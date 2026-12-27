// CUDA kernels of the route planner. Each one is the hand-written form of a PyTorch expression in world.py / paths.py
// and keeps its order of operations (no fused multiply-adds except the written ones).

__device__ inline float dot3(float a, float b, float c, float x, float y, float z) {
    return c * z + fmaf(b, y, a * x);
}

// A link's rotation (columns 0-2) and position (column 3), row by row.
struct Pose { float v[12]; };

// The pose of the lane's parent (identity rotation at the palm, parent < 0). One warp holds the 32 links of a hand.
__device__ __forceinline__ Pose from_parent(Pose a, int parent) {
    Pose b;
    #pragma unroll
    for (int j = 0; j < 12; j++) {
        float r = __shfl_sync(0xffffffff, a.v[j], parent & 31);
        b.v[j] = parent >= 0 ? r : float(j % 4 == j / 4);
    }
    return b;
}

__device__ __forceinline__ Pose compose(Pose parent, Pose r) {
    Pose out;
    #pragma unroll
    for (int j = 0; j < 12; j++) {
        int row = j & ~3, col = j & 3;
        out.v[j] = dot3(parent.v[row], parent.v[row + 1], parent.v[row + 2], r.v[col], r.v[4 + col], r.v[8 + col]);
        if (col == 3) out.v[j] += parent.v[row + 3];
    }
    return out;
}

// A link's pose in its parent: the fixed rotation times a turn about its z axis (every joint of the hand turns about z).
__device__ __forceinline__ Pose joint_pose(const float* fixed, const float* offset, float sn, float cs) {
    Pose out;
    #pragma unroll
    for (int row = 0; row < 3; row++) {
        const float* f = fixed + row * 3;
        out.v[4 * row] = fmaf(f[1], sn, f[0] * cs);
        out.v[4 * row + 1] = fmaf(f[1], cs, f[0] * (-sn));
        out.v[4 * row + 2] = f[2];
        out.v[4 * row + 3] = offset[row];
    }
    return out;
}

// Points on the links of `count` hands, in the palm frame. info: joint column, then the parents of the three
// pointer-doubling rounds, 32 lanes each.
extern "C" __global__ void forward(const float* __restrict__ q, const float* __restrict__ fixed,
        const float* __restrict__ offsets, const int* __restrict__ info, const int* __restrict__ link,
        const float* __restrict__ local, float* __restrict__ out, int count, int points) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32, t = threadIdx.x & 31;
    if (i >= count) return;
    int column = info[t];
    float a = column >= 0 ? q[i * 28 + column] : 0.f, sq = a * a;
    float th = sqrtf(sq + 1.e-20f);
    float A = sq < 1.e-6f ? 1.f - sq / 6.f : sinf(th) / th;
    float B = sq < 1.e-6f ? .5f - sq / 24.f : (1.f - cosf(th)) / sq;
    float sn = A * a, cs = 1.f - B * sq;
    Pose r = joint_pose(fixed + (t + 1) * 9, offsets + (t + 1) * 3, sn, cs);
    #pragma unroll
    for (int k = 0; k < 3; k++) {
        int parent = info[32 * (1 + k) + t];
        Pose next = compose(from_parent(r, parent), r);
        #pragma unroll
        for (int j = 0; j < 12; j++) if (parent >= 0) r.v[j] = next.v[j];
    }
    for (int first = 0; first < points; first += 32) {
        int index = first + t, j = min(index, points - 1);
        float x = local[j * 3], y = local[j * 3 + 1], z = local[j * 3 + 2];
        Pose p = from_parent(r, link[j] - 1);
        #pragma unroll
        for (int row = 0; row < 3; row++) {
            float v = dot3(p.v[4 * row], p.v[4 * row + 1], p.v[4 * row + 2], x, y, z);
            if (index < points) out[(i * points + index) * 3 + row] = p.v[4 * row + 3] + v;
        }
    }
}

// Gradient of `compose` for the lane as parent (left, arrives from its child) and as child (right).
__device__ __forceinline__ Pose compose_grad(Pose parent, Pose r, Pose g, int child) {
    Pose left, right, out;
    #pragma unroll
    for (int j = 0; j < 12; j++) {
        int u = j / 4, v = j % 4;
        right.v[j] = v == 3
            ? fmaf(parent.v[u + 8], g.v[v + 8], parent.v[u] * g.v[v]) + parent.v[u + 4] * g.v[v + 4]
            : fmaf(parent.v[u + 8], g.v[v + 8], fmaf(parent.v[u + 4], g.v[v + 4], parent.v[u] * g.v[v]));
        if (v == 3) left.v[j] = g.v[u * 4 + 3];
        else {
            float m = g.v[u * 4] * r.v[v * 4] + g.v[u * 4 + 1] * r.v[v * 4 + 1] + g.v[u * 4 + 2] * r.v[v * 4 + 2];
            left.v[j] = m + g.v[u * 4 + 3] * r.v[v * 4 + 3];
        }
    }
    #pragma unroll
    for (int j = 0; j < 12; j++) {
        float d = __shfl_sync(0xffffffff, left.v[j], child & 31);
        out.v[j] = right.v[j] + (child >= 0 ? d : 0.f);
    }
    return out;
}

__device__ inline float column_dot(const float* r, Pose g, int u, int v) {
    return fmaf(r[u + 6], g.v[v + 8], fmaf(r[u + 3], g.v[v + 4], r[u] * g.v[v]));
}

// d (sum of grad * points) / d q. child: the inverse of the three parent rounds; first / order: the points of a link.
extern "C" __global__ void backward(const float* __restrict__ q, const float* __restrict__ fixed,
        const float* __restrict__ offsets, const int* __restrict__ info, const int* __restrict__ child,
        const float* __restrict__ local, const int* __restrict__ first, const int* __restrict__ order,
        const float* __restrict__ grad, float* __restrict__ dq, int count, int points) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32, t = threadIdx.x & 31;
    if (i >= count) return;
    Pose g = {};
    for (int k = first[t]; k < first[t + 1]; k++) {
        const float* b = grad + (i * points + order[k]) * 3;
        const float* p = local + order[k] * 3;
        #pragma unroll
        for (int u = 0; u < 3; u++) {
            g.v[u * 4 + 3] += b[u];
            #pragma unroll
            for (int v = 0; v < 3; v++) g.v[u * 4 + v] += b[u] * p[v];
        }
    }
    int column = info[t];
    float w = column >= 0 ? q[i * 28 + column] : 0.f, sq = w * w;
    float th = sqrtf(sq + 1.e-20f);
    float st = sinf(th), ct = cosf(th);
    float A = sq < 1.e-6f ? 1.f - sq / 6.f : st / th;
    float B = sq < 1.e-6f ? .5f - sq / 24.f : (1.f - ct) / sq;
    const float* r = fixed + (t + 1) * 9;
    Pose x = joint_pose(r, offsets + (t + 1) * 3, A * w, 1.f - B * sq);
    Pose a = from_parent(x, info[32 + t]), y = compose(a, x);
    Pose b = from_parent(y, info[64 + t]), z = compose(b, y);
    Pose c = from_parent(z, info[96 + t]);
    g = compose_grad(c, z, g, child[64 + t]);
    g = compose_grad(b, y, g, child[32 + t]);
    g = compose_grad(a, x, g, child[t]);
    if (t < 6) dq[i * 28 + t] = 0.f;
    if (column < 0) return;
    // Through so3_exp in the order of its automatic differentiation.
    float d00 = column_dot(r, g, 0, 0), d01 = column_dot(r, g, 0, 1);
    float d10 = column_dot(r, g, 1, 0), d11 = column_dot(r, g, 1, 1);
    float da = d10 * w - d01 * w, db = -sq * d00 - sq * d11;
    float dt;
    if (sq < 1.e-6f) dt = -db / 24.f - da / 6.f;
    else {
        float dth = (db / sq * st - da * (A / th)) + da / th * ct;
        dt = -db * (B / sq) + dth / (2.f * th);
    }
    float kd = (d00 * B * w) + (d11 * B * w);
    float k10 = -kd + d10 * A, k01 = kd + d01 * A;
    dq[i * 28 + column] = k10 - k01 + dt * w + dt * w;
}

// Points -> grid_sample coordinates (z, y, x) and the distance to the grid's box.
extern "C" __global__ void to_grid(const float* __restrict__ p, const float* lower, const float* upper,
        float* __restrict__ g, float* __restrict__ outside, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float t[3];
    #pragma unroll
    for (int a = 0; a < 3; a++) {
        float x = p[i * 3 + a], l = lower[a], h = upper[a];
        float v = fminf(fmaxf(l, x), h);
        g[3 * i + 2 - a] = 2.f * (v - l) / (h - l) - 1.f;
        t[a] = x - v;
    }
    outside[i] = sqrtf((t[0] * t[0] + t[2] * t[2]) + t[1] * t[1]);
}

extern "C" __global__ void to_grid_backward(const float* __restrict__ p, const float* lower, const float* upper,
        const float* __restrict__ grad, const float* __restrict__ grad_outside, const float* outside,
        float* __restrict__ out, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float d = outside[i], w = grad_outside[i];
    #pragma unroll
    for (int a = 0; a < 3; a++) {
        float x = p[3 * i + a], l = lower[a], h = upper[a], v = fminf(fmaxf(x, l), h);
        float dr = d > 0.f ? w * ((x - v) / d) : 0.f;
        float dv = 2.f * (grad[3 * i + 2 - a] / (h - l)) - dr;
        dv = x < l || x > h ? 0.f : (x == l || x == h ? dv * .5f : dv);
        out[3 * i + a] = dr + dv;
    }
}

// Gradient of 0.5 * relu(radius - distance - allowance * near + margin)^2 for the distance and for `near`, and the
// relu itself. The first and last pose of a path are fixed.
extern "C" __global__ void repulsion(const float* __restrict__ distance, const float* __restrict__ near,
        const float* __restrict__ allowance, const float* radius, const float* margin,
        float* __restrict__ grad_distance, float* __restrict__ grad_near, float* __restrict__ push,
        int count, int poses, int balls) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int frame = i / balls, ball = i % balls, pose = frame % poses;
    float a = allowance[(frame / poses) * balls + ball];
    float raw = radius[ball] - distance[i];
    float z = (pose > 0 && pose < poses - 1) ? fmaxf(0.f, (raw - a * near[i]) + margin[frame]) : 0.f;
    grad_distance[i] = -z;
    grad_near[i] = (-z) * a;
    push[i] = z;
}
