// Penetration of the hand's collision hulls into an object's, for many hand poses, with Coal's exact convex distance.
// Built by hull_check.py. The Python binding of the same library gives the same numbers, about four times slower.
#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include <coal/distance.h>
#include <coal/shape/geometric_shapes.h>

using namespace coal;

struct Hulls {
    std::vector<std::unique_ptr<ConvexBase>> shapes;  // the hand's hulls, then the object's
    std::vector<double> boxes;                        // centre and half size of each, in its own frame
    DistanceRequest request;
};

// Hulls closer than this are measured (metres).
static const double kMargin = 0.0005, kBoxMargin = 0.00051;

extern "C" Hulls* hulls_new(const double* points, const long* count, int total, const double* boxes) {
    try {
        auto out = std::make_unique<Hulls>();
        out->request.enable_signed_distance = true;
        out->request.gjk_tolerance = 1e-8;
        out->request.epa_tolerance = 1e-8;
        out->boxes.assign(boxes, boxes + total * 6);
        for (int i = 0; i < total; ++i) {
            auto vertices = std::make_shared<std::vector<Vec3s>>();
            vertices->reserve(count[i]);
            for (int j = 0; j < count[i]; ++j, points += 3) vertices->emplace_back(points[0], points[1], points[2]);
            out->shapes.emplace_back(ConvexBase::convexHull(vertices, vertices->size(), true, "Qt"));
        }
        return out.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" void hulls_delete(Hulls* hulls) { delete hulls; }

// position (poses, links, 3), rotation (poses, links, 3, 3): the hand's links in the object frame; link: the link of each
// hand hull. out (poses, hand): the deepest penetration of each hand hull plus kMargin, 0 when it is farther than that.
// Returns 0, or a negative number after a failed distance.
extern "C" int hulls_depth(const Hulls* hulls, int poses, int hand, int links, const long* link, const float* position,
                           const float* rotation, double* out) {
    const int total = hulls->shapes.size();
    const Transform3s identity = Transform3s::Identity();
    try {
        for (int row = 0; row < poses; ++row) {
            for (int h = 0; h < hand; ++h) {
                const long at = long(row) * links + link[h];
                const float *p = position + at * 3, *r = rotation + at * 9;
                const double* a = hulls->boxes.data() + h * 6;
                double centre[3], half[3];
                for (int i = 0; i < 3; ++i) {
                    centre[i] = p[i] + (a[0] * r[i * 3] + a[1] * r[i * 3 + 1] + a[2] * r[i * 3 + 2]);
                    half[i] = a[3] * std::abs(r[i * 3]) + a[4] * std::abs(r[i * 3 + 1]) + a[5] * std::abs(r[i * 3 + 2]);
                }
                double deepest = 0;
                for (int o = hand; o < total; ++o) {
                    const double* b = hulls->boxes.data() + o * 6;
                    if (std::abs(centre[0] - b[0]) > half[0] + b[3] + kBoxMargin ||
                        std::abs(centre[1] - b[1]) > half[1] + b[4] + kBoxMargin ||
                        std::abs(centre[2] - b[2]) > half[2] + b[5] + kBoxMargin)
                        continue;
                    Matrix3s turn;
                    turn << r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8];
                    const Transform3s pose(turn, Vec3s(p[0], p[1], p[2]));
                    DistanceResult result;
                    const double depth = -distance(hulls->shapes[h].get(), pose, hulls->shapes[o].get(), identity,
                                                   hulls->request, result);
                    if (!std::isfinite(depth) || std::abs(depth) >= .2) return -1;
                    deepest = std::max(deepest, depth + kMargin);
                }
                out[row * hand + h] = deepest;
            }
        }
    } catch (...) {
        return -2;
    }
    return 0;
}
