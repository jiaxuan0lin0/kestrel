# Training performance checks

The local `train.py` launcher budgets CPU threads from the process's allowed
CPU affinity divided by `LOCAL_WORLD_SIZE` (capped at 32). For a 48-CPU,
four-worker allocation this gives 12 threads per worker. `--cpu-threads 6`
overrides this budget. The budget covers PyTorch, math-library environment
variables, SimulationApp, Carbonite/TBB defaults, and USD's Work scheduler.
Kit's USD extension resets PXR/OpenBLAS environment variables to 16 while it
loads, so the launcher reapplies the budget after extension loading.

Add `--startup-profile /absolute/output/directory` to a normal training command
to write `startup_rankN.json`. The spans include scene creation, PhysX stage
attachment/loading, simulation views, articulation/rigid-object initialization,
and individual contact sensors. Spans are nested: do not sum inclusive parent
spans with their children. Timers use wall time without extra GPU synchronizations
and are removed before the training loop.

Fabric replication is a separate existing configuration option:
`env.scene.clone_in_fabric=true`. `sim.use_fabric=true` does not enable it.
The installed Isaac Lab scene implementation stores this option but does not
forward it to `physx_replicate(use_fabric=...)`. The local launcher now forwards
it during scene construction when explicitly enabled, without editing Isaac Lab.
The `[PERF] Forwarding clone_in_fabric=True` message confirms this adapter ran.
Validate resets, contact filtering and complete PPO updates before selecting it
for a task. Changing only a launcher's thread count cannot make serial USD/PhysX
initialization use every GPU.

The four-GPU, 16384-environment-per-rank comparison on 2026-09-23 found no
overall gain from the Fabric/thread/contact-binding combination: environment
startup was 800.97 s before and 821.89 s after; steady PPO iterations averaged
28.59 s and 28.62 s. Fabric stays disabled by default. The contact-binding change
itself reduced the measured binder call from about 3.61 ms to 2.80 ms; that local
improvement is not an end-to-end throughput claim.

## Experimental single physics load

`--experimental-single-physics-load` on `train.py` skips the second forced USD
physics load only after a successful GPU stage attachment. The normal CPU path
and failed attachments retain the original load. This option is **off by
default**, is scoped to initial environment creation, and changes no physics
parameters, rewards or observation storage.

The full four-GPU test reduced environment initialization from **800.97 s to
408.80 s** (13.35 to 6.81 minutes, about 49%). Six PPO iterations completed;
the last four averaged 27.64 s versus 28.59 s for the baseline. These are short,
fresh-policy measurements, not a guaranteed long-run throughput improvement.

It is not numerically identical to the original initialization. A four-GPU
fixed-action comparison had identical initial states, then differences up to
15 micrometres in object position, 0.00123 rad in joint position, 0.204 N in
palmar force, and one contact count. Repeating the original path was exactly
reproducible in that test. Use this as an explicit startup experiment; short
PPO tests do not establish equivalent long-run learning or convergence.

To try it, append `--experimental-single-physics-load` to the existing
`train/train.py` command. Leave `env.scene.clone_in_fabric=false`
to match the measured configuration. The CPU budget and contact-binding cache
are already enabled without this experimental switch.

## Physics-tick contact reads and host synchronization (2026-09-29)

A Grasp policy step runs 12 physics ticks. On one RTX 5090 with 16384
environments, the step took 786 ms, of which PhysX simulation took 237 ms. The
GPU was busy for only about a third of the step. Most of the remaining time was
host work on every tick. The largest per-tick costs were:

- **Hand contact reads.** The tracker read 26 single-body contact sensors, at
  two PhysX tensor-API calls and a copy kernel each. Palmar retention read
  25 raw-contact views. Together these took 77 tensor-API calls per tick,
  about 130 ms per step.
- **CoM reads.** Isaac Lab re-read every environment's link-local center of
  mass from the CPU-side PhysX model after each physics step and joint write.
  At 16384 environments one read takes about 52 ms. The proprioception link
  velocities triggered one read every policy step, and the palm-Jacobian
  refresh after resets another.
- **Uploads that synchronize.** Joint gathers with Python lists, Isaac Lab
  target setters given lists, and per-target boolean gathers in the reset
  metrics each uploaded data and synchronized. There were about 1000 host
  synchronizations per step.

Changes. Each of these produces exactly the same values as before:

- `mdp/hand_contact_view.py` creates one PhysX contact view over the 26
  hand-body sensor bodies, with filters `[Object, Table]`.
  - The tracker's force magnitudes come from one force-matrix call per tick.
  - The palmar classifier read its rows of the view's raw contact buffer
    (2026-10-10: possession S2 replaced it; the view reads no raw contacts).
  - When the view is created, its body-major layout is checked against the
    sensors' paths.
  - An environment that has not been stepped since its reset reads zero, as
    the sensor buffers do.
  - Scenes without PhysX sensors, such as unit-test doubles, keep the
    per-sensor path.
  - Building the view costs about 85 s once at startup with 16384
    environments, because PhysX matches one pattern per body.
- `controllers/static_com.py` reuses Isaac Lab's CoM buffer for the hand
  after one PhysX read. This is valid because hand CoMs never change in this
  task: only `set_coms_index` writes CoMs, and it writes that same buffer.
- Joint gathers use cached device indices (`mdp/joint_index.py`).
- Isaac Lab target setters receive cached int32 Warp id arrays.
- Reset metrics are copied to the host in one transfer. The per-target means
  are then grouped on the host.
- Clearance constants are uploaded once.

Measured with `logs/validation/perf_audit_20260929/profile_rollout.py`: real
Grasp runner, replay and curriculum evaluation enabled, starting from Contact
model_71, one RTX 5090, 16384 environments.

- **Collection:** 25.9 s → 19.7 s per PPO iteration (24 % less). A policy
  step fell from 786 ms to 590–610 ms.
- **Unchanged:** learning time (about 2.5 s) and peak GPU memory
  (22.0 GiB → 22.1 GiB).
- **Largest remaining host cost:** the tracker's own elementwise tick
  computation, about 160 ms per step and about 1100 kernel launches per tick.

Verification:

- **Seeded rollouts.** Seeded 128-environment rollouts ran for 120 steps. At
  every step, every observation, reward, termination, tracker, progress,
  safety, credit and palmar tensor, and the physical state, was bitwise
  identical to the previous code. So were the logged metrics.
- **Unit tests.** `tests/kestrel/core/test_physics_tick_batching.py` passes, and
  the rest of the suite has the same failure set as before these changes.
