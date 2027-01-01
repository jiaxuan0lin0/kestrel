# The Kestrel recipe

For everyone who wants to know what the policy sees, does and is paid for, or who changes one of these. Kestrel is one
continuous task: approach an object on a table, adjust it in contact, reach the target grasp, bring the object to a goal pose
in the air and hold it.

| If you ask | Read |
| --- | --- |
| What happens in an episode, and what counts as success | [Episode](#episode), [Ladder](#ladder), [Episode end](#episode-end) |
| What the policy is paid for | [Rewards](#rewards) |
| What the policy and the critic see | [Observations](#observations), [Sensing model](#sensing-model) |
| What an action does | [Actions](#actions) |
| Where episodes start, and which grasp comes next | [Starts and grasp sampler](#starts-and-grasp-sampler), [Continuation pool](#continuation-pool) |
| What is randomised, and how contact is simulated | [Domain randomisation](#domain-randomisation), [Physics](#physics) |
| Network sizes, PPO and exploration settings | [Network and PPO](#network-and-ppo) |

All numbers are the code defaults, which are the settings of the reference run. To change one, see
[docs/TRAINING.md](../../../../docs/TRAINING.md#settings). Each section names its source modules; paths that start with
`core/` are relative to `manipulation/tasks/kestrel/`, the others to `task/`.

| Property | Value |
| --- | --- |
| Task ID | `Isaac-Kestrel-FR3-H22-v0` |
| Robot | FR3 (7 joints) with the right H22 hand (22 joints) |
| Physics / policy rate | 240 Hz / 60 Hz |
| Episode length | 15 s for the first goal, then 3 s for each further one |
| Target | palm pose in the object frame and 22 hand joint angles, per episode |

## Episode

1. A sampler picks a target grasp and a start type. The environment takes the object of that grasp.
2. The policy climbs a ladder of 32 rows. A row is confirmed when its condition holds for a short time. The confirmed row
   never goes back within an episode.
3. The last row is confirmed when the object is held at its goal pose in the target grasp. The object then gets another goal,
   up to 11 in one episode. The episode ends in success at the last goal, and earlier at a failure or when the time is over.

## Ladder

Source: `course/ladder.py`, `course/lift.py`, `guidance/reference_depth.py`, `guidance/contact_memory.py`.

The ladder has three parts. In rows A the hand touches the object and moves it on the table until the target grasp becomes
reachable. In rows B it moves into the target grasp in contact, with the object on the table. The last rows lift the object.

| Row | Condition | Pays |
| --- | --- | --- |
| A0 | The thumb pad and one other fingertip pad each carry at least 0.1 N on the object | 7.5 |
| A1 - A9 | The reference depth is at most 13.83, 9.56, 6.61, 4.57, 3.16, 2.19, 1.51, 1.05, 0.72 cm | 7.5 each |
| A10 | The reference depth is at most 0.5 cm, or the final hold B10 is met. Switches to rows B | 7.5 |
| B0 | At least two of the fingers that touch the object in the reference grasp carry load | 15 |
| B1 - B9 | Palm and fingertip pad errors within the bands below, hand loaded | 15 each |
| B10 | Palm within 2 cm and 10 deg, pads within 2 cm and 25 deg, with the reference contact of B0 | 100 |
| 11 - 11.8 | Object ever closer to its goal pose in position and rotation, nine rows with tighter bands (below) | 15 each |
| 12 | Object within 2 cm and 10 deg of its goal pose, with the palm and pad bands of B10 | 100 for each goal |

The reference depth says whether the target grasp is reachable. It places the target hand on the object's current pose and
measures how deep the lowest point of that hand is below the table top. At zero the whole hand fits above the table.

Bands of rows B1 to B9. The pad error is that of the worst fingertip.

| Row | Palm position (cm) | Palm rotation (deg) | Pad position (cm) | Pad angle (deg) |
| --- | --- | --- | --- | --- |
| B1 | 15.89 | 134.8 | 15.89 | 147.8 |
| B2 | 12.62 | 101.0 | 12.62 | 121.3 |
| B3 | 10.02 | 75.6 | 10.02 | 99.6 |
| B4 | 7.96 | 56.6 | 7.96 | 81.7 |
| B5 | 6.32 | 42.4 | 6.32 | 67.1 |
| B6 | 5.02 | 31.8 | 5.02 | 55.1 |
| B7 | 3.99 | 23.8 | 3.99 | 45.2 |
| B8 | 3.17 | 17.8 | 3.17 | 37.1 |
| B9 | 2.52 | 13.4 | 2.52 | 30.5 |

Bands of the lift rows. The first two columns are the errors of the object from its goal pose; both must hold.

| Row | Object position (cm) | Object rotation (deg) | Palm position (cm) | Palm rotation (deg) | Pad position (cm) | Pad angle (deg) |
| --- | --- | --- | --- | --- | --- | --- |
| 11 | 29.6 | 134.8 | 5.0 | 30.0 | 3.0 | 50.0 |
| 11.1 | 22.0 | 101.0 | 4.7 | 27.8 | 2.9 | 47.2 |
| 11.2 | 16.3 | 75.6 | 4.3 | 25.6 | 2.8 | 44.4 |
| 11.3 | 12.1 | 56.6 | 4.0 | 23.3 | 2.7 | 41.7 |
| 11.4 | 8.9 | 42.4 | 3.7 | 21.1 | 2.6 | 38.9 |
| 11.5 | 6.6 | 31.8 | 3.3 | 18.9 | 2.4 | 36.1 |
| 11.6 | 4.9 | 23.8 | 3.0 | 16.7 | 2.3 | 33.3 |
| 11.7 | 3.6 | 17.8 | 2.7 | 14.4 | 2.2 | 30.6 |
| 11.8 | 2.7 | 13.4 | 2.3 | 12.2 | 2.1 | 27.8 |
| 12 | 2.0 | 10.0 | 2.0 | 10.0 | 2.0 | 25.0 |

How a row is confirmed:

- **Rows A and B** need 12 consecutive control steps (0.2 s) in which the condition holds and the table supports the
  object at every physics step. A1 to A10 are counted in parallel, and so are B0 to B10, so a deep row can confirm the rows
  before it.
- **Lift rows** need 12 control steps in total. A break does not reset the count. They are confirmed one after the other.
  The hand must not lean on the table (at most 5 N in total). The bands are the same for every goal, near or far. So the
  rows 11 to 11.8 whose bands the object already meets when B10 is confirmed are passed at that moment. Row 12 never is.
- **Payment** is spread over the 12 steps: each new best count pays one twelfth, and the confirmation pays the rest.
- **Rows met at the start are not paid.** A start that already meets some A or B rows passes them without payment. So do
  the lift rows passed at B10. B0 is not paid either when a deeper B row is confirmed first.

### Goal pose

Source: `course/goal_pose.py`, `course/next_goal.py`, `state/goal_distance.py`, `mdp/object_goal.py`.

A goal is a position and an orientation of the object in the robot base frame. The policy knows the first one from the first
step.

- **Draw.** At a native start 256 random arm postures are drawn around the start posture. The target grasp in the palm of each
  gives a pose of the object. A pose counts when the object is 0.30 to 0.75 m in front of the robot, within 0.35 m to the side
  and 0.10 to 0.50 m high, and when the arm, the palm and the object stay clear of the table. The goal is the one whose tilt is
  nearest to a tilt drawn from 0 to 90 deg. If none counts, the goal is straight up, 0.25 to 0.35 m above the robot base.
- **Errors.** The position error is the way of the centroid of the object's surface to its place at the goal. The rotation
  error is the angle of the turn that is left. The rows, the progress payments and the critic all read these two.
- **Next goals.** When row 12 is confirmed, the goal changes and the episode goes on with the same grasp. The next goal is drawn
  in the same way around the present arm posture, at most 20 cm and 90 deg from the object. That step is still paid by the old
  goal, and the next observation shows the new one. Row 12 starts again and pays again; the rows below it stay confirmed.
- **Statistics.** The success of an episode, also for the grasp sampler, means that its first goal was reached. What follows is
  logged in `Metrics/next_goal/`.

## Rewards

Source: `mdp/rewards.py`, `guidance/best_progress.py`, `core/mdp/rewards.py`, `core/mdp/balanced_failure.py`.

### Best-so-far progress

These terms guide the policy between rows. Each term pays only when its quantity becomes better than its best value so far.
Losing progress and regaining it pays nothing. Most records restart at each newly confirmed row; those of the reference
depth and the pad distances last for the whole episode, those of the object's two errors until its goal changes. "-" means
that the term does not pay in that part.

| Quantity | Rows A | Rows B and lift | Unit |
| --- | --- | --- | --- |
| Reference depth, while the object is on the table | 80 | 160 | per m |
| Palm position error | 37.5 | 75 | per m |
| Palm rotation error | 4 | 8 | per rad |
| Thumb pad to object, nearest other pad to object | 7.5 | - | per m, only for A0 |
| Share of the reference fingers in contact | - | 8 | per full share |
| Finger path length to its place, each finger / worst finger | - | 4.8 / 48 | per m |
| Fingertip pad angle, each finger / worst finger | - | 0.96 / 4.8 | per rad |
| Hand joint error, RMS and maximum | - | 0.2 each | per rad |
| Approach angle of the target hand from straight down, beyond 100 deg | 20 | 40 | per rad |
| Contact hold | 4 | 8 | per full level |
| Position error of the object from its goal pose | - | 75 | per m, lift rows, while the object is held |
| Rotation error of the object from its goal pose | - | 8 | per rad, lift rows, while the object is held |
| Reference grasp kept during the lift | - | 4 | per full level, lift rows |

- The finger path length goes around the object. It comes from a learned field over the whole hand (`guidance/hand_rope.py`) plus
  the penetration depth of the finger nodes, read from the object's signed distance field (`guidance/object_sdf.py`).
- On rows B1 to B10 the palm and finger payments are scaled by a contact memory between 0.1 and 1. It rises when the
  reference contact is held for 0.2 s and survives losses of up to 1 s.
- The contact hold is a level, not a record: losing contact takes its payment back. The finger terms also become
  two-way once the hand has been inside the final bands.
- If the object's position error grows by 2.5 cm from its best value, or its rotation error by 12.5 deg, the payment for what
  was lost is taken back, for each of the two on its own.
- `table_region_level` pays up to 0.015 per control step while the object is supported near the middle of the table, in
  rows A and B. It falls to half at 19.5 cm in x and 29 cm in y from the centre.

### Milestones and contact records

| Term | Pays |
| --- | --- |
| `ladder_milestone` | The row payments of the ladder table |
| `thumb_contact_record`, `finger_contact_record` | Up to 0.05 each, for thumb and finger contact, scaled by the pose quality |
| `grasp_confirmation_record`, `grasp_stability_record` | Up to 0.4 and 1.0, for holding a contact without a break and then keeping it |
| `success_hold_record` | Up to 2.0, for the share of the final hold reached |

### Costs

| Term | Charge |
| --- | --- |
| `time_out`, `overload`, `object_out_of_bounds` | -5 at the ending |
| `balanced_failure_tail` | At a failure: about what waiting for the time limit would have cost. It fades in as the success rate of the exploration block rises |
| `lift_return_drop_cost` | -1 when a lifted object returns to the table, and -1 when it is dropped |
| `hand_object_force_cost` | 0.05 per s and N above 25 N on each hand body, at most 3 per s |
| `table_contact_cost` | 0.05 per s and N by which the object presses on the table above its weight plus 5 N, at most 3 per s |
| `table_force_excess_cost` | 0.075 per N s above 20 N, for the body that presses hardest on the table |
| `hand_joint_load_cost` | 0.01 per s times the sum of squared joint loads, each relative to its torque limit |
| `hand_command_over_limit_cost` | 0.15 times the amount by which the hand command exceeds its limits |

Four terms exist but are off in this recipe: `success_bonus`, `table_success_bonus`, `feedforward_fight_cost` and
`fall_clawback`. A step with a solver fault gives zero reward (`zero_reward_on_solver_fault`).

## Episode end

Source: `mdp/terminations.py`, `safety/out_of_bounds.py`, `safety/object_safety.py`.

| Ending | Condition |
| --- | --- |
| `success` | Row 12 confirmed at the last goal |
| `time_out` | 15 s before the first goal is reached, 3 s after the latest one |
| `hand_table_overload`, `hand_object_overload` | Smoothed total contact force of the hand and arm on the table, or on the object, of 100 N or more |
| `object_out_of_bounds` | Object centre more than 5 mm below the table top, or outside x -0.45 to 0.50 m, y -0.55 to 0.55 m |
| `solver_fault` | The physics solver failed in this environment; the episode is discarded |

A dropped object does not end the episode as long as it stays on the table.

## Observations

Source: `mdp/observations.py`, `core/mdp/observations.py`, `core/mdp/hand_object_geometry.py`, `core/sensing/sensor_model.py`.

### Actor

The actor reads only measured, commanded or known quantities. Joint and object readings pass through the sensing model
below.

| Group | Size | Content |
| --- | --- | --- |
| `policy` | 192 | See the next table |
| `feedforward_command` | 22 | Held feed-forward of each hand joint |
| `object_goal` | 18 | What is left to the goal pose of the object: the way (3) and the turn (6) of the object in the axes of the robot base, then those of the palm to the target grasp at the goal, in its own axes. All 0 at the goal |
| `object_shape` | 30 | Frozen shape code (26) and object size (4) |
| `fingertip_error` | 40 | The way and the turn of each fingertip to its place in the target grasp, in the palm frame |
| `hand_object_geometry` | 18 surface tokens | The hand keypoints now and the object's surface near each of them |
| `target_hand_geometry` | 18 surface tokens | The same for the hand in the target grasp |
| `hand_split` | 132 | Used only by the split head, see [Actions](#actions) |
| `policy_block` | embedded to 32 | Index of the exploration block |

| Part of `policy` | Size |
| --- | --- |
| Arm and hand state: palm pose and twist, arm joints, hand joints, velocities, target errors | 109 |
| Object pose in the palm frame | 9 |
| Object pose in the robot base frame | 9 |
| Error to the target grasp: palm pose and hand joints | 31 |
| Target grasp, and the object index (not fed to the network) | 32 |
| Magnitude of the palm position and rotation error | 2 |

### Critic

The critic also reads the simulated state without noise:

- the `policy`, `object_goal` and geometry groups computed from the true state, and the columns of the actor's input that
  differ from them;
- ladder state, counts of the current rows and the gaps to the best-so-far records;
- lift state: the object's two errors from its goal, now and when the way to it began, the goals still to come, carried
  weight, slip, support by the table;
- contact memory, forces relative to their limits, remaining time;
- the drawn delays and biases of the sensing model;
- the drawn physics: density, friction factors, pad stiffness.

`target_hand_geometry` is the same for both. These inputs are five more tokens of the critic: what the actor reads, the errors
of the sensing, the physics, the progress of the task, the gaps to the best so far.

### Sensing model

Drawn per episode unless noted. The delays have a resolution of one physics step.

| Quantity | Value |
| --- | --- |
| Hand command delay | 0 to 25 ms |
| Arm command delay | 0 to 33 ms |
| Joint reading delay | 0 to 25 ms |
| Object pose delay | 0 to 150 ms, with a jitter of up to 17 ms per frame |
| Object pose rate | 30 Hz, 2.5 % of the frames missing |
| Object pose bias | position within 3 mm and rotation within 1.5 deg, plus a fit error within 2 mm and 1 deg |
| Object pose noise per frame | 7 mm (standard deviation per axis), rotation within 3.54 deg |
| Hand joint reading noise | 0.01 rad and 0.1 rad/s |
| Hand joints that hold their last command | starts with probability 0.05 per step, 3 joints for 1 to 6 steps |
| Whole command missed | probability 0.01 per step |

## Actions

Source: `core/control/arm_actions.py`, `core/control/actions.py`, `core/rl/split_head.py`, `core/rl/model/d2.py`,
`manipulation/controllers/fr3_joint_delta.py`.

The policy outputs 29 values in [-1, 1]: 7 for the arm and 22 for the hand.

**Arm.** Each value is a joint speed. The controller integrates it into a joint target and holds the target when the value
is zero.

| Setting | Value |
| --- | --- |
| Maximum joint speed | 0.64 rad/s (joints 1 to 4), 0.96 rad/s (joints 5 to 7) |
| Maximum joint acceleration | 4 rad/s^2 |
| Margin to the joint limits | 0.10 rad |
| Low-level control | joint PD with gravity compensation, inside the FR3's position-dependent speed limits |

**Hand.** Each value is one net drive of a joint. One unit is 0.02 rad per step (1.2 rad/s), or the feed-forward torque that
gives the same PD torque. Under load the drive must go partly into the joint target and partly into the feed-forward torque:

- A small split head estimates the external load on each joint. It learns only from a supervised loss on the simulated
  contact load, not from the PPO loss.
- The estimate sets the share of the drive that becomes feed-forward torque. The rest moves the joint target.
- A drive against the current feed-forward first reduces that feed-forward.

The environment action therefore has 51 values: 7 arm, 22 hand targets, 22 feed-forward torques. There is no command filter.

## Starts and grasp sampler

Source: `mdp/reset.py`, `core/mdp/arm_reset.py`, `core/mdp/arm_starts.py`, `core/mdp/start_bins.py`,
`core/targets/target_sampling.py`.

| Start | Description |
| --- | --- |
| Hover | Object at rest in a random table cell. Open hand above the table: palm x -0.25 to 0.15 m, y -0.25 to 0.25 m, height 0.15 to 0.40 m, tilt within 30 deg, yaw within 60 deg, at least 6 cm from the object |
| Near | Hand at the reference palm pose around the object, with the fingers between open and the reference grasp. Object on the table or held just above it |

- Objects start at x -0.10 to 0.10 m and y -0.15 to 0.15 m in 5 cm cells, with 16 yaw directions.
- Near starts come from a table computed in advance. Starts with the object held up were checked in simulation, and they
  begin with a feed-forward torque that holds the object.
- Near starts that already meet row B9 are limited to about 20 % of the native starts.
- A near start whose inverse kinematics fail at reset becomes a hover start.

The sampler draws pairs of a grasp and a start type. The weight of a pair grows with (1 - s)^2, where s is a running average
of its success. A floor of 0.55 and a cap of 5 times the uniform share keep every pair in training. Only native starts count
for s.

### Continuation pool

Source: `pool/`.

A share of 30 % of the environments does not start from a native start but from a stored state of an earlier episode.

- States are stored when an episode confirms a row, and from supported moments of episodes that confirm none. States after
  the first lift-off are not stored.
- A restored episode continues with the row, the physics draws and the sensing state of its source.
- The LSTM memory of a restored state is computed again with the current networks from the 16 steps before it.
- Per target, states are dropped after 50 updates, but the newest 16 stay. At most 256 are kept.

## Domain randomisation

Source: `env_cfg.py`, `core/scene/`.

| Quantity | Range | Drawn |
| --- | --- | --- |
| Friction of hand pads, hand shell, object and table | factor 0.5 to 2, each on its own | per environment |
| Object mass, known prop mass m | 0.5 m to min(2 m, 0.5 kg), log-uniform | per environment |
| Object mass, other objects | density 300 to 2700 kg/m^3, at most 0.5 kg | per environment |
| Joint PD gains | factor 0.8 to 1.2 | per environment |
| Arm joint friction | 0 to 1.2 N m (joints 1 to 4), 0 to 0.8 N m (joints 5 to 7) | per environment |
| Fingertip pad stiffness | factor 0.5 to 2, log-uniform | per environment |
| Table height | -1 to 1 cm | per episode |
| Goal pose of the object | see [Goal pose](#goal-pose) | per goal |

The sensing model above is part of the randomisation. Playback uses the nominal physics and keeps the sensing model.

Nominal friction coefficients: hand pad 0.8, hand skin 0.6, metal 0.1, arm 0.5, object 0.5, table 0.2; object on table 0.35.

## Physics

Source: `manipulation/physics/newton/solver_cfg.py`, `manipulation/physics/newton/contact_materials.py`,
`core/newton/solver_health.py`.

Newton detects the contacts and MuJoCo Warp solves them: Newton solver, implicit-fast integrator, elliptic friction cones,
50 iterations and 50 line search steps, 1 step per 1/240 s. The fingertip pads are compliant (5800 N/m). All other contacts
are stiff. Every environment has fixed contact buffers. An overflow or a high rate of solver faults stops the run.
[Contact physics](../../../../docs/contact_physics.md) gives the reasons for these values.

## Network and PPO

Source: `runner_cfg.py`, `core/rl/`.

| Setting | Value |
| --- | --- |
| Actor and critic | separate networks: tokens, 2 Transformer layers, a memory for each token, 2 Transformer layers, output blocks |
| Tokens | 256 wide: one for each finger, the palm, the arm, the object's pose, its shape, the target grasp and the object's goal; the critic has five more (`core/rl/model/entity_tokens.py`) |
| Surface tokens | 36, which every Transformer layer reads: near 18 points of the hand now and of the hand in the target grasp, from the surface points and the frozen shape encoder's local features (`core/rl/model/surface_tokens.py`) |
| Memory | one LSTM with 256 units for each token. A token goes on as `x + a W3(SiLU(W1 z) * W2 z)` with `z = [norm(x), LSTM(norm(x))]` and a learned `a` that starts at 0.1 |
| Output blocks | gated residual blocks, 1024 wide (`core/rl/model/heads.py`) |
| Input normalisation | running mean and variance; the goal of the object and the columns that only some rows use enter as they are |
| Value normalisation | the critic learns returns normalised by their running mean and variance (`core/rl/value_normalization.py`) |
| Initial action standard deviation | 0.6 |
| Steps per environment and update | 16 (also the LSTM's backpropagation length) |
| Epochs / minibatches | 2 / 4. Each minibatch is computed in `agent.micro_batches` = 4 parts with accumulated gradients: the same gradient in less memory. With more parts set `agent.entity_token_chunk_rows` to the rows of a part (8,192 environments, 8 parts: 4096) |
| Discount / GAE lambda | 0.998 / 0.95 |
| Clip range / gradient norm | 0.2 / 1.0 |
| Critic learning rate | 3e-4, fixed |
| Actor learning rate | starts at 1e-4, within 1e-6 to 5e-4; follows the mean KL of an epoch (threshold 0.016) |
| Bounds loss | 1e-4 on action means beyond 1.1, 1e-3 on commands that the controller discards |
| Weight decay | proportional to the squared learning rate, on every matrix of the tokens, the Transformer, the LSTMs and the output blocks: factor 0.04 for the actor, 0.08 for the critic, 0.04 for the layer that joins the tokens for the output blocks (`agent.*_square_decay`). Not on biases, norms, the output layer and the learned vectors that start near 1 (`core/rl/model/token_decay.py`). Small shares are summed in float64 before they reach the weights (`core/rl/square_decay.py`) |

**Exploration blocks (SAPG).** The environments are split into four equal blocks. All blocks share the networks and differ in
a learned block embedding and in their entropy coefficients. Each block trains on its own samples. Playback uses the last
block.

| Block | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| Entropy coefficient, arm | 8.5e-4 | 7.0e-4 | 5.9e-4 | 5.0e-4 |
| Entropy coefficient, hand | 4.8e-4 | 4.0e-4 | 3.4e-4 | 2.9e-4 |

**Several GPUs.** Every rank owns whole objects, and with them their targets, sampler statistics and pool states
(`course/rank_local.py`). Only gradients, normalisation statistics and logs are combined. With
`env.object_placement=replicated` every rank holds all objects and the ranks share one sampler; pool states stay on the rank
that recorded them ([Object placement](../../../../docs/object_placement.md)).
