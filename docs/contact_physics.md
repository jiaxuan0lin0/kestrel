# Contact physics

For people who change a contact, solver or actuator setting, or who ask why it has its value. The values are in
`manipulation/physics/newton/`: `solver_cfg.py` (solver), `contact_materials.py` (stiffness), `pad_compliance.py` (pads),
`pair_friction.py` (friction). They are the same in training, in playback and in the programs that make the start tables.

The rule behind them: a setting should be close to the real robot. We do not try to copy another simulator.

| Setting | Value | Why |
| --- | --- | --- |
| Physics rate | 240 Hz | Contact stiffness depends on it, see below |
| Contacts of hard surfaces | `solref` (1/120 s, 1), `solimp` 0.99 to 0.999 within 1 mm | 1/120 s, two physics steps, is the hardest contact MuJoCo allows at this rate. The defaults of MuJoCo let hard finger parts sink several millimetres into an object |
| Contacts of fingertip pads | 5,800 N/m per contact patch | The hand's manual: 30 N at 5.15 mm |
| Friction cones | elliptic | With pyramidal cones an object starts to slide too early in diagonal directions |
| `impratio` | 10 | With 1, held objects creep more. With 30 or 100 they creep less, but the grip slips at a lower load |
| `noslip_iterations` | 0 | Other values turn the joint friction of the hand into a dead zone |
| Collision shapes of the hand | the convex pieces of the maker's high-fidelity model | Simplified hulls cut off up to 10 mm of the real surface |
| Hand actuators | explicit PD with the gains of the maker's torque-control model, plus feed-forward torque | As on the real hand |

## If you change something

- **Another physics rate changes the contacts.** Penetration grows with the square of the time constant, and the time constant
  follows the physics step. Measure it again.
- **The tables no longer fit.** Target grasps, settled poses and starts were tested with these values.
  [Make them again](../train/PREPARE.md).
- **Checkpoints of the old physics do not load.** A checkpoint records these settings.

## Known limits

- An object pushed fast over the table can rock between its edges and tip over more easily than in reality.
- A held object creeps slowly; in the tests by less than 1 mm per second.
- The same run on a GPU does not give exactly the same numbers twice.
- Friction coefficients and pad stiffness were not measured on our own hand. The training randomises both:
  [the ranges](../manipulation/tasks/kestrel/task/README.md#domain-randomisation).

The tests behind the cones, `impratio`, the hulls and the first two limits used a 6 cm cube and an earlier model of the hand.
They were not repeated with the present one.
