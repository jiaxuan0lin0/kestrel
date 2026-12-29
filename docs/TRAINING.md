# Settings, metrics and checkpoints

For everyone who watches a run, changes a setting or uses a checkpoint. A setting goes behind the command that starts the run:

```bash
train/launch.sh --name test --updates 1000 -- --seed 43 agent.save_interval=200
```

How to start and continue a run is in [train/README.md](../train/README.md), what the settings of the task mean in the
[recipe](../manipulation/tasks/kestrel/task/README.md).

- [Watch a run](#watch-a-run)
- [Settings](#settings)
- [Several GPUs](#several-gpus)
- [Output files](#output-files)
- [Move a run to another machine](#move-a-run-to-another-machine)
- [Checkpoint contract](#checkpoint-contract)
- [Playback](#playback)

## Watch a run

```bash
tensorboard --logdir runs/NAME
```

| Tag | Meaning |
| --- | --- |
| `Ladder/milestone/final_rate` | Final success: share of ended episodes that confirmed the last row |
| `Ladder/milestone/{contact_entry,reach,final_hold,lift}_rate` | Share of ended episodes that got this far |
| `Ladder/row_<k>_<label>/reached_rate` | The same for every ladder row; shows where episodes stop |
| `Ladder/native_hover/...`, `Ladder/native_near/...`, `Ladder/pool/...` | The same numbers by start source |
| `Loss/sapg/success_block{0..3}` | Final success by exploration block |
| `Train/mean_reward`, `Train/mean_episode_length` | Mean over recent episodes |
| `Episode_Reward/<term>`, `Episode_Termination/<term>` | Mean of each reward term; how episodes end |
| `Curriculum/ladder_sampler/...` | Success statistics over the grasps, from the target sampler |

The sampler gives hard grasps more practice over time, so these rates can stand still while every grasp improves. Compare
runs by start source: the shares of hover starts, near starts and restored states change during training.

Tags for the health of a run:

| Tag | Look closer if |
| --- | --- |
| `Ladder/milestone/final_rate` | It falls by 5 points within 500 updates |
| `Loss/kl` | It stays above 0.04 |
| `Loss/learning_rate` | It stays at its floor or jumps |
| `Loss/explained_variance` | It drops: the critic no longer fits the returns |
| `Perf/collection_time`, `Perf/learning_time` | An update takes twice as long as before (seconds per update) |
| `Metrics/solver/fault_rate` | It is not close to zero: share of steps with a solver fault |
| `Metrics/solver/overflow_*` | It is not zero: a contact buffer is too small |
| `Perf/log_writer_dropped_updates` | It is not zero: the log writer fell behind |

A separate process writes the log and flushes it every 10 reports, every 60 s, and at each checkpoint. A buffer overflow or
a high solver fault rate stops the run with an error.

Per-target values are in `target_metrics/`, not in TensorBoard:

```python
import numpy as np
data = np.load("target_metrics/it_000100.npz")
values = dict(zip(data["tags"].tolist(), data["values"].tolist()))
first, last, count = data["updates"]    # the updates the file covers
```

A file covers `agent.target_metrics_interval` updates (default 20) and is named after the last one. Episode counts are sums
over these updates, means of episodes are weighted by their number, and running states are the latest values.

## Settings

The defaults are the settings of our reference run. They are in the code: `core/rl/runner_cfg.py` and `task/runner_cfg.py`
for the learning, `core/env_cfg.py` and `task/env_cfg.py` for the environment (all in `manipulation/tasks/kestrel/`).

`train/launch.sh --help` lists the options of the launcher. These belong to `train.py` and go after `--`:

| Option | Meaning |
| --- | --- |
| `--target-set NAME` | Name of a target set, or its directory; default: the full set |
| `--targets ID,ID,...` | Train on these targets only; default: the whole set |
| `--seed N` | Seed (default 42); each rank adds its rank number; `-1` draws one |
| `--amend NAME=VALUE` | With `--resume`: allow one difference to the checkpoint, see [Checkpoint contract](#checkpoint-contract) |
| `--video`, `--video_length`, `--video_interval` | Record clips; in training only rank 0 records |
| `--startup-profile DIR` | Write startup timings of every rank |
| `env.<field>=<value>`, `agent.<field>=<value>` | Change any other setting (Hydra syntax) |

You can also start `train.py` without the launcher:

| Option | Meaning |
| --- | --- |
| `--list-targets` | Print the targets and exit |
| `--device cuda:0[,cuda:1,...]` | GPUs to use, counted within `CUDA_VISIBLE_DEVICES`; a list starts one worker per GPU. The CPU is not supported |
| `--num_envs N` | Environments per GPU (default 4096; the launcher passes 8192) |
| `--max_iterations N` | PPO updates of this start (default 2300); a resumed run does N more |
| `--experiment_name`, `--run_name` | Names in the log path |
| `--resume`, `--checkpoint`, `--load_run`, `--continue-run` | Continue from a checkpoint |
| `--cpu-threads N` | CPU threads per worker; default: the CPU affinity divided by the workers, at most 32 (the launcher passes 1) |

`python train/train.py --help` lists all of its own options. The others come from Isaac Lab.

## Several GPUs

- One worker runs per GPU, each with its own physics worlds. All workers train one policy: gradients, statistics and logs are
  combined over all of them.
- The number of environments is per GPU, so a run with more GPUs collects more data per update.
- By default each GPU trains its own share of the objects, and practice moves only between objects of the same GPU. Keep at
  least five objects per GPU; with fewer objects than GPUs a run does not start.
- With `env.object_placement=replicated` every GPU holds all objects and practice moves between all of them. It suits many
  GPUs with few objects, needs more memory per GPU, and can continue on another number of GPUs. How to choose:
  [Object placement](object_placement.md).
- Every worker splits its environments into the same four exploration blocks.
- Each GPU stores about 2 GB of practice states per checkpoint at 8,192 environments. They are written while the training
  goes on, and only the newest ones are kept.

## Output files

`train/launch.sh` writes each start of a run to `runs/<name>/from_<update>_<id>/`. `train.py` alone writes to
`logs/rsl_rl/<experiment_name>/<timestamp>[_<run_name>]/`. The directory contains:

```text
<directory>/
  params/env.yaml, params/agent.yaml     the full configuration of the run
  git/                                   the uncommitted changes of the repository at the start
  events.out.tfevents.*                  TensorBoard log
  target_metrics/it_<update>.npz         per-target metrics of 20 updates (names and values)
  init_parameters.pt                     the parameters at the start of the run
  model_<update>.pt                      checkpoint: network, optimiser, shared state, contract
  rank_shards/                           checkpoint: each rank's own state
  videos/                                clips, if requested
```

A checkpoint is written every `agent.save_interval` updates (default 100). When the one of update 1000 is written, those of
100 to 900 are deleted, at 2000 those of 1100 to 1900, and so on (`agent.keep_interval`, default 1000): a run loses at most
100 updates when it is stopped, and one checkpoint per 1000 updates stays.

The model file holds what all ranks share. `rank_shards/` holds, per rank, the target sampler and the random generators, and
the practice states of the newest checkpoint; with `env.object_placement=replicated` the one target sampler is in the model
file. Continuing needs both; from an older checkpoint the practice states start empty. Playback needs only the model file.

## Move a run to another machine

No file of a run needs its old location. The new machine needs the installation and the data
([train/README.md](../train/README.md), steps 1 and 2), its own `KESTREL_DATA`, and the files of one checkpoint. On the old
machine, in the repository:

```bash
run=runs/first/<folder of the run>    # holds model_<update>.pt and rank_shards/
update=38900                          # the newest one; print it with: python train/find_checkpoint.py runs/first
rsync -a --relative "$run/model_$update.pt" "$run"/rank_shards/*it"$update".* NEW_MACHINE:/path/to/kestrel/
```

Copy after the run has stopped: training deletes older checkpoints.

Then start it there with the same command and `--resume`. A resume compares the content of the data, never its path; if
something differs, it stops and says which setting. The rule for another number of GPUs applies here too: add
`-- --amend rank_layout=fresh`, which a run with `env.object_placement=replicated` does not need.

A checkpoint from before the project was renamed (schema 211) must be rewritten once, into a new folder:

```bash
python scripts/kestrel/convert_checkpoint_211_to_212.py OLD_RUN/model_38900.pt runs/first/converted
```

## Checkpoint contract

A checkpoint records a contract of the training setup: robot, physics, sensing, observations, rewards, target set, network and
learning rules, and the versions of Newton, MuJoCo Warp and Warp. Continuing compares all of it with the new configuration;
playback leaves out the learning rules. If something differs, loading stops and prints each difference.

- Repeat every setting that you changed for the original run.
- A checkpoint from an older version of the code can differ in a default. Pass the old value that the error prints, for
  example `agent.actor_token_square_decay=0 agent.critic_token_square_decay=0` for one trained before that decay was on.
- Checkpoints of another schema version or from the PhysX version cannot be loaded; schema 211 can be converted, see above.

`--amend NAME=VALUE` allows one named difference on purpose. It is recorded in the new checkpoints.

| Amendment | Allows |
| --- | --- |
| `rank_layout=fresh` | Another number of GPUs, or the other [object placement](object_placement.md); the target sampler, the pool and the random generators start empty |
| `attention_square_decay=set` | The weight decay of the attention module (on by default) for a checkpoint that was trained without it |
| `kl_threshold=changed` | Another KL threshold of the actor's learning rate (`agent.algorithm.epoch_kl_threshold`) |
| `bounds_loss=changed` | Other bounds loss settings (`agent.algorithm.bounds_loss_*`) |
| `arm_speed=changed` | Other joint speed limits of the arm command |
| `lstm_norm_cap=replaces_weight_decay` | A norm cap on the actor's LSTM in place of its weight decay |
| `lstm_cap_size=changed` | Another size of that cap |
| `lstm_rate_ratio=changed` | Another learning rate fraction of the capped LSTM |
| `start_pool=unified` | A checkpoint from before the unified start pool |

## Playback

```bash
python train/train.py --play --device cuda:0 --num_envs 16 --video --video_length 900 \
  --checkpoint "$(python train/find_checkpoint.py runs/first)"
```

- Playback runs on one GPU and does not train. With `--video` it stops after `--video_length` steps, and 900 steps are one
  15 s episode. Without `--video` it runs until you interrupt it.
- The video is 1280 x 720 and shows one environment. It goes to `videos/play/` next to the checkpoint. Rendering uses EGL
  and needs no display.
- `--targets ID` plays one target. `python train/train.py --list-targets` prints the IDs.
- Use the target set of the training run and repeat the settings that you changed for it. Playback checks them against the
  checkpoint's contract.
- Friction, gains, mass and table height take their nominal values. The sensing delays and noise stay on.
- All environments play the last exploration block, which has the lowest entropy coefficients.
- Playback does not export the policy to TorchScript or ONNX.
