"""Kestrel runner: the continuation pool, the conditional advantage scale and the ladder's logs (no curriculum
state: every episode climbs the in-episode ladder, ladder.py)."""

from __future__ import annotations
import copy
import json
import threading
from collections.abc import Mapping
from pathlib import Path
import torch
from manipulation.tasks.kestrel.core.checkpoint import store
from manipulation.tasks.kestrel.core.rl.runner import StageRunner
from manipulation.tasks.kestrel.core.task_state.tracker import (
    get_task_state,
)
from . import contract
from .pool.runtime import ContinuationPool
from .guidance.best_progress import ResetSlackLog, best_progress_of
from .course.ladder import LadderEpisodeLog
from .course.lift import GoalLog, LiftEventLog
from .course.next_goal_log import NextGoalLog
from .advantage_scale import AdvantageScale, advantage_scale_config


def _say(message):
    """A report that never raises (after a fail-together agreement no rank may raise alone, even on a broken stdout)."""
    try:
        print(message)
    except Exception:
        pass


LSTM_DECAY_PATH = "training.recurrent_ppo.lstm_weight_decay"
LSTM_CAP_PATH = "training.recurrent_ppo.lstm_norm_cap"


def _cap_replaces_decay(value: str) -> str:
    if value != "replaces_weight_decay":
        raise ValueError("lstm_norm_cap accepts only 'replaces_weight_decay'")
    return value


def _contract_value(contract, path: str):
    """The JSON value at ``path`` of a (read-only) contract; None where it is absent."""
    for key in path.split("."):
        if not isinstance(contract, Mapping) or key not in contract:
            return None
        contract = contract[key]
    return json.loads(json.dumps(contract, default=dict))


def _require_cap_replaces_decay(saved, live) -> None:
    """The lstm_norm_cap amendment's condition: the checkpoint decayed the actor's LSTM matrices and had no cap; the
    run caps them, without that decay, and keeps the critic's."""
    decayed, current = (_contract_value(contract, LSTM_DECAY_PATH) or {} for contract in (saved, live))
    if (not decayed.get("actor") or _contract_value(saved, LSTM_CAP_PATH) is not None or current.get("actor")
            or current.get("critic") != decayed.get("critic") or _contract_value(live, LSTM_CAP_PATH) is None):
        raise ValueError("The lstm_norm_cap amendment requires a checkpoint with the actor's LSTM weight decay "
                         "and no cap, and a configured cap without that decay")


KL_SCHEDULE_PATH = "training.recurrent_ppo.kl_schedule"


def _kl_threshold_changed(value: str) -> str:
    if value != "changed":
        raise ValueError("kl_threshold accepts only 'changed'")
    return value


def _require_kl_threshold_alone(saved, live) -> None:
    """The kl_threshold amendment's condition: two epoch-mean schedules that differ in their KL threshold alone."""
    before, after = (_contract_value(contract, KL_SCHEDULE_PATH) or {} for contract in (saved, live))
    if (before.get("kind") != "epoch_mean" or before.keys() != after.keys()
            or before["kl_threshold"] == after["kl_threshold"]
            or any(before[key] != after[key] for key in before if key != "kl_threshold")):
        raise ValueError("The kl_threshold amendment requires two epoch_mean schedules that differ in kl_threshold alone")


ATTENTION_DECAY_PATH = "training.attention_square_decay"


def _attention_decay_set(value: str) -> str:
    if value != "set":
        raise ValueError("attention_square_decay accepts only 'set'")
    return value


def _require_attention_decay_set(saved, live) -> None:
    """The attention_square_decay amendment's condition: the run decays the attention, and the checkpoint did not or
    did by the same entry (a relaunch of the amended run with its own arguments)."""
    before, after = (_contract_value(contract, ATTENTION_DECAY_PATH) for contract in (saved, live))
    if after is None or before not in (None, after):
        raise ValueError("The attention_square_decay amendment requires a configured attention decay and a checkpoint "
                         "without one or with the same one")


LSTM_RATE_KEY = "actor_lstm_rate_as_a_fraction_of_the_actor_adaptive_rate"


def _lstm_rate_changed(value: str) -> str:
    if value != "changed":
        raise ValueError("lstm_rate_ratio accepts only 'changed'")
    return value


def _require_lstm_rate_alone(saved, live) -> None:
    """The lstm_rate_ratio amendment's condition: two capped runs whose cap entries differ in the LSTM rate fraction
    alone (an entry without the fraction steps the matrices at the actor's rate)."""
    before, after = (_contract_value(contract, LSTM_CAP_PATH) for contract in (saved, live))
    if (before is None or after is None or before.get(LSTM_RATE_KEY, 1.0) == after.get(LSTM_RATE_KEY, 1.0)
            or any(before.get(key) != after.get(key) for key in before.keys() | after.keys() if key != LSTM_RATE_KEY)):
        raise ValueError("The lstm_rate_ratio amendment requires two capped runs that differ in the actor LSTM's "
                         "rate fraction alone")


BOUNDS_LOSS_PATH = "training.recurrent_ppo.bounds_loss"
# The contract entries a run's rank layout determines (the rank_layout amendment).
RANK_LAYOUT_PATHS = ("training.object_cloning", "training.object_sharding", "training.rank_local")
WORLD_SIZE_PATH = "training.rank_local.world_size"
PLACEMENT_PATH = "training.rank_local.object_placement"
# The target sampler's section of a model file: the reference to every rank's shard, which holds the sampler state of
# its own targets (object_placement "sharded"), or the one shared sampler's state and that reference ("replicated").
RANK_SHARDS_SCHEMA, SHARED_SAMPLER_SCHEMA = "kestrel_rank_shards", "kestrel_shared_sampler"


def _bounds_loss_changed(value: str) -> str:
    if value != "changed":
        raise ValueError("bounds_loss accepts only 'changed'")
    return value


# The closed-gate loss of both LSTMs (the closed_gate_loss amendment): its coefficient and bound per role.
CLOSED_GATE_LOSS_PATHS = tuple(f"shared.model_inputs.{role}.recurrent.closed_gate_loss" for role in ("actor", "critic"))


def _closed_gate_loss_changed(value: str) -> str:
    if value != "changed":
        raise ValueError("closed_gate_loss accepts only 'changed'")
    return value


def _rank_layout_fresh(value: str) -> str:
    if value != "fresh":
        raise ValueError("rank_layout accepts only 'fresh'")
    return value


# The arm command's joint speed limits and the contract entries they determine (the arm_speed amendment): the limits
# and the bounds loss's copy of them with the windup bound built on them.
ARM_SPEED_PATH = "shared.base_actuation.command.max_joint_speed_rad_s"
ARM_SPEED_PATHS = (ARM_SPEED_PATH, "training.recurrent_ppo.bounds_loss.chain.arm.max_speed_rad_s",
                   "training.recurrent_ppo.bounds_loss.chain.arm.windup_rad")


def _arm_speed_changed(value: str) -> str:
    if value != "changed":
        raise ValueError("arm_speed accepts only 'changed'")
    return value


# The unified start pool (user 12-21; the start_pool amendment): the start contract's start type and pool record, and the
# continuation pool's share of always-original lanes (continuation_pool/core.py).
START_POOL_PATHS = ("stage.start.start_type", "stage.start.start_pool",
                    "training.continuation_pool.original_reset_share")
POOL_SHARE_KEY = "original_reset_share"


def _start_pool_unified(value: str) -> str:
    if value != "unified":
        raise ValueError("start_pool accepts only 'unified'")
    return value


def _require_start_pool_change(saved, live) -> None:
    """The start_pool amendment's condition: a checkpoint of the start rule before the unified start pool (no start pool
    record) continued by a run with it."""
    if _contract_value(saved, "stage.start.start_pool") is not None or _contract_value(live, "stage.start.start_pool") is None:
        raise ValueError("The start_pool amendment continues a checkpoint without the unified start pool in a run with it")


LSTM_CAP_SIZE_KEYS = ("actor_multiple_of_the_nominal_initialization_norm", "actor_frobenius_radius")


def _lstm_cap_size_changed(value: str) -> str:
    if value != "changed":
        raise ValueError("lstm_cap_size accepts only 'changed'")
    return value


def _require_lstm_cap_size_alone(saved, live) -> None:
    """The lstm_cap_size amendment's condition: two capped runs whose cap entries differ in the cap's size alone (its
    multiple of the nominal initialization norm and the radii that follow from it)."""
    before, after = (_contract_value(contract, LSTM_CAP_PATH) for contract in (saved, live))
    if (before is None or after is None or before.get(LSTM_CAP_SIZE_KEYS[0]) == after.get(LSTM_CAP_SIZE_KEYS[0])
            or any(before.get(key) != after.get(key) for key in before.keys() | after.keys()
                   if key not in LSTM_CAP_SIZE_KEYS)):
        raise ValueError("The lstm_cap_size amendment requires two capped runs that differ in the cap's size alone")


class KestrelRunner(StageRunner):
    """The model file holds the run's shared sections (the weights, the SAPG state, the advantage scale). Each rank's
    own targets' sampler and pool sections and its generator states live in its shard (rank_local.py), its pool's rows in
    a file of their own; one process writes the same with world size 1. With object_placement "replicated" the model file
    also holds the one shared sampler's state, and a resume may use any number of ranks."""
    STAGE_ID = "kestrel"
    TASK_LOGGER = True
    STATE_SECTIONS = ("advantage_scale",)
    # lstm_norm_cap (12-12): a run that caps the actor's LSTM matrices (agent.actor_lstm_norm_cap) continues a
    # checkpoint that decayed them - the weights, Adam's moments and the optimizer groups are the checkpoint's.
    # kl_threshold (12-13, experiment): a run continues a checkpoint with another epoch-mean KL threshold; the actor's
    # rate is the checkpoint's and the schedule moves it from there.
    # lstm_rate_ratio (12-13, experiment): a capped run continues a capped checkpoint with another fraction of the
    # actor's rate on the LSTM matrices (agent.actor_lstm_rate_ratio); Adam's moments are the checkpoint's.
    # bounds_loss (12-13, experiment): a run continues a checkpoint with other bounds-loss settings (agent.algorithm.
    # bounds_loss_*). rank_layout (12-13, experiment): a run of another rank layout (e.g. one rank, or the other
    # object_placement) continues a checkpoint's shared sections only - the weights, the optimizer, the SAPG state -
    # with its own fresh target sampler, continuation pool and RNG streams in place of the checkpoint's rank shards.
    # arm_speed (12-13, experiment): a run continues a checkpoint under other joint speed limits of the arm command
    # (env.actions.arm.max_joint_speed_rad_s): the same request then means another joint speed.
    # closed_gate_loss (12-25, user): a run continues a checkpoint with other coefficients or another bound of the
    # closed-gate loss (agent.<role>.recurrent_closed_gate_coef, model.recurrent.CLOSED_GATE); the weights, the optimizer and the pool rows are the checkpoint's.
    # start_pool (12-21, user): a run with the unified start pool (ladder sampler version 4) continues a checkpoint of
    # the former start rule (sampler version 3): the hover statistics and the
    # easy cohort are the checkpoint's, the near items' EMAs start empty, the pool rows are the checkpoint's.
    RESUME_AMENDMENTS = {"lstm_norm_cap": _cap_replaces_decay,
                         "attention_square_decay": _attention_decay_set,
                         "kl_threshold": _kl_threshold_changed, "lstm_rate_ratio": _lstm_rate_changed,
                         "bounds_loss": _bounds_loss_changed, "rank_layout": _rank_layout_fresh,
                         "arm_speed": _arm_speed_changed, "lstm_cap_size": _lstm_cap_size_changed,
                         "start_pool": _start_pool_unified, "closed_gate_loss": _closed_gate_loss_changed}
    # The (model file, iteration) last written: OnPolicyRunner's final save() repeats the last save point's.
    _published = None
    # The thread that writes this rank's pool rows of the last save point.
    _rows_writer = None
    # The seed whose generator streams a resumed run continues (the loaded shard's): later shards record it.
    _rng_origin_seed = None
    # A load refused or failed after it began installing: the runner takes no further save, load or training.
    _refused_load = None

    def validate_train_cfg(self, train_cfg):
        contract.validate_kestrel_training_configuration(train_cfg, self._task_env)

    def configure_logger(self):
        self.logger.compact_grasp_metrics = True
        # The ladder's summaries per row and start source (ladder.LadderEpisodeLog; [sum, count] pairs pooled over the
        # ranks), fed by the task state at every ending, and the FR3 arm/bracket contact rates (arm_contacts.py; the
        # wrap-start IK outcomes ride on the reset's sampling_metric_totals).
        tracker = get_task_state(self._task_env)
        # The target sampler was built before the task state, from the configuration's layout (reset.KestrelReset
        # _ladder_row_labels): its rows must be the live ladder's.
        sampler_rows = self._reset_sampler._target_sampler.row_labels
        if sampler_rows != tracker.ladder.layout.labels():
            raise ValueError(f"The ladder target sampler's rows {sampler_rows} differ from the task state's ladder "
                             f"layout {tracker.ladder.layout.name} rows {tracker.ladder.layout.labels()}")
        tracker.ladder_log = LadderEpisodeLog(tracker.ladder, self._task_env.step_dt)
        # The money the best-so-far record resets reopened per term (best_progress.ResetSlackLog: LadderReset/*).
        ledger = best_progress_of(self._task_env)
        ledger.slack_log = ResetSlackLog(ledger)
        # The first 0.5 s per start kind (start_window.py: Reset/start_window/<kind>/*).
        # The hand/object and hand/table overload triggers (object_safety.py: SafetyDiag/*).
        # The table force cost (table_force_cost.TableForceExcess: Metrics/table_force_excess/*) and the out-of-bounds
        # endings' causes (out_of_bounds.OutOfBoundsLog: Metrics/out_of_bounds/*).
        from .safety.out_of_bounds import OutOfBoundsLog

        # The episodes' charged RETURNs / DROPs by phase (lift.LiftEventLog: Metrics/lift_events/*; the user 12-07).
        tracker.lift_event_log = LiftEventLog(tracker.lift)
        # The success by the episode's goal and what is left of the way at the end (lift.GoalLog: Metrics/goal/*).
        tracker.goal_log = GoalLog(tracker.lift, tracker.ladder, ledger)
        # The goals after the first one (next_goal_log.NextGoalLog: Metrics/next_goal/*).
        tracker.next_goal_log = NextGoalLog(tracker)
        # The joint-ticks above the joints' velocity limits (Newton has none: core/sensing/joint_speed_excess.py).
        from manipulation.tasks.kestrel.core.sensing.joint_speed_excess import JointSpeedExcess

        speed_excess = JointSpeedExcess(tracker._robot)
        tracker.add_tick_observer(speed_excess)
        self.logger.episode_total_accumulators = (tracker.ladder_log, ledger.slack_log, tracker.arm_contacts,
                                                  tracker.start_window, tracker.safety, tracker.table_force_excess,
                                                  OutOfBoundsLog(self._task_env), tracker.lift_event_log,
                                                  tracker.goal_log, tracker.next_goal_log, self._reset_sampler.goals,
                                                  tracker.contact_sensing, speed_excess)
        from . import metrics

        self.logger.console, self.logger.report_metrics = metrics.log_console, metrics.console_metrics
        if self.is_distributed:
            # Rank-local (rank_local.py): the per-target sampler and pool parts ride in the log's one gather_object
            # (fixed shapes: padded to the largest local target count); rank 0 merges them by global id. A log failure
            # is raised on every rank at the next fail-together reduction (the PPO boundary or the save point).
            self.logger.rank_part_provider = self._rank_part
            self.logger.rank_part_merger = self._merge_rank_parts
            self.logger.failure_sink = self.record_failure
            # The rollout's NaN check raises at the PPO boundary, on every rank together (its device flags ride in the
            # boundary's reduction, LocalLadderTaskState.synchronize), instead of on its own rank at the rollout's end.
            if self.alg.rollout_nan_check is not None:
                self.alg.rollout_nan_check.deferred = True

    def build_stage_runtime(self, train_cfg):
        # Inside _build_runtime (no collective): a rank's failure here meets the other ranks at the setup agreement
        # (stage 2's rank-local task state holds this rank's targets only). PLAN_D D3: every target of the rank with two
        # validated reference fingers; the finger-node and reference-depth tables built now (hand_node_way: the
        # reference hand's per-grasp points of this rank's targets, their range checks), not at a later first use.
        tracker = get_task_state(self._task_env)
        tracker.require_reference_fingers()
        tracker.hand_node_way()
        self._continuation_pool = ContinuationPool(
            self._task_env,
            self.alg,
            self._reset_sampler,
            train_cfg.get("continuation_pool", {}),
        )
        self.alg.rollout_observers = (self._continuation_pool,)
        # The same initial predictor on every rank by construction (its fixed seed; the setup agreement compares its
        # digest, LocalLadderTaskState.plan); none with agent.advantage_scale.enabled False.
        scale_config = advantage_scale_config(train_cfg["advantage_scale"])
        self._advantage_scale = (None if scale_config is None else AdvantageScale(
            self.alg.critic, scale_config, self.device, distributed=self.is_distributed))
        self.alg.advantage_weighting = self._advantage_scale
        self._initial_scale_state = (None if self._advantage_scale is None
                                     else copy.deepcopy(self._advantage_scale.state_dict()))
        self.alg.rollout_lane_kind = lambda: self._continuation_pool.kind
        # The pool's per-update metric part is padded to the run's largest local target count (the log's fixed block).
        self._continuation_pool.max_local_targets = int(self.rank_layout["max_local_targets"])
        if self.is_distributed:
            # The pool merges its candidates at the PPO boundary, under the boundary's guard (rank_local.py).
            self._continuation_pool.boundary_merge = True
        from .course.rank_local import PUBLISH_STATUS_WORDS, SHARD_STATUS_WORDS

        # The save point's host status words (filled in place under the guard).
        self._shard_host_word = torch.zeros(SHARD_STATUS_WORDS, dtype=torch.long)
        self._publish_host_word = torch.zeros(PUBLISH_STATUS_WORDS, dtype=torch.long)

    def metric_schema(self):
        """The fixed layout of this rank's part of the log's per-target block (rank 0 decodes every rank's part with
        its own): the sampler's rows and table width, the pool's table columns, scalars and episode-group cells."""
        pool = self._continuation_pool
        return (tuple(self._reset_sampler._target_sampler.row_labels), pool.metric_schema())

    def save_schedule(self):
        """When the save points come (OnPolicyRunner: every save_interval-th iteration and the last one) and whether
        the run saves at all (a run without a log directory saves nothing)."""
        return int(self.cfg["save_interval"]), self.logger.log_dir is not None

    def boundary_flags(self):
        """The device flag the PPO boundary folds into its failure word (rank_local.LocalLadderTaskState.synchronize):
        the rollout's NaN flags (the deferred check) or the pool's exact-capture flags - no host read."""
        flags = self._continuation_pool.capture_failed()
        check = self.alg.rollout_nan_check
        pending = None if check is None else check.pending_failed()
        return flags if pending is None else flags | pending

    def boundary_flag_error(self):
        """The error a raised boundary flag stands for (after the boundary's reduction, where reading is free)."""
        check = self.alg.rollout_nan_check
        for raise_pending in ((check.raise_pending,) if check is not None else ()) + (
                lambda: self._continuation_pool.state_codec.check_exact_capture(),):
            try:
                raise_pending()
            except Exception as error:
                return error
        return None

    def print_lanes(self):
        sapg = self.alg.sapg
        blocks = "" if sapg is None else f" (SAPG blocks {sapg.layout.sizes})"
        print(
            f"[LADDER] {self.alg.storage.num_envs} of {self._task_env.num_envs} environments per GPU are PPO training "
            f"lanes{blocks}; the target sampler pools every block's stochastic hover-start episodes, the balanced tail "
            f"keeps each block's own."
        )

    @classmethod
    def build_stage_contract(cls, runner):
        return contract.build_stage_contract(runner)

    @classmethod
    def build_model_input_contract(cls, runner):
        return contract.build_model_input_contract(runner)

    def training_contract(self):
        return contract.build_training_contract(self)

    def validate_before_save(self):
        contract.validate_kestrel_success_hold_configuration(
            self._task_env.cfg.actions.task_state
        )

    @property
    def rank_selection(self):
        """The run's whole target selection (rank_local.run_selection; every rank's targets), loaded once."""
        selection = self.__dict__.get("_rank_selection")
        if selection is None:
            from .course.rank_local import run_selection

            selection = self._rank_selection = run_selection(self._task_env.cfg)
        return selection

    @property
    def rank_layout(self):
        """The run's rank-local layout (rank_local.rank_layout: world size, local target counts, padding), from the
        configuration alone, cached."""
        layout = self.__dict__.get("_rank_layout")
        if layout is None:
            from .course.rank_local import rank_layout

            layout = self._rank_layout = rank_layout(self._task_env.cfg, self.rank_selection)
        return layout

    @property
    def shared_targets(self) -> bool:
        """Whether every rank holds every target and the ranks share one sampler (env.object_placement)."""
        from .course.rank_local import shared_targets

        return shared_targets(self._task_env.cfg)

    def distributed_task_state(self):
        """Several ranks: the rank-local task state (rank_local.LocalLadderTaskState) - no event gather; every rank's
        own sampler at its boundary, or the shared one from the ranks' summed counts, and one fail-together
        reduction."""
        from .course.rank_local import LocalLadderTaskState

        return LocalLadderTaskState(self, self.device)

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        self._require_usable()
        try:
            super().learn(num_learning_iterations, init_at_random_ep_len)
        finally:
            self._finish_rows()
        failure = self.take_pending_failure()
        if failure is not None:
            raise failure

    def _require_usable(self):
        if self._refused_load is not None:
            raise RuntimeError(f"This runner refused a checkpoint load and may hold partial state: {self._refused_load}")

    def _rank(self):
        return (self.gpu_global_rank, self.gpu_world_size) if self.is_distributed else (0, 1)

    def _rank_part(self):
        """This rank's part of the log's per-target block (fixed shapes for the run, padded to the largest local target
        count and, for the sampler's per-grasp table, the largest local grasp count): the ladder sampler's and the
        continuation pool's, both in ONE host transfer. Shared targets: the sampler's part from rank 0 alone (every rank
        holds the same state)."""
        if self.shared_targets and self._rank()[0] != 0:
            pool = self._continuation_pool.take_metric_device_part()
            return {"sampler": None, "pool": None if pool is None else pool[1](pool[0].cpu().numpy())}
        padded, padded_grasps = int(self.rank_layout["max_local_targets"]), int(self.rank_layout["max_local_grasps"])
        sampler, finish_sampler = self._reset_sampler._target_sampler.metric_device_part(padded, padded_grasps)
        pool = self._continuation_pool.take_metric_device_part()
        values = sampler if pool is None else torch.cat((sampler, pool[0]))
        host = values.cpu().numpy()
        return {"sampler": finish_sampler(host[:len(sampler)]),
                "pool": None if pool is None else pool[1](host[len(sampler):])}

    def _merge_rank_parts(self, parts):
        """Rank 0: every rank's per-target parts merged by global id - (the sampler's metrics as extras values, the
        pool's as loss values): the metrics one process over every target logs."""
        from manipulation.tasks.kestrel.core.targets.target_sampling import LadderTargetSampler

        samplers = [part["sampler"] for part in (parts[:1] if self.shared_targets else parts)]
        sampler = LadderTargetSampler.merge_metric_parts(samplers, self._reset_sampler._target_sampler.row_labels)
        pools = [part["pool"] for part in parts]
        pool = {} if any(part is None for part in pools) else self._continuation_pool.merge_metric_parts(pools)
        return sampler, pool

    def _write_shard(self, model_path, iteration):
        """This rank's shard of the checkpoint (rank_local.shard_path): the sampler (None for a shared one: the model
        file has it) and pool sections and the generator states with their origin seed."""
        from .course.rank_local import SHARD_SCHEMA, SHARD_VERSION, rng_state, shard_path

        rank, world_size = self._rank()
        path = shard_path(model_path, iteration, rank, world_size)
        path.parent.mkdir(parents=True, exist_ok=True)
        # The generator states' origin: the configured (per-rank) seed of the run that started the stream, kept across
        # resumes (a resumed run restores the stream, whatever seed it was configured with).
        seed = self._rng_origin_seed if self._rng_origin_seed is not None else int(
            getattr(self._task_env.cfg, "seed", 0) or 0)
        store.write(dict(schema=SHARD_SCHEMA, version=SHARD_VERSION,
                         target_sampler=None if self.shared_targets else self._reset_sampler.state_dict(),
                         continuation_pool=self._continuation_pool.state_dict(), seed=seed, rng=rng_state(self.device)),
                    path)

    def _store_rows(self, model_path, iteration):
        """This rank's pool rows of the save point: copied from the GPU here, compressed and written by a thread beside
        the training (without Python's lock). The rank's older rows files of the folder go when the new one is complete.
        A failed write raises at the next fail-together point (record_failure)."""
        from .course.rank_local import rows_files, rows_path

        self._finish_rows()
        rank = self._rank()[0]
        path = rows_path(model_path, iteration, rank)
        rows = self._continuation_pool.pool.state_dict()

        def write():
            try:
                store.write_arrays(rows, path)
                for update, older in rows_files(model_path, rank).items():
                    if update < iteration:
                        older.unlink()
            except Exception as error:
                self.record_failure(error)
            finally:
                rows.clear()

        self._rows_writer = threading.Thread(target=write, name="pool-rows")
        self._rows_writer.start()

    def _finish_rows(self):
        """Wait until the rows of the last save point are written."""
        writer, self._rows_writer = self._rows_writer, None
        if writer is not None:
            writer.join()

    def _retire_checkpoints(self, iteration):
        """Rank 0, when the checkpoint of a multiple of agent.keep_interval is written: the run's earlier checkpoints
        go, except those of a multiple, also those up to the resumed update in the folders of the same run name that it
        continues. The rows files of the present folder are their writers' (_store_rows). A removal failure is only
        reported."""
        from .course.rank_local import SHARD_DIRECTORY

        keep = int(self.cfg["keep_interval"])
        if int(iteration) % keep:
            return
        present = Path(self.logger.log_dir).resolve()
        folders = [(present, int(iteration), "it")]
        for event in reversed(self._provenance):
            if event["event"] == "resumed":
                source = Path(event["source"]["path"]).resolve().parent
                if source.parent != present.parent:
                    break
                if source != present:
                    folders.append((source, int(event["iteration"]) + 1, "*it"))
        try:
            for folder, end, prefix in folders:
                for model in folder.glob("model_*.pt"):
                    update = model.stem.removeprefix("model_")
                    if update.isdigit() and int(update) < end and (int(update) % keep or int(update) == 0):
                        model.unlink()
                        for part in (folder / SHARD_DIRECTORY).glob(f"{prefix}{update}.rank*"):
                            part.unlink()
        except OSError as error:
            _say(f"[WARN] Could not remove an earlier checkpoint: {error}")

    def save_point(self, iteration):
        """The save point (several ranks; at OnPolicyRunner's save iterations on every rank, rank_local.py): every rank
        writes its shard under a guard, then one fixed all_gather of int64[2] per rank = [failed, iteration]; rank 0
        writes the model file under a guard and one broadcast of its outcome follows. A failure anywhere raises on every
        rank together. Then every rank hands its pool rows to its writer (_store_rows)."""
        import os

        from manipulation.tasks.kestrel.core.rl.guarded_collectives import control, describe
        from .course.rank_local import PUBLISH_STATUS_WORDS, SHARD_STATUS_WORDS

        self._require_usable()
        rank, world_size = self._rank()
        model_path = os.path.join(self.logger.log_dir, f"model_{iteration}.pt")
        # Reserved at setup (LocalLadderTaskState.initialize): no allocation between the guard and the collective.
        words = control(self.device)
        mine = words.reserve("shard_status", (SHARD_STATUS_WORDS,))
        every = words.reserve("shard_statuses", (world_size, SHARD_STATUS_WORDS))
        published = words.reserve("publish_status", (PUBLISH_STATUS_WORDS,))
        host = self._shard_host_word
        error = None
        try:
            self._write_shard(model_path, iteration)
        except Exception as caught:
            error = caught
        error = error or self.take_pending_failure()
        host[0], host[1] = int(error is not None), int(iteration)
        mine.copy_(host)
        torch.distributed.all_gather(list(every.unbind(0)), mine)
        statuses = every.tolist()
        failed = [r for r, row in enumerate(statuses) if row[0]]
        if failed:
            raise RuntimeError(f"The checkpoint {model_path} failed on rank(s) {failed}"
                               + (f": {describe(error)}" if error is not None else "")) from error
        if len({row[1] for row in statuses}) != 1:
            raise RuntimeError(f"The ranks reached their save points at different iterations "
                               f"{[row[1] for row in statuses]} (this rank: {iteration})")
        publish = self._publish_host_word
        publish.zero_()
        if rank == 0:
            try:
                self._write_model(model_path)
            except Exception as caught:
                error = caught
                publish[0] = 1
        published.copy_(publish)
        torch.distributed.broadcast(published, src=0)
        if int(published.tolist()[0]):
            raise RuntimeError(f"The model file {model_path} could not be written by rank 0"
                               + (f": {describe(error)}" if error is not None else "")) from error
        self._published = (model_path, int(iteration))
        self._store_rows(model_path, int(iteration))
        if rank == 0:
            self._retire_checkpoints(iteration)
            try:
                self.logger.save_model(model_path, int(iteration))
            except Exception as caught:
                _say(f"[WARN] The model file {model_path} could not be handed to the logger: {describe(caught)}")

    def save(self, path, infos=None):
        """Several ranks: nothing, the save point wrote the checkpoint (save_point). One process: its shard, the model
        file and its pool rows. A path just written (OnPolicyRunner's final save repeats the last save point's) is not
        written again."""
        self._require_usable()
        iteration = int(self.current_learning_iteration)
        if self.is_distributed or self._published == (path, iteration):
            return
        self._write_shard(path, iteration)
        self._write_model(path, infos)
        self._published = (path, iteration)
        self._store_rows(path, iteration)
        self._retire_checkpoints(iteration)
        self.logger.save_model(path, iteration)

    def state_dict(self):
        """The model file's state: the shared sections, the advantage scale and - in the target sampler's place - the
        number of ranks whose shards belong to it, with the state of a shared sampler."""
        state = super().state_dict()
        shared = {"state": state["target_sampler"]} if self.shared_targets else {}
        state.update(target_sampler=dict(schema=self._sampler_schema(), world_size=self._rank()[1], **shared))
        if self._advantage_scale is not None:
            state.update(advantage_scale=self._advantage_scale.state_dict())
        return state

    def _sampler_schema(self) -> str:
        return SHARED_SAMPLER_SCHEMA if self.shared_targets else RANK_SHARDS_SCHEMA

    def _drops_shards(self, state) -> bool:
        """Whether this resume of a shared sampler runs on another number of ranks than the checkpoint: no shard is
        read."""
        return self.shared_targets and state["target_sampler"]["world_size"] != self._rank()[1]

    def _report_dropped_shards(self):
        """Rank 0: the resume on another number of ranks dropped the checkpoint's pool rows and generator states."""
        dropped, self._dropped_shards = self._dropped_shards, None
        rank, world_size = self._rank()
        if dropped is None or rank != 0:
            return
        environments = self._task_env.num_envs
        _say(f"[INFO] Resume on {world_size} rank(s) of a checkpoint of {dropped['world_size']} rank(s): the shared "
             f"target sampler continues; the continuation pool starts empty and refills; the generators start "
             f"new streams; {environments * world_size} environments in total ({environments} per rank): a PPO update's "
             f"batch changes with the rank count.")

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        """Resume ``path``: every rank reads the model file, its own shard and its newest pool rows, then (several
        ranks) one fixed status exchange: a failure on any rank raises on every rank and the runner takes nothing
        further (_refused_load). A shared sampler's checkpoint of another number of ranks: the model file alone
        (_drops_shards)."""
        self._require_usable()
        self._model_path, self._shard, self._restored_rows, self._dropped_shards = Path(path), None, None, None
        if not self.is_distributed:
            try:
                result = super().load(path, load_cfg, strict, map_location)
            finally:
                self._shard = None
            self._report_restored_rows([self._restored_rows or 0])
            self._report_dropped_shards()
            return result
        status = self._distributed_state.load_status
        error, result = None, None
        try:
            result = super().load(path, load_cfg, strict, map_location)
            status[0], status[1] = 0, self._restored_rows or 0
        except Exception as caught:
            error = caught
            status.zero_()
            status[0] = 1
        finally:
            self._shard = None
        try:
            failed, statuses = self._distributed_state.exchange_load_status(status)
            if error is not None:
                raise error
            if failed:
                raise RuntimeError(f"Checkpoint load failed on rank(s) {failed} (this rank loaded {path}).")
            self._distributed_state.after_load()
        except Exception as refusal:
            from manipulation.tasks.kestrel.core.rl.guarded_collectives import describe

            self._refused_load = describe(refusal)
            raise
        # After the agreement only reports: no rank raises alone.
        self._report_restored_rows([row[0] for row in statuses])
        self._report_dropped_shards()
        return result

    def _report_restored_rows(self, rows):
        """Rank 0: how many pool rows each rank restored (``rows``)."""
        if self._restored_rows is None or self._rank()[0] != 0:
            return
        empty = [rank for rank, count in enumerate(rows) if not count]
        _say(f"[INFO] {sum(rows)} continuation-pool rows restored from {self._model_path.parent}"
             + (f"; the pool of rank(s) {empty} starts empty." if empty else "."))

    def _read_shard(self):
        """This rank's shard of the checkpoint being loaded (read once per load)."""
        if self._shard is None:
            from .course.rank_local import shard_path

            path = shard_path(self._model_path, self._loading_iteration, *self._rank())
            self._shard = torch.load(path, weights_only=True, map_location="cpu")
        return self._shard

    def _read_rows(self):
        """This rank's newest stored pool rows at or before the update being loaded, None without one: an older
        checkpoint of a folder (a rank keeps its newest rows only) resumes with an empty pool."""
        from .course.rank_local import rows_files

        files = rows_files(self._model_path, self._rank()[0])
        updates = [update for update in files if update <= self._loading_iteration]
        rows = store.read_arrays(files[max(updates)]) if updates else None
        self._restored_rows = 0 if rows is None else len(rows["uid"])
        return rows

    def validate_state(self, state, amendments):
        if "lstm_norm_cap" in amendments:
            _require_cap_replaces_decay(self._loading_contract, self._contract)
        if "attention_square_decay" in amendments:
            _require_attention_decay_set(self._loading_contract, self._contract)
        if "kl_threshold" in amendments:
            _require_kl_threshold_alone(self._loading_contract, self._contract)
        if "lstm_rate_ratio" in amendments:
            _require_lstm_rate_alone(self._loading_contract, self._contract)
        if "lstm_cap_size" in amendments:
            _require_lstm_cap_size_alone(self._loading_contract, self._contract)
        if "start_pool" in amendments:
            _require_start_pool_change(self._loading_contract, self._contract)
        expected = self._state_sections()
        if not isinstance(state, dict) or set(state) != expected:
            raise ValueError(f"Checkpoint state sections differ: expected {sorted(expected)}, got "
                             f"{sorted(state) if isinstance(state, dict) else type(state).__name__}")
        if "rank_layout" in amendments:
            # The shards are another rank layout's: none is read.
            if self._advantage_scale is not None:
                self._advantage_scale.validate_state_dict(state["advantage_scale"])
            return
        unified = "start_pool" in amendments
        if self.shared_targets:
            self._reset_sampler.validate_state_dict(state["target_sampler"]["state"], sampler_from_version_3=unified)
        elif not self._drops_shards(state):
            self._reset_sampler.validate_state_dict(self._read_shard()["target_sampler"],
                                                    sampler_from_version_3=unified)
        if self._advantage_scale is not None:
            self._advantage_scale.validate_state_dict(state["advantage_scale"])

    def resume_contract_skip(self):
        return ((LSTM_DECAY_PATH, LSTM_CAP_PATH) if "lstm_norm_cap" in self._amendments else ()) + (
            (ATTENTION_DECAY_PATH,) if "attention_square_decay" in self._amendments else ()) + (
            (KL_SCHEDULE_PATH,) if "kl_threshold" in self._amendments else ()) + (
            (LSTM_CAP_PATH,) if "lstm_rate_ratio" in self._amendments else ()) + (
            (BOUNDS_LOSS_PATH,) if "bounds_loss" in self._amendments else ()) + (
            RANK_LAYOUT_PATHS if "rank_layout" in self._amendments else ()) + (
            ARM_SPEED_PATHS if "arm_speed" in self._amendments else ()) + (
            (LSTM_CAP_PATH,) if "lstm_cap_size" in self._amendments else ()) + (
            CLOSED_GATE_LOSS_PATHS if "closed_gate_loss" in self._amendments else ()) + (
            START_POOL_PATHS if "start_pool" in self._amendments else ())

    def _state_sections(self) -> set[str]:
        # Without the scale (agent.advantage_scale.enabled False) the checkpoint has no advantage_scale section.
        sections = super()._state_sections()
        return sections if self._advantage_scale is not None else sections - {"advantage_scale"}

    def load_state(self, state, amendments):
        from .course.rank_local import fresh_rng, restore_rng

        if "lstm_norm_cap" in amendments:
            self._amendment_details["lstm_norm_cap"] = {
                "from": {LSTM_DECAY_PATH: _contract_value(self._loading_contract, LSTM_DECAY_PATH), LSTM_CAP_PATH: None},
                "to": {path: _contract_value(self._contract, path) for path in (LSTM_DECAY_PATH, LSTM_CAP_PATH)}}
        if "attention_square_decay" in amendments:
            self._amendment_details["attention_square_decay"] = {
                "from": {ATTENTION_DECAY_PATH: _contract_value(self._loading_contract, ATTENTION_DECAY_PATH)},
                "to": {ATTENTION_DECAY_PATH: _contract_value(self._contract, ATTENTION_DECAY_PATH)}}
        if "kl_threshold" in amendments:
            self._amendment_details["kl_threshold"] = {
                "from": {KL_SCHEDULE_PATH: _contract_value(self._loading_contract, KL_SCHEDULE_PATH)},
                "to": {KL_SCHEDULE_PATH: _contract_value(self._contract, KL_SCHEDULE_PATH)}}
        if "lstm_rate_ratio" in amendments:
            self._amendment_details["lstm_rate_ratio"] = {
                "from": {LSTM_CAP_PATH: _contract_value(self._loading_contract, LSTM_CAP_PATH)},
                "to": {LSTM_CAP_PATH: _contract_value(self._contract, LSTM_CAP_PATH)}}
        if "bounds_loss" in amendments:
            self._amendment_details["bounds_loss"] = {
                "from": {BOUNDS_LOSS_PATH: _contract_value(self._loading_contract, BOUNDS_LOSS_PATH)},
                "to": {BOUNDS_LOSS_PATH: _contract_value(self._contract, BOUNDS_LOSS_PATH)}}
        if "lstm_cap_size" in amendments:
            self._amendment_details["lstm_cap_size"] = {
                "from": {LSTM_CAP_PATH: _contract_value(self._loading_contract, LSTM_CAP_PATH)},
                "to": {LSTM_CAP_PATH: _contract_value(self._contract, LSTM_CAP_PATH)}}
        if "arm_speed" in amendments:
            self._amendment_details["arm_speed"] = {
                "from": {ARM_SPEED_PATH: _contract_value(self._loading_contract, ARM_SPEED_PATH)},
                "to": {ARM_SPEED_PATH: _contract_value(self._contract, ARM_SPEED_PATH)}}
        if "start_pool" in amendments:
            self._amendment_details["start_pool"] = {
                "from": {path: _contract_value(self._loading_contract, path) for path in START_POOL_PATHS},
                "to": {path: _contract_value(self._contract, path) for path in START_POOL_PATHS}}
        if "closed_gate_loss" in amendments:
            self._amendment_details["closed_gate_loss"] = {
                "from": {path: _contract_value(self._loading_contract, path) for path in CLOSED_GATE_LOSS_PATHS},
                "to": {path: _contract_value(self._contract, path) for path in CLOSED_GATE_LOSS_PATHS}}
        if "rank_layout" in amendments:
            self._amendment_details["rank_layout"] = {
                "from": {path: _contract_value(self._loading_contract, path) for path in (WORLD_SIZE_PATH,
                                                                                          PLACEMENT_PATH)},
                "to": {path: _contract_value(self._contract, path) for path in (WORLD_SIZE_PATH, PLACEMENT_PATH)}}
            if self._advantage_scale is not None:
                self._advantage_scale.load_state_dict(state["advantage_scale"])
            return
        shard = None if self._drops_shards(state) else self._read_shard()
        try:
            sampler = state["target_sampler"]["state"] if self.shared_targets else shard["target_sampler"]
            self._reset_sampler.load_state_dict(sampler, sampler_from_version_3="start_pool" in amendments)
            if self._advantage_scale is not None:
                self._advantage_scale.load_state_dict(state["advantage_scale"])
            if shard is None:
                self._dropped_shards = state["target_sampler"]
                fresh_rng(getattr(self._task_env.cfg, "seed", 0) or 0, self._loading_iteration)
                return
            self._continuation_pool.load_state_dict(shard["continuation_pool"], rows=self._read_rows())
            restore_rng(shard["rng"], self.device)
            self._rng_origin_seed = int(shard["seed"])
        except Exception as error:
            from manipulation.tasks.kestrel.core.rl.guarded_collectives import describe

            self._refused_load = f"a failed install: {describe(error)}"
            raise

    def fresh_state(self):
        state = super().fresh_state()
        if self._advantage_scale is not None:
            state.update(advantage_scale=copy.deepcopy(self._initial_scale_state))
        return state

    @classmethod
    def prepare_playback_state(cls, playback):
        """A playback episode climbs the ladder of its arm's layout from its own start like a training episode."""
        tracker = get_task_state(playback.task_env)
        if tracker.best_progress is None:
            raise ValueError("Kestrel playback requires its best-so-far ledger (best_progress.py)")
        contract.validate_tabletop_goal_configuration(tracker.cfg)
        contract.validate_kestrel_success_hold_configuration(tracker.cfg)
        contract.validate_kestrel_observation_configuration(tracker.cfg)

    @classmethod
    def apply_playback_state(cls, playback):
        contract.validate_reward_configuration(playback.task_env)
        tracker = get_task_state(playback.task_env)
        layout = tracker.ladder.layout
        print(
            f"[INFO] Playback Kestrel: shaping arm {tracker.cfg.shaping_arm} (support rule "
            f"{'on' if tracker.support_rule else 'off'}); every episode climbs layout {layout.name}'s ladder of "
            f"{layout.K} rows from the "
            "row after its start's scanned top (the rows up to it passed unpaid at the reset; A0 the thumb pad and another "
            "pad held 0.2 s, its confirmation passing the depth rows it meets unpaid; A1 .. A9 and the switch A10 on the "
            "effective reference depth, the switch passing B0 and the B rows it meets unpaid): the nested hold rows of a "
            "segment held 12 full control "
            "intervals in parallel and paid at once up to the final-hold row, whose confirmation starts the lift rows "
            "11 ... 11.8 and 12 one after the other, each 12 qualifying control intervals counted over the episode (a "
            "break keeps the count) with the hand off the table (the object may rest on it) within its height "
            "tolerance (5.0 ... 2.2 cm; row 12 1.5 cm at the final band, the success); "
            "15 s episodes."
        )
