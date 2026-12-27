# Object placement on several GPUs

`env.object_placement` decides which objects each GPU (rank) of a training run
holds. One GPU holds all of them either way. Both values are for new runs: a
checkpoint continues under its own.

| | `sharded` (default) | `replicated` |
| --- | --- | --- |
| Objects, distance tables, targets | each object on one rank | all on every rank |
| Target sampler | one per rank, over its own grasps | one, shared by all ranks |
| Memory for the tables per rank | shrinks with the number of ranks | the same on every rank |
| Objects needed | at least one per rank | any number |
| Resume | the same number of ranks | any number of ranks |

Choose `sharded` when one GPU cannot hold every object's tables (the detour and
signed distance tables take about 37 MB per object of 20 grasps), `replicated`
when it can, above all when many GPUs share few objects.

## The shared sampler

A PPO update sums the ranks' endings as integer counts in one additional
`all_reduce`. Every rank then takes the same step from the sums, so neither the
number of ranks nor which rank saw an ending changes the result. The step equals the ordered update of
`sharded` averaged over the orders of the update's endings
(`core/targets/target_sampling.LadderTargetSampler`). The easy cohort and rule
Q's bounds apply to the run, not to a rank.

## The continuation pool

A rank keeps and restores the rows it recorded; no row moves between ranks.
`agent.continuation_pool.min_states_per_target` counts over the run: with
`replicated` a rank keeps `ceil(min_states_per_target / ranks)` rows of a target
at any age. `Loss/continuation_pool_restore/no_stored_state_share` is the share
of restores that found no row on their rank and started as an original episode.

The rows of a rank take, on the GPU and in its rows file of a checkpoint, at most

    (rows per target on a rank * targets on the rank + young_row_reserve) * 96.8 KB

With 10,000 targets and the default reserve, in GB:

| Ranks | 1 | 2 | 4 | 8 | 16 | 32 |
| --- | --- | --- | --- | --- | --- | --- |
| `sharded`, per rank | 16.5 | 8.7 | 4.8 | 2.9 | 1.9 | 1.5 |
| `replicated`, per rank | 16.5 | 8.7 | 4.8 | 2.9 | 1.9 | 1.9 |

Every checkpoint writes the rows files of all ranks (at most 23 GB on 8) and
then removes the previous ones; choose `agent.save_interval` accordingly.

## Traffic between the ranks

With `replicated`, per PPO update:

- two `all_reduce` of a fixed size, `(31 * grasps + 69 * targets) * 8` bytes
  together for a ladder of 28 rows (6.0 MB for 10,000 targets of 2,000 grasps):
  the counts of the sampler and the pool, and the start monitor;
- the log's gather to rank 0. The per-target tables of the run stay on rank 0. A
  rank sends about 50 KB of scalars and 1.6 KB per episode that ended on it, so
  rank 0 receives `ranks * (50 KB + 1.6 KB * endings per rank)`.

## Resuming a `replicated` run

On the same number of ranks every rank restores its pool and generators. On
another number the networks and the sampler continue, the pool starts empty and
refills, and the generators start new streams; the log names the old and the new
number of ranks, the rows dropped and the new total number of environments.

`--amend rank_layout=fresh` continues the networks under the other placement,
with a new sampler, pool and generators.
