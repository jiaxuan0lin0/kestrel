"""Data-parallel pretraining against one process: the evaluation split over two CPU processes (gloo), the two-GPU
gradient of one batch (NCCL, synchronized batch norm over the ball pairs), a short two-GPU training run and a two-GPU
run resumed after a crash, on the small dataset of the training test. The encoder's layers are Linear (float32 matmul
without TF32 by default), so only float32 rounding separates the runs."""
import json
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from train.shape_encoder import training as train_module
from train.shape_encoder.dataset import (
    assemble_shape_arrays,
    build_shape_arrays,
    write_shape_dataset,
)
from train.shape_encoder.model import ShapeEncoder
from train.shape_encoder.training import (
    COMPLETE_MARKER,
    PretrainCfg,
    _Data,
    _init_processes,
    _loss_share,
    _SdfModel,
    build_modules,
    _share,
    evaluate,
    pretrain,
    random_rotations,
)
from tests.shape_encoder.test_shape_dataset import CFG, SOURCES

needs_two_gpus = pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA GPUs")


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _join(rank, world, port):
    os.environ.update(WORLD_SIZE=str(world), RANK=str(rank), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port))


def _dataset(path):
    arrays = assemble_shape_arrays([build_shape_arrays(SOURCES, CFG, device="cpu")], CFG)
    arrays["split"][:] = [0, 1, 1]  # two validation objects, one per process
    write_shape_dataset(path, arrays, CFG, {})
    return path


def _records(output):
    return [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def _flat(metrics, prefix=""):
    """Evaluation metrics with the global decoder's nested block as "global.<key>" (pytest.approx takes flat dicts)."""
    out = {}
    for key, value in metrics.items():
        if isinstance(value, dict):
            out.update(_flat(value, f"{prefix}{key}."))
        else:
            out[prefix + key] = value
    return out


def _models():
    torch.manual_seed(0)
    return _SdfModel(*build_modules(PretrainCfg(dataset="", output="", fps_backend="torch")))


def _evaluations(data):
    # One object per chunk, as each process sees it, so the per-object arithmetic is the same in both runs.
    turns = random_rotations(len(data.val), torch.Generator().manual_seed(2))
    return {"val": evaluate(_models(), data, data.val, 0.1, chunk_objects=1),
            "turned": evaluate(_models(), data, data.val, 0.1, chunk_objects=1, rotation=turns),
            "one_object": evaluate(_models(), data, data.val[:1], 0.1, chunk_objects=1)}


def _evaluate_worker(rank, world, port, data_dir, out_dir):
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    result = _evaluations(_Data(str(data_dir), torch.device("cpu")))
    (out_dir / f"rank{rank}.json").write_text(json.dumps(result))
    dist.destroy_process_group()


def test_shares_cover_every_row_once():
    for count in (1, 64, 580):
        for world in (1, 2, 3, 4, 8):
            rows = [i for rank in range(world) for i in range(count)[_share(count, rank, world)]]
            assert rows == list(range(count))


def test_evaluation_split_over_processes_equals_one_process(tmp_path):
    data_dir = _dataset(tmp_path / "data")
    expected = _evaluations(_Data(str(data_dir), torch.device("cpu")))
    mp.spawn(_evaluate_worker, args=(2, _free_port(), data_dir, tmp_path), nprocs=2)
    for rank in range(2):
        got = json.loads((tmp_path / f"rank{rank}.json").read_text())
        for part in ("val", "turned", "one_object"):  # one_object leaves rank 0 an empty share
            assert _flat(got[part]) == pytest.approx(_flat(expected[part]), rel=1e-6, abs=1e-9)


def _gradient_case(device):
    """A fixed model and batch of five unit-radius clouds; the wide truncation keeps every query in the loss."""
    torch.manual_seed(0)
    model = _SdfModel(*build_modules(PretrainCfg(dataset="", output="", fps_backend="torch"))).to(device)
    generator = torch.Generator().manual_seed(1)
    direction = nn.functional.normalize(torch.randn(5, 2048, 3, generator=generator), dim=-1)
    clouds = direction * (0.4 + 0.6 * torch.rand(5, 2048, 1, generator=generator))
    query = torch.rand(5, 64, 3, generator=generator) * 2.2 - 1.1
    target = torch.rand(5, 64, generator=generator) * 0.2 - 0.1
    return model, [t.to(device) for t in (clouds, query, target)]


def _gradient_worker(rank, world, port, out_dir):
    _join(rank, world, port)
    rank, world, device = _init_processes()
    model, batch = _gradient_case(device)
    model.encoder = nn.SyncBatchNorm.convert_sync_batchnorm(model.encoder)
    parallel = DistributedDataParallel(model, device_ids=[device.index], broadcast_buffers=False)
    (_loss_share(parallel, *batch, _share(5, rank, world), world, 10.0, 1.0)[0] * world).backward()
    if rank == 0:
        torch.save({name: p.grad.cpu() for name, p in model.named_parameters()}, out_dir / "grads.pt")
    dist.destroy_process_group()


@needs_two_gpus
def test_two_gpu_gradient_is_the_one_gpu_batch_gradient(tmp_path):
    model, batch = _gradient_case(torch.device("cuda:0"))
    _loss_share(model, *batch, slice(0, 5), 1, 10.0, 1.0)[0].backward()
    mp.spawn(_gradient_worker, args=(2, _free_port(), tmp_path), nprocs=2)  # shares of 2 and 3 objects
    parallel = torch.load(tmp_path / "grads.pt")
    assert parallel.keys() == dict(model.named_parameters()).keys()
    for name, p in model.named_parameters():
        one, two = p.grad.cpu().double(), parallel[name].double()
        assert one.norm() > 0, name
        # The max-pools and ReLUs make single entries sensitive to float32 rounding (batch norm over the pairs of
        # 2 + 3 objects instead of 5 can hand a pool to another pair, moving a share of the gradient), so compare
        # whole tensors. Measured on H100: relative L2 error <= 4e-3 and norm ratio within 1e-3, against 0.1 to 0.96
        # with unsynchronized batch norm (perturbing the one-GPU input by 1e-6 alone gives ~3e-2); a wrong loss
        # scale moves the norm ratio.
        assert (two - one).norm() / one.norm() < 2e-2, name
        assert abs(two.norm() / one.norm() - 1) < 1e-2, name


def _pretrain_worker(rank, world, port, cfg):
    _join(rank, world, port)
    pretrain(PretrainCfg(**cfg))


def _crashing_pretrain_worker(rank, world, port, cfg):
    _join(rank, world, port)
    lr = train_module._lr

    def crash_at_the_third_step(run_cfg, step):
        if step == 2:
            raise RuntimeError("simulated crash")
        return lr(run_cfg, step)

    train_module._lr = crash_at_the_third_step
    pretrain(PretrainCfg(**cfg))


def _common(data_dir):
    return dict(dataset=str(data_dir), steps=4, batch_objects=5, queries_per_object=64, warmup_steps=1,
                eval_interval=2, log_interval=1, fps_backend="torch")


def _assert_same_run(expected, actual, *, rel):
    """Same records in the same order, losses and evaluation metrics within ``rel`` (the latent between/within
    ratio, which divides by the small spread of an object's latents across resamples, within 2e-2)."""
    assert [(r["step"], "loss" in r) for r in actual] == [(r["step"], "loss" in r) for r in expected]
    ratio = "latent_between_over_within"
    for a, b in zip(expected, actual):
        if "loss" in a:
            assert b["loss"] == pytest.approx(a["loss"], rel=rel)
            continue
        for split in ("val", "train"):
            assert b[split][ratio] == pytest.approx(a[split][ratio], rel=2e-2)
            assert ({k: v for k, v in _flat(b[split]).items() if k != ratio}
                    == pytest.approx({k: v for k, v in _flat(a[split]).items() if k != ratio}, rel=rel, abs=1e-7))


@needs_two_gpus
def test_two_gpu_pretraining_follows_the_one_gpu_run(tmp_path):
    data_dir = _dataset(tmp_path / "data")
    pretrain(PretrainCfg(output=str(tmp_path / "one"), device="cuda:0", **_common(data_dir)))
    mp.spawn(_pretrain_worker, args=(2, _free_port(), dict(output=str(tmp_path / "two"), **_common(data_dir))),
             nprocs=2)
    one, two = _records(tmp_path / "one"), _records(tmp_path / "two")
    assert [r["step"] for r in two] == [1, 2, 2, 3, 4, 4]
    _assert_same_run(one, two, rel=1e-4)
    assert (tmp_path / "two" / COMPLETE_MARKER).exists()
    single, parallel = _load(tmp_path / "one" / "last.pt"), _load(tmp_path / "two" / "last.pt")
    assert parallel["processes"] == 2 and single["processes"] == 1
    entries = differing = 0
    for part in ("encoder", "field", "decoder", "global_decoder"):
        assert parallel[part].keys() == single[part].keys()
        for key, value in single[part].items():
            if not value.is_floating_point():
                assert torch.equal(parallel[part][key], value), key
                continue
            differing += int(((parallel[part][key] - value).abs() > 1e-5).sum())
            entries += value.numel()
    # Rounding differences stay below 1e-5 except where Adam turns the sign of a near-zero gradient (lr per step).
    assert differing / entries < 1e-2
    # The data-parallel checkpoint loads into a plain (unsynchronized batch-norm) encoder.
    ShapeEncoder(fps_backend="torch").load_state_dict(parallel["encoder"])


@needs_two_gpus
def test_two_gpu_run_resumes_after_a_crash(tmp_path):
    data_dir = _dataset(tmp_path / "data")
    mp.spawn(_pretrain_worker, args=(2, _free_port(), dict(output=str(tmp_path / "reference"), **_common(data_dir))),
             nprocs=2)
    resumed = tmp_path / "resumed"
    with pytest.raises(mp.ProcessRaisedException, match="simulated crash"):
        mp.spawn(_crashing_pretrain_worker, args=(2, _free_port(), dict(output=str(resumed), **_common(data_dir))),
                 nprocs=2)
    assert _load(resumed / "last.pt")["step"] == 2 and not (resumed / COMPLETE_MARKER).exists()
    mp.spawn(_pretrain_worker, args=(2, _free_port(), dict(output=str(resumed), **_common(data_dir))), nprocs=2)
    assert (resumed / COMPLETE_MARKER).exists()
    # Same batches after the resume (the sampling state comes back in every process) and no repeated records.
    _assert_same_run(_records(tmp_path / "reference"), _records(resumed), rel=1e-4)
