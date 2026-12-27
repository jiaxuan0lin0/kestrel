"""Short CPU runs of the pretraining loop (pure-PyTorch sampling), for the code path, resume and export."""
import json

import numpy as np
import pytest
import torch

from train.shape_encoder import training as train_module
from train.shape_encoder.corruption import to_centroid
from train.shape_encoder.dataset import (
    assemble_shape_arrays,
    build_shape_arrays,
    write_shape_dataset,
)
from train.shape_encoder.export import FROZEN_ENCODER_SCHEMA, export_frozen_encoder
from train.shape_encoder.model import SHAPE_LOCAL_DIM, ShapeEncoder
from train.shape_encoder.training import (
    COMPLETE_MARKER,
    SHAPE_CHECKPOINT_SCHEMA,
    PretrainCfg,
    pretrain,
)
from tests.shape_encoder.test_shape_dataset import CFG, SOURCES

PARTS = ("encoder", "field", "decoder", "global_decoder")


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    path = tmp_path_factory.mktemp("shape") / "data"
    arrays = assemble_shape_arrays([build_shape_arrays(SOURCES, CFG, device="cpu")], CFG)
    arrays["split"][:] = [0, 1, 0]
    write_shape_dataset(path, arrays, CFG, {})
    return path


def _cfg(dataset, output, **overrides):
    settings = dict(steps=3, batch_objects=2, queries_per_object=64, warmup_steps=1, eval_interval=3, log_interval=1,
                    device="cpu", fps_backend="torch")
    settings.update(overrides)
    return PretrainCfg(dataset=str(dataset), output=str(output), **settings)


def _records(output):
    return [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def test_pretraining_loop_writes_checkpoints_and_metrics(dataset, tmp_path):
    output = pretrain(_cfg(dataset, tmp_path / "run", rotate=False))
    records = _records(output)
    losses = [r for r in records if "loss" in r]
    assert [r["step"] for r in losses] == [1, 2, 3]
    for r in losses:  # total = joint + global_weight (1) * global
        assert r["loss"] == pytest.approx(r["loss_joint"] + r["loss_global"], rel=1e-6)
    final = records[-1]
    assert final["step"] == 3 and set(final["val"]) >= {"l1", "near_sign_accuracy", "uniform_iou",
                                                        "latent_between_over_within", "global"}
    assert set(final["val"]["global"]) == {"l1", "l1_mm_at_median_scale", "near_sign_accuracy", "uniform_iou"}
    assert json.loads((output / COMPLETE_MARKER).read_text())["steps"] == 3
    checkpoint = _load(output / "best.pt")
    assert checkpoint["schema"] == SHAPE_CHECKPOINT_SCHEMA and checkpoint["model"]["fps_backend"] == "torch"
    assert set(PARTS) <= set(checkpoint) and checkpoint["model"]["local_dim"] == SHAPE_LOCAL_DIM
    assert "optimizer" not in checkpoint and {"optimizer", "generator"} <= set(_load(output / "last.pt"))
    encoder = ShapeEncoder(fps_backend="torch")
    encoder.load_state_dict(checkpoint["encoder"])

    frozen = export_frozen_encoder(output / "last.pt", dataset, tmp_path / "frozen.pt", min_snr=0.0, device="cpu",
                                   fps_backend="torch")
    assert frozen["columns"] >= 1 and frozen["checkpoint_step"] == 3
    assert frozen["fps_backend"] == {"pretraining": "torch", "export": "torch"}
    saved = _load(tmp_path / "frozen.pt")
    assert saved["schema"] == FROZEN_ENCODER_SCHEMA and saved["objects"]["names"] == ["flat", "tall", "cube"]
    with np.load(dataset / "shapes.npz") as arrays:
        clouds = torch.as_tensor(arrays["canonical"][arrays["split"] == 0])
    encoder.load_state_dict(saved["encoder"])
    encoder.eval()
    with torch.no_grad():
        latent = encoder(to_centroid(clouds)[0]).double()
    features = (latent - saved["whitening"]["mean"]) @ saved["whitening"]["projection"]
    torch.testing.assert_close(features.var(dim=0, unbiased=False), torch.ones(features.shape[1], dtype=torch.float64),
                               atol=1e-3, rtol=0)


@pytest.fixture
def reproducible_cpu():
    """One thread and deterministic kernels: multithreaded CPU sums round differently between runs, and Adam turns
    that into ~1e-4 weight differences after a few steps even between two uninterrupted runs."""
    threads, deterministic = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(deterministic)
    torch.set_num_threads(threads)


def test_an_interrupted_run_resumes_to_the_uninterrupted_result(dataset, tmp_path, monkeypatch, reproducible_cpu):
    reference = pretrain(_cfg(dataset, tmp_path / "reference", steps=4, eval_interval=2))
    lr = train_module._lr

    def crash_at_the_third_step(cfg, step):
        if step == 2:
            raise RuntimeError("simulated crash")
        return lr(cfg, step)

    monkeypatch.setattr(train_module, "_lr", crash_at_the_third_step)
    with pytest.raises(RuntimeError, match="simulated crash"):
        pretrain(_cfg(dataset, tmp_path / "resumed", steps=4, eval_interval=2))
    assert _load(tmp_path / "resumed" / "last.pt")["step"] == 2
    assert not (tmp_path / "resumed" / COMPLETE_MARKER).exists()
    monkeypatch.setattr(train_module, "_lr", lr)
    resumed = pretrain(_cfg(dataset, tmp_path / "resumed", steps=4, eval_interval=2))

    for name in ("last.pt", "best.pt"):
        expected, actual = _load(reference / name), _load(resumed / name)
        assert actual["step"] == expected["step"]
        for part in PARTS:
            for key, value in expected[part].items():
                torch.testing.assert_close(actual[part][key], value, rtol=0, atol=0)
    # The records of the resumed run are those of the uninterrupted one, without repeated steps.
    assert [(r["step"], "loss" in r) for r in _records(resumed)] == [(r["step"], "loss" in r) for r in _records(reference)]
    assert [r["loss"] for r in _records(resumed) if "loss" in r] == [r["loss"] for r in _records(reference) if "loss" in r]


def test_finished_and_foreign_run_directories_are_refused(dataset, tmp_path):
    output = pretrain(_cfg(dataset, tmp_path / "run", steps=1, eval_interval=1))
    with pytest.raises(FileExistsError):
        pretrain(_cfg(dataset, output, steps=1, eval_interval=1))
    (output / COMPLETE_MARKER).unlink()
    with pytest.raises(ValueError, match="other settings"):
        pretrain(_cfg(dataset, output, steps=2, eval_interval=1))
