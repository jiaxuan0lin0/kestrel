"""The random frames of the encoder's training, export and per-orientation table."""
import numpy as np
import pytest
import torch

from manipulation.tasks.kestrel.shape.policy_table import PolicyShapeTable
from train.shape_encoder import training as train_module
from train.shape_encoder.dataset import assemble_shape_arrays, build_shape_arrays, write_shape_dataset
from train.shape_encoder.encode_orientations import encode_orientations
from train.shape_encoder.export import export_frozen_encoder, reconstruction_by_width, size_statistics
from train.shape_encoder.model import ShapeEncoder
from train.shape_encoder.training import PretrainCfg, pretrain, random_rotations, turn_points
from tests.shape_encoder.test_shape_dataset import CFG, SOURCES


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    path = tmp_path_factory.mktemp("turned") / "data"
    arrays = assemble_shape_arrays([build_shape_arrays(SOURCES, CFG, device="cpu")], CFG)
    arrays["split"][:] = [0, 1, 0]
    write_shape_dataset(path, arrays, CFG, {})
    return path


def _cfg(dataset, output, **overrides):
    return PretrainCfg(dataset=str(dataset), output=str(output), **{
        **dict(steps=1, batch_objects=2, queries_per_object=64, warmup_steps=1, eval_interval=1, log_interval=1,
               device="cpu", fps_backend="torch"), **overrides})


def test_random_rotations_are_uniform_proper_rotations():
    r = random_rotations(40000, torch.Generator().manual_seed(0), "cpu").double()
    torch.testing.assert_close(r @ r.mT, torch.eye(3, dtype=torch.float64).expand_as(r), atol=1e-5, rtol=0)
    torch.testing.assert_close(torch.linalg.det(r), torch.ones(len(r), dtype=torch.float64), atol=1e-5, rtol=0)
    assert r.mean(0).abs().max() < 0.015 and (r.square().mean(0) - 1 / 3).abs().max() < 0.015
    # Haar measure: the turning angle has density (1 - cos a) / pi, mean pi / 2 + 2 / pi.
    angle = torch.arccos(((r.diagonal(dim1=1, dim2=2).sum(-1) - 1) / 2).clamp(-1, 1))
    assert angle.mean() == pytest.approx(np.pi / 2 + 2 / np.pi, abs=0.01)


def _first_batch(dataset, output, monkeypatch, **overrides):
    """Clouds, queries and targets of the first training step."""
    seen, real = [], train_module._loss_share

    def record(model, clouds, query, target, *args):
        seen.append([t.clone() for t in (clouds, query, target)])
        return real(model, clouds, query, target, *args)

    monkeypatch.setattr(train_module, "_loss_share", record)
    pretrain(_cfg(dataset, output, **overrides))
    monkeypatch.setattr(train_module, "_loss_share", real)
    return seen[0]


def test_cloud_and_queries_turn_together_and_keep_their_distances(dataset, tmp_path, monkeypatch):
    fixed = random_rotations(2, torch.Generator().manual_seed(5))
    monkeypatch.setattr(train_module, "random_rotations", lambda count, *_: fixed[:1].expand(count, 3, 3))
    plain = _first_batch(dataset, tmp_path / "plain", monkeypatch, rotate=False)
    turned = _first_batch(dataset, tmp_path / "turned", monkeypatch, rotate=True)
    for k in (0, 1):  # each point p of the drawn batch becomes R p
        torch.testing.assert_close(turned[k], torch.einsum("ij,bnj->bni", fixed[0], plain[k]), atol=1e-6, rtol=0)
    torch.testing.assert_close(turned[2], plain[2], atol=0, rtol=0)


def test_queries_and_targets_follow_a_cloud_with_errors(dataset, tmp_path, monkeypatch):
    """A cloud moved by ``shift`` and divided by 2: the queries move with it and the true distances halve."""
    shift = torch.tensor([[0.05, 0.0, -0.02]])
    monkeypatch.setattr(train_module, "corrupt", lambda p, *_: p)
    monkeypatch.setattr(train_module, "to_centroid", lambda p, *_: (p, torch.zeros(len(p), 3), torch.ones(len(p))))
    true = _first_batch(dataset, tmp_path / "true", monkeypatch, rotate=False, truncation=9.0)
    monkeypatch.setattr(train_module, "to_centroid", lambda p, *_: (
        (p + shift[:, None]) / 2, shift.expand(len(p), 3), torch.full((len(p),), 2.0)))
    moved = _first_batch(dataset, tmp_path / "moved", monkeypatch, rotate=False, truncation=9.0)
    for k in (0, 1):
        torch.testing.assert_close(moved[k], (true[k] + shift) / 2, atol=1e-6, rtol=0)
    torch.testing.assert_close(moved[2], true[2] / 2, atol=1e-6, rtol=0)


def test_evaluation_turns_every_object_by_its_own_row(dataset):
    data = train_module._Data(str(dataset), torch.device("cpu"))
    torch.manual_seed(0)
    model = train_module._SdfModel(*train_module.build_modules(_cfg(dataset, "")))
    objects, turns = torch.arange(3), random_rotations(3, torch.Generator().manual_seed(1))
    together = train_module._evaluate_objects(model, data, objects, 0.1, 2, 256, turns)
    for i in range(3):
        alone = train_module._evaluate_objects(model, data, objects[i:i + 1], 0.1, 1, 256, turns[i:i + 1])
        torch.testing.assert_close(together["latent"][i], alone["latent"][0], atol=1e-5, rtol=1e-4)
        assert together["l1"][i] == pytest.approx(float(alone["l1"][0]), rel=1e-4)
    assert (together["latent"] - train_module._evaluate_objects(model, data, objects, 0.1, 2, 256, None)["latent"]
            ).abs().max() > 1e-4


def test_size_statistics_cover_scales_and_factors():
    radius, scales = np.array([1.0, 2.0, 9.0]), np.array([[0.1, 0.2], [0.3, np.nan], [5.0, 5.0]])
    train = np.array([True, True, False])
    rows = [f * s * radius[i] for i in (0, 1) for s in scales[i] if np.isfinite(s) for f in (1.0, 1.3)]
    assert size_statistics(radius, scales, train, np.array([1.0, 1.3])) == pytest.approx((np.mean(rows), np.std(rows)))


def test_orientation_table_holds_the_code_of_each_turned_cloud_about_its_centroid(dataset, tmp_path):
    run = pretrain(_cfg(dataset, tmp_path / "run"))
    summary = export_frozen_encoder(run / "last.pt", dataset, tmp_path / "frozen.pt", columns=3, device="cpu",
                                    fps_backend="torch", turns_per_object=3, widths=(1, 3, 128))
    assert summary["statistics"] == {"turned_frames_per_object": 3,
                                     "scale_factors": pytest.approx([1.0, 1.075, 1.15, 1.225, 1.3])}
    assert summary["columns"] == 3 and list(summary["held_out_error_by_columns"]) == ["1", "3", "128"]
    # Clouds away from their origin: the frame does not depend on where the recorded one is.
    moved = np.array([0.3, -0.2, 0.1])
    clouds = np.stack([s.cloud for s in SOURCES]).astype(np.float64) + moved
    names = [s.name for s in SOURCES]
    table = encode_orientations(tmp_path / "frozen.pt", names, clouds, orientations=5, seed=3, device="cpu",
                                fps_backend="torch")
    frozen = torch.load(tmp_path / "frozen.pt", weights_only=False)
    assert table["feature"].shape == (3, 5, 3) and torch.equal(table["rotations"][0], torch.eye(3))
    assert table["origin"] == frozen["origin"] and frozen["objects"]["names"] == names
    torch.testing.assert_close(table["centroid_unit"] - torch.as_tensor(moved), frozen["objects"]["centroid_unit"],
                               atol=1e-6, rtol=0)
    torch.testing.assert_close(table["radius_unit"], frozen["objects"]["radius_unit"], atol=1e-6, rtol=0)
    torch.save(table, tmp_path / "table.pt")     # the file the policy opens
    read = PolicyShapeTable(tmp_path / "table.pt", [names[2], names[0]], [0.5, 2.0])
    torch.testing.assert_close(read.radius_m.double(), torch.tensor([0.5, 2.0]) * table["radius_unit"][[2, 0]], atol=1e-6, rtol=0)
    assert (read.frames, read.feature_width) == (5, 3) and torch.equal(read.codes[read.code_row.long()], table["feature"][[2, 0]])
    encoder = ShapeEncoder(fps_backend="torch")
    encoder.load_state_dict(frozen["encoder"])
    encoder.eval()
    for i, cloud in enumerate(clouds):
        about = cloud - cloud.mean(0)
        radius = np.linalg.norm(about, axis=1).max()
        np.testing.assert_allclose(table["centroid_unit"][i], cloud.mean(0))
        np.testing.assert_allclose(table["radius_unit"][i], radius)
        for k in (0, 4):
            turned = about @ table["rotations"][k].double().numpy().T
            with torch.no_grad():
                latent = encoder(torch.as_tensor(turned / radius, dtype=torch.float32)[None])
            code = (latent[0].double() - frozen["whitening"]["mean"]) @ frozen["whitening"]["projection"]
            torch.testing.assert_close(table["feature"][i, k].double(), code, atol=1e-3, rtol=1e-3)


def test_the_error_by_code_width_is_the_encoders_own_at_full_width(dataset, tmp_path):
    run = pretrain(_cfg(dataset, tmp_path / "run"))
    state = torch.load(run / "last.pt", weights_only=False)
    modules = train_module._SdfModel(*train_module.build_modules(_cfg(dataset, "")))
    for name in ("encoder", "field", "decoder", "global_decoder"):
        getattr(modules, name).load_state_dict(state[name])
    data = train_module._Data(str(dataset), torch.device("cpu"))
    basis = np.linalg.qr(np.random.default_rng(0).normal(size=(128, 128)))[0]
    whitening = {"mean": np.full(128, 0.1), "vectors": basis}
    errors = reconstruction_by_width(modules, dataset, whitening, [2, 128], 0.1, torch.device("cpu"), rotate=False)
    full = train_module.evaluate(modules, data, data.val, 0.1)["global"]
    assert errors[128] == pytest.approx(full, rel=1e-4) and abs(errors[2]["l1"] - full["l1"]) > 1e-6
