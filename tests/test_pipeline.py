"""CPU-only checks on synthetic images, NOT the student's photo experiment.

Deep adapters are tested with explicit stubs; no claim of pretrained/GPU quality.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import experiments
from demo import demo_image
from inpainting import Inpainter, Metrics, region_metrics, square_mask


def synthetic(height=128, width=128):
    yy, xx = np.indices((height, width))
    return np.stack([xx % 256, yy % 256, (xx + yy) % 256], axis=-1).astype(np.uint8)


@pytest.mark.parametrize("ratio", [0.1, 0.25, 0.4])
def test_square_area(ratio):
    mask = square_mask((512, 512), ratio)
    yy, xx = np.where(mask)
    assert xx.max() - xx.min() == yy.max() - yy.min()
    assert abs((mask > 0).mean() - ratio) < 0.002
    assert set(np.unique(mask)) == {0, 255}


def test_mask_cannot_clip_at_edge():
    with pytest.raises(ValueError, match="tepi"):
        square_mask((512, 512), 0.4, (0.05, 0.05))


def test_telea_never_sees_hidden_ground_truth():
    first = synthetic()
    mask = square_mask(first.shape, 0.25)
    second = first.copy()
    second[mask > 0] = 255 - second[mask > 0]
    engine = Inpainter("telea", {"device": "cpu"})
    a = engine.predict(first, mask, radius=3)
    b = engine.predict(second, mask, radius=3)
    assert np.array_equal(a, b), "Hidden GT pixels must never affect the model input"
    assert np.array_equal(a[mask == 0], first[mask == 0])


def test_mask_metrics_do_not_include_outside_region():
    reference = synthetic()
    mask = square_mask(reference.shape, 0.25)
    result = reference.copy()
    result[mask == 0] = 0
    values, _ = region_metrics(reference, result, mask)
    assert np.isinf(values["psnr_mask"])
    assert values["ssim_mask"] == pytest.approx(1)
    assert values["ssim_full"] < 1


def test_irregular_mask_not_misrepresented_as_crop_metric():
    image = synthetic()
    mask = square_mask(image.shape, 0.25)
    mask[64, 64] = 0
    with pytest.raises(ValueError, match="crop"):
        region_metrics(image, image, mask)


def test_lpips_normalization_and_exact_crop():
    calls = []
    class Recorder:
        def __call__(self, a, b):
            calls.append((tuple(a.shape), float(a.min()), float(a.max())))
            return ((a - b) ** 2).mean()
    metric = Metrics.__new__(Metrics)
    metric.model = Recorder()  # Test interface only; not a substitute for learned LPIPS.
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    mask = square_mask(image.shape, 0.25)
    values = metric(image, image, mask)
    assert values["lpips_full"] == 0 and values["lpips_mask"] == 0
    assert calls == [((1, 3, 128, 128), -1., -1.), ((1, 3, 64, 64), -1., -1.)]


def test_lama_padding_and_normalization():
    import torch
    class Stub:
        def __call__(self, image, mask):
            assert image.shape[-1] % 8 == image.shape[-2] % 8 == 0
            assert float((image * mask).abs().max()) == 0
            assert set(mask.unique().tolist()) <= {0., 1.}
            return torch.ones_like(image) * 0.25
    engine = Inpainter.__new__(Inpainter)
    engine.method, engine.config, engine.device, engine.model = "lama", {}, "cpu", Stub()
    image = synthetic(93, 117)
    mask = square_mask(image.shape, 0.25)
    result = engine.predict(image, mask)
    assert result.shape == image.shape
    assert np.all(result[mask > 0] == 64)
    assert np.array_equal(result[mask == 0], image[mask == 0])


def test_sd_steps_seed_and_mask_forwarded():
    observed = {}
    class Stub:
        def __call__(self, **kwargs):
            observed.update(kwargs)
            img = np.array(kwargs["image"])
            msk = np.array(kwargs["mask_image"])
            assert np.all(img[msk > 0] == 0)
            return SimpleNamespace(images=[Image.fromarray(np.full_like(img, 77))],
                                   nsfw_content_detected=[False])
    engine = Inpainter.__new__(Inpainter)
    engine.method, engine.config, engine.device, engine.model = "sd", {}, "cpu", Stub()
    rgb = synthetic(93, 117)
    mask = square_mask(rgb.shape, 0.25)
    result = engine.predict(rgb, mask, prompt="empty road", seed=46, steps=8)
    assert observed["num_inference_steps"] == 8
    assert observed["generator"].initial_seed() == 46
    assert observed["prompt"] == "empty road"
    assert result.shape == rgb.shape and np.all(result[mask > 0] == 77)
    assert np.array_equal(result[mask == 0], rgb[mask == 0])


def test_demo_new_image_keeps_aspect_and_known_pixels(tmp_path):
    rgb = synthetic(137, 251)
    photo = tmp_path / "new.png"
    Image.fromarray(rgb).save(photo)
    mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    mask[40:100, 70:160] = 255
    mask_path = tmp_path / "mask.png"
    Image.fromarray(mask).save(mask_path)
    output = tmp_path / "demo"
    result = demo_image(photo, mask_path, config={"device": "cpu", "image_size": 128},
                        method="telea", output_dir=output)
    assert result.is_file()
    with Image.open(output / "before.png") as opened:
        assert np.array_equal(np.array(opened), rgb)
    with Image.open(output / "telea.png") as opened:
        assert opened.size == (251, 137)
        assert np.array_equal(np.array(opened)[mask == 0], rgb[mask == 0])
    assert not (output / "metrics.csv").exists(), "No ground truth metrics for arbitrary removal"


def make_data(tmp_path, count=10):
    root = tmp_path / "raw"
    (root / "photos").mkdir(parents=True)
    (root / "nrp").mkdir()
    for index in range(count):
        exif = Image.Exif()
        exif[271] = "Synthetic test fixture"
        image = Image.fromarray((synthetic() + index).astype(np.uint8))
        image.save(root / "photos" / f"p{index}.jpg", exif=exif)
        image.save(root / "nrp" / f"p{index}_nrp.jpg")
    config = json.loads((Path(__file__).resolve().parents[1] / "config.json").read_text())
    config.update(data_root=str(root), manifest=str(tmp_path / "manifest.csv"), require_edited=False,
                  output_dir=str(tmp_path / "outputs"), model_dir=str(tmp_path / "weights"), device="cpu")
    experiments.make_manifest(root, config["manifest"], ["p0.jpg", "p1.jpg"] if count > 1 else ["p0.jpg"],
                              ["p0.jpg"])
    return config


def test_personal_data_checks_and_companion_exclusion(tmp_path):
    config = make_data(tmp_path)
    frame, audit = experiments.load_manifest(config)
    assert len(frame) == 10 and len(audit) == 10
    assert all(a["has_exif"] for a in audit)
    (Path(config["data_root"]) / "nrp" / "p0_nrp.jpg").unlink()
    with pytest.raises(FileNotFoundError, match="Frame NRP"):
        experiments.load_manifest(config)


def test_pipeline_artifacts_and_resume(tmp_path, monkeypatch):
    config = make_data(tmp_path, count=1)
    config.update(validate_assignment=False, image_size=256)
    class TestMetric:
        def __init__(self, *_):
            pass
        def __call__(self, ref, pred, mask):
            values, _ = region_metrics(ref, pred, mask)
            # Explicit sentinel for orchestration tests only, not an actual LPIPS result.
            return {**values, "lpips_full": -99., "lpips_mask": -99.}
    class TestEngine(Inpainter):
        def __init__(self, method, cfg):
            super().__init__("telea", cfg)
            self.provenance = {"test_stub_for": method}
    monkeypatch.setattr(experiments, "Metrics", TestMetric)
    monkeypatch.setattr(experiments, "Inpainter", TestEngine)
    summary = experiments.run_experiment(config)
    output = Path(config["output_dir"])
    assert len(summary) == 9
    assert len(pd.read_csv(output / "metrics.csv")) == 9
    assert len(pd.read_csv(output / "ablation.csv")) == 4
    assert len(list((output / "grids").glob("*.png"))) == 3
    experiments.run_experiment(config)
    assert len(pd.read_csv(output / "metrics.csv")) == 9, "Resume must not duplicate rows"
    with pytest.raises(ValueError, match="berubah"):
        experiments.run_experiment({**config, "sd_steps": 8})


def test_coin_experiment_uses_edited_input_and_original_for_metrics(tmp_path, monkeypatch):
    for folder in ("raw", "Edited", "nrp"):
        (tmp_path / folder).mkdir()
    original = tmp_path / "raw" / "foto01.png"
    edit = tmp_path / "Edited" / "foto01.png"
    reference = synthetic(256, 256)
    edited = reference.copy()
    edited[120:135, 120:135] = (240, 200, 50)
    edited[0, 0] = 4  # Minor export variation outside the coin mask.
    Image.fromarray(reference).save(original)
    original_bytes = original.read_bytes()
    Image.fromarray(reference).save(tmp_path / "nrp" / "foto01_nrp.png")
    config = json.loads((Path(__file__).resolve().parents[1] / "config.json").read_text())
    config.update(data_root=str(tmp_path), manifest=str(tmp_path / "manifest.csv"),
                  output_dir=str(tmp_path / "outputs"), model_dir=str(tmp_path / "weights"),
                  validate_assignment=False, image_size=256, methods=["telea"])

    with pytest.raises(FileNotFoundError, match="Editan belum ada"):
        experiments.make_manifest(tmp_path, config["manifest"], require_edited=True)
    Image.fromarray(edited).save(edit)
    manifest = experiments.make_manifest(tmp_path, config["manifest"], require_edited=True)
    assert manifest.iloc[0]["edited_image"] == "Edited/foto01.png"

    class TestEngine(Inpainter):
        def __init__(self, method, config):
            super().__init__(method, config)
            self.provenance = {"method": method}

        def predict(self, source, mask, **kwargs):
            assert np.array_equal(source, edited)
            assert np.all(mask[120:135, 120:135] > 0)
            return super().predict(source, mask, **kwargs)

    class TestMetric:
        def __init__(self, *_):
            pass

        def __call__(self, original_rgb, result, mask):
            assert np.array_equal(original_rgb, reference)
            values, _ = region_metrics(original_rgb, result, mask)
            return {**values, "lpips_full": -99., "lpips_mask": -99.}

    monkeypatch.setattr(experiments, "Inpainter", TestEngine)
    monkeypatch.setattr(experiments, "Metrics", TestMetric)
    summary = experiments.run_experiment(config)
    assert list(summary.target_ratio) == [0.1, 0.25, 0.4]
    assert len(pd.read_csv(Path(config["output_dir"]) / "ablation.csv")) == 4
    assert original.read_bytes() == original_bytes

    edited[0, 0] = 255
    Image.fromarray(edited).save(edit)
    row = manifest.iloc[0].to_dict()
    with pytest.raises(ValueError, match="di luar mask 10%"):
        experiments.load_experiment_images(config, row)


def test_case_errors_leave_partial_artifacts_and_retry_on_resume(tmp_path, monkeypatch):
    config = make_data(tmp_path, count=2)
    config.update(validate_assignment=False, image_size=256, mask_ratios=[0.25, 0.4, 0.1])
    manifest = pd.read_csv(config["manifest"])
    manifest["prompt"] = manifest["id"]
    manifest.to_csv(config["manifest"], index=False)
    should_fail = True

    class TestEngine(Inpainter):
        def __init__(self, method, config):
            super().__init__("telea", config)
            self.requested_method = method

        def predict(self, source, mask, *, prompt="", **kwargs):
            if should_fail and self.requested_method == "sd" and prompt == "foto01" and np.isclose(
                (mask > 0).mean(), 0.25, atol=0.005
            ):
                raise RuntimeError("SD safety checker menandai hasil")
            return super().predict(source, mask, **kwargs)

        def timed_predict(self, source, mask, *, prompt="", radius=None, **kwargs):
            if should_fail and (radius == 1 or (
                self.requested_method == "sd" and prompt == "foto02" and (mask > 0).mean() > 0.3
            )):
                raise RuntimeError("Case inference failed")
            return super().timed_predict(source, mask, prompt=prompt, radius=radius, **kwargs)

    monkeypatch.setattr(experiments, "Inpainter", TestEngine)
    monkeypatch.setattr(experiments, "Metrics",
                        lambda _: lambda *_: dict.fromkeys(experiments.METRIC_NAMES, 0.5))
    output = Path(config["output_dir"])
    summary = experiments.run_experiment(config)
    errors = pd.read_csv(output / "case_errors.csv")
    assert set(errors.loc[errors.stage == "experiment", "case_id"]) == {"foto01_mask25", "foto02_mask40"}
    assert list(errors.loc[errors.stage == "ablation", "radius"]) == [1, 1]
    assert not (output / "cases" / "foto01_mask25" / "sd.png").exists()
    assert not (output / "cases" / "foto02_mask40" / "sd.png").exists()
    assert (output / "cases" / "foto02_mask10" / "sd.png").is_file()
    assert summary.loc[summary.method == "sd", "scored_cases"].tolist() == [2, 1, 1]
    assert pd.read_csv(output / "metrics.csv").shape[0] == 16
    assert json.loads((output / "run.json").read_text())["state"] == "machine_outputs_partial"
    should_fail = False
    experiments.run_experiment(config)
    assert pd.read_csv(output / "metrics.csv").shape[0] == 18
    assert pd.read_csv(output / "case_errors.csv").empty
    assert json.loads((output / "run.json").read_text())["complete"]


def test_rating_grids_keep_fixed_order_and_hide_names_for_forms(tmp_path, monkeypatch):
    case_id = "foto01_mask25"
    case = tmp_path / "cases" / case_id
    case.mkdir(parents=True)
    mask = square_mask((16, 16), 0.25)
    names = ["reference", "input", "telea", "lama", "sd"]
    for color, name in enumerate(names):
        image = np.full((16, 16, 3), color, dtype=np.uint8)
        if name == "input":
            image[mask > 0] = 0
        Image.fromarray(image).save(case / f"{name}.png")
    Image.fromarray(mask).save(case / "mask.png")
    (tmp_path / "config_used.json").write_text(json.dumps({"survey_ratio": 0.25}), encoding="utf-8")
    pd.DataFrame([{"case_id": case_id, "target_ratio": 0.25, "method": method}
                  for method in reversed(experiments.METHODS)]
                 + [{"case_id": "foto02_mask25", "target_ratio": 0.25, "method": "telea"}]).to_csv(
        tmp_path / "metrics.csv", index=False)

    calls = []

    def record_grid(path, images, titles, zoom_mask):
        assert [int(image[0, 0, 0]) for image in images] == list(range(5))
        assert not images[1][mask > 0].any()
        assert np.array_equal(zoom_mask, mask)
        calls.append((path, titles))

    monkeypatch.setattr(experiments, "save_grid", record_grid)
    named = tmp_path / "rating" / "named" / f"{case_id}.png"
    forms = tmp_path / "rating" / "google_forms" / f"{case_id}.png"
    assert experiments.export_rating_grids(tmp_path) == [(named, forms)]
    before = ["Foto asli (tanpa koin)", "Input bermask 25%"]
    assert calls == [
        (named, before + ["A - Telea", "B - LaMa", "C - Stable Diffusion"]),
        (forms, before + ["A", "B", "C"]),
    ]


@pytest.mark.parametrize("name", ["01_Eksperimen_Inpainting_Kaggle.ipynb", "02_Demo_Gambar_Baru_Kaggle.ipynb"])
def test_notebook_code_and_embedded_sources_are_current(name):
    root = Path(__file__).resolve().parents[1]
    notebook = json.loads((root / name).read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if source.startswith("%%writefile "):
            first, source = source.split("\n", 1)
            filename = first.split(" ", 1)[1]
            assert source.rstrip() == (root / filename).read_text(encoding="utf-8").rstrip()
            if not filename.endswith(".py"):
                continue
        assert cell["outputs"] == [] and cell["execution_count"] is None
        compile(source, f"{name}:{cell['id']}", "exec")
