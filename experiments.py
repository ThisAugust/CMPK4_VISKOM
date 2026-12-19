"""Dataset, repeatable experiments, ablation and respondent sheets."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil

import numpy as np
import pandas as pd
from PIL import Image

from inpainting import (Inpainter, Metrics, METHODS, environment_info, experiment_image,
                        masked_input, read_rgb, save_grid, save_json, seed_everything,
                        sha256, square_mask)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}


METRIC_NAMES = [f"{metric}_{region}" for region in ("mask", "full")
                for metric in ("psnr", "ssim", "lpips")]
SCORE_COLUMNS = ["case_id", "image_id", "method", "target_ratio", "actual_ratio", "seconds", "device", *METRIC_NAMES]
ERROR_COLUMNS = ["case_id", "method", "stage", "radius", "error_type", "error"]


def make_manifest(data_root, destination, texture_files=(), structure_files=(),
                  prompts=None, centers=None, *, require_edited=False):
    """Pair originals, NRP frames and, when requested, coin edits by stem."""
    root = Path(data_root).resolve()
    photo_dir = root / ("raw" if require_edited else "photos")
    nrp_dir = root / "nrp"
    if not photo_dir.is_dir():
        raise FileNotFoundError(f"Buat folder foto utama: {photo_dir}")
    photos = sorted(p for p in photo_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not photos:
        raise ValueError(f"Belum ada foto di {photo_dir}")
    prompts, centers = prompts or {}, centers or {}
    filenames = {p.name for p in photos}
    for named in (set(texture_files), set(structure_files), set(prompts), set(centers)):
        if not named <= filenames:
            raise ValueError(f"Nama foto tidak ditemukan: {sorted(named - filenames)}")
    edits = {}
    if require_edited:
        for path in sorted((root / "Edited").glob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                stem = path.stem.casefold()
                if stem in edits:
                    raise ValueError(f"Lebih dari satu editan untuk {path.stem} di {path.parent}.")
                edits[stem] = path
        missing = [p.name for p in photos if p.stem.casefold() not in edits]
        if missing:
            raise FileNotFoundError(f"Editan belum ada di {root / 'Edited'} untuk: {', '.join(missing)}. "
                                    "Gunakan nama dasar yang sama, misalnya foto01.png untuk foto01.jpg.")
    rows = []
    for index, path in enumerate(photos, start=1):
        matches = sorted(p for p in nrp_dir.glob("*") if p.suffix.lower() in IMAGE_SUFFIXES
                         and p.stem.lower() == f"{path.stem}_nrp".lower())
        if len(matches) > 1:
            raise ValueError(f"Frame NRP ambigu untuk {path.name}")
        cx, cy = centers.get(path.name, (0.5, 0.5))
        row = {"id": f"foto{index:02d}", "image": path.relative_to(root).as_posix(),
               "nrp_frame": matches[0].relative_to(root).as_posix() if matches else "",
               "prompt": prompts.get(path.name, ""), "center_x": cx, "center_y": cy,
               "texture": int(path.name in texture_files),
               "structure": int(path.name in structure_files)}
        if require_edited:
            row["edited_image"] = edits[path.stem.casefold()].relative_to(root).as_posix()
        rows.append(row)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(destination, index=False)
    return pd.DataFrame(rows)


def load_manifest(config):
    path = Path(config["manifest"])
    if not path.exists():
        raise FileNotFoundError(f"Manifest belum ada: {path}. Isi melalui notebook terlebih dahulu.")
    frame = pd.read_csv(path, keep_default_na=False)
    needed = {"id", "image", "nrp_frame", "prompt", "center_x", "center_y", "texture", "structure"}
    if config.get("require_edited", False) and "edited_image" not in frame:
        raise ValueError("Manifest belum punya kolom edited_image. Buat ulang lewat pengaturan data notebook.")
    if not needed <= set(frame):
        raise ValueError(f"Kolom manifest kurang: {needed - set(frame)}")
    if "edited_image" in frame and (frame.edited_image.eq("").any() or frame.edited_image.duplicated().any()):
        raise ValueError("Setiap foto asli harus memiliki tepat satu file editan yang berbeda.")
    if frame.empty or frame.id.duplicated().any() or frame.image.duplicated().any():
        raise ValueError("Manifest kosong atau memiliki ID/foto duplikat")
    if not all(re.fullmatch(r"[A-Za-z0-9_-]+", str(x)) for x in frame.id):
        raise ValueError("ID hanya boleh huruf, angka, underscore, dan tanda minus")
    if not set(config["methods"]) <= set(METHODS) or not config["methods"]:
        raise ValueError("Metode tidak dikenal/kosong")
    if len(set(config["methods"])) != len(config["methods"]):
        raise ValueError("Metode duplikat")
    strict = config.get("validate_assignment", True)
    size = int(config["image_size"])
    if size < 256 or size % 8:
        raise ValueError("image_size minimal 256 dan kelipatan 8; default 512")
    if strict:
        if len(frame) < 10 or any(Path(x).name.startswith("ext_") for x in frame.image):
            raise ValueError("Eksperimen wajib memakai >=10 foto pribadi, bukan ext_.")
        if set(config["methods"]) != set(METHODS):
            raise ValueError("Eksperimen wajib membandingkan Telea, LaMa, dan SD.")
        if sorted(config["mask_ratios"]) != [0.1, 0.25, 0.4]:
            raise ValueError("NRP 5054241046 wajib mask persegi 10/25/40%.")
        if len(set(config["ablation_radii"])) < 4:
            raise ValueError("Ablation wajib minimal 4 nilai berbeda.")
        if sum(int(x) == 1 for x in frame.texture) < 2 or sum(int(x) == 1 for x in frame.structure) < 1:
            raise ValueError("Tandai >=2 foto bertekstur dan >=1 struktur yang terpotong mask di manifest.")
    root = Path(config["data_root"])
    audit = []
    for row in frame.to_dict("records"):
        photo = root / row["image"]
        if not photo.is_file():
            raise FileNotFoundError(photo)
        with Image.open(photo) as image:
            exif = image.getexif()
            has_exif = bool(exif)
            dimensions = image.size
        if strict and not has_exif:
            raise ValueError(f"EXIF tidak ditemukan: {photo.name}. Gunakan file foto asli.")
        companion = root / row["nrp_frame"] if row["nrp_frame"] else None
        if strict and (companion is None or not companion.is_file()):
            raise FileNotFoundError(f"Frame NRP belum ada untuk {photo.name}; gunakan nrp/<nama>_nrp.jpg.")
        if companion is not None and companion.is_file():
            with Image.open(companion) as image:
                image.verify()
        for ratio in config["mask_ratios"]:
            square_mask((size, size), float(ratio), (float(row["center_x"]), float(row["center_y"])))
        entry = {"id": row["id"], "image": row["image"], "sha256": sha256(photo),
                 "width": dimensions[0], "height": dimensions[1], "has_exif": has_exif,
                 "nrp_frame": row["nrp_frame"],
                 "nrp_sha256": sha256(companion) if companion and companion.is_file() else ""}
        if "edited_image" in row:
            edited = root / row["edited_image"]
            if not edited.is_file():
                raise FileNotFoundError(f"Editan belum ada: {edited}")
            entry.update(edited_image=row["edited_image"], edited_sha256=sha256(edited))
        audit.append(entry)
    if len({a["sha256"] for a in audit}) != len(audit):
        raise ValueError("Isi foto duplikat ditemukan; gunakan foto yang berbeda.")
    return frame, audit


def load_experiment_images(config, row):
    root = Path(config["data_root"])
    size = config["image_size"]
    reference, transform = experiment_image(root / row["image"], size)
    if "edited_image" not in row:
        return reference, reference, transform
    edited_path = root / row["edited_image"]
    edited, edited_transform = experiment_image(edited_path, size)
    if edited_transform != transform:
        raise ValueError(f"{edited_path.name}: ukuran/orientasi berbeda dari foto asli. Jangan crop atau resize.")
    smallest = min(config["mask_ratios"])
    mask = square_mask(reference.shape, smallest, (float(row["center_x"]), float(row["center_y"])))
    # Ignore small export/decoder differences while checking where the coin was added.
    difference = np.abs(edited.astype(np.int16) - reference.astype(np.int16))
    changed = np.any(difference > 4, axis=-1)
    if not changed.any():
        raise ValueError(f"{edited_path.name}: perubahan tidak terlihat di crop tengah. Cek letak koin.")
    if changed[mask == 0].any():
        raise ValueError(f"{edited_path.name}: ada piksel yang berubah di luar mask {smallest:.0%}. "
                         "Cek CENTERS, tutup seluruh koin dan bayangannya, lalu ekspor PNG tanpa mengubah latar.")
    return reference, edited, transform


def prepare_cases(config, manifest):
    output = Path(config["output_dir"])
    cases = []
    for row in manifest.to_dict("records"):
        reference, edited, transform = load_experiment_images(config, row)
        for ratio in config["mask_ratios"]:
            case_id = f"{row['id']}_mask{round(ratio * 100):02d}"
            folder = output / "cases" / case_id
            folder.mkdir(parents=True, exist_ok=True)
            mask = square_mask(reference.shape, ratio, (float(row["center_x"]), float(row["center_y"])))
            Image.fromarray(reference).save(folder / "reference.png")
            if "edited_image" in row:
                Image.fromarray(edited).save(folder / "edited.png")
            Image.fromarray(mask).save(folder / "mask.png")
            Image.fromarray(masked_input(edited, mask)).save(folder / "input.png")
            metadata = {**row, "case_id": case_id, "target_ratio": ratio,
                        "actual_ratio": float((mask > 0).mean()), "transform": transform}
            save_json(folder / "case.json", metadata)
            cases.append(metadata)
    return cases


def read_case(output, case):
    folder = Path(output) / "cases" / case["case_id"]
    with Image.open(folder / "mask.png") as image:
        mask = np.array(image.convert("L"))
    reference = np.array(read_rgb(folder / "reference.png"))
    source = np.array(read_rgb(folder / "edited.png")) if "edited_image" in case else reference
    return source, reference, mask, folder


def summarize_scores(frame):
    grouped = frame.groupby(["method", "target_ratio"])
    return (grouped[METRIC_NAMES + ["seconds"]].mean()
            .join(grouped.case_id.nunique().rename("scored_cases")).reset_index())


def build_summaries(output):
    output = Path(output)
    frame = pd.read_csv(output / "metrics.csv")
    summary = summarize_scores(frame)
    summary.to_csv(output / "summary.csv", index=False)
    for case_id, group in frame.groupby("case_id"):
        folder = output / "cases" / case_id
        with Image.open(folder / "mask.png") as image:
            mask = np.array(image)
        methods = [m for m in METHODS if m in set(group.method)]
        paths = [folder / "input.png"] + [folder / f"{m}.png" for m in methods] + [folder / "reference.png"]
        titles = ["Input bermask"] + methods + ["Ground truth"]
        if (folder / "edited.png").is_file():
            paths.insert(0, folder / "edited.png")
            titles.insert(0, "Foto dengan koin")
        images = [np.array(read_rgb(p)) for p in paths]
        save_grid(output / "grids" / f"{case_id}.png", images, titles, mask)
    return summary


def run_ablation(config, cases, metrics, record_error):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output = Path(config["output_dir"])
    chosen = [c for c in cases if np.isclose(c["target_ratio"], 0.25)]
    if not chosen:
        return
    engine = Inpainter("telea", config)
    records = []
    try:
        for case in chosen:
            try:
                source, reference, mask, _ = read_case(output, case)
            except Exception as error:
                record_error(case, "telea", "ablation", error)
                continue
            for radius in config["ablation_radii"]:
                try:
                    result, seconds = engine.timed_predict(source, mask, radius=radius)
                    scores = metrics(reference, result, mask)
                except Exception as error:
                    record_error(case, "telea", "ablation", error, radius=radius)
                    continue
                destination = output / "ablation" / f"{case['case_id']}_r{radius}.png"
                destination.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(result).save(destination)
                records.append({"case_id": case["case_id"], "radius": radius, "seconds": seconds,
                                **scores})
    finally:
        engine.close()
    frame = pd.DataFrame(records, columns=["case_id", "radius", "seconds", *METRIC_NAMES])
    frame.to_csv(output / "ablation.csv", index=False)
    grouped = frame.groupby("radius")
    means = (grouped[["seconds", *METRIC_NAMES]].mean()
             .join(grouped.case_id.nunique().rename("scored_cases")).reset_index())
    means.to_csv(output / "ablation_summary.csv", index=False)
    if means.empty:
        (output / "ablation_graph.png").unlink(missing_ok=True)
        return
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, metric in zip(axes, ("psnr_mask", "ssim_mask", "lpips_mask")):
        ax.plot(means.radius, means[metric], marker="o")
        ax.set(xlabel="Radius Telea (piksel)", ylabel=metric)
        ax.set_xticks(means.radius)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output / "ablation_graph.png", dpi=150)
    plt.close(fig)


def prepare_survey(config, cases, done):
    """Create five respondent packets; never generate fake votes."""
    output = Path(config["output_dir"])
    if set(config["methods"]) != set(METHODS):
        return
    folder = output / "survey"
    key_path = folder / "private_key.csv"
    selected = [c for c in cases if np.isclose(c["target_ratio"], config.get("survey_ratio", 0.25))
                and all((c["case_id"], method) in done for method in METHODS)]
    if key_path.is_file():
        # Previously shared packets and submitted votes must keep the same A/B/C mapping.
        published = set(pd.read_csv(key_path, dtype=str).case_id)
        selected = [c for c in selected if c["case_id"] in published]
    if not selected:
        return
    folder.mkdir(exist_ok=True)
    rng = np.random.default_rng(config["seed"])
    keys, blanks = [], []
    for number in range(1, 6):
        respondent = f"R{number:02d}"
        ordered = rng.permutation(len(selected))
        for sequence, index in enumerate(ordered, start=1):
            case = selected[index]
            methods = rng.permutation(METHODS)
            case_folder = output / "cases" / case["case_id"]
            paths = [case_folder / "input.png"] + [case_folder / f"{m}.png" for m in methods]
            images = [np.array(read_rgb(p)) for p in paths]
            save_grid(folder / respondent / f"{sequence:02d}_{case['case_id']}.png", images,
                      ["Input bermask", "A", "B", "C"])
            for choice, method in zip("ABC", methods):
                keys.append({"respondent_id": respondent, "case_id": case["case_id"],
                             "choice": choice, "method": method})
            blanks.append({"respondent_id": respondent, "case_id": case["case_id"], "choice": ""})
    pd.DataFrame(keys).to_csv(key_path, index=False)
    template = folder / "votes.csv"
    if not template.exists():
        pd.DataFrame(blanks).to_csv(template, index=False)
    (folder / "instructions.txt").write_text(
        "Pilih A/B/C yang paling realistis untuk tiap gambar. Isi votes.csv.\n"
        "Bagikan hanya folder R01..R05 kepada responden. Jangan bagikan private_key.csv.\n"
        "Identitas responden cukup kode; jangan isi jawaban untuk mereka.\n", encoding="utf-8")
    summarize_votes(output)


def summarize_votes(output):
    folder = Path(output) / "survey"
    votes = pd.read_csv(folder / "votes.csv", keep_default_na=False, dtype=str)
    key = pd.read_csv(folder / "private_key.csv", dtype=str)
    if votes.duplicated(["respondent_id", "case_id"]).any():
        raise ValueError("Jawaban responden untuk kasus yang sama terduplikasi")
    votes["choice"] = votes.choice.str.strip().str.upper()
    filled = votes[votes.choice != ""].copy()
    if not set(filled.choice) <= set("ABC"):
        raise ValueError("Pilihan responden harus A, B, atau C")
    joined = filled.merge(key, on=["respondent_id", "case_id", "choice"], how="left", validate="one_to_one")
    if joined.method.isna().any():
        raise ValueError("ID responden/kasus tidak dikenal; gunakan template yang tersedia")
    counts = joined.groupby("method").size().reindex(METHODS, fill_value=0).rename("votes").reset_index()
    counts.to_csv(folder / "vote_summary.csv", index=False)
    expected = key.groupby("respondent_id").case_id.nunique()
    actual = filled.groupby("respondent_id").case_id.nunique()
    complete = sum(int(actual.get(r, 0)) == int(n) for r, n in expected.items())
    save_json(folder / "status.json", {"filled_answers": len(filled), "complete_respondents": int(complete),
                                      "minimum_met": complete >= 5})
    return counts


def run_experiment(config):
    """Full run or resume only when data, code and settings match exactly."""
    config = dict(config)
    manifest, audit = load_manifest(config)  # fail before downloading anything
    output = Path(config["output_dir"])
    source_hashes = {p: sha256(Path(__file__).with_name(p)) for p in ("inpainting.py", "experiments.py")}
    identity = {"config": config, "manifest": manifest.to_dict("records"), "audit": audit,
                "code": source_hashes}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    receipt = output / "run.json"
    if receipt.exists() and json.loads(receipt.read_text())["fingerprint"] != fingerprint:
        raise ValueError("Data/parameter/kode berubah. Gunakan output_dir baru agar hasil tidak tercampur.")
    output.mkdir(parents=True, exist_ok=True)
    save_json(receipt, {"fingerprint": fingerprint, "state": "running", "complete": False})
    save_json(output / "config_used.json", config)
    save_json(output / "environment.json", environment_info())
    save_json(output / "source_hashes.json", source_hashes)
    manifest.to_csv(output / "manifest_used.csv", index=False)
    pd.DataFrame(audit).to_csv(output / "data_audit.csv", index=False)
    seed_everything(config["seed"])
    csv_path = output / "metrics.csv"
    records = pd.read_csv(csv_path).to_dict("records") if csv_path.exists() else []
    done = {(r["case_id"], r["method"]) for r in records}
    errors = []
    error_path = output / "case_errors.csv"

    def record_error(case, method, stage, error, radius=None):
        detail = {"case_id": case["case_id"], "method": method, "stage": stage, "radius": radius,
                  "error_type": type(error).__name__, "error": str(error)}
        errors.append(detail)
        pd.DataFrame(errors, columns=ERROR_COLUMNS).to_csv(error_path, index=False)
        print(f"  Lewati {detail['case_id']} ({method}, {stage}): {detail['error_type']}: {error}", flush=True)

    try:
        if not csv_path.exists():
            pd.DataFrame(columns=SCORE_COLUMNS).to_csv(csv_path, index=False)
        pd.DataFrame(columns=ERROR_COLUMNS).to_csv(error_path, index=False)
        cases = prepare_cases(config, manifest)
        metrics = Metrics(config["model_dir"])
        for method in config["methods"]:
            remaining = [c for c in cases if (c["case_id"], method) not in done]
            if not remaining:
                continue
            print(f"{method}: {len(remaining)} kasus", flush=True)
            engine = Inpainter(method, config)
            try:
                save_json(output / f"model_{method}.json", engine.provenance)
                warmed_up = False
                for case in remaining:
                    options = {"prompt": case["prompt"], "seed": config["seed"]}
                    try:
                        source, reference, mask, folder = read_case(output, case)
                        if not warmed_up:
                            engine.predict(source, mask, **options)
                            warmed_up = True
                        result, seconds = engine.timed_predict(source, mask, **options)
                        scores = metrics(reference, result, mask)
                    except Exception as error:
                        record_error(case, method, "experiment", error)
                        continue
                    Image.fromarray(result).save(folder / f"{method}.png")
                    records.append({"case_id": case["case_id"], "image_id": case["id"], "method": method,
                                    "target_ratio": case["target_ratio"], "actual_ratio": case["actual_ratio"],
                                    "seconds": seconds, "device": "cpu" if method == "telea" else engine.device,
                                    **scores})
                    checkpoint = csv_path.with_suffix(".csv.tmp")
                    pd.DataFrame(records, columns=SCORE_COLUMNS).to_csv(checkpoint, index=False)
                    checkpoint.replace(csv_path)
                    done.add((case["case_id"], method))
                    print(f"  {case['case_id']}: {seconds:.2f} s", flush=True)
            finally:
                engine.close()
        summary = build_summaries(output)
        run_ablation(config, cases, metrics, record_error)
        prepare_survey(config, cases, done)
        state = "machine_outputs_partial" if errors else "machine_outputs_complete"
        save_json(receipt, {"fingerprint": fingerprint, "state": state, "complete": not errors,
                            "skipped_attempts": len(errors),
                            "human_tasks": "Respondent votes, >=3 failure analyses, hypothesis comparison remain manual."})
        return summary
    except Exception as error:
        save_json(receipt, {"fingerprint": fingerprint, "state": "failed", "complete": False,
                            "error": f"{type(error).__name__}: {error}"})
        raise


def export_failure_images(output, case_ids):
    if len(set(case_ids)) < 3:
        raise ValueError("Pilih minimal 3 kasus gagal yang berbeda setelah melihat hasil.")
    output = Path(output)
    sources = [output / "grids" / f"{c}.png" for c in case_ids]
    if any(not p.is_file() for p in sources):
        raise FileNotFoundError("ID kasus gagal tidak ditemukan di folder grids")
    destination = output / "failure_cases"
    destination.mkdir(exist_ok=True)
    for source in sources:
        shutil.copy2(source, destination / source.name)
    return destination
