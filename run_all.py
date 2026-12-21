"""One-command reproduction requested by the assignment PDF."""
import argparse
import json
from pathlib import Path

from experiments import load_experiment_images, load_manifest, run_experiment
from report import build_report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--check-data", action="store_true",
                        help="Validasi manifest, EXIF, pasangan NRP, dan input tanpa menjalankan model.")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.check_data:
        manifest, _ = load_manifest(config)
        for row in manifest.to_dict("records"):
            load_experiment_images(config, row)
        print(f"Data valid: {len(manifest)} set foto, rasio mask {config['mask_ratios']}.")
        return

    result = run_experiment(config)
    print(result.to_string(index=False))
    if config.get("survey_dir"):
        build_report(config["output_dir"], config["survey_dir"], config["output_dir"])


if __name__ == "__main__":
    main()
