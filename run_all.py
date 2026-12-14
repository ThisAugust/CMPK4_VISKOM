"""One-command reproduction requested by the assignment PDF."""
import argparse
import json
from pathlib import Path

from experiments import run_experiment, summarize_votes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--votes-only", action="store_true", help="Rekap votes.csv yang sudah diisi responden")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    result = summarize_votes(config["output_dir"]) if args.votes_only else run_experiment(config)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
