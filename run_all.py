"""One-command reproduction requested by the assignment PDF."""
import argparse
import json
from pathlib import Path

from experiments import run_experiment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    result = run_experiment(config)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
