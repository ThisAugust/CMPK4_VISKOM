"""Rebuild the presentation tables from inference CSVs and the collected survey."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from experiments import summarize_scores
from inpainting import METHODS


LABELS = {"telea": "Telea", "lama": "LaMa", "sd": "SD 1.5"}
OPTIONS = ("A", "B", "C")


def build_report(run_dir, survey_dir, output_dir):
    run_dir, survey_dir, output_dir = map(Path, (run_dir, survey_dir, output_dir))
    questions = pd.read_csv(survey_dir / "questions.csv", dtype=str, keep_default_na=False)
    responses = pd.read_csv(survey_dir / "responses.csv", dtype=str, keep_default_na=False)
    metrics = pd.read_csv(run_dir / "metrics.csv")

    if len(questions) != 10 or questions["question"].duplicated().any() or questions["case_id"].duplicated().any():
        raise ValueError("Pemetaan survei harus mencantumkan 10 pertanyaan dan kasus yang unik.")
    if responses.empty or set(responses.columns) != {"Timestamp", *questions["question"]}:
        raise ValueError("CSV survei harus berisi Timestamp dan pertanyaan yang cocok dengan questions.csv.")

    totals = Counter()
    per_question = []
    for row in questions.to_dict("records"):
        mapping = {option: row[option] for option in OPTIONS}
        if set(mapping.values()) != set(METHODS):
            raise ValueError(f"Pemetaan metode tidak lengkap: {row['case_id']}.")
        votes = responses[row["question"]]
        if not votes.isin(OPTIONS).all():
            raise ValueError(f"Jawaban kosong atau tidak valid: {row['question']}.")
        counts = Counter(votes.map(mapping))
        totals.update(counts)
        per_question.append({"case_id": row["case_id"], **{m: counts[m] for m in METHODS}})

    mask_cases = metrics.loc[metrics["target_ratio"].eq(0.25), ["case_id", "image_id"]].drop_duplicates()
    photo_ids = questions[["case_id"]].merge(mask_cases, on="case_id", how="left", validate="one_to_one")["image_id"]
    selected = metrics.loc[metrics["image_id"].isin(photo_ids)]
    expected = set(product(photo_ids, METHODS, (0.10, 0.25, 0.40)))
    actual = set(selected[["image_id", "method", "target_ratio"]].itertuples(index=False, name=None))
    if photo_ids.isna().any() or actual != expected or len(selected) != len(expected):
        raise ValueError("Hasil inferensi belum lengkap untuk ketiga metode dan tiga rasio pada foto survei.")

    vote_total = len(responses) * len(questions)
    summary = pd.DataFrame({"method": [LABELS[m] for m in METHODS],
                            "votes": [totals[m] for m in METHODS], "total_choices": vote_total})
    summary["percent_of_choices"] = (100 * summary["votes"] / vote_total).round(2)
    output_dir.mkdir(parents=True, exist_ok=True)
    selected.to_csv(output_dir / "metrics_survey10.csv", index=False)
    summarize_scores(selected).to_csv(output_dir / "summary_survey10.csv", index=False)
    summary.to_csv(output_dir / "survey_totals.csv", index=False)
    pd.DataFrame(per_question).to_csv(output_dir / "survey_by_question.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
    bars = ax.bar(summary["method"], summary["votes"], color="#0878B6")
    ax.bar_label(bars, padding=3)
    ax.set(ylabel="Jumlah suara", ylim=(0, max(totals.values()) * 1.15))
    fig.savefig(output_dir / "survey_votes.png", dpi=150)
    plt.close(fig)
    print(f"Survei: {len(responses)} responden, {vote_total} suara. Tabel perbandingan: {len(selected)} hasil.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="results/reference")
    parser.add_argument("--survey-dir", default="data/survey")
    parser.add_argument("--output-dir", default="outputs/recheck")
    args = parser.parse_args()
    build_report(args.run_dir, args.survey_dir, args.output_dir)


if __name__ == "__main__":
    main()
