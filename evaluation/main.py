#!/usr/bin/env python3
"""
evaluation/main.py

Runs the routing pipeline on dataset/sample_messages.csv (which has known
expected outputs) and reports accuracy metrics, so you can validate the
system before running it on the full dataset/messages.csv.

Usage:
    GROQ_API_KEY=gsk_... python3 evaluation/main.py
    python3 evaluation/main.py --no-llm     # rules-only dry run, no API key needed
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(__file__), "..")))

from data_loader import load_dataset  # noqa: E402
from pipeline import run_pipeline  # noqa: E402
from main import (  # noqa: E402
    get_client,
    DEFAULT_TEXT_MODEL,
    DEFAULT_VISION_MODEL,
    DEFAULT_AUDIO_MODEL,
    DEFAULT_PACE_SECONDS,
)


def load_sample(dataset_dir: str) -> list[dict]:
    path = os.path.join(dataset_dir, "sample_messages.csv")
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def evidence_overlap(pred: str, gold: str) -> float:
    """Fraction of gold evidence IDs that appear in the predicted set (0 if gold is 'none')."""
    gold_ids = {x.strip() for x in gold.split(";") if x.strip() and x.strip().lower() != "none"}
    if not gold_ids:
        return 1.0 if pred.strip().lower() in ("none", "") else 0.0
    pred_ids = {x.strip() for x in pred.split(";") if x.strip() and x.strip().lower() != "none"}
    if not pred_ids:
        return 0.0
    return len(gold_ids & pred_ids) / len(gold_ids)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    default_dataset_dir = os.path.normpath(os.path.join(here, "..", "..", "dataset"))

    parser = argparse.ArgumentParser(description="Evaluate the router against sample_messages.csv")
    parser.add_argument("--dataset-dir", default=default_dataset_dir)
    parser.add_argument("--text-model", default=DEFAULT_TEXT_MODEL)
    parser.add_argument("--vision-model", default=DEFAULT_VISION_MODEL)
    parser.add_argument("--audio-model", default=DEFAULT_AUDIO_MODEL)
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--pace-seconds", type=float, default=None)
    parser.add_argument("--verbose", action="store_true", help="Print every mismatch")
    args = parser.parse_args()

    ds = load_dataset(args.dataset_dir)
    gold_rows = load_sample(args.dataset_dir)
    if args.limit:
        gold_rows = gold_rows[: args.limit]

    gold_by_id = {r["message_id"]: r for r in gold_rows}

    client = get_client(args.no_llm)
    pace = args.pace_seconds
    if pace is None:
        pace = 0.0 if (args.no_llm or client is None) else DEFAULT_PACE_SECONDS

    predictions = run_pipeline(
        ds, client, args.text_model, args.vision_model, args.audio_model,
        messages=gold_rows, pace_seconds=pace,
    )
    pred_by_id = {r["message_id"]: r for r in predictions}

    n = len(gold_rows)
    action_correct = 0
    type_correct = 0
    both_correct = 0
    evidence_scores = []
    confidence_errors = []

    for mid, gold in gold_by_id.items():
        pred = pred_by_id.get(mid)
        if not pred:
            continue
        a_ok = pred["action"] == gold["action"]
        t_ok = pred["message_type"] == gold["message_type"]
        action_correct += int(a_ok)
        type_correct += int(t_ok)
        both_correct += int(a_ok and t_ok)
        evidence_scores.append(evidence_overlap(pred["evidence_message_ids"], gold["evidence_message_ids"]))
        try:
            confidence_errors.append(abs(float(pred["confidence"]) - float(gold["confidence"])))
        except (TypeError, ValueError):
            pass

        if args.verbose and not (a_ok and t_ok):
            print(f"\nMISMATCH {mid}")
            print(f"  gold: action={gold['action']} type={gold['message_type']} reason={gold['reason']}")
            print(f"  pred: action={pred['action']} type={pred['message_type']} reason={pred['reason']}")

    print("\n=== Evaluation Report ===")
    print(f"Samples evaluated: {n}")
    print(f"Action accuracy:        {action_correct}/{n} = {action_correct / n:.1%}")
    print(f"Message type accuracy:  {type_correct}/{n} = {type_correct / n:.1%}")
    print(f"Both correct:           {both_correct}/{n} = {both_correct / n:.1%}")
    if evidence_scores:
        print(f"Avg evidence overlap:   {sum(evidence_scores) / len(evidence_scores):.1%}")
    if confidence_errors:
        print(f"Mean |confidence diff|: {sum(confidence_errors) / len(confidence_errors):.2f}")


if __name__ == "__main__":
    main()
