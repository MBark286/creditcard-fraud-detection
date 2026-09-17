#!/usr/bin/env python3
"""
One-off analysis: pick the decision threshold that minimizes actual
dollar cost - using each row's own Amount value as the cost of a missed
fraud - instead of maximizing F1, which implicitly treats a false
positive and a missed fraud as equally costly. No real fraud team
believes that.

The cost-optimal threshold is swept and selected on the VALIDATION
split, the same rule find_optimal_threshold() follows for the F1
threshold - selecting it on the test split (as an earlier version of
this script did) is the same leakage this project's README documents
having removed from the F1 threshold: it biases the reported savings by
tuning a hyperparameter (the threshold) against the exact data used to
report its performance. Both thresholds' costs are then evaluated once,
exactly, on the untouched test split.

The false-positive cost has no real figure in this dataset (there's no
"customer support call cost" column) - it's necessarily an assumption.
Run at a few illustrative values rather than presenting one guess as
ground truth, and see how much the "right" threshold actually moves.

Usage:
    poetry run python scripts/find_cost_optimal_threshold.py --data artifacts/creditcard.csv
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.calibration import cost_at_threshold, find_cost_optimal_threshold
from src.models.evaluator import find_optimal_threshold
from src.models.preprocessor import load_and_split_data

# Illustrative, not real business figures: low (pure friction), medium (a
# support call), high (losing the customer / manual rework).
FALSE_POSITIVE_COST_SCENARIOS = {"low ($5)": 5.0, "medium ($25)": 25.0, "high ($100)": 100.0}


def main() -> None:
    parser = argparse.ArgumentParser(description="Cost-optimal threshold analysis")
    parser.add_argument("--data", type=str, default="artifacts/creditcard.csv")
    parser.add_argument(
        "--artifacts", type=str, default="artifacts", help="Where model/scaler live"
    )
    parser.add_argument(
        "--output", type=str, default=None, help="Where to write results (default: artifacts)"
    )
    args = parser.parse_args()

    artifacts_dir = Path(args.artifacts)
    output_dir = Path(args.output) if args.output else artifacts_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    scaler = joblib.load(artifacts_dir / "scaler.pkl")
    model = joblib.load(artifacts_dir / "model_data.pkl")

    _X_train, X_val, X_test, _y_train, y_val, y_test = load_and_split_data(args.data)

    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)
    y_val_arr = y_val.to_numpy()
    y_test_arr = y_test.to_numpy()

    f1_threshold = find_optimal_threshold(model, X_val_s, y_val_arr)
    y_proba_val = model.predict_proba(X_val_s)[:, 1]
    y_proba = model.predict_proba(X_test_s)[:, 1]

    # Per-row false-negative cost: the actual dollar amount of that
    # transaction - a fraud that slips through costs exactly what it
    # stole, not some average.
    fn_costs_val = X_val["Amount"].to_numpy()
    fn_costs = X_test["Amount"].to_numpy()

    results: dict[str, Any] = {"f1_optimal_threshold": f1_threshold, "scenarios": {}}

    plt.figure(figsize=(9, 6))
    visible_costs = []
    for label, fp_cost in FALSE_POSITIVE_COST_SCENARIOS.items():
        # Selected on validation, never on test - see the module docstring.
        cost_threshold, _, _ = find_cost_optimal_threshold(
            y_val_arr, y_proba_val, fn_costs_val, fp_cost
        )
        # The plotted curve and both reported costs are test-split cost,
        # evaluated exactly at each threshold of interest rather than
        # snapped to the nearest of a sweep grid's points.
        thresholds = np.linspace(0.0, 1.0, 200)
        costs = np.array(
            [cost_at_threshold(y_test_arr, y_proba, fn_costs, fp_cost, t) for t in thresholds]
        )
        cost_at_cost_optimal = cost_at_threshold(
            y_test_arr, y_proba, fn_costs, fp_cost, cost_threshold
        )
        cost_at_f1 = cost_at_threshold(y_test_arr, y_proba, fn_costs, fp_cost, f1_threshold)
        results["scenarios"][label] = {
            "fp_cost": fp_cost,
            "cost_optimal_threshold": cost_threshold,
            "total_cost_at_cost_optimal": cost_at_cost_optimal,
            "total_cost_at_f1_threshold": cost_at_f1,
        }
        plt.plot(thresholds, costs, label=f"FP cost = {label}")
        plt.scatter([cost_threshold], [cost_at_cost_optimal], zorder=5)
        visible_costs.append(costs[thresholds >= 0.05])

    plt.axvline(
        f1_threshold, color="k", linestyle="--", label=f"F1-optimal threshold ({f1_threshold:.3f})"
    )
    plt.xlabel("Decision threshold")
    plt.ylabel("Total cost on test split ($)")
    plt.title("Expected Cost vs Decision Threshold")
    plt.legend()
    plt.grid(True, alpha=0.3)
    # Below ~threshold 0.05, almost every transaction is flagged and cost
    # explodes into the millions (nearly the whole test split becomes a
    # false positive) — that region swamps the y-axis and hides the part
    # of the curve that actually matters for picking an operating point.
    plt.xlim(0.05, 1.0)
    plt.ylim(0, max(c.max() for c in visible_costs) * 1.05)
    cost_curve_path = output_dir / "cost_curve.png"
    plt.savefig(cost_curve_path, dpi=300, bbox_inches="tight")
    plt.close()

    results_path = output_dir / "cost_analysis.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nF1-optimal threshold (current production default): {f1_threshold:.4f}\n")
    header = (
        f"{'FP cost scenario':<16} {'Cost-optimal threshold':>24} "
        f"{'Cost @ optimal':>16} {'Cost @ F1-threshold':>20}"
    )
    print(header)
    for label, r in results["scenarios"].items():
        print(
            f"{label:<16} {r['cost_optimal_threshold']:>24.4f} "
            f"${r['total_cost_at_cost_optimal']:>14,.0f} ${r['total_cost_at_f1_threshold']:>18,.0f}"
        )
    optimal_thresholds = {r["cost_optimal_threshold"] for r in results["scenarios"].values()}
    thresholds_agree = len(optimal_thresholds) == 1
    if thresholds_agree:
        print(
            "\nNote: the cost-optimal threshold (selected on validation) is identical "
            "across all three FP-cost scenarios. The model's predicted probabilities are "
            "strongly bimodal on the validation split (most rows sit near 0.0 or 1.0, few "
            "in between), so the region around the optimum is a flat plateau: no "
            "transaction's probability falls between the threshold values that would "
            "separate these scenarios. This conclusion is specific to $5-$100 FP costs - "
            "a much larger FP cost would eventually cross that gap and push the threshold "
            "higher."
        )

    print(f"\nCost curve saved to {cost_curve_path}")
    print(f"Full results saved to {results_path}")


if __name__ == "__main__":
    main()
