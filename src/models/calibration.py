"""
Calibration diagnostics and cost-driven threshold selection.

Separate from evaluator.py's threshold selection (which maximizes F1) —
these are for questions evaluator.py doesn't answer: "are the predicted
probabilities themselves trustworthy?" and "what threshold minimizes
actual dollar cost, given false positives and false negatives cost
different amounts?"
"""

import numpy as np


def reliability_diagram_data(
    y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10, floor: float = 1e-6
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Bin predictions on a LOG scale of predicted probability (not
    equal-width, and not equal-count quantiles) and return, per bin, the
    mean predicted probability, the observed fraud rate, and the bin count.

    Neither of the two usual choices works here: with ~0.17% fraud,
    equal-width bins over [0, 1] dump nearly everything into the first
    bin, and equal-COUNT quantile bins fare no better - with fraud this
    rare, even the top 10%-by-count bin is still overwhelmingly confident
    true negatives, so the tiny high-probability tail where fraud
    actually lives gets buried inside it either way. Log-spaced bins by
    VALUE give that tail the resolution it needs regardless of how few
    rows fall there.

    The bin edges are fixed (from `floor` to 1.0), not derived from each
    model's own smallest prediction. With data-dependent edges, two models
    get different bins, and a model whose predictions never get very close
    to 0 ends up with its top bin stretched over most of [0, 1], which makes
    it look as if it never gets confident even when it does.

    A well-calibrated model has mean predicted probability close to the
    observed rate in every bin (points near the diagonal).

    Args:
        y_true: True binary labels
        y_proba: Predicted probability of the positive class
        n_bins: Total number of bins: one for everything below `floor`
            (including exact zeros from float32 underflow) plus
            n_bins - 1 log-spaced bins between `floor` and 1.0.
        floor: Lower edge of the log-spaced bins, shared by every model
            compared on the same diagram.

    Returns:
        (mean_predicted, observed_rate, bin_counts) - one entry per
        non-empty bin.
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba, dtype=np.float64)

    log_edges = np.geomspace(floor, 1.0, n_bins)
    edges = np.concatenate([[0.0], log_edges])
    # digitize against the interior edges: values strictly below `floor`
    # fall into bin 0; np.digitize's default right=False places a value
    # exactly equal to `floor` into bin 1, the first log-spaced bin.
    bin_ids = np.digitize(y_proba, edges[1:-1])

    mean_predicted, observed_rate, bin_counts = [], [], []
    for b in range(n_bins):
        mask = bin_ids == b
        if not mask.any():
            continue
        mean_predicted.append(y_proba[mask].mean())
        observed_rate.append(y_true[mask].mean())
        bin_counts.append(int(mask.sum()))

    return np.array(mean_predicted), np.array(observed_rate), np.array(bin_counts)


def cost_at_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    fn_costs: np.ndarray,
    fp_cost: float,
    threshold: float,
) -> float:
    """
    Total expected cost of operating at one exact threshold — the same
    per-threshold computation find_cost_optimal_threshold() sweeps, factored
    out so a specific threshold of interest (e.g. the production F1-optimal
    one) can be costed exactly, rather than approximated by the nearest
    point on a coarse sweep grid.
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    fn_costs = np.asarray(fn_costs)

    predicted_fraud = y_proba >= threshold
    false_negative = (~predicted_fraud) & (y_true == 1)
    false_positive = predicted_fraud & (y_true == 0)
    return float(fn_costs[false_negative].sum() + false_positive.sum() * fp_cost)


def find_cost_optimal_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    fn_costs: np.ndarray,
    fp_cost: float,
    n_thresholds: int = 200,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Sweep candidate thresholds and find the one minimizing total expected
    cost, instead of maximizing F1 — F1 implicitly treats a false positive
    and a missed fraud as equally costly, which no real fraud team
    actually believes.

    Args:
        y_true: True binary labels
        y_proba: Predicted probability of the positive class
        fn_costs: Per-row cost of a false negative (e.g. that row's
            actual transaction Amount — money genuinely lost to fraud
            that slipped through). Only entries where y_true == 1 are
            used; costs for other rows are ignored.
        fp_cost: Flat assumed cost of a false positive (e.g. customer
            friction / support cost of a wrongly-declined transaction) —
            necessarily an assumption, since this dataset has no real
            figure for it. Run this at a few illustrative values rather
            than treating one guess as ground truth.
        n_thresholds: Number of candidate thresholds to sweep

    Returns:
        (best_threshold, thresholds, total_cost_per_threshold)
    """
    thresholds = np.linspace(0.0, 1.0, n_thresholds)
    total_costs = np.array(
        [cost_at_threshold(y_true, y_proba, fn_costs, fp_cost, t) for t in thresholds]
    )

    best_idx = int(np.argmin(total_costs))
    return float(thresholds[best_idx]), thresholds, total_costs
