import numpy as np

from src.models.calibration import find_cost_optimal_threshold, reliability_diagram_data


def test_reliability_diagram_bins_cover_all_rows():
    rng = np.random.RandomState(0)
    y_proba = rng.beta(0.5, 20, size=2000)  # heavily right-skewed, like real fraud scores
    y_true = rng.binomial(1, y_proba)

    mean_predicted, observed_rate, bin_counts = reliability_diagram_data(y_true, y_proba, n_bins=10)

    # Every row must land in exactly one bin — the only assertion here that
    # isn't already guaranteed by construction (the function only ever
    # appends to these three arrays together, for a bin it just measured,
    # so their equal length and bin_counts > 0 hold for ANY binning logic,
    # correct or not, as long as the empty-bin skip itself is intact).
    assert bin_counts.sum() == len(y_true)
    # Bins are built from log-spaced, strictly increasing probability
    # edges, so mean predicted probability must be non-decreasing bin to
    # bin — a real check that would catch reversed edges or rows
    # misassigned across bin boundaries, unlike the tautological checks
    # this replaces.
    assert np.all(np.diff(mean_predicted) >= 0)


def test_reliability_diagram_detects_a_well_calibrated_model():
    """
    If predicted probabilities exactly equal the true underlying
    probability used to generate labels, observed rate per bin should
    track mean predicted probability closely — the reliability diagram's
    whole point.
    """
    rng = np.random.RandomState(0)
    n = 20_000
    true_p = rng.uniform(0, 1, n)
    y_true = rng.binomial(1, true_p)

    mean_predicted, observed_rate, _ = reliability_diagram_data(y_true, true_p, n_bins=10)

    assert np.abs(mean_predicted - observed_rate).max() < 0.05


def test_reliability_diagram_detects_overconfidence():
    """
    A model that always predicts higher than the true rate (e.g. SMOTE-
    style inflation) should show observed_rate below mean_predicted in the
    bins that actually carry enough data to say so — not necessarily
    every bin, since a bin with only a handful of rows is dominated by
    sampling noise regardless of the underlying relationship.
    """
    rng = np.random.RandomState(0)
    n = 20_000
    true_p = rng.uniform(0, 0.5, n)
    y_true = rng.binomial(1, true_p)
    overconfident_proba = np.clip(true_p * 2, 0, 1)  # systematically inflated

    mean_predicted, observed_rate, bin_counts = reliability_diagram_data(
        y_true, overconfident_proba, n_bins=10
    )

    well_populated = bin_counts >= 100
    assert well_populated.sum() >= 5, "test setup should produce several well-populated bins"
    assert (mean_predicted[well_populated] > observed_rate[well_populated]).all()


def test_cost_optimal_threshold_prefers_catching_an_expensive_fraud():
    """
    One very expensive fraud row and cheap false positives: the
    cost-optimal threshold should be low enough to catch it, even though
    that means tolerating some false positives.
    """
    y_true = np.array([1, 0, 0, 0, 0])
    y_proba = np.array([0.6, 0.55, 0.5, 0.4, 0.1])
    fn_costs = np.array([10_000.0, 0, 0, 0, 0])  # only the fraud row's cost matters
    fp_cost = 5.0

    threshold, thresholds, costs = find_cost_optimal_threshold(y_true, y_proba, fn_costs, fp_cost)

    # Must be low enough that the 0.6-probability fraud row gets flagged.
    assert threshold <= 0.6
    assert len(thresholds) == len(costs)


def test_cost_optimal_threshold_rises_as_false_positive_cost_rises():
    """
    Holding the fraud pattern fixed, a more expensive false positive
    assumption should push the optimal threshold up (more conservative
    about flagging) — not down or unchanged.
    """
    rng = np.random.RandomState(0)
    n = 2000
    y_true = rng.binomial(1, 0.05, n)
    fraud_proba = y_true * rng.uniform(0.4, 1.0, n)
    normal_proba = (1 - y_true) * rng.uniform(0, 0.6, n)
    y_proba = np.clip(fraud_proba + normal_proba, 0, 1)
    fn_costs = np.full(n, 500.0)

    threshold_cheap_fp, _, _ = find_cost_optimal_threshold(y_true, y_proba, fn_costs, fp_cost=1.0)
    threshold_expensive_fp, _, _ = find_cost_optimal_threshold(
        y_true, y_proba, fn_costs, fp_cost=1000.0
    )

    assert threshold_expensive_fp >= threshold_cheap_fp


def test_cost_optimal_threshold_raises_no_error_on_degenerate_inputs():
    y_true = np.zeros(10)
    y_proba = np.linspace(0, 1, 10)
    fn_costs = np.zeros(10)

    threshold, _, _ = find_cost_optimal_threshold(y_true, y_proba, fn_costs, fp_cost=1.0)
    assert 0.0 <= threshold <= 1.0
