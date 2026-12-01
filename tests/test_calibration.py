import numpy as np

from src.models.calibration import find_cost_optimal_threshold, reliability_diagram_data


def test_reliability_diagram_bins_cover_all_rows():
    rng = np.random.RandomState(0)
    y_proba = rng.beta(0.5, 20, size=2000)  # heavily right-skewed, like real fraud scores
    y_true = rng.binomial(1, y_proba)

    mean_predicted, _observed_rate, bin_counts = reliability_diagram_data(
        y_true, y_proba, n_bins=10
    )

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

    # floor matched to this synthetic data's range (0-1, not fraud-rare),
    # so the bins actually spread over it.
    mean_predicted, observed_rate, bin_counts = reliability_diagram_data(
        y_true, overconfident_proba, n_bins=10, floor=1e-2
    )

    well_populated = bin_counts >= 100
    assert well_populated.sum() >= 5, "test setup should produce several well-populated bins"
    assert (mean_predicted[well_populated] > observed_rate[well_populated]).all()


def test_reliability_diagram_uses_log_spacing_not_linear():
    """
    reliability_diagram_data()'s whole documented rationale is that
    log-spaced bins give the rare high-probability tail resolution that
    linear bins would collapse into one bucket. Predicted probabilities
    here span four orders of magnitude (1e-4 to 1e-1), the kind of
    dynamic range a real fraud score covers - checking the bin count
    above a fixed cutoff catches that directly, unlike monotonicity,
    which holds for either binning scheme.
    """
    rng = np.random.RandomState(3)
    n = 5000
    y_proba = 10 ** rng.uniform(-4, -1, size=n)
    y_true = rng.binomial(1, y_proba)

    mean_predicted, _observed_rate, _bin_counts = reliability_diagram_data(
        y_true, y_proba, n_bins=10
    )

    # Log-spaced edges from floor (~1e-4) to 1.0 spread this range across
    # most of the 10 bins, so several land above 1e-3. Linear edges over
    # the same floor-to-1.0 range are ~0.11 wide each, so every row (max
    # proba here is ~0.1) falls into the single bin nearest zero and none
    # ever lands above 1e-3.
    bins_above_1e3 = int((mean_predicted > 1e-3).sum())
    assert bins_above_1e3 >= 4, (
        f"only {bins_above_1e3} bins landed above 1e-3 mean predicted "
        f"probability - expected several with true log spacing"
    )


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

    threshold, thresholds, _costs = find_cost_optimal_threshold(y_true, y_proba, fn_costs, fp_cost)

    # Must be low enough that the 0.6-probability fraud row gets flagged.
    assert threshold <= 0.6
    assert len(thresholds) == 200
    assert thresholds.min() == 0.0
    assert thresholds.max() == 1.0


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


def test_cost_optimal_threshold_resolves_a_known_interior_optimum():
    """
    A coarse sweep grid can silently pass every existing test here, since
    none of them check the grid can actually resolve where the true
    optimum sits. This constructs a case where the true cost-optimal
    threshold is analytically known to sit strictly between 0 and 1, and
    checks the returned threshold lands within one grid step of it - a
    2-point sweep (thresholds = [0.0, 1.0]) fails this by construction.
    """
    y_true = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    y_proba = np.array([0.9, 0.3, 0.85, 0.75, 0.65, 0.55, 0.45, 0.35, 0.25, 0.15])
    fn_costs = np.array([100.0, 100.0, 0, 0, 0, 0, 0, 0, 0, 0])
    fp_cost = 20.0

    threshold, thresholds, _costs = find_cost_optimal_threshold(y_true, y_proba, fn_costs, fp_cost)

    grid_step = thresholds[1] - thresholds[0]
    # The known-good window: at any threshold in (0.85, 0.9], only the
    # 0.9-probability fraud is missed (cost 100) and no normal row (the
    # nearest is at 0.85) is flagged, for a total cost of 100. Dropping
    # the threshold to 0.85 or below also catches the 0.3-probability
    # fraud but flags 6 normals (0.35 through 0.85), costing 6*20=120 -
    # worse. A sweep unable to resolve this narrow interior window would
    # land outside it.
    assert 0.85 < threshold <= 0.9, f"expected the interior optimum in (0.85, 0.9], got {threshold}"
    assert grid_step < 0.05, f"grid step {grid_step} too coarse to resolve this case"
