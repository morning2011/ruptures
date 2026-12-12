import numpy as np
import pytest
from ruptures import Binseg
from ruptures.costs import CostLinear, CostNormal, CostRbf, cost_factory
from ruptures.costs.costml import CostMl
from ruptures.datasets import pw_constant
from ruptures.exceptions import NotEnoughPoints


@pytest.fixture(scope="module")
def signal_bkps_1D():
    signal, bkps = pw_constant(n_features=1, seed=1234567890)
    return signal, bkps


@pytest.fixture(scope="module")
def signal_bkps_1D_noisy():
    signal, bkps = pw_constant(n_features=1, noise_std=1, seed=1234567890)
    return signal, bkps


@pytest.fixture(scope="module")
def signal_bkps_5D():
    signal, bkps = pw_constant(n_features=5, seed=1234567890)
    return signal, bkps


@pytest.fixture(scope="module")
def signal_bkps_5D_noisy():
    signal, bkps = pw_constant(n_features=5, noise_std=1, seed=1234567890)
    return signal, bkps


cost_names = {
    "ar",
    "l1",
    "l2",
    "normal",
    "rbf",
    "rank",
    "clinear",
    "mahalanobis",
    "cosine",
}


@pytest.mark.parametrize("cost_name", cost_names)
def test_costs_1D_names(signal_bkps_1D, cost_name):
    signal, bkps = signal_bkps_1D
    cost = cost_factory(cost_name)
    cost.fit(signal)
    cost.fit(signal.flatten())
    cost.error(0, 100)
    cost.error(100, signal.shape[0])
    cost.error(10, 50)
    cost.sum_of_costs(bkps)
    with pytest.raises(NotEnoughPoints):
        if cost_name == "cosine":
            cost.min_size = 4
            cost.error(1, 2)
        elif cost_name == "l2":
            cost.error(1, 1)
        elif cost_name == "rbf":
            cost.error(1, 1)
        else:
            cost.error(1, 2)


@pytest.mark.parametrize("cost_name", cost_names)
def test_costs_1D_noisy_names(signal_bkps_1D_noisy, cost_name):
    signal, bkps = signal_bkps_1D_noisy
    cost = cost_factory(cost_name)
    cost.fit(signal)
    cost.fit(signal.flatten())
    cost.error(0, 100)
    cost.error(100, signal.shape[0])
    cost.error(10, 50)
    cost.sum_of_costs(bkps)
    with pytest.raises(NotEnoughPoints):
        if cost_name == "cosine":
            cost.min_size = 4
            cost.error(1, 2)
        elif cost_name == "l2":
            cost.error(1, 1)
        elif cost_name == "rbf":
            cost.error(1, 1)
        else:
            cost.error(1, 2)


@pytest.mark.parametrize("cost_name", cost_names)
def test_costs_5D_names(signal_bkps_5D, cost_name):
    signal, bkps = signal_bkps_5D
    cost = cost_factory(cost_name)
    try:
        cost.fit(signal)
    except np.linalg.LinAlgError as e:
        if cost_name == "mahalanobis":
            reason_msg = (
                "The Mahalanobis metric matrix cannot be computed "
                "because the signal has a singular covariance matrix"
            )
            pytest.skip(reason_msg)
        else:
            raise
    cost.error(0, 100)
    cost.error(100, signal.shape[0])
    cost.error(10, 50)
    cost.sum_of_costs(bkps)
    if cost_name == "l2":
        assert cost.error(1, 2) == 0.0, "CostL2 on segment of size 1 returns 0."

    with pytest.raises(NotEnoughPoints):
        if cost_name == "cosine":
            cost.min_size = 4
            cost.error(1, 2)
        elif cost_name == "l2":
            cost.error(1, 1)
        elif cost_name == "rbf":
            cost.error(1, 1)
        else:
            cost.error(1, 2)


@pytest.mark.parametrize("cost_name", cost_names)
def test_costs_5D_noisy_names(signal_bkps_5D_noisy, cost_name):
    signal, bkps = signal_bkps_5D_noisy
    cost = cost_factory(cost_name)
    cost.fit(signal)
    cost.error(0, 100)
    cost.error(100, signal.shape[0])
    cost.error(10, 50)
    cost.sum_of_costs(bkps)
    with pytest.raises(NotEnoughPoints):
        if cost_name == "cosine":
            cost.min_size = 4
            cost.error(1, 2)
        elif cost_name == "l2":
            cost.error(1, 1)
        elif cost_name == "rbf":
            cost.error(1, 1)
        else:
            cost.error(1, 2)


def test_factory_exception():
    with pytest.raises(ValueError):
        cost_factory("Dummy cost name")


# Test CostLinear
def test_costlinear(signal_bkps_5D_noisy, signal_bkps_1D_noisy):
    # Creation of data. For convenience, we use
    # already generated signal_bkps_5D and signal_bkps_1D
    signal_regressors, _ = signal_bkps_5D_noisy  # regressors
    signal, bkps = signal_bkps_1D_noisy  # observed signal
    n = signal.shape[0]  # number of samples

    # First dimension is the observed signal.
    # Stack observed signal and regressors.
    # Add intercept to regressors
    s = np.c_[signal, signal_regressors, np.ones(n)]
    # Compute error
    c = CostLinear().fit(s)
    c.error(0, 100)
    c.error(100, n)
    c.error(10, 50)
    c.sum_of_costs(bkps)
    with pytest.raises(NotEnoughPoints):
        c.error(10, 11)


# Test CostNormal
def test_costnormal():
    # For signals that have truly constant segments, CostNormal should not fail
    # with the correction on the diagonal of the covariance matrix.

    # generate data
    signal_1D = np.r_[np.ones(100), np.arange(100), np.zeros(100)]
    signal_2D = np.c_[signal_1D, signal_1D[::-1]]
    n_samples = signal_1D.shape[0]
    bkps = [100, 200, n_samples]

    # test cost function
    for signal in (signal_1D, signal_2D):
        c = CostNormal(add_small_diag=True).fit(signal=signal)
        c.error(0, 100)
        c.error(100, n_samples)
        c.error(10, 50)
        c.sum_of_costs(bkps)
        with pytest.raises(NotEnoughPoints):
            c.error(10, 11)

    # test cost function without correction
    c = CostNormal(add_small_diag=False).fit(signal=signal_1D)
    assert np.isinf(c.error(0, 100))


def test_costml(signal_bkps_5D_noisy, signal_bkps_1D_noisy):
    """Test if `CostMl.fit` actually (re-)fits the metric matrix.

    Refitting the metric matrix should only happen if the user did not
    provide a metric matrix.
    """
    # no user-defined metric matrix
    c = CostMl()
    for signal, bkps in (signal_bkps_5D_noisy, signal_bkps_1D_noisy):
        c.fit(signal=signal)
        c.error(0, 100)
        c.sum_of_costs(bkps)
    # with a user-defined metric matrix
    signal, bkps = signal_bkps_5D_noisy
    _, n_dims = signal.shape
    c = CostMl(metric=np.eye(n_dims))
    c.fit(signal)
    c.error(10, 50)
    assert np.allclose(c.metric, np.eye(n_dims))


def test_costl2_small_data():
    """Test if CostL2 returns the correct segmentation for small data."""
    signal = np.array([0.0, 0.1, 1.2, 1.0])
    n_samples = signal.shape[0]
    algo = Binseg(model="l2", min_size=1, jump=1).fit(signal)
    computed_break_dict = {}
    for n_bkps in range(n_samples):
        try:
            result = algo.predict(n_bkps=n_bkps)
        except Exception as e:
            result = e
            computed_break_dict
        computed_break_dict[n_bkps] = result

    expected_break_dict = {0: [4], 1: [2, 4], 2: [2, 3, 4], 3: [1, 2, 3, 4]}
    err_msg = (
        f"Wrong segmentation, expected {expected_break_dict}, ",
        "got {computed_break_dict}.",
    )
    assert expected_break_dict == computed_break_dict, err_msg


# Tests for CostRbf: scale invariance, default bandwidth and memory behaviour.
def _sparse_counts(n_samples=400, seed=0):
    """Sparse counting signal: mostly zeros, a few regimes of activity."""
    rng = np.random.default_rng(seed)
    levels = np.repeat(rng.choice([0.0, 2.0, 7.0], size=4), n_samples // 4)
    mask = rng.random(n_samples) < 0.12
    return np.where(mask, rng.poisson(levels + 0.5), 0.0)


@pytest.mark.parametrize("scale", [1e-6, 1e-3, 1.0, 1e3, 1e6])
def test_costrbf_scale_invariance_sparse(scale):
    """Rescaling a sparse counting signal must not change the cost."""
    signal = _sparse_counts()
    reference = CostRbf().fit(signal)
    scaled = CostRbf().fit(signal * scale)
    # Same kernel: gamma scales as the inverse of the squared unit.
    assert scaled.gamma == pytest.approx(reference.gamma / scale**2, rel=1e-9)
    for start, end in [(0, 100), (37, 250), (100, 400)]:
        assert scaled.error(start, end) == pytest.approx(
            reference.error(start, end), rel=1e-4, abs=1e-4
        )


@pytest.mark.parametrize("scale", [1e-6, 1e-3, 1.0, 1e3, 1e6])
def test_costrbf_scale_invariance_quantized(scale):
    """Rescaling a quantized (integer-valued) signal must not change the cost."""
    rng = np.random.default_rng(3)
    signal = np.repeat(rng.normal(size=5), 80)
    signal = np.round(signal + rng.normal(size=signal.size))
    reference = CostRbf().fit(signal)
    scaled = CostRbf().fit(signal * scale)
    assert scaled.gamma == pytest.approx(reference.gamma / scale**2, rel=1e-9)
    for start, end in [(0, 80), (10, 300), (120, 400)]:
        assert scaled.error(start, end) == pytest.approx(
            reference.error(start, end), rel=1e-4, abs=1e-4
        )


@pytest.mark.parametrize("scale", [1e-6, 1e-3, 1.0, 1e3, 1e6])
def test_costrbf_scale_invariance_continuous(scale):
    """For continuous signals the historical median heuristic is unchanged."""
    signal, _ = pw_constant(n_samples=300, n_features=1, noise_std=1, seed=12)
    reference = CostRbf().fit(signal)
    scaled = CostRbf().fit(signal * scale)
    assert scaled.gamma == pytest.approx(reference.gamma / scale**2, rel=1e-9)
    assert scaled.error(0, 150) == pytest.approx(reference.error(0, 150), rel=1e-5)


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_costrbf_default_gamma_equals_median_heuristic(scale):
    """The default bandwidth is still the inverse median squared distance."""
    from scipy.spatial.distance import pdist

    signal, _ = pw_constant(n_samples=200, n_features=2, noise_std=1, seed=5)
    signal = signal * scale
    cost = CostRbf().fit(signal)
    median = np.median(pdist(signal.reshape(200, -1), metric="sqeuclidean"))
    assert cost.gamma == pytest.approx(1.0 / median, rel=1e-9)


def test_costrbf_explicit_gamma_is_used():
    """An explicit bandwidth must be used as is, whatever the signal scale."""
    signal, _ = pw_constant(n_samples=200, n_features=1, noise_std=1, seed=3)
    for scale in [1e-6, 1.0, 1e6]:
        cost = CostRbf(gamma=0.25).fit(signal * scale)
        assert cost.gamma == 0.25
        # With a fixed gamma, the kernel is computed from the raw signal, so
        # the cost does change with the unit (historical behaviour).
        assert np.isfinite(cost.error(0, 100))


def test_costrbf_median_heuristic_ignores_zero_distances():
    """When more than half of the samples are equal, use the positive distances."""
    from scipy.spatial.distance import pdist

    rng = np.random.default_rng(1)
    # 80% of the samples are zero: the median of all pairwise distances is 0,
    # which used to make the bandwidth fall back to an arbitrary 1.0.
    signal = np.where(rng.random(200) < 0.8, 0.0, rng.normal(size=200) + 5.0)
    distances = pdist(signal.reshape(-1, 1), metric="sqeuclidean")
    assert np.count_nonzero(distances == 0) > distances.size // 2
    cost = CostRbf().fit(signal)
    expected = 1.0 / np.median(distances[distances > 0])
    assert cost.gamma == pytest.approx(expected, rel=1e-9)


def test_costrbf_median_heuristic_unchanged_for_continuous_signals():
    """When few pairs are equal, the historical median heuristic is unchanged."""
    from scipy.spatial.distance import pdist

    rng = np.random.default_rng(2)
    signal = rng.normal(size=300)
    distances = pdist(signal.reshape(-1, 1), metric="sqeuclidean")
    assert np.count_nonzero(distances == 0) <= distances.size // 2
    cost = CostRbf().fit(signal)
    assert cost.gamma == pytest.approx(1.0 / np.median(distances), rel=1e-9)


def test_costrbf_constant_signal():
    """A constant signal has a flat cost (no spurious change point)."""
    from ruptures.detection import Window

    signal = np.zeros(200)
    cost = CostRbf().fit(signal)
    # The cost grows linearly with the segment length when the kernel is
    # constant (up to the diagonal terms).
    assert cost.error(0, 50) == pytest.approx(cost.error(50, 100))
    assert cost.error(0, 50) < cost.error(0, 100)
    assert len(Window(model="rbf").fit_predict(signal, n_bkps=1)) == 1


@pytest.mark.parametrize(
    "algo_name", ["Window", "Binseg", "BottomUp", "Pelt", "Dynp"]
)
def test_costrbf_scale_invariance_segmentation(algo_name):
    """Default rbf detection gives the same segmentation for any unit."""
    from ruptures.detection import BottomUp, Dynp, Pelt, Window

    rng = np.random.default_rng(7)
    n_samples = 800
    # Sparse counting signal (more than half of the samples are equal).
    levels = np.repeat(rng.choice([0.0, 2.0, 7.0], size=4), n_samples // 4)
    signal = np.where(rng.random(n_samples) < 0.12, rng.poisson(levels + 0.5), 0.0)

    algos = {
        "Window": Window(width=80, model="rbf"),
        "Binseg": Binseg(model="rbf"),
        "BottomUp": BottomUp(model="rbf"),
        "Pelt": Pelt(model="rbf"),
        "Dynp": Dynp(model="rbf"),
    }
    kwargs = {"pen": 2.0} if algo_name == "Pelt" else {"n_bkps": 2}
    reference = algos[algo_name].fit_predict(signal, **kwargs)
    for scale in [1e-6, 1e-3, 1e3, 1e6]:
        result = algos[algo_name].fit_predict(signal * scale, **kwargs)
        assert list(result) == list(reference)
