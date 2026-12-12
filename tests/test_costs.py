import numpy as np
import pytest
from ruptures import Binseg
from ruptures.costs import CostAR, CostLinear, CostNormal, cost_factory
from ruptures.costs._least_squares import least_squares_cost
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


def _least_squares_rss_reference(covar, signal):
    """Least-squares residual evaluated with a high-precision QR decomposition.

    This is an independent reference for the regression costs, used to check
    that :func:`least_squares_cost` returns the actual minimum of the sum of
    squared residuals even when the design is rank deficient or ill
    conditioned.  The computation is carried out in extended precision
    (``numpy.longdouble``) with a Householder QR and column pivoting.
    """
    ld = np.longdouble
    X = np.asarray(covar, dtype=ld)
    y = np.asarray(signal, dtype=ld).reshape(-1)
    m, p = X.shape
    A = X.copy()
    col_norms = np.einsum("ij,ij->j", A, A)
    scale = np.sqrt(col_norms.max()) if p else ld(0)
    tol = max(m, p) * np.finfo(np.float64).eps * scale
    reflectors = []
    for k in range(min(m, p)):
        j = k + int(np.argmax(col_norms[k:]))
        if col_norms[j] <= tol * tol:
            break
        if j != k:
            A[:, [k, j]] = A[:, [j, k]]
            col_norms[[k, j]] = col_norms[[j, k]]
        x = A[k:, k].copy()
        nx = np.sqrt(x @ x)
        if nx == 0:
            break
        alpha = -nx if x[0] >= 0 else nx
        v = x
        v[0] -= alpha
        vv = v @ v
        if vv == 0:
            continue
        A[k:, k:] -= (ld(2) / vv) * np.outer(v, v @ A[k:, k:])
        A[k, k] = alpha
        A[k + 1 :, k] = 0
        reflectors.append((k, v.copy(), ld(2) / vv))
        if k + 1 < p:
            col_norms[k + 1 :] = np.einsum(
                "ij,ij->j", A[k + 1 :, k + 1 :], A[k + 1 :, k + 1 :]
            )
    rank = 0
    for k in range(min(m, p)):
        if abs(A[k, k]) > tol:
            rank = k + 1
        else:
            break
    # Project y on the column space: apply the reflectors to y, the residual is
    # the tail which corresponds to the null space of the design.
    r = y.copy()
    for k, v, tau in reflectors:
        r[k:] -= tau * v * (v @ r[k:])
    return float(r[rank:] @ r[rank:])


def test_least_squares_cost_redundant_column():
    """A redundant explanatory column must not change the regression cost."""
    rng = np.random.default_rng(0)
    n_samples = 200
    regressors = rng.normal(size=(n_samples, 3))
    signal = (regressors @ np.array([2.0, -1.0, 0.5])).reshape(-1, 1)
    signal += 0.3 * rng.normal(size=(n_samples, 1))

    base = np.c_[signal, regressors, np.ones(n_samples)]
    redundant = np.c_[
        signal,
        regressors,
        regressors[:, 0] * 2.0,
        -regressors[:, 2],
        np.ones(n_samples),
    ]

    cost_base = CostLinear().fit(base).error(0, n_samples)
    cost_redundant = CostLinear().fit(redundant).error(0, n_samples)

    assert cost_base > 0
    assert np.isclose(cost_redundant, cost_base, rtol=1e-10)

    # The reference (independent) residual agrees with both.
    assert np.isclose(
        cost_redundant,
        _least_squares_rss_reference(redundant[:, 1:], redundant[:, :1]),
        rtol=1e-10,
    )


def test_least_squares_cost_rank_deficient():
    """Rank-deficient designs must give the true residual, not zero."""
    rng = np.random.default_rng(1)
    n_samples = 60
    regressors = rng.normal(size=(n_samples, 3))
    signal = (regressors @ np.array([1.0, 2.0, -1.0])).reshape(-1, 1)
    signal += 0.1 * rng.normal(size=(n_samples, 1))

    # Exact duplicate column -> rank deficiency.
    covar = np.c_[regressors, regressors[:, 1], np.ones(n_samples)]
    cost = least_squares_cost(covar, signal)
    reference = _least_squares_rss_reference(covar, signal)

    assert cost > 0
    assert np.isclose(cost, reference, rtol=1e-10)
    # Adding the duplicate does not change the fit of the reduced design.
    reduced = np.c_[regressors, np.ones(n_samples)]
    assert np.isclose(cost, least_squares_cost(reduced, signal), rtol=1e-10)


def test_least_squares_cost_quantized_autoregressive():
    """Quantised AR signal with repeated lag columns must not yield zero cost."""
    order = 4
    # Periodic, quantised signal: the lag covariates are collinear on any
    # segment, so the design is rank deficient.
    signal = np.repeat(np.array([0.0, 1.0, 2.0]), 30).reshape(-1, 1)
    cost = CostAR(order=order).fit(signal)

    for start, end in [(0, 30), (0, 90), (30, 90), (10, 40)]:
        value = cost.error(start, end)
        reference = _least_squares_rss_reference(
            cost.covar[start:end], cost.signal[start:end]
        )
        assert value >= 0
        assert np.isclose(value, reference, rtol=1e-10, atol=1e-12)


def test_least_squares_cost_nonzero_error_not_perfect_fit():
    """A genuine (small) fitting error must never be reported as a perfect fit."""
    rng = np.random.default_rng(2)
    n_samples, n_regressors = 50, 3
    covar = rng.normal(size=(n_samples, n_regressors))
    # A unit vector orthogonal to the column space of the covariates.
    ortho = np.linalg.svd(covar, full_matrices=True)[0][:, n_regressors]
    for offset in (1e-3, 1e-6, 1e-9):
        signal = (covar @ np.array([1.0, 2.0, 3.0]) + offset * ortho).reshape(-1, 1)
        value = least_squares_cost(covar, signal)
        reference = _least_squares_rss_reference(covar, signal)
        assert value > 0
        # The residual is exactly the squared norm of the orthogonal part.
        assert np.isclose(value, offset**2, rtol=1e-9)
        assert np.isclose(value, reference, rtol=1e-9)


def test_least_squares_cost_ill_conditioned_matches_reference():
    """Full-rank but ill-conditioned designs: relative error below 1e-11.

    The signal is built as ``X @ beta`` plus a known component orthogonal to
    the column space, so the true least-squares residual has the closed form
    ``||orthogonal part||**2``.  With a badly conditioned design the
    double-precision residual ``y - X @ coef`` suffers from catastrophic
    cancellation; the extended-precision evaluation must still recover the
    expected residual.
    """
    rng = np.random.default_rng(3)
    for cond in (1e6, 1e8, 1e9, 1e10):
        for _ in range(5):
            n_samples, n_regressors = 80, 5
            u, _ = np.linalg.qr(rng.normal(size=(n_samples, n_regressors)))
            v, _ = np.linalg.qr(rng.normal(size=(n_regressors, n_regressors)))
            singular = np.logspace(0, -np.log10(cond), n_regressors)
            covar = u @ np.diag(singular) @ v.T
            # Unit vector orthogonal to the column space of the design.
            q_full, _ = np.linalg.qr(covar, mode="complete")
            ortho = q_full[:, n_regressors]
            gap = 1e-3
            signal = (
                covar @ rng.normal(size=n_regressors) + gap * np.sqrt(n_samples) * ortho
            ).reshape(-1, 1)
            # The orthogonal component has squared norm gap**2 * n_samples.
            expected = gap**2 * n_samples
            cost = least_squares_cost(covar, signal)
            assert np.isclose(cost, expected, rtol=1e-11)

            # The independent high-precision reference agrees as well.
            reference = _least_squares_rss_reference(covar, signal)
            assert np.isclose(cost, reference, rtol=1e-9)


def test_least_squares_cost_preserves_segmentation():
    """Redundant regressors must not change the detected change points."""
    from ruptures.datasets import pw_linear
    from ruptures.detection import Binseg, Dynp

    for seed in range(3):
        signal, _ = pw_linear(
            n_samples=400, n_features=3, n_bkps=3, noise_std=0.2, seed=seed
        )
        observed = signal[:, 0].reshape(-1, 1)
        regressors = signal[:, 1:]
        base = np.c_[observed, regressors, np.ones(len(observed))]
        # Add two exact copies (rescaled) of existing regressors: they carry no
        # additional information and must not modify the fit nor the
        # segmentation.
        redundant = np.c_[
            observed,
            regressors,
            regressors[:, 0] * 3.0,
            -regressors[:, 1],
            np.ones(len(observed)),
        ]

        cost_base = CostLinear().fit(base)
        cost_redundant = CostLinear().fit(redundant)
        for estimator in (Dynp, Binseg):
            bkps_base = estimator(custom_cost=cost_base, min_size=5).fit_predict(
                base, n_bkps=3
            )
            bkps_redundant = estimator(
                custom_cost=cost_redundant, min_size=5
            ).fit_predict(redundant, n_bkps=3)
            assert bkps_base == bkps_redundant
        assert np.isclose(
            cost_base.sum_of_costs(bkps_base),
            cost_redundant.sum_of_costs(bkps_redundant),
            rtol=1e-10,
        )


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
