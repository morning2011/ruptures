r"""Least-squares cost shared by the regression-based cost functions.

:class:`ruptures.costs.costlinear.CostLinear` and
:class:`ruptures.costs.costautoregressive.CostAR` both estimate, on each
segment :math:`I`, the minimum of

.. math::
    \sum_{t\in I} \|y_t - \delta' x_t\|_2^2

over the regression coefficients :math:`\delta`.  The cost of a segment is that
minimum, i.e. the sum of squared residuals of the ordinary least-squares fit.

Computing it from the ``residual`` array returned by
:func:`numpy.linalg.lstsq` is unreliable.  When the design matrix is rank
deficient -- a redundant regressor, duplicated lag columns on a constant
stretch of a quantised autoregressive signal, a segment whose length equals the
number of regressors, ... -- ``lstsq`` returns an *empty* residual array, so
``residual.sum()`` silently yields ``0``.  A genuine fitting error is then
reported as a perfect fit, which collapses the detected change points.

Here the least-squares coefficients are still obtained from ``lstsq`` (a valid
minimiser even for rank-deficient designs, where it returns the minimum-norm
solution), but the residual is evaluated explicitly as ``y - X @ coef`` in
extended precision, and the sum of squares of that residual is returned.  This
gives the actual least-squares residual regardless of the rank of the design,
and evaluating it in extended precision avoids the cancellation error of the
double-precision subtraction, so a truly non-zero fitting error is never
reported as a perfect fit, even for badly conditioned designs.
"""

import numpy as np
from numpy.typing import NDArray

# Extended precision available on the platform.  On x86-64/Linux
# ``longdouble`` is the 80-bit extended format (64-bit mantissa); elsewhere
# (e.g. Windows) it degenerates to float64 and the fallback is used.
_EXTENDED = (
    np.longdouble
    if np.finfo(np.longdouble).nmant > np.finfo(np.float64).nmant
    else np.float64
)


def least_squares_cost(covar: NDArray[np.number], signal: NDArray[np.number]) -> float:
    r"""Sum of squared residuals of the least-squares fit of ``signal`` on ``covar``.

    The returned value is

    .. math::
        \min_{\delta} \sum_{t} \|y_t - \delta' x_t\|_2^2,

    i.e. the actual residual of the ordinary least-squares problem.  A
    redundant (exactly collinear) explanatory column does not change it.

    Args:
        covar (array): covariates, shape ``(n_samples, n_regressors)``.
        signal (array): observations, shape ``(n_samples,)`` or
            ``(n_samples, n_features)``.

    Returns:
        float: least-squares residual (sum of squared residuals).
    """
    X = np.asarray(covar, dtype=float)
    Y = np.asarray(signal, dtype=float)
    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)

    n_samples, n_regressors = X.shape
    if n_samples == 0:
        return 0.0
    if n_regressors == 0:
        # No covariate: the best fit is the null model, residual = sum of y**2.
        Y_ext = Y.astype(_EXTENDED)
        return float(np.sum(Y_ext * Y_ext))

    # Ordinary least-squares coefficients.  ``lstsq`` returns a minimiser even
    # for rank-deficient designs (the minimum-norm one), so the residual below
    # is the true minimum regardless of the rank.
    coef = np.linalg.lstsq(X, Y, rcond=None)[0]

    # Evaluate the residual explicitly in extended precision.  Unlike the
    # ``residual`` output of ``lstsq`` (which is empty for rank-deficient
    # designs) this is always defined, and the extended precision keeps the
    # cancellation error of ``y - X @ coef`` below the required tolerance.
    X_ext = X.astype(_EXTENDED)
    Y_ext = Y.astype(_EXTENDED)
    residual = Y_ext - X_ext @ coef.astype(_EXTENDED)
    value = float(np.sum(residual * residual))
    return value if value > 0.0 else 0.0
