r"""Kernelized mean change."""

from typing import Optional
from typing_extensions import Self
import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist, pdist

from ruptures.exceptions import NotEnoughPoints
from ruptures.base import BaseCost

# Squared distances are clipped to this interval before exponentiation, to
# avoid under/overflow in the rbf kernel.
_CLIP_MIN = 1e-2
_CLIP_MAX = 1e2
# Kernel value between two identical (distinct) samples. The distance of such a
# pair is zero, which is clipped to `_CLIP_MIN` before exponentiation.
_IDENTICAL_KERNEL = float(np.exp(-_CLIP_MIN))


def _median_pairwise_sqdist(signal: NDArray[np.number]) -> float:
    r"""Median of the pairwise squared Euclidean distances.

    For signals where more than half of the samples are identical (sparse
    counts, quantized values, ...), the median of *all* pairwise distances is
    zero and therefore cannot be used to set the kernel bandwidth. In that
    case, the median of the *positive* pairwise distances is used instead.

    Both quantities are homogeneous of degree two in the unit of the signal,
    which is what makes the resulting bandwidth scale-equivariant.

    The computation is done in place to avoid a second copy of the (quadratic
    size) distance vector.

    Args:
        signal (array): signal. Shape (n_samples, n_features).

    Returns:
        float: median of the positive pairwise squared distances, or 0.0 if
        all the samples are identical.
    """
    distances = pdist(signal, metric="sqeuclidean")
    if distances.size == 0:
        return 0.0
    if np.count_nonzero(distances == 0) <= distances.size // 2:
        # The usual median is strictly positive: use it.
        lower, upper = (distances.size - 1) // 2, distances.size // 2
        distances.partition((lower, upper))
        return float(distances[lower] + distances[upper]) / 2
    # More than half of the pairwise distances are zero. Discard the zeros
    # (in place, to avoid a second copy of the distance vector) and take the
    # median of the remaining (positive) distances.
    distances[distances == 0] = np.inf
    n_positive = distances.size - np.count_nonzero(np.isinf(distances))
    if n_positive == 0:  # constant signal
        return 0.0
    lower, upper = (n_positive - 1) // 2, n_positive // 2
    distances.partition((lower, upper))
    return float(distances[lower] + distances[upper]) / 2


class CostRbf(BaseCost):
    r"""Kernel cost function (rbf kernel)."""

    model = "rbf"

    # Number of rows of the kernel matrix processed at once. This bounds the
    # temporary memory used while computing the kernel matrix.
    _chunk_size = 512

    def __init__(self, gamma: Optional[float] = None) -> None:
        """Initialize the object.

        Args:
            gamma (float, optional): bandwidth of the rbf kernel. If None
                (default), it is set from the data with the median heuristic
                (and recomputed at each `fit`). If provided, the given value
                is used as is.
        """
        self.min_size = 1
        self.gamma = gamma
        # True when the bandwidth is derived from the data (default) as
        # opposed to being explicitly provided by the user.
        self._gamma_from_data = gamma is None
        self._gram = None
        self._kernel = None
        self._constant = False
        self._normalized_signal = None
        self._normalized_gamma = None

    @property
    def gram(self) -> NDArray[np.number]:
        r"""Generate the gram matrix (lazy loading).

        Only access this function after a `.fit()` (otherwise
        `self.signal` is not defined).

        Note: this materializes the full (n_samples, n_samples) kernel matrix
        in memory. The cost itself never needs it (see `_build_kernel`); it is
        only provided for convenience.
        """
        if self._gram is None:
            n_samples = self.signal.shape[0]
            gamma = float(self._normalized_gamma)
            signal = self._normalized_signal
            gram = np.empty((n_samples, n_samples), dtype=np.float64)
            for start in range(0, n_samples, self._chunk_size):
                end = min(start + self._chunk_size, n_samples)
                K = cdist(signal[start:end], signal, metric="sqeuclidean")
                K *= gamma
                np.clip(K, _CLIP_MIN, _CLIP_MAX, K)  # avoid under/overflow
                np.exp(-K, out=K)
                # The distance of a sample to itself is zero *before* the
                # clipping, hence a unit diagonal.
                np.fill_diagonal(K[:, start:end], 1.0)
                gram[start:end] = K
            self._gram = gram
        return self._gram

    def fit(self, signal: NDArray[np.number]) -> Self:
        """Sets parameters of the instance.

        Args:
            signal (array): signal. Shape (n_samples,) or (n_samples, n_features)

        Returns:
            self
        """
        if signal.ndim == 1:
            signal = signal.reshape(-1, 1)
        self.signal = np.ascontiguousarray(signal, dtype=np.float64)

        # A constant signal has a degenerate kernel matrix (every pair of
        # distinct samples reaches the same clipped value). The cost is then
        # available in closed form, which keeps the discrepancy curve exactly
        # constant (no spurious peak caused by rounding errors).
        self._constant = bool(
            self.signal.size > 0 and np.all(self.signal == self.signal[0])
        )

        if self._gamma_from_data:
            # Default bandwidth. The signal is normalized so that the
            # bandwidth computation is numerically safe and exactly
            # scale-equivariant (the cost only depends on gamma times the
            # squared distance, which is invariant under a change of unit).
            scale = float(np.max(np.abs(self.signal))) if self.signal.size else 0.0
            if scale > 0:
                normalized = self.signal / scale
                median = _median_pairwise_sqdist(normalized)
                normalized_gamma = 1.0 / median if median != 0 else 1.0
                # Public bandwidth, expressed on the original signal (same
                # kernel as the normalized one). It may overflow/underflow for
                # extreme scaling; the normalized values are then used
                # internally.
                with np.errstate(over="ignore", under="ignore", divide="ignore"):
                    ratio = np.divide(
                        normalized_gamma,
                        np.multiply(scale, scale, dtype=np.float64),
                    )
                self.gamma = (
                    float(ratio)
                    if np.isfinite(ratio) and ratio != 0.0
                    else float(normalized_gamma)
                )
                self._normalized_signal = normalized
                self._normalized_gamma = normalized_gamma
            else:
                self.gamma = 1.0
                self._normalized_signal = self.signal
                self._normalized_gamma = 1.0
        else:
            # User-defined bandwidth: use the signal as is.
            self._normalized_signal = self.signal
            self._normalized_gamma = float(self.gamma)

        self._gram = None
        self._kernel = None
        return self

    @property
    def kernel(self) -> NDArray[np.float32]:
        """Cumulative kernel sums (lazy loading).

        Only built when the cost of a segment is actually requested, so that
        estimators that do not call `error` (e.g. `KernelCPD`, which has its own
        C implementation) do not pay for the quadratic allocation.
        """
        if self._kernel is None:
            self._kernel = self._build_kernel()
        return self._kernel

    def _build_kernel(self) -> NDArray[np.float32]:
        r"""Column-wise cumulative sums of the rbf kernel matrix.

        Each block of rows is processed in single precision, cumulatively
        summed along the columns and shifted by the previous block's last row,
        so that the whole matrix never needs to be materialized.

        Returns:
            array of shape (n_samples, n_samples): entry (i, j) is
            $\sum_{k \leq i} k(x_k, x_j)$ where $k$ is the rbf kernel.
        """
        signal = self._normalized_signal
        n_samples = signal.shape[0]
        gamma = float(self._normalized_gamma)
        kernel = np.empty((n_samples, n_samples), dtype=np.float32)
        rows = np.arange(self._chunk_size)
        offset = None
        for start in range(0, n_samples, self._chunk_size):
            end = min(start + self._chunk_size, n_samples)
            # Squared distances are computed in double precision (stable for
            # close samples), then scaled and exponentiated in single
            # precision for speed and memory.
            K = cdist(signal[start:end], signal, metric="sqeuclidean")
            K *= gamma
            np.clip(K, _CLIP_MIN, _CLIP_MAX, K)  # avoid under/overflow
            K = K.astype(np.float32)
            np.exp(-K, out=K)
            # The distance of a sample to itself is zero *before* the clipping,
            # hence a unit diagonal.
            K[rows[: end - start], np.arange(start, end)] = 1.0
            np.cumsum(K, axis=0, out=K)
            if offset is not None:
                K += offset
            kernel[start:end] = K
            offset = K[-1].copy()
        return kernel

    def error(self, start: int, end: int) -> float:
        """Return the approximation cost on the segment [start:end].

        Args:
            start (int): start of the segment
            end (int): end of the segment

        Returns:
            segment cost

        Raises:
            NotEnoughPoints: when the segment is too short (less than `min_size` samples).
        """
        if end - start < self.min_size:
            raise NotEnoughPoints
        n_points = end - start
        if self._constant:  # closed form, avoids rounding-error artifacts
            # Sum of the kernel block: n_points on the diagonal plus
            # _IDENTICAL_KERNEL outside of it (the clipping is active for
            # identical samples, whatever the bandwidth).
            kernel_sum = n_points + _IDENTICAL_KERNEL * n_points * (n_points - 1)
            return n_points - kernel_sum / n_points
        kernel = self._kernel
        if kernel is None:  # lazy building
            kernel = self.kernel
        # The sum over the diagonal block [start:end, start:end] of the kernel
        # matrix is the difference between two cumulative sums. Both the
        # difference and the accumulation are done in single precision, which
        # is accurate enough for the relative comparison performed by the
        # search algorithms (the cumulative sums themselves are float32).
        last_row = kernel[end - 1]
        if start == 0:
            kernel_sum = float(last_row[0:end].sum())
        else:
            kernel_sum = float(
                np.subtract(last_row[start:end], kernel[start - 1, start:end]).sum()
            )
        return n_points - kernel_sum / n_points
