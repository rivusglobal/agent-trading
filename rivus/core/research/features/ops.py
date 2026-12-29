"""2D numpy operator library for formula-based feature engineering.

Time-series ops take ``(n_instruments, n_timesteps)``: last value per instrument, or the full series
with ``rolling=True``. Cross-sectional ops take 1D ``(n_instruments,)``.
"""

from __future__ import annotations

import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Iterator, NamedTuple, Optional

import numpy as np

# Caps how many window positions a strided-window operator reduces in one
# numpy call. sliding_window_view itself is free (a stride trick, no copy),
# but every reduction over it (nanmean/nansum/etc.) materializes a real
# (n_inst, block, window) temp per block. On the compute_ic alpha-eval shape
# (multi-year hourly bars, wide crypto universe) an unblocked reduction's temp
# blew past the 4 GiB cgroup RSS cap that bounds this pod (see
# rivus/application/research/alpha/alpha_eval.py's _RLIMIT_ADDRESS_SPACE_BYTES docstring:
# the cgroup cap, not RLIMIT_AS, is the binding memory limit) — trading the
# CPU-time-rlimit kill this vectorization fixes for a cgroup-OOM kill instead.
#
# A per-block temp is (n_inst, block, window) -- fixing ``block`` alone still
# scales linearly in ``window``, and a formula may look back thousands of bars
# (``MAX_DECLARED_LOOKBACK_BARS``). A formula with a several-thousand-bar
# window on a wide universe would reproduce the same
# cgroup-OOM this fix exists to close, just past the window this constant's
# benchmark used. ``_window_block_size`` below sizes the block dynamically
# against a fixed byte budget instead, so the temp stays bounded for ANY
# window: at large windows the block shrinks (more, smaller block iterations
# -- CPU time degrades gracefully back toward, but never past, a rlimit kill,
# never an OOM); at small windows it is capped so tiny windows don't turn into
# thousands of block iterations of pure dispatch overhead.
_WINDOW_BLOCK_BYTES_BUDGET: int = 64 * 1024 * 1024  # 64 MiB per temp array
_WINDOW_BLOCK_SIZE_CAP: int = 2048

# numpy's nan-reductions emit a Python RuntimeWarning (not an FP flag, so ``np.errstate`` does not
# cover it) on a window with no valid observation. An all-NaN window is a normal state here (a new
# listing, a halted feed) and every op already maps it to NaN, so the warning is pure noise -- and a
# crash under ``-W error``. Only these three messages are silenced, never RuntimeWarning wholesale.
_EMPTY_WINDOW_WARNING_RE: str = (
    "Mean of empty slice|All-NaN slice encountered|Degrees of freedom <= 0 for slice"
)
_FLOAT64_TINY: float = float(np.finfo(np.float64).tiny)
# std outside this range comes from squares that under/overflow (~1e-308 / ~1e308): recompute scaled
_STD_SAFE_LO: float = 1e-150
_STD_SAFE_HI: float = 1e150
# A window with std exactly 0 is either constant (0 is right at every scale) or has deviations below
# ~1e-161 from its mean, which needs values of magnitude below ~1e-145 (any two doubles of magnitude
# M differ by at least ~1e-16 * M). Only windows whose largest value is below this need the rescale.
_STD_FLAT_MAGNITUDE: float = 1e-100


@contextmanager
def _quiet_empty_windows() -> Iterator[None]:
    """Silence numpy's empty-window RuntimeWarnings (see ``_EMPTY_WINDOW_WARNING_RE``)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=_EMPTY_WINDOW_WARNING_RE, category=RuntimeWarning)
        yield


def _window_block_size(n_inst: int, window: int) -> int:
    """Window-axis block size bounding one temp to ~64 MiB; raises if even one window
    position exceeds the budget, rather than an eventual OOM kill.
    """
    bytes_per_window = max(n_inst, 1) * max(window, 1) * 8  # float64
    if bytes_per_window > _WINDOW_BLOCK_BYTES_BUDGET:
        raise ValueError(
            f"window={window} at n_inst={n_inst} instruments needs "
            f"{bytes_per_window / 1e6:.0f} MB for a single window position, "
            f"exceeding the {_WINDOW_BLOCK_BYTES_BUDGET / 1e6:.0f} MB per-temp "
            "budget this operator bounds memory to -- reduce the "
            "window or the instrument universe for this formula"
        )
    dynamic = max(1, _WINDOW_BLOCK_BYTES_BUDGET // bytes_per_window)
    return min(dynamic, _WINDOW_BLOCK_SIZE_CAP)


def _exact_block_size(n_inst: int, window: int) -> int:
    """Smaller, because an exact kernel keeps several arrays of one block at the same time."""
    return max(1, _window_block_size(n_inst, window) // _EXACT_CHUNK_DIVISOR)


def _last_window(x: np.ndarray, window: int, rolling: bool) -> np.ndarray:
    """Columns that can influence the final output column when ``rolling=False``.

    Bit-identical to the full rolling pass except in two accepted cases: ``tsquantile`` on float32
    input (it computes in float64, so the two paths differ by ~1e-8) and ``decay_linear`` on
    non-contiguous / Fortran-ordered input (BLAS summation order differs, up to 2e-16).
    """
    if rolling or window < 1 or x.shape[1] <= window:
        return x
    return x[:, -window:]


def _rolling_apply(x: np.ndarray, window: int, func, rolling: bool) -> np.ndarray:
    """Generic rolling window helper for 2D arrays."""
    x = _inf_as_missing(_last_window(x, window, rolling))
    n_inst, n_time = x.shape
    out = np.full((n_inst, n_time), np.nan, dtype=np.float64)
    if n_time >= window:
        windows = np.lib.stride_tricks.sliding_window_view(x, window, axis=1)
        n_windows = windows.shape[1]
        block = _window_block_size(n_inst, window)
        with _quiet_empty_windows():
            for s in range(0, n_windows, block):
                e = min(s + block, n_windows)
                chunk = windows[:, s:e]
                if func is np.nanmean and not np.isnan(x[:, s : e + window - 1]).any():
                    out[:, window - 1 + s : window - 1 + e] = chunk.mean(axis=-1)
                else:
                    out[:, window - 1 + s : window - 1 + e] = func(chunk, axis=-1)
    if rolling:
        return out
    return out[:, -1]


def tsmean(x: np.ndarray, window: int, rolling: bool = False) -> np.ndarray:
    """Rolling mean over the time axis."""
    return _rolling_apply(x, window, np.nanmean, rolling)


def _rescale_unsafe_std(arr: np.ndarray, std: np.ndarray, axis: int) -> np.ndarray:
    """Recompute out-of-range std windows on max-abs-scaled data; others stay bit-identical."""
    with np.errstate(invalid="ignore"):
        unsafe = (std < _STD_SAFE_LO) | (std > _STD_SAFE_HI)
    zero = std == 0  # a zero std needs >= 2 finite values, so no window below is all-NaN
    if zero.any():
        flat = np.moveaxis(arr, axis, -1)[zero]  # (k, window)
        unsafe[zero] = np.abs(np.nanmax(flat, axis=-1)) < _STD_FLAT_MAGNITUDE
    if unsafe.any():
        sub = np.moveaxis(arr, axis, -1)[unsafe]  # (k, window)
        peak = np.nanmax(np.abs(sub), axis=-1)
        scale = np.where(peak > 0, peak, 1.0)
        std[unsafe] = np.nanstd(sub / scale[:, None], axis=-1, ddof=1) * scale
    return std


def _nanstd_ddof1(arr: np.ndarray, axis: int = -1) -> np.ndarray:
    """``np.nanstd(ddof=1)`` for any magnitude: windows whose std falls outside the safe
    range are recomputed on max-abs-scaled data; others keep plain ``nanstd`` bit for bit.
    """
    return _rescale_unsafe_std(arr, np.nanstd(arr, axis=axis, ddof=1), axis)


def _std_ddof1_no_nan(arr: np.ndarray, axis: int = -1) -> np.ndarray:
    """Bit-identical to ``_nanstd_ddof1`` for NaN-free inputs."""
    return _rescale_unsafe_std(arr, np.std(arr, axis=axis, ddof=1), axis)


#
# Reducing every window afresh costs O(window) per output. The moment operators instead take
# windowed sums of the powers of the deviations from a per-block centre, as differences of running
# sums, which costs O(1) per output. Differencing running sums cancels, so each window carries a
# conditioning number ``cond = (sum of d^k over everything summed so far) / (window moment)``: the
# relative error of its moment is about ``window_count * eps * cond``. A window whose ``cond`` is
# not below ``_FAST_COND_MAX``, whose variance is outside ``[_FAST_VAR_LO, _FAST_VAR_HI]`` (the
# fourth powers would under/overflow), or whose sums are not finite (NaN fails every comparison)
# is recomputed by the exact per-window kernel, so those windows are bit-identical to it and the
# rest agree to ~1e-12 relative. The running sums restart in every block of ``window`` windows (at
# least ``_FAST_BLOCK_MIN_WINDOWS``), centred on that block's mean, which keeps ``cond`` low for
# ordinary price-like series (99.7% of windows pass at 1% NaN; blocks of ``2 * window`` let a trend
# push it to 97%, and the 3% recomputed exactly then dominate the cost at large windows).
# Fewer than ``_FAST_MIN_WINDOWS`` windows (``rolling=False``, or a short panel) and windows shorter
# than ``_FAST_MIN_WINDOW_LEN`` cost more through running sums than directly, so they take the exact
# kernel and stay bit-identical to it.
_FAST_COND_MAX: float = 1e3
_FAST_VAR_LO: float = 1e-60
_FAST_VAR_HI: float = 1e60
_FAST_BLOCK_MIN_WINDOWS: int = 8
_FAST_MIN_WINDOWS: int = 8
# Below these window lengths the per-block overhead of the running sums outweighs the O(window)
# saving (measured on 100 x 20000: ~0.5x at window 3-5 and parity near 10; the slope, whose exact
# kernel is cheap, only breaks even near 20 and wins from ~32).
_FAST_MIN_WINDOW_LEN: int = 10
_FAST_MIN_WINDOW_LEN_LIGHT: int = 32
# A moment that is exactly 0 (integer or symmetric windows: a zero covariance, a zero skew) comes
# out of running sums as rounding noise; a window whose cross moment is below this fraction of its
# scale is recomputed exactly, so such zeros stay exact. Random data lands there with probability
# ~1e-9.
_FAST_ZERO_FLOOR: float = 1e-9
# A block in which more than this fraction of the scoreable windows was recomputed exactly (a flat
# or ill-conditioned panel) costs the running sums plus the exact kernel, up to ~3.7x the exact
# kernel alone; ``_run_blocks`` then probes the running sums less and less often until a block
# passes.
_FAST_REJECT_FRACTION: float = 0.5
# Same-shaped temporaries alive at once in the running-sum kernels; sizes a block's arrays so they
# total ~one per-temp memory budget.
_FAST_TEMPS: int = 16
# The exact kernels hold ~4 copies-worth of temporaries over the windows they are given.
_EXACT_CHUNK_DIVISOR: int = 4


class _CentralSums(NamedTuple):
    """Per-window moments about each window's own mean, for one block of windows."""

    n: np.ndarray  # valid count
    m2: np.ndarray  # sum (d - mu)^2
    m3: np.ndarray  # sum (d - mu)^3 (zeros when not requested)
    m4: np.ndarray  # sum (d - mu)^4 (zeros when not requested)
    ok: np.ndarray  # True where the cumulative-sum value is trustworthy


def _fast_block_windows(n_inst: int, window: int) -> int:
    """Windows per running-sum block, or 0 if the kernels' ~``_FAST_TEMPS`` arrays of one block
    would not fit the per-temp memory budget in total (the caller then uses the exact kernel).
    """
    _window_block_size(n_inst, window)
    columns_in_budget = _WINDOW_BLOCK_BYTES_BUDGET // (max(n_inst, 1) * 8 * _FAST_TEMPS)
    if columns_in_budget <= window:
        return 0
    return max(1, min(max(_FAST_BLOCK_MIN_WINDOWS, window), columns_in_budget - window))


def _window_sums(running: np.ndarray, window: int) -> np.ndarray:
    """Sums over every ``window`` consecutive columns, from the running sums along axis 1."""
    out = running[:, window - 1 :].copy()
    out[:, 1:] -= running[:, :-window]
    return out


def _block_centre(xb: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Per-instrument mean of the valid values of a column block (0 if there are none)."""
    count = valid.sum(axis=1)
    total = np.where(valid, xb, 0.0).sum(axis=1)
    return np.where(count > 0, total / np.maximum(count, 1), 0.0)


def _block_deviations(xb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(valid, centre, d)``: ``d = x - centre`` with 0 where missing, centre = block mean."""
    valid = ~np.isnan(xb)
    centre = _block_centre(xb, valid)
    return valid, centre, np.where(valid, xb - centre[:, None], 0.0)


def _central_sums(xb: np.ndarray, window: int, order: int) -> _CentralSums:
    """Windowed central moments of one column block via running sums (see section comment).

    ``xb`` is ``(n_inst, n_windows + window - 1)``; ``order`` is 2 (m2 only) or 4 (m2, m3, m4).
    """
    valid, _, d = _block_deviations(xb)
    d2 = d * d
    n = _window_sums(np.cumsum(valid, axis=1), window).astype(np.float64)
    c2 = np.cumsum(d2, axis=1)
    s1 = _window_sums(np.cumsum(d, axis=1), window)
    s2 = _window_sums(c2, window)
    with np.errstate(all="ignore"):
        mu = s1 / n
        m2 = s2 - s1 * mu
        cond = c2[:, window - 1 :] / m2
        if order >= 4:
            c4 = np.cumsum(d2 * d2, axis=1)
            s3 = _window_sums(np.cumsum(d2 * d, axis=1), window)
            s4 = _window_sums(c4, window)
            m3 = s3 - 3.0 * mu * s2 + 2.0 * mu * mu * s1
            m4 = s4 - 4.0 * mu * s3 + 6.0 * mu * mu * s2 - 3.0 * mu**3 * s1
            cond = np.maximum(cond, c4[:, window - 1 :] * n / (m2 * m2))
            nonzero = np.abs(m3) >= _FAST_ZERO_FLOOR * m2**1.5
        else:
            m3 = m4 = np.zeros_like(m2)
            nonzero = True
        variance = m2 / n
        ok = (
            (cond < _FAST_COND_MAX)
            & (variance >= _FAST_VAR_LO)
            & (variance <= _FAST_VAR_HI)
            & nonzero
        )
    return _CentralSums(n=n, m2=m2, m3=m3, m4=m4, ok=ok)


# ``views`` is (n_inst, n_windows, window); the result is in ``mask``'s row-major order.
def _exact_windows(
    mask: np.ndarray, exact: Callable[..., np.ndarray], *views: np.ndarray
) -> np.ndarray:
    """``exact`` on the windows selected by ``mask`` (n_inst, n_windows), in budget-sized chunks."""
    rows, cols = np.nonzero(mask)
    per_chunk = max(
        1, _WINDOW_BLOCK_BYTES_BUDGET // (views[0].shape[-1] * 8 * _EXACT_CHUNK_DIVISOR)
    )
    out = np.empty(rows.size, dtype=np.float64)
    for a in range(0, rows.size, per_chunk):
        sel = (rows[a : a + per_chunk], cols[a : a + per_chunk])
        out[a : a + per_chunk] = exact(*(v[sel] for v in views))
    return out


@dataclass(frozen=True)
class _BlockSchedule:
    """How many windows there are and how they are split into fast and exact blocks."""

    n_windows: int
    fast_step: int
    exact_step: int
    exact_only: bool


def _run_blocks(
    schedule: _BlockSchedule,
    fast_block: Callable[[int, int], bool],
    exact_block: Callable[[int, int], None],
) -> None:
    """Run windows ``[0, n_windows)`` block by block, on the running sums unless they keep failing.

    Rejected windows are the exact kernel, bit-identical to it. A block that is back on the running
    sums after a rejected one is within ~1e-12 of exact, NOT bit-identical to it (what it would have
    been had the call stayed exact).
    """
    if schedule.fast_step < 1 and not schedule.exact_only:
        raise ValueError(f"running-sum block size must be positive, got {schedule.fast_step}")
    exact_until = schedule.n_windows if schedule.exact_only else 0
    backoff = 0
    s = 0
    while s < schedule.n_windows:
        if s < exact_until:
            e = min(s + schedule.exact_step, exact_until, schedule.n_windows)
            exact_block(s, e)
        else:
            e = min(s + schedule.fast_step, schedule.n_windows)
            if fast_block(s, e):
                exact_until = e + backoff
                backoff = max(2 * backoff, schedule.fast_step)
            else:
                backoff = 0
        s = e


@dataclass(frozen=True)
class _CentralOperator:
    """A cumulative-sum moment operator: its moment order, minimum observations and kernels."""

    order: int
    min_obs: int
    fast: Callable[[_CentralSums], np.ndarray]
    exact: Callable[[np.ndarray], np.ndarray]


def _rolling_central_apply(
    x: np.ndarray,
    window: int,
    rolling: bool,
    operator: _CentralOperator,
    *,
    exact_only: bool = False,
) -> np.ndarray:
    """Drive a cumulative-sum moment operator, sending untrustworthy windows to ``exact``."""
    x = _inf_as_missing(_last_window(x, window, rolling))
    n_inst, n_time = x.shape
    out = np.full((n_inst, n_time), np.nan, dtype=np.float64)
    if n_time >= window:
        windows = np.lib.stride_tricks.sliding_window_view(x, window, axis=1)
        n_windows = windows.shape[1]
        step = _fast_block_windows(n_inst, window)

        def exact_block(s: int, e: int) -> None:
            with _quiet_empty_windows():
                chunk = windows[:, s:e]
                if operator.exact is _nanstd_ddof1 and not np.isnan(x[:, s : e + window - 1]).any():
                    out[:, window - 1 + s : window - 1 + e] = _std_ddof1_no_nan(chunk)
                else:
                    out[:, window - 1 + s : window - 1 + e] = operator.exact(chunk)

        def fast_block(s: int, e: int) -> bool:
            sums = _central_sums(x[:, s : e + window - 1], window, operator.order)
            enough = sums.n >= operator.min_obs
            with np.errstate(all="ignore"):
                res = np.where(enough, operator.fast(sums), np.nan)
            redo = enough & ~sums.ok
            if redo.any():
                with _quiet_empty_windows():
                    res[redo] = _exact_windows(redo, operator.exact, windows[:, s:e])
            out[:, window - 1 + s : window - 1 + e] = res
            return bool(redo.sum() > _FAST_REJECT_FRACTION * enough.sum())

        _run_blocks(
            _BlockSchedule(
                n_windows,
                step,
                _exact_block_size(n_inst, window),
                exact_only
                or n_windows < _FAST_MIN_WINDOWS
                or window < _FAST_MIN_WINDOW_LEN
                or step == 0,
            ),
            fast_block,
            exact_block,
        )
    if rolling:
        return out
    return out[:, -1]


def tsstd(x: np.ndarray, window: int, rolling: bool = False) -> np.ndarray:
    """Rolling std (ddof=1) over the time axis."""
    return _rolling_central_apply(
        x,
        window,
        rolling,
        _CentralOperator(
            order=2,
            min_obs=2,
            fast=lambda sums: np.sqrt(sums.m2 / (sums.n - 1.0)),
            exact=_nanstd_ddof1,
        ),
    )


def _inf_as_missing(x: np.ndarray) -> np.ndarray:
    """``±inf`` -> NaN, so every op below treats it as a MISSING observation."""
    return np.where(np.isfinite(x), x, np.nan)


def tszscore(x: np.ndarray, window: int, rolling: bool = False) -> np.ndarray:
    """Rolling z-score: (x - mean) / std. ``±inf`` is missing."""
    x = _inf_as_missing(_last_window(x, window, rolling))
    mean = tsmean(x, window, rolling=True)
    std = tsstd(x, window, rolling=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where((std == 0) | np.isnan(std), 0.0, (x - mean) / std)
    z = np.where(np.isnan(mean) | np.isnan(x), np.nan, z)
    if rolling:
        return z
    return z[:, -1]


def tsmin(x: np.ndarray, window: int, rolling: bool = False) -> np.ndarray:
    """Rolling min over the time axis."""
    return _rolling_apply(x, window, np.nanmin, rolling)


def tsmax(x: np.ndarray, window: int, rolling: bool = False) -> np.ndarray:
    """Rolling max over the time axis."""
    return _rolling_apply(x, window, np.nanmax, rolling)


def tssum(x: np.ndarray, window: int, rolling: bool = False) -> np.ndarray:
    """Rolling sum over the time axis. An all-NaN window is NaN (not 0.0)."""

    def _nansum_min1(arr, axis):
        return np.where(np.isnan(arr).all(axis=axis), np.nan, np.nansum(arr, axis=axis))

    return _rolling_apply(x, window, _nansum_min1, rolling)


def tsprod(x: np.ndarray, window: int, rolling: bool = False) -> np.ndarray:
    """Rolling product over the time axis. An all-NaN window is NaN (not 1.0)."""
    if window < 1:
        raise ValueError(f"tsprod window must be >= 1, got {window}")

    def _nanprod_min1(arr: np.ndarray, axis: int) -> np.ndarray:
        return np.where(np.isnan(arr).all(axis=axis), np.nan, np.nanprod(arr, axis=axis))

    return _rolling_apply(x, window, _nanprod_min1, rolling)


def _skew_windows(chunks: np.ndarray) -> np.ndarray:
    """Exact Fisher-Pearson skewness of every window in ``chunks`` (reduces the last axis)."""
    with _quiet_empty_windows():
        m = np.nanmean(chunks, axis=-1, keepdims=True)
        std = _nanstd_ddof1(chunks)[..., None]
    n_valid = np.sum(~np.isnan(chunks), axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(std == 0, 0.0, (chunks - m) / std)
    raw_sum = np.nansum(z**3, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        adj = n_valid / ((n_valid - 1) * (n_valid - 2))
    adj = np.where(n_valid < 3, np.nan, adj)
    return adj * raw_sum


def _skew_from_sums(sums: _CentralSums) -> np.ndarray:
    n = sums.n
    std = np.sqrt(sums.m2 / (n - 1.0))
    return (n / ((n - 1.0) * (n - 2.0))) * (sums.m3 / std**3)


def tsskew(x: np.ndarray, window: int, rolling: bool = False) -> np.ndarray:
    """Rolling skewness (Fisher-Pearson, no scipy).

    Uses per-instrument non-NaN count rather than the window size, so
    instruments with missing data get the correct adjustment factor.
    Returns NaN for instruments where the non-NaN count is < 3.
    """
    return _rolling_central_apply(
        x,
        window,
        rolling,
        _CentralOperator(order=4, min_obs=3, fast=_skew_from_sums, exact=_skew_windows),
    )


def delay(x: np.ndarray, n: int, rolling: bool = False) -> np.ndarray:
    """Lag by n bars along the time axis."""
    n_inst, n_time = x.shape
    if rolling:
        out = np.full((n_inst, n_time), np.nan, dtype=np.float64)
        if n < n_time:
            out[:, n:] = x[:, : n_time - n]
        return out
    # rolling=False: return x[:, -1-n] i.e. value n bars ago
    idx = n_time - 1 - n
    if idx < 0:
        return np.full(n_inst, np.nan, dtype=np.float64)
    return x[:, idx]


def ema_halflife(x: np.ndarray, halflife: int, rolling: bool = False) -> np.ndarray:
    """EMA by halflife for 2D arrays. alpha = 1 - exp(-ln(2)/halflife)."""
    x = _inf_as_missing(x)
    n_inst, n_time = x.shape
    alpha = 1.0 - np.exp(-np.log(2.0) / halflife)
    valid = ~np.isnan(x)
    seen = np.maximum.accumulate(valid, axis=1)  # a valid bar at or before t
    seen_before = np.zeros_like(seen)
    seen_before[:, 1:] = seen[:, :-1]
    # out_t = decay_t * out_{t-1} + drive_t, with (decay, drive) = (1 - alpha, alpha * x_t) on a
    # valid bar after the seed, (0, x_t) on the seed, (1, 0) on a missing bar. The recursion is the
    # only serial part, so it runs over contiguous (n_inst,) rows with two in-place ufunc calls.
    decay = np.ascontiguousarray(np.where(valid, np.where(seen_before, 1.0 - alpha, 0.0), 1.0).T)
    drive = np.ascontiguousarray(np.where(valid, np.where(seen_before, alpha, 1.0) * x, 0.0).T)
    state = np.empty((n_time, n_inst), dtype=np.float64)
    state[0] = drive[0]
    for t in range(1, n_time):
        np.multiply(decay[t], state[t - 1], out=state[t])
        state[t] += drive[t]
    out = np.ascontiguousarray(np.where(seen.T, state, np.nan).T)
    if rolling:
        return out
    return out[:, -1]


_MIN_PAIR_WINDOW: int = 2
_MIN_SLOPE_WINDOW: int = 2


class _JointMoments(NamedTuple):
    """Paired second moments computed over a single joint valid mask.

    Every field is derived from the SAME per-instrument joint mask
    ``~isnan(x) & ~isnan(y)`` so covariance and both variances share an
    identical point set — the invariant Pearson correlation and OLS require.
    """

    n_valid: np.ndarray  # (n_inst,) joint non-NaN count
    mx: np.ndarray  # (n_inst,) mean of x over the joint mask
    my: np.ndarray  # (n_inst,) mean of y over the joint mask
    cov_xy: np.ndarray  # (n_inst,) covariance (ddof)
    var_x: np.ndarray  # (n_inst,) variance of x (ddof)
    var_y: np.ndarray  # (n_inst,) variance of y (ddof)


def _joint_moments(xc: np.ndarray, yc: np.ndarray, ddof: int) -> _JointMoments:
    """Compute paired second moments over the joint valid mask of two slices."""
    valid = ~np.isnan(xc) & ~np.isnan(yc)
    n_valid = valid.sum(axis=-1).astype(np.float64)
    xv = np.where(valid, xc, np.nan)
    yv = np.where(valid, yc, np.nan)
    mx = np.nanmean(xv, axis=-1)
    my = np.nanmean(yv, axis=-1)
    dx = xv - np.expand_dims(mx, -1)
    dy = yv - np.expand_dims(my, -1)
    with np.errstate(invalid="ignore"):
        denom = n_valid - ddof
        ok = denom > 0
        cov_xy = np.where(ok, np.nansum(dx * dy, axis=-1) / denom, np.nan)
        var_x = np.where(ok, np.nansum(dx * dx, axis=-1) / denom, np.nan)
        var_y = np.where(ok, np.nansum(dy * dy, axis=-1) / denom, np.nan)
    insufficient = n_valid <= ddof
    cov_xy = np.where(insufficient, np.nan, cov_xy)
    var_x = np.where(insufficient, np.nan, var_x)
    var_y = np.where(insufficient, np.nan, var_y)
    return _JointMoments(n_valid=n_valid, mx=mx, my=my, cov_xy=cov_xy, var_x=var_x, var_y=var_y)


class _PairSums(NamedTuple):
    """Per-window joint moments about each window's own means, for one block of windows."""

    n: np.ndarray  # joint valid count
    mxx: np.ndarray  # sum (dx - mean_x)^2
    myy: np.ndarray
    mxy: np.ndarray  # sum (dx - mean_x)(dy - mean_y)
    mean_x: np.ndarray  # window mean of dx (relative to the block centre)
    mean_y: np.ndarray
    dx_last: np.ndarray  # dx / dy at the window's last column (relative to the block centre)
    dy_last: np.ndarray
    last_valid: np.ndarray  # the window's last column is a joint observation
    ok: np.ndarray


def _pair_central_sums(xb: np.ndarray, yb: np.ndarray, window: int) -> _PairSums:
    """Windowed joint central moments of one column block via running sums (see section comment)."""
    joint = ~np.isnan(xb) & ~np.isnan(yb)
    _, _, dx = _block_deviations(np.where(joint, xb, np.nan))
    _, _, dy = _block_deviations(np.where(joint, yb, np.nan))
    n = _window_sums(np.cumsum(joint, axis=1), window).astype(np.float64)
    cxx = np.cumsum(dx * dx, axis=1)
    cyy = np.cumsum(dy * dy, axis=1)
    sx = _window_sums(np.cumsum(dx, axis=1), window)
    sy = _window_sums(np.cumsum(dy, axis=1), window)
    sxx = _window_sums(cxx, window)
    syy = _window_sums(cyy, window)
    sxy = _window_sums(np.cumsum(dx * dy, axis=1), window)
    with np.errstate(all="ignore"):
        mean_x = sx / n
        mean_y = sy / n
        mxx = sxx - sx * mean_x
        myy = syy - sy * mean_y
        mxy = sxy - sx * mean_y
        cond = np.maximum(cxx[:, window - 1 :] / mxx, cyy[:, window - 1 :] / myy)
        var_x = mxx / n
        var_y = myy / n
        ok = (
            (cond < _FAST_COND_MAX)
            & (var_x >= _FAST_VAR_LO)
            & (var_x <= _FAST_VAR_HI)
            & (var_y >= _FAST_VAR_LO)
            & (var_y <= _FAST_VAR_HI)
            & (np.abs(mxy) >= _FAST_ZERO_FLOOR * np.sqrt(mxx * myy))
        )
    return _PairSums(
        n=n,
        mxx=mxx,
        myy=myy,
        mxy=mxy,
        mean_x=mean_x,
        mean_y=mean_y,
        dx_last=dx[:, window - 1 :],
        dy_last=dy[:, window - 1 :],
        last_valid=joint[:, window - 1 :],
        ok=ok,
    )


@dataclass(frozen=True)
class _PairOperator:
    """A paired cumulative-sum operator: its fast kernel and its per-window reference kernel."""

    fast: Callable[[_PairSums], np.ndarray]
    exact: Callable[[np.ndarray, np.ndarray], np.ndarray]


def _pair_central_apply(
    x: np.ndarray,
    y: np.ndarray,
    window: int,
    rolling: bool,
    operator: _PairOperator,
) -> np.ndarray:
    """Pair counterpart of ``_rolling_central_apply``; fewer than two joint points -> NaN."""
    if x.shape != y.shape:
        raise ValueError(
            f"Paired operator inputs must share shape; got {x.shape!r} and {y.shape!r}"
        )
    x = _inf_as_missing(_last_window(x, window, rolling))
    y = _inf_as_missing(_last_window(y, window, rolling))
    n_inst, n_time = x.shape
    out = np.full((n_inst, n_time), np.nan, dtype=np.float64)
    if n_time >= window:
        wx = np.lib.stride_tricks.sliding_window_view(x, window, axis=1)
        wy = np.lib.stride_tricks.sliding_window_view(y, window, axis=1)
        n_windows = wx.shape[1]
        step = _fast_block_windows(n_inst, window)

        def exact_block(s: int, e: int) -> None:
            with _quiet_empty_windows():
                out[:, window - 1 + s : window - 1 + e] = operator.exact(wx[:, s:e], wy[:, s:e])

        def fast_block(s: int, e: int) -> bool:
            sums = _pair_central_sums(x[:, s : e + window - 1], y[:, s : e + window - 1], window)
            enough = sums.n >= _MIN_PAIR_WINDOW
            with np.errstate(all="ignore"):
                res = np.where(enough, operator.fast(sums), np.nan)
            redo = enough & ~sums.ok
            if redo.any():
                with _quiet_empty_windows():
                    res[redo] = _exact_windows(redo, operator.exact, wx[:, s:e], wy[:, s:e])
            out[:, window - 1 + s : window - 1 + e] = res
            return bool(redo.sum() > _FAST_REJECT_FRACTION * enough.sum())

        _run_blocks(
            _BlockSchedule(
                n_windows,
                step,
                _exact_block_size(n_inst, window),
                n_windows < _FAST_MIN_WINDOWS or window < _FAST_MIN_WINDOW_LEN or step == 0,
            ),
            fast_block,
            exact_block,
        )
    if rolling:
        return out
    return out[:, -1]


def tscov(x: np.ndarray, y: np.ndarray, window: int, rolling: bool = False) -> np.ndarray:
    """Pair-rolling covariance (ddof=1) over the time axis."""
    if window < _MIN_PAIR_WINDOW:
        raise ValueError(f"tscov window must be >= {_MIN_PAIR_WINDOW}, got {window}")

    def _exact(xc: np.ndarray, yc: np.ndarray) -> np.ndarray:
        return _joint_moments(xc, yc, ddof=1).cov_xy

    return _pair_central_apply(
        x,
        y,
        window,
        rolling,
        _PairOperator(fast=lambda sums: sums.mxy / (sums.n - 1.0), exact=_exact),
    )


def tscorr(x: np.ndarray, y: np.ndarray, window: int, rolling: bool = False) -> np.ndarray:
    """Pair-rolling Pearson correlation over the time axis."""
    if window < _MIN_PAIR_WINDOW:
        raise ValueError(f"tscorr window must be >= {_MIN_PAIR_WINDOW}, got {window}")

    def _exact(xc: np.ndarray, yc: np.ndarray) -> np.ndarray:
        m = _joint_moments(xc, yc, ddof=1)
        var_prod = m.var_x * m.var_y
        # var_x * var_y over/underflows for |x| outside ~1e-77..1e77 (corr 0.0 / NaN for valid
        # input); the split form is exact there. Normal magnitudes keep the original expression.
        in_range = np.isfinite(var_prod) & (var_prod > _FLOAT64_TINY)
        denom = np.where(in_range, np.sqrt(var_prod), np.sqrt(m.var_x) * np.sqrt(m.var_y))
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.where((denom > 0) & ~np.isnan(denom), m.cov_xy / denom, np.nan)
        return np.clip(corr, -1.0, 1.0)  # rounding can put a perfect correlation at 1 + 2e-16

    def _fast(sums: _PairSums) -> np.ndarray:
        return np.clip(sums.mxy / np.sqrt(sums.mxx * sums.myy), -1.0, 1.0)

    return _pair_central_apply(x, y, window, rolling, _PairOperator(fast=_fast, exact=_exact))


def tsslope(y: np.ndarray, window: int, rolling: bool = False) -> np.ndarray:
    """Rolling OLS slope of ``y`` on the index ``0..window-1`` (``cov/var``); any NaN in a
    window gives NaN.
    """
    if window < _MIN_SLOPE_WINDOW:
        raise ValueError(f"tsslope window must be >= {_MIN_SLOPE_WINDOW}, got {window}")
    y = _inf_as_missing(_last_window(y, window, rolling))
    n_inst, n_time = y.shape
    # the per-temp memory budget, checked BEFORE the O(window) index is allocated
    _window_block_size(n_inst, window)
    t = np.arange(window, dtype=np.float64)
    t_mean = t.mean()
    t_dm = t - t_mean
    var_t = float((t_dm**2).sum())
    out = np.full((n_inst, n_time), np.nan, dtype=np.float64)

    def exact_cov_ty(windows: np.ndarray) -> np.ndarray:
        y_mean = windows.mean(axis=-1, keepdims=True)
        return ((windows - y_mean) * t_dm).sum(axis=-1)

    if n_time >= window:
        windows_full = np.lib.stride_tricks.sliding_window_view(y, window, axis=1)
        n_windows = windows_full.shape[1]
        block = _fast_block_windows(n_inst, window)
        few = n_windows < _FAST_MIN_WINDOWS or window < _FAST_MIN_WINDOW_LEN_LIGHT or block == 0
        if few:
            block = _window_block_size(n_inst, window)
        for s in range(0, n_windows, block):
            e = min(s + block, n_windows)
            if few:
                cov_ty = exact_cov_ty(windows_full[:, s:e])
            else:
                # sum(t_dm) == 0, so the window mean drops out of the numerator; centring on the
                # block mean instead keeps the dot product's rounding at the scale of the window
                # (a NaN anywhere in the window still makes it NaN)
                yb = y[:, s : e + window - 1]
                shifted = yb - _block_centre(yb, ~np.isnan(yb))[:, None]
                cov_ty = np.einsum(
                    "ijk,k->ij",
                    np.lib.stride_tricks.sliding_window_view(shifted, window, axis=1),
                    t_dm,
                )
                # rounding error of the dot product ~ eps * (window / 2) * sum|shifted|; a window
                # whose value is not well above that (a far spike dragged the centre, or the
                # window is nearly flat) is recomputed exactly
                abs_sum = _window_sums(
                    np.cumsum(np.where(np.isnan(shifted), 0.0, np.abs(shifted)), axis=1),
                    window,
                )
                with np.errstate(all="ignore"):
                    trusted = (window / 2.0) * abs_sum < _FAST_COND_MAX * np.abs(cov_ty)
                redo = np.isfinite(cov_ty) & ~trusted
                if redo.any():
                    cov_ty[redo] = _exact_windows(redo, exact_cov_ty, windows_full[:, s:e])
            out[:, window - 1 + s : window - 1 + e] = cov_ty / var_t
    if rolling:
        return out
    return out[:, -1]


def tsresid(y: np.ndarray, x: np.ndarray, window: int, rolling: bool = False) -> np.ndarray:
    """Residual at the last window point of a rolling OLS of ``y`` on ``x``."""
    if window < _MIN_PAIR_WINDOW:
        raise ValueError(f"tsresid window must be >= {_MIN_PAIR_WINDOW}, got {window}")

    def _exact(xc: np.ndarray, yc: np.ndarray) -> np.ndarray:
        m = _joint_moments(xc, yc, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = np.where((m.var_x > 0) & ~np.isnan(m.var_x), m.cov_xy / m.var_x, np.nan)
        intercept = m.my - slope * m.mx
        # Residual of the last window point. If the last point is itself NaN in
        # either series the residual is undefined (NaN), preventing a NaN last
        # value from silently reading as a spurious finite residual.
        # ``...`` (not ``:, -1``) so this works for both the 2D (n_inst, window)
        # shape and the 3D (n_inst, n_windows, window) strided view.
        last_valid = ~np.isnan(xc[..., -1]) & ~np.isnan(yc[..., -1])
        pred_last = intercept + slope * xc[..., -1]
        resid = yc[..., -1] - pred_last
        resid = np.where(m.n_valid < _MIN_PAIR_WINDOW, np.nan, resid)
        resid = np.where(last_valid, resid, np.nan)
        return resid

    def _fast(sums: _PairSums) -> np.ndarray:
        slope = sums.mxy / sums.mxx
        fitted = sums.mean_y + slope * (sums.dx_last - sums.mean_x)
        return np.where(sums.last_valid, sums.dy_last - fitted, np.nan)

    return _pair_central_apply(x, y, window, rolling, _PairOperator(fast=_fast, exact=_exact))


def tsquantile(x: np.ndarray, q: float, window: int, rolling: bool = False) -> np.ndarray:
    """Rolling quantile (NaN-aware) over the time axis.

    ``q`` is in ``[0, 1]``. Windows that are all-NaN produce NaN.
    """
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"tsquantile q must be in [0, 1], got {q}")

    x = np.asarray(x, dtype=np.float64)

    def _quantile(arr, axis):
        # Sort-based equivalent of ``np.nanquantile(arr, q, axis=axis)`` (method "linear"):
        # NaN sorts last, so the first ``n`` entries are the valid values. numpy's own
        # per-slice Python loop (apply_along_axis) is ~800x slower on a strided window view.
        srt = np.sort(arr, axis=axis)
        n = arr.shape[axis] - np.isnan(arr).sum(axis=axis)
        virtual = (n - 1) * q
        prev = np.where(virtual >= n - 1, n - 1, np.floor(virtual).astype(np.intp))
        nxt = np.minimum(prev + 1, n - 1)
        prev, nxt = np.maximum(prev, 0), np.maximum(nxt, 0)
        lo = np.take_along_axis(srt, np.expand_dims(prev, axis), axis).squeeze(axis)
        hi = np.take_along_axis(srt, np.expand_dims(nxt, axis), axis).squeeze(axis)
        gamma = virtual - prev
        # numpy's ``_lerp``: the two-sided form keeps the result monotone at gamma >= 0.5
        diff = hi - lo
        res = np.where(gamma >= 0.5, hi - diff * (1 - gamma), lo + diff * gamma)
        return np.where(n == 0, np.nan, res)

    with np.errstate(invalid="ignore"):
        return _rolling_apply(x, window, _quantile, rolling)


def _kurt_windows(chunks: np.ndarray) -> np.ndarray:
    """Exact sample-adjusted excess kurtosis of every window in ``chunks`` (last axis)."""
    with _quiet_empty_windows():
        m = np.nanmean(chunks, axis=-1, keepdims=True)
    n_valid = np.sum(~np.isnan(chunks), axis=-1).astype(np.float64)
    dev = chunks - m
    with np.errstate(divide="ignore", invalid="ignore"):
        m2 = np.nansum(dev**2, axis=-1) / n_valid
        m4 = np.nansum(dev**4, axis=-1) / n_valid
        m2_sq = m2**2
        g2 = np.where(m2 == 0, np.nan, m4 / m2_sq - 3.0)
        # m2**2 / m4 over/underflow for |x| outside ~1e-77..1e77 (NaN for valid input;
        # kurtosis is scale free). Recompute those windows on max-abs-scaled deviations.
        scale_unsafe = ~np.isnan(m2) & ~(
            np.isfinite(m2_sq) & (m2_sq > _FLOAT64_TINY) & np.isfinite(m4)
        )
        if scale_unsafe.any():
            with _quiet_empty_windows():
                peak = np.nanmax(np.abs(dev), axis=-1, keepdims=True)
            sdev = dev / peak
            m2_s = np.nansum(sdev**2, axis=-1) / n_valid
            m4_s = np.nansum(sdev**4, axis=-1) / n_valid
            g2 = np.where(scale_unsafe, m4_s / m2_s**2 - 3.0, g2)
        return np.where(n_valid < 4, np.nan, _kurt_adjust(g2, n_valid))


def _kurt_adjust(g2: np.ndarray, n_valid: np.ndarray) -> np.ndarray:
    """Sample-adjusted excess kurtosis (the G2 scipy reports with bias=False) from the biased g2."""
    return ((n_valid + 1.0) * g2 + 6.0) * (n_valid - 1.0) / ((n_valid - 2.0) * (n_valid - 3.0))


def _kurt_from_sums(sums: _CentralSums) -> np.ndarray:
    return _kurt_adjust(sums.n * sums.m4 / (sums.m2 * sums.m2) - 3.0, sums.n)


def tskurt(x: np.ndarray, window: int, rolling: bool = False) -> np.ndarray:
    """Rolling sample-adjusted excess kurtosis (G2) on each instrument's non-NaN count; NaN
    below 4.
    """
    return _rolling_central_apply(
        x,
        window,
        rolling,
        _CentralOperator(order=4, min_obs=4, fast=_kurt_from_sums, exact=_kurt_windows),
    )


def tsrank(x: np.ndarray, window: int, rolling: bool = False) -> np.ndarray:
    """Rolling percentile rank in [0, 1] of the window's LAST value (inverse of
    :func:`tsquantile`); NaN if it is NaN or under two values.

    Ties count strictly below, not averaged as in :func:`rank_s`: within one history a
    flat window reads as no movement.
    """

    def _rank_of_last(arr, axis):
        # Axis-generic (not hardcoded to axis=1): _rolling_apply's vectorized
        # window view calls this with axis=-1 over a 3D (n_inst, n_windows,
        # window) array, not the 2D (n_inst, window) shape a naive per-timestep
        # loop would have passed.
        last = np.take(arr, -1, axis=axis)
        n_valid = (arr.shape[axis] - np.count_nonzero(np.isnan(arr), axis=axis)).astype(np.float64)
        # NaN compares False, so missing values are never counted as below
        below = np.count_nonzero(arr < np.expand_dims(last, axis=axis), axis=axis).astype(
            np.float64
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            rank = below / (n_valid - 1.0)
        return np.where(np.isnan(last) | (n_valid < 2), np.nan, rank)

    return _rolling_apply(x, window, _rank_of_last, rolling)


def tsargmax(x: np.ndarray, window: int, rolling: bool = False) -> np.ndarray:
    """1-based day of the window maximum, counted from the OLDEST bar (the newest is ``window``).

    WorldQuant 101's ``Ts_ArgMax(x, d)`` ("which day ts_max(x, d) occurred on"). Ties resolve to
    the oldest bar. A window with any NaN is NaN: a missing bar makes "which day" undefined, and
    skipping it would shift every later position. Uses only the window's own bars.
    """
    if window < 1:
        raise ValueError(f"tsargmax window must be >= 1, got {window}")

    def _argmax_day(arr, axis):
        # argmax treats NaN as the largest value, so a NaN in the window is exactly what it returns
        # (first one); the value found at that index is NaN iff the window has any NaN
        idx = np.argmax(arr, axis=axis)
        top = np.take_along_axis(arr, np.expand_dims(idx, axis), axis).squeeze(axis)
        return np.where(np.isnan(top), np.nan, idx + 1.0)

    return _rolling_apply(x, window, _argmax_day, rolling)


def tsargmin(x: np.ndarray, window: int, rolling: bool = False) -> np.ndarray:
    """1-based day of the window minimum, counted from the OLDEST bar (the newest is ``window``).

    WorldQuant 101's ``Ts_ArgMin(x, d)`` ("which day ts_min(x, d) occurred on"). Ties resolve to
    the oldest bar. A window with any NaN is NaN: a missing bar makes "which day" undefined, and
    skipping it would shift every later position. Uses only the window's own bars.
    """
    if window < 1:
        raise ValueError(f"tsargmin window must be >= 1, got {window}")

    def _argmin_day(arr: np.ndarray, axis: int) -> np.ndarray:
        idx = np.argmin(arr, axis=axis)
        bottom = np.take_along_axis(arr, np.expand_dims(idx, axis), axis).squeeze(axis)
        return np.where(np.isnan(bottom), np.nan, idx + 1.0)

    return _rolling_apply(x, window, _argmin_day, rolling)


def decay_linear(x: np.ndarray, window: int, rolling: bool = False) -> np.ndarray:
    """Linearly decaying weighted mean: weights ``window..1`` (newest heaviest), summing to 1.

    WorldQuant 101's ``decay_linear(x, d)``. A window with any NaN is NaN rather than silently
    re-normalised over fewer bars. Boolean input is read as 0/1.
    """
    if window < 1:
        raise ValueError(f"decay_linear window must be >= 1, got {window}")
    x = np.asarray(x, dtype=np.float64)
    # the per-temp memory budget, checked BEFORE the O(window) weights are allocated: a huge
    # window must be rejected, not allocated and then rejected
    _window_block_size(x.shape[0], window)
    weights = np.arange(1, window + 1, dtype=np.float64)
    weights /= weights.sum()

    def _weighted(arr, axis):
        return np.tensordot(arr, weights, axes=([axis], [0]))

    return _rolling_apply(x, window, _weighted, rolling)


# A cross-section is "flat" (z-scored to 0.0) only when its std is BOTH below
# the historical absolute floor AND within float rounding of its own mean.
#
# The absolute floor alone is not scale-free: an Amihud
# illiquidity cross-section (|ret| / dollar volume at ~1e9 dollar volume) has a
# REAL std of ~1e-12, so every row z-scored to all-zeros, every row was rank-
# degenerate, and the compute-IC job failed with "all alpha evaluation metrics
# are None".
# The relative test separates that from a genuinely constant row: n identical
# values give a std of pure summation rounding, bounded by
# ~log2(n) * 2.2e-16 * |mean| under numpy's pairwise summation
# (~4.4e-15 * |mean| at 2**20 instruments), so 1e-12 leaves
# a >200x margin while sitting many orders of magnitude below any real
# dispersion. Requiring BOTH conditions makes the new rule's flat set a strict
# subset of the old one, so every cross-section the old rule z-scored is
# z-scored bit-identically (same nanmean/nanstd calls on the same array).
#
# Known limits of a cross-section-only rule (documented, not fixed here):
#
# * Rounding noise centred near ZERO is z-scored. The relative test only
#   protects noise riding on a large offset (|mean| >> std). A formula that is
#   exactly zero in exact arithmetic but not in floating point -- e.g.
#   p[:, -1] - tsmean(p, w) on a stale / halted-feed panel, or (p * 1.1) / 1.1 - p
#   -- now emits ranked noise where the old absolute floor emitted zeros. Telling
#   that apart needs to know the bar is stale, which a cross-section cannot. The formula
#   alpha families offer that guard, opt-in: ``stale_bars`` (``stale_bars.py``) drops an
#   instrument whose last closes are exactly equal. The second formula above stays a limit.
# * A constant row of large magnitude (|value| >~ 1e6) has a rounding std above
#   the absolute floor, so BOTH rules z-score it: rounding in the mean makes
#   it a constant +-1 (or 0) row, identical under the old and new rule;
#   score_usability counts such a row as constant, not as signal.
# * Scale range: np.nanstd squares deviations, so cross-sections beyond roughly
#   1e-150 .. 1e150 under/overflow (std -> 0 or inf) and are not scale-free.
_ZSCORE_ABS_STD_FLOOR: float = 1e-10
_ZSCORE_REL_STD_FLOOR: float = 1e-12


def _zscore_last_axis_finite(finite_vals: np.ndarray) -> np.ndarray:
    """Z-score along the last axis when ``±inf`` has already been replaced by NaN."""
    with _quiet_empty_windows(), np.errstate(invalid="ignore", over="ignore"):
        m = np.nanmean(finite_vals, axis=-1, keepdims=True)
        s = np.nanstd(finite_vals, axis=-1, ddof=0, keepdims=True)
    flat = (s < _ZSCORE_ABS_STD_FLOOR) & (s <= _ZSCORE_REL_STD_FLOOR * np.abs(m))
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.where(flat, 0.0, (finite_vals - m) / s)
    return np.where(np.isnan(finite_vals), np.nan, result)


def _zscore_last_axis(vals: np.ndarray) -> np.ndarray:
    """Z-score each cross-section along the last axis; non-finite entries are NaN in and NaN out.

    ``±inf`` (e.g. a ratio over a zero-volume bar) is treated as missing for
    THIS instrument only. Before, one inf made the mean inf and the std NaN, so
    the whole row came out NaN — one bad bar erased every instrument's score.
    """
    return _zscore_last_axis_finite(_inf_as_missing(vals))


def _per_bar(op: Callable[[np.ndarray], np.ndarray], x: np.ndarray) -> np.ndarray:
    """``op`` reduces the last axis; run it over instruments, separately for every bar of a 2D
    ``(n_instruments, n_time)`` panel. Transposed contiguous, so it matches 1D bit for bit.
    """
    if x.ndim == 1:
        return op(x)
    return op(np.ascontiguousarray(x.T)).T


#: More groups than the largest market has sectors; one label per instrument is always allowed.
_MOST_LABELS: int = 1000


def _refuse_many_labels(labels: np.ndarray, instruments: int) -> None:
    """Refuses ``labels`` if nearly every cell has its own."""
    sortable, _ = _prepare_sort_labels(labels)
    count = np.unique(sortable).size
    most = max(instruments, _MOST_LABELS)
    if count > most:
        raise ValueError(
            f"group has {count} different labels; at most {most} are allowed, so pass a "
            "label such as a sector and not a price"
        )


def _group_labels(x: np.ndarray, group: np.ndarray) -> np.ndarray:
    """``group`` as an array; refused unless it labels every instrument or every value."""
    labels = np.asarray(group)
    if labels.shape not in (x.shape, x.shape[:1]):
        raise ValueError(
            "a grouped operator needs one group label per value or per instrument: "
            f"group shape {labels.shape}, value shape {x.shape}; if the values are already one "
            "number per instrument, take the newest labels with lag(<group>, 0)"
        )
    return labels


def _non_nan_label_mask(labels: np.ndarray) -> np.ndarray:
    """True where a group label is present (non-NaN/NaT/None)."""
    if np.issubdtype(labels.dtype, np.floating) or np.issubdtype(labels.dtype, np.complexfloating):
        return ~np.isnan(labels)
    if np.issubdtype(labels.dtype, np.datetime64) or np.issubdtype(labels.dtype, np.timedelta64):
        return ~np.isnat(labels)
    if labels.dtype == object:
        return np.fromiter(
            (v is not None and bool(v == v) for v in labels.ravel()),
            dtype=bool,
            count=labels.size,
        ).reshape(labels.shape)
    return np.ones(labels.shape, dtype=bool)


def _encode_object_labels(labels: np.ndarray) -> np.ndarray:
    """Map object labels to dense intp codes (-1 for None/NaN/NaT) before sorting."""
    table: dict[object, int] = {}
    codes = np.fromiter(
        (
            table.setdefault(v, len(table)) if (v is not None and bool(v == v)) else -1
            for v in labels.ravel()
        ),
        dtype=np.intp,
        count=labels.size,
    )
    return codes.reshape(labels.shape)


def _prepare_sort_labels(labels: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return ``(sortable_labels, encoded_object)`` so missing object labels never split runs."""
    if labels.dtype == object:
        return _encode_object_labels(labels), True
    return labels, False


def _group_block_rows(n_inst: int, label_itemsize: int) -> int:
    """Bar-axis block size bounding grouped operator temporaries to the per-temp byte budget."""
    bytes_per_bar = max(n_inst, 1) * (max(8, label_itemsize) + 8 * _FAST_TEMPS)
    return max(1, _WINDOW_BLOCK_BYTES_BUDGET // bytes_per_bar)


def _valid_bucket_length_groups(
    new_bucket: np.ndarray, valid_mask: np.ndarray
) -> list[tuple[int, np.ndarray]]:
    """Group contiguous valid-label buckets by exact length for batched z-scoring."""
    starts = np.flatnonzero(new_bucket)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = new_bucket.size
    lengths = ends - starts
    valid_bucket = valid_mask[starts]
    starts = starts[valid_bucket]
    lengths = lengths[valid_bucket]
    if starts.size == 0:
        return []
    len_order = np.argsort(lengths, kind="stable")
    s_sorted = starts[len_order]
    l_sorted = lengths[len_order]
    change = np.flatnonzero(l_sorted[1:] != l_sorted[:-1]) + 1
    cuts = np.concatenate(([0], change, [l_sorted.size]))
    groups: list[tuple[int, np.ndarray]] = []
    for i in range(cuts.size - 1):
        c0 = int(cuts[i])
        c1 = int(cuts[i + 1])
        length = int(l_sorted[c0])
        b_starts = s_sorted[c0:c1]
        if length == 1:
            groups.append((1, b_starts))
        else:
            groups.append((length, b_starts[:, None] + np.arange(length, dtype=np.intp)))
    return groups


def _zscore_grouped_rows(xt: np.ndarray, lt: np.ndarray) -> np.ndarray:
    """Grouped z-score per row of ``xt`` (NaN = missing) using per-row labels ``lt``."""
    n_bars, n_inst = xt.shape
    sort_lt, encoded_obj = _prepare_sort_labels(lt)
    order = np.argsort(sort_lt, axis=1, kind="stable")
    sv = np.take_along_axis(xt, order, axis=1)
    sg = np.take_along_axis(sort_lt, order, axis=1)
    sg_valid = sg >= 0 if encoded_obj else _non_nan_label_mask(sg)

    new_bucket = np.ones((n_bars, n_inst), dtype=bool)
    if n_inst > 1:
        new_bucket[:, 1:] = (sg[:, 1:] != sg[:, :-1]) | ~sg_valid[:, 1:] | ~sg_valid[:, :-1]

    sv_flat = sv.ravel()
    res_flat = np.full(sv_flat.size, np.nan, dtype=np.float64)
    for length, idx in _valid_bucket_length_groups(new_bucket.ravel(), sg_valid.ravel()):
        if length == 1:
            res_flat[idx] = np.where(np.isnan(sv_flat[idx]), np.nan, 0.0)
        else:
            res_flat[idx] = _zscore_last_axis_finite(sv_flat[idx])

    out = np.empty((n_bars, n_inst), dtype=np.float64)
    np.put_along_axis(out, order, res_flat.reshape(n_bars, n_inst), axis=1)
    return out


def _zscore_grouped_1d_labels(x_arr: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Grouped z-score on a 2D ``(n_inst, n_time)`` panel with fixed 1D ``(n_inst,)`` labels."""
    n_inst, n_time = x_arr.shape
    out = np.empty((n_inst, n_time), dtype=np.float64)
    sort_labels, encoded_obj = _prepare_sort_labels(labels)
    order = np.argsort(sort_labels, kind="stable")
    sg = sort_labels[order]
    sg_valid = sg >= 0 if encoded_obj else _non_nan_label_mask(sg)
    new_bucket = np.ones(n_inst, dtype=bool)
    if n_inst > 1:
        new_bucket[1:] = (sg[1:] != sg[:-1]) | ~sg_valid[1:] | ~sg_valid[:-1]
    length_groups = _valid_bucket_length_groups(new_bucket, sg_valid)
    rows = _group_block_rows(n_inst, sort_labels.dtype.itemsize)
    for s in range(0, n_time, rows):
        sv = np.ascontiguousarray(_inf_as_missing(x_arr[:, s : s + rows]).T[:, order])
        res = np.full(sv.shape, np.nan, dtype=np.float64)
        for length, idx in length_groups:
            if length == 1:
                res[:, idx] = np.where(np.isnan(sv[:, idx]), np.nan, 0.0)
            else:
                res[:, idx] = _zscore_last_axis_finite(np.ascontiguousarray(sv[:, idx]))
        out_block = np.empty(sv.shape, dtype=np.float64)
        out_block[:, order] = res
        out[:, s : s + rows] = out_block.T
    return out


def zscore_s(
    x: np.ndarray,
    group: Optional[np.ndarray] = None,
    clip: float = 3.0,
) -> np.ndarray:
    """Cross-sectional z-score, 1D or per bar on 2D. ``group`` normalizes within each group: 1D
    ``(n_inst,)`` labels hold for every bar, 2D ``(n_inst, n_time)`` labels are read per bar. A
    NaN label gives NaN.
    """
    if group is None:
        out = _per_bar(_zscore_last_axis, x)
    elif np.ndim(group) == 0:
        # A single number is no label, but a stored formula may pass one: it keeps its score.
        labels = np.asarray(group)
        out = np.full_like(x, np.nan, dtype=np.float64)
        for g in np.unique(labels):
            mask = labels == g
            out[mask] = _per_bar(_zscore_last_axis, x[mask])
    else:
        x_arr = np.asarray(x)
        labels = _group_labels(x_arr, group)
        _refuse_many_labels(labels, len(x_arr))
        if x_arr.size == 0:
            out = np.empty(x_arr.shape, dtype=np.float64)
        elif x_arr.ndim == 1:
            out = _zscore_grouped_rows(_inf_as_missing(x_arr)[None, :], labels[None, :])[0]
        elif labels.ndim == 1:
            out = _zscore_grouped_1d_labels(x_arr, labels)
        else:
            n_inst, n_time = x_arr.shape
            out = np.empty((n_inst, n_time), dtype=np.float64)
            rows = _group_block_rows(n_inst, labels.dtype.itemsize)
            for s in range(0, n_time, rows):
                xt = np.ascontiguousarray(_inf_as_missing(x_arr[:, s : s + rows]).T)
                lt = np.ascontiguousarray(labels[:, s : s + rows].T)
                out[:, s : s + rows] = _zscore_grouped_rows(xt, lt).T
    return np.clip(out, -clip, clip)


def _rank_grouped_rows(
    xt: np.ndarray, lt: np.ndarray, *, encoded_object: bool = False
) -> np.ndarray:
    """Grouped percentile rank per row of ``xt`` (NaN = missing) using per-row labels ``lt``."""
    n_bars, n_inst = xt.shape
    if encoded_object:
        sort_lt, encoded_obj = lt, True
    else:
        sort_lt, encoded_obj = _prepare_sort_labels(lt)
    order = np.lexsort((xt, sort_lt), axis=1)
    sv = np.take_along_axis(xt, order, axis=1)
    sg = np.take_along_axis(sort_lt, order, axis=1)
    sg_valid = sg >= 0 if encoded_obj else _non_nan_label_mask(sg)
    sv_nan = np.isnan(sv)

    pos = np.arange(n_inst, dtype=np.intp)
    new_bucket = np.ones((n_bars, n_inst), dtype=bool)
    new_tie = np.ones((n_bars, n_inst), dtype=bool)
    if n_inst > 1:
        with np.errstate(invalid="ignore", over="ignore"):
            new_bucket[:, 1:] = (sg[:, 1:] != sg[:, :-1]) | ~sg_valid[:, 1:] | ~sg_valid[:, :-1]
            gap = np.diff(sv, axis=1)
            scale = np.maximum(np.abs(sv[:, 1:]), np.abs(sv[:, :-1]))
            new_tie[:, 1:] = new_bucket[:, 1:] | (gap > _RANK_TIE_REL_TOL * scale) | np.isnan(gap)

    bucket_starts = np.maximum.accumulate(np.where(new_bucket, pos, 0), axis=1)
    next_stop = np.empty((n_bars, n_inst), dtype=np.intp)
    if n_inst > 1:
        next_stop[:, :-1] = np.where(new_bucket[:, 1:] | sv_nan[:, 1:], pos[1:], n_inst)
    next_stop[:, -1] = n_inst
    valid_ends = np.minimum.accumulate(next_stop[:, ::-1], axis=1)[:, ::-1]
    n_valid = valid_ends - bucket_starts

    tie_starts = np.maximum.accumulate(np.where(new_tie, pos, 0), axis=1)
    next_tie = np.empty((n_bars, n_inst), dtype=np.intp)
    if n_inst > 1:
        next_tie[:, :-1] = np.where(new_tie[:, 1:], pos[1:], n_inst)
    next_tie[:, -1] = n_inst
    tie_ends = np.minimum.accumulate(next_tie[:, ::-1], axis=1)[:, ::-1] - 1

    avg_rank = ((tie_starts - bucket_starts) + (tie_ends - bucket_starts)) / 2.0
    with np.errstate(divide="ignore", invalid="ignore"):
        pct = avg_rank / (n_valid - 1)
    pct = np.where(n_valid <= 1, 0.5, pct)
    pct = np.where(sv_nan | ~sg_valid, np.nan, pct)

    out = np.empty((n_bars, n_inst), dtype=np.float64)
    np.put_along_axis(out, order, pct, axis=1)
    return out


def rank_s(x: np.ndarray, group: Optional[np.ndarray] = None) -> np.ndarray:
    """Cross-sectional percentile rank [0, 1], 1D or per bar on 2D, optionally inside each
    ``group`` (1D labels, or 2D with each bar's own). Equal values share their average rank;
    ``±inf``/NaN are missing. A single number as ``group`` is one group.
    """
    if group is None or np.ndim(group) == 0:
        return rank_cs(x)
    x_arr = np.asarray(x, dtype=np.float64)
    labels = np.asarray(group)
    if labels.shape not in (x_arr.shape, x_arr.shape[:1]):
        raise ValueError(
            f"cross_sectional_rank needs one group label per value or per instrument: values have "
            f"shape {x_arr.shape}, groups {labels.shape}"
        )
    if x_arr.size == 0:
        return np.empty(x_arr.shape, dtype=np.float64)
    if x_arr.ndim == 1:
        return _rank_grouped_rows(_inf_as_missing(x_arr)[None, :], labels[None, :])[0]
    n_inst, n_time = x_arr.shape
    out = np.empty((n_inst, n_time), dtype=np.float64)
    if labels.ndim == 1:
        sort_labels, encoded_obj = _prepare_sort_labels(labels)
        rows = _group_block_rows(n_inst, sort_labels.dtype.itemsize)
        for s in range(0, n_time, rows):
            xt = np.ascontiguousarray(_inf_as_missing(x_arr[:, s : s + rows]).T)
            lt = np.broadcast_to(sort_labels[None, :], xt.shape)
            out[:, s : s + rows] = _rank_grouped_rows(xt, lt, encoded_object=encoded_obj).T
    else:
        rows = _group_block_rows(n_inst, labels.dtype.itemsize)
        for s in range(0, n_time, rows):
            xt = np.ascontiguousarray(_inf_as_missing(x_arr[:, s : s + rows]).T)
            lt = np.ascontiguousarray(labels[:, s : s + rows].T)
            out[:, s : s + rows] = _rank_grouped_rows(xt, lt).T
    return out


# Adjacent values this close (relative to their own magnitude) are the same value for ranking:
# a covariance or correlation of small-integer ranks is mathematically tied across instruments but
# differs in the last bits depending on summation order, which would otherwise break the tie
# arbitrarily and make the rank depend on instrument order.
_RANK_TIE_REL_TOL: float = 1e-12


def _rank_cs_1d(x: np.ndarray) -> np.ndarray:
    x = _inf_as_missing(x)
    out = np.full(x.shape, np.nan, dtype=np.float64)
    valid = ~np.isnan(x)
    n = int(valid.sum())
    if n <= 1:
        out[valid] = 0.5
        return out
    v = x[valid]
    order = np.argsort(v, kind="stable")
    sv = v[order]
    # relative to the two neighbours, not the bar's largest value: one outlier must not merge
    # distinct small values into a tie
    gap = np.diff(sv)
    scale = np.maximum(np.abs(sv[1:]), np.abs(sv[:-1]))
    new_group = np.concatenate(([True], gap > _RANK_TIE_REL_TOL * scale))
    starts = np.flatnonzero(new_group)
    ends = np.append(starts[1:], n)
    ranked = np.empty(n, dtype=np.float64)
    ranked[order] = ((starts + ends - 1) / 2.0)[np.cumsum(new_group) - 1]
    out[valid] = ranked / (n - 1)
    return out


def rank_cs(x: np.ndarray) -> np.ndarray:
    """Cross-sectional percentile rank in [0, 1] with TIES AVERAGED, 1D or per bar on 2D.

    ``inf``/NaN are missing; under two valid values rank 0.5.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        return _rank_cs_1d(x)
    return _rank_cs_2d(x)


def _rank_cs_2d(x: np.ndarray) -> np.ndarray:
    """``_rank_cs_1d`` on every column at once; bit-identical to ranking each column alone."""
    n_inst, n_time = x.shape
    out = np.empty((n_inst, n_time), dtype=np.float64)
    if x.size == 0:
        return out
    rows = max(1, _WINDOW_BLOCK_BYTES_BUDGET // (n_inst * 8 * _FAST_TEMPS))
    for s in range(0, n_time, rows):
        block = np.ascontiguousarray(_inf_as_missing(x[:, s : s + rows]).T)
        out[:, s : s + rows] = _rank_cs_rows(block).T
    return out


def _rank_cs_rows(xt: np.ndarray) -> np.ndarray:
    """Rank every row of ``xt`` (NaN = missing): stable argsort (NaN last), tie groups from the
    same neighbour-relative gap test as ``_rank_cs_1d``, group-average ranks via running max/min
    of the group start/end positions."""
    n_inst = xt.shape[1]
    n = (~np.isnan(xt)).sum(axis=1)
    order = np.argsort(xt, axis=1)
    sv = np.take_along_axis(xt, order, axis=1)
    pos = np.arange(n_inst)
    new_group = np.ones(xt.shape, dtype=bool)
    if n_inst > 1:
        with np.errstate(invalid="ignore"):
            gap = np.diff(sv, axis=1)
            scale = np.maximum(np.abs(sv[:, 1:]), np.abs(sv[:, :-1]))
            new_group[:, 1:] = (gap > _RANK_TIE_REL_TOL * scale) | np.isnan(gap)
    starts = np.maximum.accumulate(np.where(new_group, pos, 0), axis=1)
    next_start = np.empty(xt.shape, dtype=np.intp)
    next_start[:, :-1] = np.where(new_group[:, 1:], pos[1:], n_inst)
    next_start[:, -1] = n_inst
    ends = np.minimum.accumulate(next_start[:, ::-1], axis=1)[:, ::-1] - 1
    ranked = np.empty(xt.shape, dtype=np.float64)
    np.put_along_axis(ranked, order, (starts + ends) / 2.0, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = ranked / (n - 1)[:, None]
    out = np.where(np.isnan(xt), np.nan, out)
    out = np.where((n <= 1)[:, None] & ~np.isnan(xt), 0.5, out)
    return out


def scale_s(x: np.ndarray, a: float = 1.0) -> np.ndarray:
    """Cross-sectional rescale so ``sum(|x|) == a`` per bar (WorldQuant 101 ``scale(x, a)``).

    Works on 1D ``(n_inst,)`` or 2D ``(n_inst, n_time)`` input (per bar). ``±inf`` and NaN are
    missing: kept NaN and left out of the sum. A bar whose ``sum(|x|)`` is 0 is undefined (NaN).
    """
    x = _inf_as_missing(np.asarray(x, dtype=np.float64))
    denom = np.nansum(np.abs(x), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denom > 0, a * x / denom, np.nan)


def winsorize_s(x: np.ndarray, p: float = 0.01) -> np.ndarray:
    """Cross-sectional winsorize at the ``p`` and ``1 - p`` quantiles, 1D or per bar on 2D; NaNs
    preserved. No ``group`` argument: no formula can supply labels.
    """
    if np.size(p) != 1:
        raise ValueError(f"winsorize takes one number as its quantile, not shape {np.shape(p)}")
    if not 0.0 <= p < 0.5:
        raise ValueError(f"winsorize_s p must be in [0, 0.5), got {p}")

    def clip_to_quantiles(vals: np.ndarray) -> np.ndarray:
        with _quiet_empty_windows():
            lo, hi = np.nanquantile(vals, [p, 1.0 - p], axis=-1, keepdims=True)
        return np.clip(vals, lo, hi)

    return _per_bar(clip_to_quantiles, _inf_as_missing(np.asarray(x, dtype=np.float64)))


def _valid_group_mask(group: np.ndarray) -> np.ndarray:
    """True where a group label is present (finite for floats, non-None/non-NaN for objects)."""
    if np.issubdtype(group.dtype, np.floating):
        return np.isfinite(group)
    if group.dtype == object:
        return np.array(
            [v is not None and not (type(v) is float and bool(np.isnan(v))) for v in group.ravel()],
            dtype=bool,
        ).reshape(group.shape)
    return np.ones(group.shape, dtype=bool)


def _demean_1d_grouped(x_col: np.ndarray, g_col: np.ndarray) -> np.ndarray:
    """Demean 1D ``x_col`` within each valid group in 1D ``g_col``; missing group -> NaN."""
    out = np.full(x_col.shape, np.nan, dtype=np.float64)
    g_valid = _valid_group_mask(g_col)
    if not g_valid.any():
        return out
    gx = x_col[g_valid]
    gg = g_col[g_valid]
    _, inv = np.unique(gg, return_inverse=True)
    x_valid = ~np.isnan(gx)
    n_groups = int(inv.max()) + 1
    counts = np.bincount(inv, weights=x_valid.astype(np.float64), minlength=n_groups)
    sums = np.bincount(inv, weights=np.where(x_valid, gx, 0.0), minlength=n_groups)
    with np.errstate(divide="ignore", invalid="ignore"):
        means = np.where(counts > 0, sums / counts, np.nan)
    out[g_valid] = np.where(x_valid, gx - means[inv], np.nan)
    return out


def sub_s(x: np.ndarray, group: Optional[np.ndarray] = None) -> np.ndarray:
    """Cross-sectional demean, 1D or per bar on 2D. ``±inf`` is missing.

    ``group`` may be 1D ``(n_inst,)`` (static across bars) or 2D ``(n_inst, n_time)`` (per-bar
    group labels, e.g. point-in-time industry codes). Missing/NaN group labels produce NaN and
    do not contaminate any group's mean.
    """
    x_arr = _inf_as_missing(np.asarray(x, dtype=np.float64))

    def demean(vals: np.ndarray) -> np.ndarray:
        return vals - np.nanmean(vals, axis=-1, keepdims=True)

    if group is None:
        with _quiet_empty_windows():
            return _per_bar(demean, np.copy(x_arr))

    g = _group_labels(x_arr, group)
    if x_arr.ndim == 1:
        return _demean_1d_grouped(x_arr, g)
    if x_arr.ndim == 2:
        g_2d = g if g.ndim == 2 else np.broadcast_to(g[:, None], x_arr.shape)
        out = np.empty(x_arr.shape, dtype=np.float64)
        for t in range(x_arr.shape[1]):
            out[:, t] = _demean_1d_grouped(x_arr[:, t], g_2d[:, t])
        return out
    raise ValueError(f"sub_s expects 1D or 2D input, got shape {x_arr.shape!r}")


def gmask(mask: np.ndarray, when_true: np.ndarray, when_false: np.ndarray) -> np.ndarray:
    """np.where(mask, when_true, when_false)."""
    return np.where(mask, when_true, when_false)


def gwhere(cond: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Alias for gmask."""
    return gmask(cond, a, b)


def gmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element-wise multiply."""
    return a * b


def gadd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element-wise add."""
    return a + b


def safediv(num: np.ndarray, denom: np.ndarray, fill: float = 0.0) -> np.ndarray:
    """Safe division. Zero denominator -> fill; NaN numerator or denominator -> NaN."""
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.where(denom == 0, fill, num / denom)
    result = np.where(np.isnan(num), np.nan, result)
    return result


def safelog(x: np.ndarray, floor: float = 1e-10) -> np.ndarray:
    """Log with floor to avoid -inf."""
    return np.log(np.maximum(x, floor))


def signedpower(x: np.ndarray, a: float | np.ndarray) -> np.ndarray:
    """Signed power: ``sign(x) * |x|^a`` (WorldQuant 101 ``SignedPower(x, a)``).

    Maps ``0 ** (a < 0)`` and non-finite inputs to ``NaN`` (never ``inf``).
    """
    x_arr = _inf_as_missing(np.asarray(x, dtype=np.float64))
    a_arr = _inf_as_missing(np.asarray(a, dtype=np.float64))
    abs_x = np.abs(x_arr)
    zero_neg = (abs_x == 0.0) & (a_arr < 0.0)
    safe_base = np.where(zero_neg, 1.0, abs_x)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        out = np.sign(x_arr) * np.power(safe_base, a_arr)
    return np.where(zero_neg, np.nan, out)


# Deliberately NOT registered, so the next session does not re-derive this:
#
#   rank_pct      -- ``rank_s`` already returns a percentile rank in [0, 1].
#   gsub          -- ``-`` is an allowed BinOp; a named operator adds nothing.
#   tsrange       -- ``tsmax(x, n) - tsmin(x, n)``.
#   mean_s        -- ``sub_s`` is the cross-sectional demean, which is the actual
#                    use; no formula has needed the bare mean.
#   tslogreturn   -- ``safelog(safediv(x, delay(x, k)))``.
#
# This module is the single definition of the operators the formula engine resolves.
#
# Still genuinely missing and NOT addressed here, because each needs design
# rather than registration:
#
#   reg_res       -- CROSS-SECTIONAL residualisation. Only ``tsresid`` exists,
#                    which is time-series, so the standard "residual PnL vs
#                    beta + momentum + size" acceptance check is not expressible
#                    in a formula at all.
#   pair_lla_n    -- lead-lag across venues. Moot until a second venue is in a
#                    tradeable universe; today's is one venue's perps only.
GLOBAL_OPS: dict = {
    "time_series_mean": tsmean,
    "time_series_std": tsstd,
    "time_series_zscore": tszscore,
    "time_series_min": tsmin,
    "time_series_max": tsmax,
    "time_series_sum": tssum,
    "time_series_product": tsprod,
    "time_series_skew": tsskew,
    "time_series_kurtosis": tskurt,
    "time_series_rank": tsrank,
    "lag": delay,
    "exponential_mean_halflife": ema_halflife,
    "time_series_correlation": tscorr,
    "time_series_covariance": tscov,
    "time_series_slope": tsslope,
    "time_series_residual": tsresid,
    "time_series_quantile": tsquantile,
    "time_series_argmax": tsargmax,
    "time_series_argmin": tsargmin,
    "linear_decay_mean": decay_linear,
    "cross_sectional_zscore": zscore_s,
    "cross_sectional_rank": rank_s,
    "cross_sectional_rank_panel": rank_cs,
    "cross_sectional_scale": scale_s,
    "cross_sectional_winsorize": winsorize_s,
    "cross_sectional_demean": sub_s,
    "select_where": gmask,
    "choose_where": gwhere,
    "multiply": gmul,
    "add": gadd,
    "safe_divide": safediv,
    "safe_log": safelog,
    "signed_power": signedpower,
}


# Pre-rename operator names still accepted in formula strings (stored formulas,
# LLM prompts in flight). FormulaEngine rewrites them to the new name before
# parsing, so canonical forms and hashes only ever contain new names.
LEGACY_OPERATOR_ALIASES: dict[str, str] = {
    "tsmean": "time_series_mean",
    "tsstd": "time_series_std",
    "tszscore": "time_series_zscore",
    "tsmin": "time_series_min",
    "tsmax": "time_series_max",
    "tssum": "time_series_sum",
    "tsprod": "time_series_product",
    "tsskew": "time_series_skew",
    "tskurt": "time_series_kurtosis",
    "tsrank": "time_series_rank",
    "delay": "lag",
    "ema_halflife": "exponential_mean_halflife",
    "tscorr": "time_series_correlation",
    "tscov": "time_series_covariance",
    "tsslope": "time_series_slope",
    "tsresid": "time_series_residual",
    "tsquantile": "time_series_quantile",
    "tsargmax": "time_series_argmax",
    "tsargmin": "time_series_argmin",
    "decay_linear": "linear_decay_mean",
    "zscore_s": "cross_sectional_zscore",
    "rank_s": "cross_sectional_rank",
    "rank_cs": "cross_sectional_rank_panel",
    "scale_s": "cross_sectional_scale",
    "winsorize_s": "cross_sectional_winsorize",
    "sub_s": "cross_sectional_demean",
    "indneutralize": "cross_sectional_demean",
    "gmask": "select_where",
    "gwhere": "choose_where",
    "gmul": "multiply",
    "gadd": "add",
    "safediv": "safe_divide",
    "safelog": "safe_log",
    "signedpower": "signed_power",
}
