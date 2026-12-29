"""Fundamental-mode peak height from a photodiode on the scope, for coupling.

While the laser frequency is scanned (Rigol CH1 modulating its temperature),
the cavity's transmission photodiode shows a peak each time a mode comes into
resonance. Near good coupling the fundamental mode's peaks are the highest;
higher-order modes give smaller ones. Coupling better means higher
fundamental peaks - not a higher mean or median of the trace, which also rises
with power coupled into higher-order modes.

Pure numpy/scipy on arrays of volts; the aligner's ScopePeakSignals
(alignment/signals.py) feeds it the scope's streamed samples.

Peaks (fundamental_peaks): local maxima with a prominence of at least
PROMINENCE of the window's highest, then those at least FUNDAMENTAL of the
highest - the fundamentals, given good coupling. Heights are above the
window's median (the photodiode's dark level), refined by a parabola through
the top three samples.

Scan normalization (ScanProfile): the fundamental peaks are not all equally
high. Mode hops in the temperature scan make some parts of the scan
consistently lower (lab data, 2026-12-23: 0.36 V half a period away from the
highest, 0.48 V, every period, each within ~4%). Which part of the scan a
peak falls in depends on how long the window is and when it starts, so
without normalization a measurement's value jitters with it (7% at a 1 s
window). The profile is the peaks' height against where in the scan they
are - the scan monitor's voltage (another scope channel) and its direction,
which together say where in the period - learned from a calibration
recording at the alignment's start, and assumed to keep its shape while the
coupling changes. Each peak is divided by it. On the lab data this took a
1 s window's scatter from 7% to 2.0%, and a 3 s window's from 1.8% to 1.1%.

Stalls are ignored: the laser's frequency follows the temperature drive with a
thermal lag, and where it reverses (lab data: ~0.65-1.1 s after the monitor's
own turn, cf. alignment/sweeps.py) it stands still for a while - it may sit on
one mode or miss them all, and the peaks there, passed slowly, come out higher
(0.48 V vs 0.41 V) for reasons other than the coupling. Stalls show in the
calibration as wide gaps between consecutive fundamental peaks: a peak next to
a gap of more than STALL_GAP times the median gap is a stall peak, and peaks
measured at the same place in the scan are left out. As it is learned, this
follows whatever the lag is. A measurement window short enough to fall into a
stall is lengthened by the caller (ScopePeakSignals). (Near the monitor's turns the frequency sweeps
fastest; nothing is left out there.)
"""

import numpy as np
from scipy.signal import find_peaks, peak_widths

PROMINENCE = 0.25        # of the window's highest peak: a candidate peak
FUNDAMENTAL = 0.5        # of the window's highest peak: a fundamental
MIN_WIDTH_SAMPLES = 3.0  # narrower peaks are under-sampled: their height is luck
SMOOTH_S = 0.02          # the scan monitor's smoothing (and direction) scale
PROFILE_WIDTH = 0.02     # the profile's smoothing, as a fraction of the scan's span
STALL_GAP = 2.0          # x the median gap between fundamentals: a stall (lab data: the
                         # two stalls' gaps are 3.5x and 5x; 1.5x-2.5x pick the same peaks)
MIN_PEAKS = 3            # fundamental peaks for a valid measurement
CALIBRATION_PERIODS = 3  # of the scan, recorded for the profile


def margin_s():
    """How much more of both channels to read on each side of a window, so
    the monitor's smoothing and direction hold up to the window's edges."""
    return 2 * SMOOTH_S


def fundamental_peaks(volts, prominence=PROMINENCE, fundamental=FUNDAMENTAL):
    """(indices, heights above the dark level, median width in samples) of
    the fundamental peaks in a trace. Empty when it holds no peak."""
    v = np.asarray(volts, dtype=float)
    empty = np.array([], int), np.array([]), float('nan')
    if v.size < 5:
        return empty
    y = v - np.median(v)
    top = y.max()
    if not top > 0:
        return empty
    idx, _ = find_peaks(y, prominence=prominence * top)
    if not idx.size:
        return empty
    heights = _parabolic_top(y, idx)
    keep = heights >= fundamental * heights.max()
    idx, heights = idx[keep], heights[keep]
    width = float(np.median(peak_widths(y, idx, rel_height=0.5)[0]))
    return idx, heights, width


def _parabolic_top(y, idx):
    """The vertex of a parabola through each peak's top three samples."""
    i = np.clip(idx, 1, len(y) - 2)
    a, b, c = y[i - 1], y[i], y[i + 1]
    denom = a - 2 * b + c
    with np.errstate(divide='ignore', invalid='ignore'):
        top = b - 0.125 * (a - c) ** 2 / denom
    return np.where(denom < 0, np.maximum(top, b), b)


def scan_position(ref_volts, dt, smooth_s=SMOOTH_S):
    """(position, direction) per sample of the scan monitor: its voltage
    smoothed over smooth_s, and +1 / -1 rising / falling over +-smooth_s."""
    r = np.asarray(ref_volts, dtype=float)
    k = max(int(round(smooth_s / dt)), 1)
    if r.size <= 2 * k:
        return r, np.zeros(r.size)
    pos = np.convolve(r, np.ones(k) / k, mode='same')
    edge = k // 2 + 1                        # 'same' convolution sags at the ends
    pos[:edge], pos[-edge:] = pos[edge], pos[-edge - 1]
    direction = np.zeros(r.size)
    direction[k:-k] = np.sign(pos[2 * k:] - pos[:-2 * k])
    direction[:k], direction[-k:] = direction[k], direction[-k - 1]
    return pos, direction


def turns(direction):
    """Sample indices where the scan monitor reverses."""
    where = np.flatnonzero(direction)
    if where.size < 2:
        return where[:0]
    return where[1:][np.diff(direction[where]) != 0]


def scan_period(ref_volts, dt, smooth_s=SMOOTH_S):
    """The scan's period (s) from a stretch of its monitor, or None when it
    holds fewer than two turns of the same kind or does not move above its
    noise (a slow or stopped scan)."""
    r = np.asarray(ref_volts, dtype=float)
    pos, direction = scan_position(r, dt, smooth_s)
    if not np.ptp(pos) > 20 * float(np.std(r - pos)):
        return None
    flips = turns(direction)
    kinds = direction[flips]
    gaps = np.concatenate([np.diff(flips[kinds == s]) for s in (1, -1)])
    return float(np.median(gaps)) * dt if gaps.size else None


def stall_peaks(idx, factor=None):
    """True for each peak (sample indices, in order) next to a gap of more
    than factor (default STALL_GAP) x the median gap: where the scan's
    frequency stands still."""
    factor = STALL_GAP if factor is None else factor
    idx = np.asarray(idx)
    if idx.size < 3:
        return np.zeros(idx.size, bool)
    gaps = np.diff(idx).astype(float)
    wide = gaps > factor * np.median(gaps)
    out = np.zeros(idx.size, bool)
    out[:-1] |= wide
    out[1:] |= wide
    return out


class ScanProfile:
    """Fundamental peak height against where in the scan it is (the monitor's
    position and direction), relative to the calibration's median peak: g ~ 1,
    lower where the scan is consistently lower. Built from the peaks of a
    calibration recording, which also says where the scan stalls."""

    def __init__(self, positions, directions, heights, stalled, span, period_s):
        self.positions = np.asarray(positions, float)
        self.directions = np.asarray(directions, float)
        self.heights = np.asarray(heights, float)
        self.stalled = np.asarray(stalled, bool)
        self.reference = float(np.median(self.heights[~self.stalled]))
        self.span = float(span)
        self.period_s = period_s
        self.sigma = max(PROFILE_WIDTH * self.span, 1e-9)

    @classmethod
    def calibrate(cls, volts, ref_volts, dt, period_s=None):
        """The profile from a recording of both channels (CALIBRATION_PERIODS
        of the scan), or a reason (str) why there is none."""
        idx, heights, width = fundamental_peaks(volts)
        if idx.size < 6:
            return f'only {idx.size} fundamental peaks in the calibration recording (is the scan on?)'
        if width < MIN_WIDTH_SAMPLES:
            return under_sampled(width)
        pos, direction = scan_position(ref_volts, dt)
        span = float(np.ptp(pos))
        if not span > 0:
            return 'the scan monitor does not move (is the scan on?)'
        stalled = stall_peaks(idx)
        if (~stalled).sum() < 4:
            return 'too few fundamental peaks away from the scan\'s stalls'
        return cls(pos[idx], direction[idx], heights, stalled, span, period_s)

    def lookup(self, positions, directions):
        """(g, stalled) at each (position, direction): g the relative height,
        NaN where the calibration had no peak close enough; stalled True
        where the calibration's peaks there were at a stall."""
        g = np.full(len(positions), np.nan)
        stalled = np.zeros(len(positions), bool)
        for i, (x, s) in enumerate(zip(positions, directions)):
            w = np.exp(-0.5 * ((self.positions - x) / self.sigma) ** 2)
            # a peak right at a turn of the monitor may be taken for the other
            # direction; there both directions are at the same place anyway
            for weights in (w * (self.directions == s), w):
                if weights.sum() >= 0.5:      # about one calibration peak within a sigma
                    stalled[i] = (weights * self.stalled).sum() > 0.5 * weights.sum()
                    g[i] = (weights * self.heights).sum() / weights.sum() / self.reference
                    break
        return g, stalled

    def describe(self):
        usable = self.heights[~self.stalled]
        return {'peaks': int(self.heights.size), 'stall_peaks': int(self.stalled.sum()),
                'reference_v': self.reference, 'period_s': self.period_s,
                'lowest': float(usable.min() / self.reference),
                'highest': float(usable.max() / self.reference)}


def under_sampled(width):
    return (f'peaks only {width:.1f} samples wide: their height is under-sampled '
            f'- raise the scope\'s sample rate')


def measure_peaks(volts, dt, ref_volts=None, profile=None, margin=0, min_peaks=MIN_PEAKS):
    """One measurement: (value, spread, n, reason). value is the median
    fundamental peak height (V above dark) inside `margin` samples on each
    side. With a profile each peak is divided by it at its place in the scan,
    and peaks at the scan's stalls are left out; without one, peaks next to
    a wide gap within the window are. reason is '' unless invalid."""
    n = len(volts)
    idx, heights, width = fundamental_peaks(volts)
    core = (idx >= margin) & (idx < n - margin)
    n_unknown = 0
    if profile is None:
        g, stalled = None, stall_peaks(idx)
        keep = core & ~stalled
    else:
        pos, direction = scan_position(ref_volts, dt)
        g, stalled = profile.lookup(pos[idx], direction[idx])
        known = np.isfinite(g) & (g > 0)
        keep = core & known & ~stalled
        n_unknown = int((core & ~known).sum())
    n_stall = int((core & stalled).sum())
    if keep.sum() < min_peaks:
        why = [f'{n_stall} at stalls of the scan'] if n_stall else []
        if n_unknown:
            why.append(f'{n_unknown} where the calibration had none (scan changed?)')
        more = f' ({", ".join(why)} left out)' if why else ''
        return None, None, int(keep.sum()), (
            f'{keep.sum()} fundamental peaks{more}: is the scan on? window shorter '
            f'than a few peak spacings?')
    if width < MIN_WIDTH_SAMPLES:
        return None, None, int(keep.sum()), under_sampled(width)
    h = heights[keep] if g is None else heights[keep] / g[keep]
    med = float(np.median(h))
    spread = float(1.4826 * np.median(np.abs(h - med))) if h.size > 1 else float('nan')
    return med, spread, int(h.size), ''
