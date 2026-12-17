"""Pixel statistics of camera frames, shared by whatever measures them
(the analysis box's intensity rows, the aligner's brightness signal).

Pure numpy, no device or GUI code. Quantiles are measured on a regular
subsample: on a 2048x2048 frame the exact quantiles cost ~46 ms, the
subsampled ones ~4 ms and differ by ~0.07%. A quarter of a million pixels pins
them far tighter than the shot noise between two frames does. The maximum is
always taken on every pixel: it exists to catch the one hot spot (saturation),
which a subsample would miss.
"""

import numpy as np

QUANTILE_SAMPLES = 250_000


def quantile_subsample(frame):
    """A regular subsample of the frame with at most ~QUANTILE_SAMPLES pixels
    (a view, no copy: .copy() it to keep it past the next frame of a camera
    that reuses its buffers)."""
    step = max(1, int(np.ceil(np.sqrt(frame.size / QUANTILE_SAMPLES))))
    return frame[::step, ::step]


def percentile(frame_or_subsample, q):
    return float(np.percentile(frame_or_subsample, q))


def frame_levels(frame):
    """{'median', 'p99', 'max'} of one frame.

    median  the background, and with it the camera's own offset and any stray
            room light: the baseline everything else should be read against
    p99     the beam itself, without being at the mercy of one hot pixel the
            way the maximum is. It is the beam only while the beam covers more
            than 1% of the frame: crop to it (ROI) when it is smaller
    max     saturation: the one value that says the frame has stopped being a
            measurement
    """
    median, p99 = np.percentile(quantile_subsample(frame), (50, 99))
    return {'median': float(median), 'p99': float(p99), 'max': float(frame.max())}
