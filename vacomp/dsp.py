"""Signal processing: extracting a gain-reduction curve and applying it.

A compressor's gain reduction (GR) is an internal signal that cannot be measured, so it is
estimated from a dry/wet recording as the difference of their levels:

    GR_dB[n] = 20 log10(rms_wet[n]) - 20 log10(rms_dry[n])

Multiplying the curve back onto the dry signal gives the "amplitude match", the model-free
reference every model is compared to.
"""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import bilinear, hilbert, lfilter

SAMPLE_RATE = 44100
RMS_WINDOW = 1024  # about 23 ms: smooth enough to be a control signal, fast enough to track gain
GR_MIN_DB, GR_MAX_DB = -30.0, 5.0  # real curves span about [-28, +4], the rest is silence noise


def windowed_rms(x, window=RMS_WINDOW):
    """Causal moving RMS, computed from a running sum so its cost does not depend on the window."""
    running = torch.cumsum((x**2).double(), dim=-1)
    delayed = F.pad(running, (window, 0))[..., : x.shape[-1]]
    return torch.sqrt(((running - delayed) / window).to(x.dtype).clamp(min=1e-10))


def gain_reduction_db(dry, wet, window=RMS_WINDOW):
    """Estimate the GR curve from a dry/wet pair. Negative values mean attenuation."""
    return 20 * torch.log10(windowed_rms(wet, window)) - 20 * torch.log10(windowed_rms(dry, window))


def apply_gain(x, gr_db):
    """Apply a GR curve as a plain multiplicative gain, the "amplitude match"."""
    return x * 10.0 ** (gr_db.clamp(GR_MIN_DB, GR_MAX_DB) / 20.0)


# --- NumPy helpers for analysis and metrics -------------------------------------------------


def moving_mean_square(x, window, centered=False):
    """Sliding mean of x squared. Near the edges it averages the samples that exist."""
    running = np.concatenate(([0.0], np.cumsum(x * x)))
    n = np.arange(len(x))
    high = n - window // 2 + window if centered else n + 1
    low, high = np.clip(high - window, 0, len(x)), np.clip(high, 0, len(x))
    return (running[high] - running[low]) / np.maximum(high - low, 1)


def to_db(x):
    return 20.0 * np.log10(np.maximum(x, 1e-10))


def detector_gr_db(detector, dry, wet):
    """GR curve from one of the level detectors compared in the thesis (Tables 3 and 4).

    detector: "hilbert", "simple_diff", or an RMS window length such as 1024.
    """
    if detector == "hilbert":
        return to_db(np.abs(hilbert(wet))) - to_db(np.abs(hilbert(dry)))
    if detector == "simple_diff":  # rebuilds the wet signal perfectly, but the curve is just noise
        ratio = np.divide(wet, dry, out=np.ones_like(wet), where=np.abs(dry) > 1e-10)
        return to_db(np.abs(ratio))
    rms = lambda x: np.sqrt(moving_mean_square(x, detector, centered=True))  # noqa: E731
    return to_db(rms(wet)) - to_db(rms(dry))


def a_weight(x, sample_rate=SAMPLE_RATE):
    """Filter a signal with the A-weighting curve, which approximates loudness perception."""
    f1, f2, f3, f4 = 20.598997, 107.65265, 737.86223, 12194.217
    numerator = [(2 * np.pi * f4) ** 2 * 10 ** (1.9997 / 20.0), 0, 0, 0, 0]
    denominator = np.polymul(
        [1, 4 * np.pi * f4, (2 * np.pi * f4) ** 2], [1, 4 * np.pi * f1, (2 * np.pi * f1) ** 2]
    )
    denominator = np.polymul(np.polymul(denominator, [1, 2 * np.pi * f3]), [1, 2 * np.pi * f2])
    return lfilter(*bilinear(numerator, denominator, sample_rate), x)
