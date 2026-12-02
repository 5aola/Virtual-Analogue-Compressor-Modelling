"""The evaluation metrics. Envelope metrics score the gain, spectral ones the colour."""

import auraloss
import numpy as np
import torch

from vacomp.dsp import GR_MAX_DB, GR_MIN_DB, RMS_WINDOW, a_weight, moving_mean_square, to_db

_mr_stft = auraloss.freq.MultiResolutionSTFTLoss(
    fft_sizes=[1024, 2048, 512], hop_sizes=[120, 240, 50], win_lengths=[600, 1200, 240]
)


def gr_mae(dry, prediction, wet):
    """Mean error of the GR curve measured on the output, in dB. Works for any model."""

    def curve(y):
        level = lambda x: to_db(np.sqrt(moving_mean_square(x, RMS_WINDOW)))  # noqa: E731
        return np.clip(level(y) - level(dry), GR_MIN_DB, GR_MAX_DB)

    return np.mean(np.abs(curve(prediction) - curve(wet)))


def mr_ste(prediction, wet):
    """Multi-resolution short-time energy: compares energy envelopes, tolerant to misalignment."""
    distances = []
    for window in (256, 1024, 4096):
        p = moving_mean_square(prediction, window, centered=True)
        w = moving_mean_square(wet, window, centered=True)
        distances.append(np.sum(np.abs(p - w)) / (np.sum(np.abs(w)) + 1e-8))
    return np.mean(distances)


def mr_nrmse(prediction, wet):
    """Normalised error of the RMS envelope at several window lengths."""
    errors = []
    for window in (512, 1024, 2048):
        p = np.sqrt(moving_mean_square(prediction, window))
        w = np.sqrt(moving_mean_square(wet, window))
        errors.append(np.sqrt(np.mean((w - p) ** 2)) / (np.sqrt(np.mean(w * w)) + 1e-8))
    return np.mean(errors)


def esr(prediction, wet):
    """Error-to-signal ratio."""
    return np.sum((wet - prediction) ** 2) / (np.sum(wet * wet) + 1e-8)


def spectral_flux_error(prediction, wet):
    """How faithfully the frame-to-frame spectral change is kept, which tracks transients."""
    errors = []
    for n_fft in (512, 1024, 2048):
        window = torch.hann_window(n_fft)
        flux = lambda x: torch.diff(  # noqa: E731
            torch.stft(x, n_fft, n_fft // 4, window=window, return_complex=True).abs(), dim=-1
        )
        p, w = flux(prediction), flux(wet)
        errors.append(float((w - p).abs().mean() / (w.abs().mean() + 1e-8)))
    return np.mean(errors)


def energy_decay_error(prediction, wet):
    """Difference of the energy decay curves in dB, which summarises the release contour."""

    def decay(x):
        curve = torch.flip(torch.cumsum(torch.flip(x**2, dims=(-1,)), dim=-1), dims=(-1,))
        return 10 * torch.log10((curve / (curve[..., :1] + 1e-8)).clamp(min=1e-8))

    return float((decay(wet) - decay(prediction)).abs().mean())


def all_metrics(dry, prediction, wet):
    """All metrics for one chunk of 1-D float64 NumPy signals."""
    p, w = torch.from_numpy(prediction).float()[None], torch.from_numpy(wet).float()[None]
    return {
        "GR MAE (dB)": gr_mae(dry, prediction, wet),
        "MR-STE": mr_ste(prediction, wet),
        "M_NRMSE": mr_nrmse(prediction, wet),
        "MAE": np.mean(np.abs(prediction - wet)),
        "MSE": np.mean((prediction - wet) ** 2),
        "ESR (A-wt)": esr(a_weight(prediction), a_weight(wet)),
        "MR-STFT": float(_mr_stft(p[None], w[None])),
        "EDC": energy_decay_error(p, w),
        "M_SF": spectral_flux_error(p, w),
    }


def score(dry, prediction, wet, chunk=441000):
    """Score signals in 10 s chunks and average weighted by duration, so songs count by length."""
    rows = [
        (stop - start, all_metrics(dry[start:stop], prediction[start:stop], wet[start:stop]))
        for start in range(0, len(wet), chunk)
        if (stop := min(start + chunk, len(wet))) - start >= 2048
    ]
    total = sum(frames for frames, _ in rows)
    return {key: sum(n * row[key] for n, row in rows) / total for key in rows[0][1]}
