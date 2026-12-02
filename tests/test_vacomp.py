"""Tests of the signal processing, the models and the training steps. Run with: pytest"""

from pathlib import Path

import numpy as np
import pytest
import torch

from vacomp.dsp import apply_gain, detector_gr_db, gain_reduction_db, windowed_rms
from vacomp.inference import compress, predict_gr
from vacomp.metrics import esr, mr_nrmse, mr_ste
from vacomp.models import MODELS, WaveformLSTM, build_model, decode_bins, load_pretrained, soft_targets
from vacomp.train import fix_polarity, predictor_loss, recipe, train_waveform_epoch, validate

GOLDEN = np.load(Path(__file__).parent / "fixtures" / "golden_models.npz")
PUBLISHED = [f"ssl/{name}" for name in MODELS] + ["la2a/lstm32tvc", "la2a/blackbox_gr_lstm", "la2a/dsp_lstm"]


def fixed_input(n=8192):
    """The signal the original research code was recorded on, see test_matches_original_code."""
    noise = torch.randn(n, generator=torch.Generator().manual_seed(1234))
    t = torch.arange(n, dtype=torch.float32) / 44100.0
    gate = 0.05 + 0.45 * (torch.sin(2 * np.pi * 7.0 * t) > 0).float()
    return ((0.7 * torch.sin(2 * np.pi * 220.0 * t) + 0.3 * noise) * gate).view(1, 1, -1)


def test_rms_of_a_sine():
    x = torch.sin(2 * torch.pi * 441 * torch.arange(44100) / 44100)
    assert windowed_rms(x, 1000)[-1].item() == pytest.approx(1 / np.sqrt(2), abs=1e-3)


def test_rms_is_causal():
    x = torch.randn(1000)
    y = x.clone()
    y[500:] = 0.0
    assert torch.equal(windowed_rms(x, 64)[:500], windowed_rms(y, 64)[:500])


def test_a_constant_gain_is_recovered():
    dry = 0.3 * torch.randn(8192)
    gr = gain_reduction_db(dry, dry * 10 ** (-6 / 20))
    assert gr[1024:].mean().item() == pytest.approx(-6.0, abs=1e-3)


def test_apply_gain_uses_amplitude_decibels():
    assert apply_gain(torch.ones(1), torch.full((1,), -20.0)).item() == pytest.approx(0.1)


@pytest.mark.parametrize("detector", ["hilbert", 64, 1024])
def test_detectors_recover_a_constant_gain(detector):
    dry = np.random.default_rng(0).standard_normal(16384)
    gr = detector_gr_db(detector, dry, dry * 0.5)
    assert np.median(gr[4096:-4096]) == pytest.approx(20 * np.log10(0.5), abs=0.01)


def test_metrics_of_a_gain_error():
    wet = np.random.default_rng(1).standard_normal(16384)
    assert esr(wet, wet) == 0.0
    assert mr_ste(0.5 * wet, wet) == pytest.approx(0.75, rel=1e-3)
    assert mr_nrmse(0.5 * wet, wet) == pytest.approx(0.5, rel=1e-3)


@pytest.mark.parametrize("model_id", PUBLISHED)
def test_parameter_counts_match_the_thesis(model_id):
    device, name = model_id.split("/")
    model = load_pretrained(name, device)  # also proves that the weights fit the architecture
    assert sum(p.numel() for p in model.parameters()) == int(GOLDEN[f"{model_id}/num_params"])


@pytest.mark.parametrize("model_id", PUBLISHED)
@torch.no_grad()
def test_matches_original_code(model_id):
    """The rewrite must give the outputs recorded from the original research code."""
    device, name = model_id.split("/")
    model = load_pretrained(name, device)
    knobs = torch.linspace(0.2, 0.8, 2 if device == "la2a" else 4).view(1, -1)
    dry = fixed_input()
    if isinstance(model, WaveformLSTM):
        # The recording is the second of two consecutive calls, so it exercises the state.
        gr = (-6.0 + 5.0 * torch.sin(2 * np.pi * 3.0 * torch.arange(8192) / 44100.0)).view(1, 1, -1)
        model.reset_state()
        model(dry, knobs, gr)
        np.testing.assert_allclose(model(dry, knobs, gr)[..., -512:], GOLDEN[f"{model_id}/y"], atol=2e-4)
    else:
        # The same continuation: the second half of a signal that repeats.
        output = model(torch.cat((dry, dry), dim=-1), knobs)[..., 32:]
        np.testing.assert_allclose(output, GOLDEN[f"{model_id}/raw"], atol=2e-4)
        curve = model.to_db(output, 8192)[..., -512:]
        np.testing.assert_allclose(curve, GOLDEN[f"{model_id}/db"], atol=2e-4)


@torch.no_grad()
def test_dsp_lstm_is_the_baseline_with_its_input_swapped():
    baseline, colour = build_model("lstm32tvc").eval(), build_model("dsp_lstm").eval()
    colour.load_state_dict(baseline.state_dict())
    x, knobs, gr = 0.1 * torch.randn(1, 1, 2048), torch.rand(1, 4), torch.full((1, 1, 2048), -6.0)
    assert torch.equal(colour(x, knobs, gr), baseline(apply_gain(x, gr), knobs))


@torch.no_grad()
def test_streaming_equals_one_pass():
    model = load_pretrained("dsp_lstm")
    x, knobs, gr = 0.1 * torch.randn(1, 1, 2560), torch.rand(1, 4), torch.full((1, 1, 2560), -6.0)
    model.reset_state()
    whole = model(x, knobs, gr)
    model.reset_state()
    parts = [model(x[..., s : s + 512], knobs, gr[..., s : s + 512]) for s in range(0, 2560, 512)]
    assert torch.allclose(torch.cat(parts, dim=-1), whole, atol=1e-4)


@torch.no_grad()
def test_predictor_is_causal():
    model = load_pretrained("blackbox_gr_lstm")
    x, knobs = 0.1 * torch.randn(1, 1, 25600), torch.rand(1, 4)
    y = x.clone()
    y[..., 12800:] = 0.0
    assert torch.allclose(model(x, knobs)[..., :50], model(y, knobs)[..., :50])


def test_bins_decode_recovers_the_value():
    logits = 12.0 * (soft_targets(torch.full((1, 1, 5), -7.25)) - 0.5)
    assert decode_bins(logits).mean().item() == pytest.approx(-7.25, abs=0.05)


def test_negating_the_readout_flips_the_output_exactly():
    model = build_model("dsp_lstm").eval()
    x, knobs, gr = 0.1 * torch.randn(1, 1, 1024), torch.rand(1, 4), torch.zeros(1, 1, 1024)
    before = model(x, knobs, gr)
    model.reset_state()
    fix_polarity(model, correlation=-0.999)
    assert torch.equal(model(x, knobs, gr), -before)


@pytest.mark.parametrize("name", ["detector_gr_lstm", "bins_gr_lstm"])
def test_predictor_loss_can_train(name):
    model = build_model(name)
    dry, knobs = 0.1 * torch.randn(2, 1, 8192), torch.rand(2, 4)
    loss = predictor_loss(model, dry, torch.full_like(dry, -3.0), knobs, warmup=4)
    loss.backward()
    assert torch.isfinite(loss) and model.head.weight.grad.abs().sum() > 0


def test_waveform_training_steps_run():
    model = build_model("dsp_lstm")
    before = model.lin.weight.clone()
    dry, wet, knobs = 0.1 * torch.randn(2, 1, 8820), 0.05 * torch.randn(2, 1, 8820), torch.rand(2, 4)
    batch = [(dry, torch.full_like(dry, -3.0), wet, knobs)]
    loss_fn = lambda p, w: torch.nn.functional.l1_loss(p, w)  # noqa: E731
    train_waveform_epoch(model, batch, torch.optim.AdamW(model.parameters()), "cpu", loss_fn)
    loss, correlation = validate(model, batch, "cpu", 0, loss_fn)
    assert not torch.equal(before, model.lin.weight)
    assert np.isfinite(loss) and -1.0 <= correlation <= 1.0


def test_recipes_are_the_recorded_ones():
    assert recipe("dsp_lstm", "ssl")["batch"] == 64
    assert recipe("blackbox_gr_lstm", "la2a")["epochs"] == 200


def test_cascade_shapes_and_commanded_gain():
    audio = 0.05 * torch.randn(8200)  # not a whole number of frames
    knobs = dict(threshold=-8, attack=3, release=0.4, ratio=4)
    assert compress(audio, knobs).shape == audio.shape
    assert compress(audio, knobs, gr_db=torch.full((8200,), -12.0)).std() < compress(audio, knobs, gr_db=torch.zeros(8200)).std()
    assert compress(audio, knobs, sidechain=audio).shape == audio.shape
    assert predict_gr(load_pretrained("blackbox_gr_lstm"), audio.view(1, 1, -1), torch.rand(1, 4)).shape == (1, 1, 8200)
