"""Combining the two stages. They are trained separately and only meet here.

Because they meet at a physical control signal, the same models can emulate the device, act
as a sidechain compressor, or follow any gain curve the user draws.
"""

import torch
import torch.nn.functional as F

from vacomp.data import normalize_knobs
from vacomp.models import HOP, load_pretrained


@torch.no_grad()
def predict_gr(predictor, dry, knobs):
    """Predict a sample-rate GR curve. dry is [B, 1, S], knobs is [B, K]."""
    usable = dry.shape[-1] - dry.shape[-1] % HOP
    curve = predictor.to_db(predictor(dry[..., :usable], knobs), usable)
    return F.pad(curve, (0, dry.shape[-1] - usable), mode="replicate")


@torch.no_grad()
def render(model, dry, knobs, gr_db=None, chunk=440960):
    """Run a waveform model over a long signal in chunks, carrying the LSTM state across."""
    model.reset_state()
    outputs = []
    for start in range(0, dry.shape[-1], chunk):
        curve = None if gr_db is None else gr_db[..., start : start + chunk]
        outputs.append(model(dry[..., start : start + chunk], knobs, curve))
    return torch.cat(outputs, dim=-1)


def compress(audio, knobs, device="ssl", gr_db=None, sidechain=None):
    """Compress mono 44.1 kHz audio with the published two-stage cascade.

    Args:
        audio: tensor [S]. The SSL models were trained on audio peaking at -12 dBFS.
        knobs: physical values, such as dict(threshold=-8, attack=3, release=0.4, ratio=4).
        device: "ssl" or "la2a".
        gr_db: commanded GR curve [S] in dB. Replaces the predictor.
        sidechain: key signal [S]. The curve is predicted from it instead of from the audio.
    """
    knob_tensor = normalize_knobs(**knobs).unsqueeze(0)
    x = audio.view(1, 1, -1)
    if gr_db is None:
        key = x if sidechain is None else sidechain.view(1, 1, -1)
        gr_db = predict_gr(load_pretrained("blackbox_gr_lstm", device), key, knob_tensor)
    return render(load_pretrained("dsp_lstm", device), x, knob_tensor, gr_db.view(1, 1, -1)).view(-1)
