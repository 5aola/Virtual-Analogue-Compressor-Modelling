"""The models of the thesis: two small LSTMs that mirror a compressor's two paths.

    GRPredictor    the sidechain: dry audio and knobs -> gain-reduction curve (172 Hz)
    WaveformLSTM   the main path: audio, knobs and that curve -> compressed audio (44.1 kHz)

Each class has one or two switches, so that every experiment changes exactly one block.
"""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from vacomp.dsp import GR_MAX_DB, GR_MIN_DB, SAMPLE_RATE, apply_gain

HOP = 256  # the predictor outputs one value per 256 samples
BLOCK = 128  # the knob conditioning updates once per 128 samples
NUM_BINS = 71  # 0.5 dB classes over [-30, +5] dB for the "bins" output


class OnePoleBank(nn.Module):
    """Eight fixed level detectors with time constants from 2 ms (attacks) to 800 ms (releases)."""

    def __init__(self, taus_ms=(2.0, 5.0, 11.0, 26.0, 61.0, 144.0, 340.0, 800.0), frames=512):
        super().__init__()
        self.frames = frames
        self.register_buffer("log_tau", torch.log(torch.tensor(taus_ms) / 1000.0))

    def forward(self, energy):
        """Smooth frame energy [B, 1, T] into [B, 8, T], assuming silence before the start."""
        a = torch.exp(-(HOP / SAMPLE_RATE) / self.log_tau.exp().clamp(5e-4, 1.0))
        j = torch.arange(self.frames, device=a.device, dtype=a.dtype)
        kernel = (1.0 - a[:, None]) * a[:, None] ** j  # truncated one-pole impulse response
        kernel = kernel / kernel.sum(dim=-1, keepdim=True)
        return F.conv1d(F.pad(energy, (self.frames - 1, 0)), kernel.flip(-1).unsqueeze(1))


class GRPredictor(nn.Module):
    """Predicts the gain-reduction curve from dry audio and knobs (thesis Section 4.2).

    The backbone is always an LSTM(8 -> 32). The four variants change one block each:

        DetectorGRLSTM   encoder="detector"   conditioning="film"     output="regression"
        BlackboxGRLSTM   encoder="learned"    (same otherwise)
        ConcatGRLSTM                          conditioning="concat"   (same otherwise)
        BinsGRLSTM                                                    output="bins"
    """

    def __init__(self, encoder="detector", conditioning="film", output="regression", knobs=4):
        super().__init__()
        self.encoder, self.conditioning, self.output = encoder, conditioning, output
        hidden = 32

        if encoder == "detector":  # blind to phase and timbre by construction, no parameters
            self.detector = OnePoleBank()
        else:  # learned from the waveform, so it could also pick up timbre
            self.frame_encoder = nn.Conv1d(1, 16, kernel_size=HOP, stride=HOP)
            self.temporal = nn.ModuleList(
                nn.Conv1d(16, 16, kernel_size=4, dilation=d) for d in (1, 4, 16, 64)
            )
            self.proj = nn.Conv1d(16, 8, kernel_size=1)
            self.act = nn.GELU()

        if conditioning == "film":  # the knobs modulate the features after the LSTM
            self.lstm = nn.LSTM(8, hidden, batch_first=True)
            self.film = nn.Linear(knobs, 2 * hidden)
            self.glu = nn.Linear(hidden, 2 * hidden)
        else:  # the knobs are simply extra LSTM inputs
            self.lstm = nn.LSTM(8 + knobs, hidden, batch_first=True)

        self.head = nn.Linear(hidden, NUM_BINS if output == "bins" else 1)

    def _encode(self, dry):
        if self.encoder == "detector":
            energy = F.avg_pool1d(dry * dry, HOP)
            level_db = 10.0 * torch.log10(self.detector(energy) + 1e-10)
            return (level_db.clamp(min=-80.0) + 80.0) / 80.0  # normalise to about [0, 1]
        features = F.pad(self.act(self.frame_encoder(dry)), (255, 0))  # causal: pad the past only
        for convolution in self.temporal:
            features = self.act(convolution(features))
        return self.proj(features)

    def forward(self, dry, knobs):
        """Map dry [B, 1, S] and knobs [B, K] to frame-rate output [B, 1 or 71, S // HOP]."""
        x = self._encode(dry).transpose(1, 2)  # [B, T, 8]
        if self.conditioning == "film":
            h, _ = self.lstm(x)
            gain, shift = self.film(knobs).unsqueeze(1).chunk(2, dim=-1)
            h = h**3 * gain + shift  # polynomial FiLM: an odd power preserves the sign
            out, gate = self.glu(h).chunk(2, dim=-1)
            h = out * F.softsign(gate)  # gated linear unit
        else:
            h, _ = self.lstm(torch.cat((x, knobs.unsqueeze(1).expand(-1, x.shape[1], -1)), dim=-1))
        return self.head(h).transpose(1, 2)

    def to_db(self, output, length=None):
        """Turn the raw output into a clamped curve in dB, optionally at sample rate."""
        db = decode_bins(output) if self.output == "bins" else output
        db = db.clamp(GR_MIN_DB, GR_MAX_DB)
        return db if length is None else F.interpolate(db, size=length, mode="linear")


def _bin_centers(like):
    return torch.linspace(GR_MIN_DB, GR_MAX_DB, NUM_BINS, device=like.device, dtype=like.dtype)


def decode_bins(logits, window=5):
    """Decode class logits to dB by averaging around the most likely bin, as CREPE does."""
    probs = torch.sigmoid(logits)
    index = torch.arange(NUM_BINS, device=logits.device).view(1, -1, 1)
    peak = probs.argmax(dim=1, keepdim=True)
    probs = probs * ((index - peak).abs() <= window)
    centers = _bin_centers(logits).view(1, -1, 1)
    return (probs * centers).sum(1, keepdim=True) / probs.sum(1, keepdim=True).clamp(min=1e-8)


def expected_db(logits):
    """Differentiable decode for training: the softmax expectation over the bins."""
    centers = _bin_centers(logits).view(1, -1, 1)
    return (torch.softmax(logits, dim=1) * centers).sum(dim=1, keepdim=True)


def soft_targets(gr_db, sigma_db=1.0):
    """Gaussian-blurred class targets for the "bins" output."""
    return torch.exp(-0.5 * ((gr_db - _bin_centers(gr_db).view(1, -1, 1)) / sigma_db) ** 2)


class KnobConditioning(nn.Module):
    """Block-rate LSTM over the input's peak level and the knobs (TVFiLMCond in NablaFX).

    Adapted from NablaFX by Marco Comunità, MIT License, see NOTICE.md.
    """

    def __init__(self, knobs, output_dim=16):
        super().__init__()
        self.pool = nn.MaxPool1d(BLOCK)
        self.lstm = nn.LSTM(1 + knobs, output_dim, batch_first=True)
        self.state = None

    def forward(self, x, knobs):
        x = F.pad(x, (0, -x.shape[-1] % BLOCK))  # pad up to a whole number of blocks
        level = self.pool(x.abs())
        inputs = torch.cat((level, knobs.unsqueeze(-1).expand(-1, -1, level.shape[-1])), dim=1)
        sequence, self.state = self.lstm(inputs.transpose(1, 2), self.state)
        return sequence.transpose(1, 2).repeat_interleave(BLOCK, dim=-1)


class GRTFiLM(nn.Module):
    """Temporal FiLM: an LSTM turns the GR curve into a scale and a shift per feature and block."""

    def __init__(self, features):
        super().__init__()
        self.pool = nn.MaxPool1d(BLOCK)
        self.lstm = nn.LSTM(1, 2 * features, batch_first=True)
        self.state = None

    def forward(self, h, gr_db):
        batch, channels, samples = h.shape
        padding = -samples % BLOCK
        h, gr_db = F.pad(h, (0, padding)), F.pad(gr_db, (0, padding))
        # More compression gives a larger value, so the max-pool catches each block's peak.
        reduction = (GR_MAX_DB - gr_db.clamp(GR_MIN_DB, GR_MAX_DB)) / (GR_MAX_DB - GR_MIN_DB)
        modulation, self.state = self.lstm(self.pool(reduction).transpose(1, 2), self.state)
        steps = h.shape[-1] // BLOCK
        gamma, beta = modulation.transpose(1, 2).reshape(batch, 2 * channels, steps, 1).chunk(2, 1)
        blocks = h.reshape(batch, channels, steps, BLOCK)
        return (blocks * gamma + beta).reshape(batch, channels, -1)[..., :samples]


class WaveformLSTM(nn.Module):
    """The sample-rate model. One trunk, and the only switch is how the GR reaches it.

        LSTM32TVC   gr_route=None         the end-to-end baseline, it never sees a GR curve
        TFiLMLSTM   gr_route="tfilm"      the curve modulates the hidden features
        DSPLSTM     gr_route="multiply"   the curve is multiplied onto the input

    DSPLSTM is literally the baseline with its input swapped, so it has the same parameters.
    The network never sees the curve itself, so it cannot ignore or re-derive the command.
    """

    def __init__(self, gr_route=None, knobs=4, hidden=32):
        super().__init__()
        self.gr_route = gr_route
        self.cond_nn = KnobConditioning(knobs)
        self.lstm = nn.LSTM(1 + 16, hidden, batch_first=True)
        self.lin = nn.Linear(hidden, 1)
        if gr_route == "tfilm":
            self.gr_tfilm = GRTFiLM(hidden)
        self.state = None

    def forward(self, x, knobs, gr_db=None):
        """Map audio [B, 1, S], knobs [B, K] and optionally GR [B, 1, S] to audio [B, 1, S]."""
        if self.gr_route == "multiply":
            x = apply_gain(x, gr_db)
        condition = self.cond_nn(x, knobs)[..., : x.shape[-1]]
        h, self.state = self.lstm(torch.cat((x, condition), dim=1).transpose(1, 2), self.state)
        if self.gr_route == "tfilm":
            h = self.gr_tfilm(h.transpose(1, 2), gr_db).transpose(1, 2)
        return torch.tanh(self.lin(h)).transpose(1, 2)

    def _layers_with_state(self):
        return [module for module in self.modules() if hasattr(module, "state")]

    def reset_state(self):
        """Forget the recurrent state, the cold start."""
        for layer in self._layers_with_state():
            layer.state = None

    def detach_state(self):
        """Keep the state but stop gradients flowing through it (truncated backpropagation)."""
        for layer in self._layers_with_state():
            if layer.state is not None:
                layer.state = tuple(s.detach() for s in layer.state)


# Names as in the thesis tables, for the published weights in weights/<device>/<name>.safetensors.
MODELS = {
    "detector_gr_lstm": (GRPredictor, {}),
    "blackbox_gr_lstm": (GRPredictor, {"encoder": "learned"}),
    "concat_gr_lstm": (GRPredictor, {"conditioning": "concat"}),
    "bins_gr_lstm": (GRPredictor, {"output": "bins"}),
    "lstm32tvc": (WaveformLSTM, {}),
    "tfilm_lstm": (WaveformLSTM, {"gr_route": "tfilm"}),
    "dsp_lstm": (WaveformLSTM, {"gr_route": "multiply"}),
}
NUM_KNOBS = {"ssl": 4, "la2a": 2}
WEIGHTS = Path(__file__).parent.parent / "weights"


def build_model(name, device="ssl"):
    cls, options = MODELS[name]
    return cls(knobs=NUM_KNOBS[device], **options)


def load_pretrained(name, device="ssl"):
    """Load a published model, such as load_pretrained("dsp_lstm", "ssl")."""
    model = build_model(name, device)
    model.load_state_dict(load_file(WEIGHTS / device / f"{name}.safetensors"))
    return model.eval()
