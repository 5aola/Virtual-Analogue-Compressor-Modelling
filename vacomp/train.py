"""Training, run from the command line:

    python -m vacomp.train blackbox_gr_lstm --device ssl --data-root /path/to/Diff-SSL-G-Comp
    python -m vacomp.train dsp_lstm --device ssl --data-root /path/to/Diff-SSL-G-Comp

The two stages are trained separately, and the colour stage only ever sees the extracted curve.
Training it on predicted curves would let it compensate the predictor's mistakes, and the curve
would stop being a command it obeys.
"""

import argparse
from pathlib import Path

import auraloss
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch.utils.data import DataLoader

from vacomp.data import CropDataset, la2a_crops, ssl_crops
from vacomp.models import HOP, build_model, decode_bins, expected_db, soft_targets

SECOND = 44100
TBPTT_STEP = 4410  # the sample-rate models update every 0.1 s of audio


def recipe(name, device):
    """The hyperparameters of the published models, as recorded in their training runs."""
    if name.endswith("gr_lstm"):
        if device == "la2a":  # a longer history for the slow optical release
            return dict(batch=16, lr=1e-3, epochs=200, crop=5 * SECOND, warmup=344)
        return dict(batch=16, lr=1e-3, epochs=150, crop=3 * SECOND, warmup=172)
    return dict(batch=64, lr=2e-3, epochs=100, crop=3 * SECOND, plateau=name == "lstm32tvc")


def masked_huber(prediction, target, mask):
    return (F.smooth_l1_loss(prediction, target, reduction="none") * mask).sum() / mask.sum().clamp(min=1)


def predictor_loss(model, dry, gr_db, knobs, warmup):
    """Huber on the curve plus Huber on its slope, which supervises attack and release timing."""
    output = model(dry, knobs)
    samples = output.shape[-1] * HOP
    target = F.avg_pool1d(gr_db[..., :samples], HOP)
    level_db = 10 * torch.log10(F.avg_pool1d(dry[..., :samples] ** 2, HOP) + 1e-12)

    mask = level_db > -60.0  # in silence the label is a meaningless ratio of tiny numbers
    mask[..., :warmup] = False  # the start of a crop depends on history the model cannot see
    pair_mask = mask[..., 1:] & mask[..., :-1]

    bce = 0.0
    weight = 1.0
    prediction = output
    if model.output == "bins":
        prediction = expected_db(output)
        element = F.binary_cross_entropy_with_logits(output, soft_targets(target), reduction="none")
        bce = (element.mean(dim=1, keepdim=True) * mask).sum() / mask.sum().clamp(min=1)
        weight = 0.1

    level = masked_huber(prediction, target, mask)
    slope = masked_huber(prediction.diff(dim=-1), target.diff(dim=-1), pair_mask)
    return bce + weight * level + slope


def train_predictor_epoch(model, loader, optimizer, device, warmup):
    model.train()
    for dry, gr_db, _, knobs in loader:
        dry, gr_db, knobs = dry.to(device), gr_db.to(device), knobs.to(device)
        loss = predictor_loss(model, dry, gr_db, knobs, warmup)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()


def train_waveform_epoch(model, loader, optimizer, device, waveform_loss):
    """Truncated backpropagation: update every 0.1 s, keep the state, cut the gradient."""
    model.train()
    for dry, gr_db, wet, knobs in loader:
        dry, gr_db, wet, knobs = dry.to(device), gr_db.to(device), wet.to(device), knobs.to(device)
        model.reset_state()
        for start in range(0, dry.shape[-1], TBPTT_STEP):
            window = slice(start, start + TBPTT_STEP)
            prediction = model(dry[..., window], knobs, gr_db[..., window])
            loss = waveform_loss(prediction, wet[..., window])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            model.detach_state()


@torch.no_grad()
def validate(model, loader, device, warmup, waveform_loss):
    """Return the validation loss, and for waveform models the correlation with the target."""
    model.eval()
    losses, correlations = [], []
    for dry, gr_db, wet, knobs in loader:
        dry, gr_db, wet, knobs = dry.to(device), gr_db.to(device), wet.to(device), knobs.to(device)
        if waveform_loss is None:
            losses.append(float(predictor_loss(model, dry, gr_db, knobs, warmup)))
            continue
        model.reset_state()
        prediction = model(dry, knobs, gr_db)
        losses.append(float(waveform_loss(prediction, wet)))
        correlations.append(float(torch.corrcoef(torch.stack((prediction.flatten(), wet.flatten())))[0, 1]))
    correlation = sum(correlations) / len(correlations) if correlations else 1.0
    return sum(losses) / len(losses), correlation


def fix_polarity(model, correlation):
    """Repair a run that converged on the inverted waveform.

    The spectral loss cannot see polarity, and once the magnitude has locked, L1 cannot pull the
    output across zero. Several thesis runs ended at a correlation near -0.999. No retraining is
    needed: tanh is odd, so negating the last layer negates the output exactly.
    """
    if correlation < -0.5:
        with torch.no_grad():
            model.lin.weight.neg_()
            model.lin.bias.neg_()


def train(name, device, data_root, out_dir="runs", epochs=None, accelerator=None):
    torch.manual_seed(42)
    settings = recipe(name, device)
    epochs = epochs or settings["epochs"]
    accelerator = accelerator or ("cuda" if torch.cuda.is_available() else "cpu")

    crops = ssl_crops if device == "ssl" else la2a_crops
    length = settings["crop"]
    train_set = CropDataset(crops(data_root, "train", length), length)
    val_set = CropDataset(crops(data_root, "val", length), length)
    train_loader = DataLoader(train_set, settings["batch"], shuffle=True, drop_last=True, num_workers=2)
    val_loader = DataLoader(val_set, settings["batch"], num_workers=2)

    model = build_model(name, device).to(accelerator)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"])
    plateau = settings.get("plateau", False)
    if plateau:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=20, min_lr=1e-6)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=1e-6)

    waveform_loss = None
    if not name.endswith("gr_lstm"):  # the same objective for the baseline and the colour stage
        mr_stft = auraloss.freq.MultiResolutionSTFTLoss(
            fft_sizes=[1024, 2048, 512], hop_sizes=[120, 240, 50], win_lengths=[600, 1200, 240]
        ).to(accelerator)
        waveform_loss = lambda p, w: 0.5 * F.l1_loss(p, w) + 0.5 * mr_stft(p, w)  # noqa: E731

    warmup = settings.get("warmup", 0)
    best_loss, best_state, best_correlation = float("inf"), None, 1.0
    for epoch in range(epochs):
        if waveform_loss is None:
            train_predictor_epoch(model, train_loader, optimizer, accelerator, warmup)
        else:
            train_waveform_epoch(model, train_loader, optimizer, accelerator, waveform_loss)
        loss, correlation = validate(model, val_loader, accelerator, warmup, waveform_loss)
        scheduler.step(loss) if plateau else scheduler.step()
        print(f"epoch {epoch}: validation loss {loss:.4f}, correlation {correlation:+.3f}")
        if loss < best_loss:
            best_loss, best_correlation = loss, correlation
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    if waveform_loss is not None:
        fix_polarity(model, best_correlation)
    target = Path(out_dir) / f"{device}_{name}.safetensors"
    target.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.cpu() for k, v in model.state_dict().items()}, target)
    print(f"best validation loss {best_loss:.4f}, weights in {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train one of the models of the thesis.")
    parser.add_argument("model", help="For example blackbox_gr_lstm or dsp_lstm.")
    parser.add_argument("--device", default="ssl", choices=["ssl", "la2a"])
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--epochs", type=int, help="Override the epochs of the thesis recipe.")
    args = parser.parse_args()
    train(args.model, args.device, args.data_root, epochs=args.epochs)
