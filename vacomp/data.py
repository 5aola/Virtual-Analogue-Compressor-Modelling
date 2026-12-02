"""The two datasets: fixed-length crops of dry audio, wet audio, GR curve and knobs."""

import re
from pathlib import Path

import soundfile as sf
import torch
from torch.utils.data import Dataset

from vacomp.dsp import RMS_WINDOW, gain_reduction_db

# Each knob is mapped linearly from this physical range to [0, 1].
KNOB_RANGES = {
    "threshold": (-20.0, 20.0),  # dB
    "attack": (0.0, 30.0),  # ms
    "release": (0.0, 1.6),  # s
    "ratio": (0.0, 10.0),
    "comp_limit": (0.0, 1.0),  # LA-2A switch
    "peak_reduction": (0.0, 100.0),  # LA-2A dial
}

# Diff-SSL-G-Comp subset: of 175 songs, the 30 loudest, then the 10 with the widest loudness range.
SSL_TRAIN_SONGS = ["Air", "BackroomInTulsa", "Borderline", "Ecstasy", "Electrvm", "LivingLie"]
SSL_TRAIN_SONGS += ["NosPalpitants", "OpenFire", "SongForJohn"]
SSL_VAL_SONGS = ["AncoraQui"]
SSL_SETTINGS = [  # threshold, attack, release, ratio
    (-12, 1, 0.1, 2),
    (-12, 10, 0.4, 10),
    (-8, 30, 0.8, 4),
    (-4, 1, 0.4, 10),
    (-4, 10, 0.1, 2),
    (0, 3, 0.8, 4),
    (4, 10, 0.1, 10),
    (8, 1, 0.1, 10),
    (8, 30, 0.4, 2),
    (12, 3, 0.8, 2),
]
# The test set is fully disjoint: never-seen songs at never-seen knob settings.
SSL_TEST_PAIRS = [
    ("IncidenteEnIntag", (-12, 1, 0.8, 2)),
    ("OralHygiene", (-8, 3, 0.4, 4)),
    ("Convertible", (4, 30, 0.8, 10)),
    ("SuchFinePeople", (4, 1, 0.8, 10)),
    ("54", (12, 1, 0.1, 2)),
]


def normalize_knobs(**knobs):
    """Map physical knob values to [0, 1]: normalize_knobs(threshold=-8, attack=3, ...)."""
    values = []
    for name, value in knobs.items():
        low, high = KNOB_RANGES[name]
        values.append((value - low) / (high - low))
    return torch.tensor(values, dtype=torch.float32)


def ssl_recording(root, song, setting, folder):
    threshold, attack, release, ratio = setting
    name = f"threshold_{threshold}_attack_{attack}_release_{release}_ratio_{ratio}"
    knobs = normalize_knobs(threshold=threshold, attack=attack, release=release, ratio=ratio)
    dry = Path(root) / "processed_normalized" / f"{song}_UnmasteredWAV.wav"
    return dry, Path(root) / folder / name / f"{song}-exported.wav", knobs


def ssl_recordings(root, split):
    """All (dry path, wet path, knobs) of a song-level split of Diff-SSL-G-Comp."""
    if split == "test":
        return [ssl_recording(root, s, c, "test_ground_truth") for s, c in SSL_TEST_PAIRS]
    songs = SSL_TRAIN_SONGS if split == "train" else SSL_VAL_SONGS
    folder = "processed_ground_truth"
    return [ssl_recording(root, s, c, folder) for s in songs for c in SSL_SETTINGS]


def ssl_crops(root, split, length):
    """Cut every recording into consecutive crops."""
    crops = []
    for dry, wet, knobs in ssl_recordings(root, split):
        frames = min(sf.info(dry).frames, sf.info(wet).frames)
        crops += [(dry, wet, knobs, i * length) for i in range(frames // length)]
    return crops


def la2a_recordings(root):
    """All (dry path, wet path, knobs) of the SignalTrain LA-2A corpus."""
    recordings = []
    for wet in sorted((Path(root) / "all").glob("target_*.wav")):
        rec_id, comp_limit, peak = re.search(r"target_(\d+)_LA2A_\w+__(\d+)__(\d+)", wet.name).groups()
        knobs = normalize_knobs(comp_limit=int(comp_limit), peak_reduction=int(peak))
        recordings.append((Path(root) / "all" / f"input_{rec_id}_.wav", wet, knobs))
    return recordings


def la2a_region(frames, split):
    """Each recording holds one setting, so the split is in time: 80%, 10% and 10%."""
    start, end = {"train": (0.0, 0.8), "val": (0.8, 0.9), "test": (0.9, 1.0)}[split]
    return round(frames * start), round(frames * end)


def la2a_crops(root, split, length):
    """Take evenly spaced crops from one time region of each recording."""
    max_crops = {"train": 24, "val": 4, "test": 8}[split]
    crops = []
    for dry, wet, knobs in la2a_recordings(root):
        start, end = la2a_region(min(sf.info(dry).frames, sf.info(wet).frames), split)
        available = (end - start) // length
        count = min(available, max_crops)
        step = (available - 1) / (count - 1) if count > 1 else 0.0
        crops += [(dry, wet, knobs, start + round(i * step) * length) for i in range(count)]
    return crops


def read_mono(path, start=0, stop=None):
    audio, _ = sf.read(path, start=start, stop=stop, dtype="float32", always_2d=True)
    return torch.from_numpy(audio.T).mean(dim=0, keepdim=True)


def read_with_gr(dry_path, wet_path, start, stop):
    """Read dry and wet and compute the GR curve, using earlier audio to fill the RMS window."""
    first = max(0, start - (RMS_WINDOW - 1))
    dry, wet = read_mono(dry_path, first, stop), read_mono(wet_path, first, stop)
    gr_db = gain_reduction_db(dry, wet)
    return dry[..., start - first :], gr_db[..., start - first :], wet[..., start - first :]


class CropDataset(Dataset):
    """One item is (dry, gr_db, wet, knobs). Each model uses the parts it needs."""

    def __init__(self, crops, length):
        self.crops, self.length = crops, length

    def __len__(self):
        return len(self.crops)

    def __getitem__(self, index):
        dry_path, wet_path, knobs, offset = self.crops[index]
        return *read_with_gr(dry_path, wet_path, offset, offset + self.length), knobs
