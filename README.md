# Restoring the Sidechain

Neural emulation of analogue compressors, split the way the hardware is split: one small network predicts how much to
turn the signal down, and a second one applies that gain and adds the analogue colour.

This is the code of my MSc thesis at the Music Technology Group, Universitat Pompeu Fabra (2026).

## The idea

A compressor has two paths. The *sidechain* measures the level and decides the gain, and the *main path* applies it and
colours the sound. End-to-end models learn both as one mapping. Most of a signal passes through a compressor nearly
unchanged, so a model can score well while only loosely following the gain, the one thing that defines the effect.

So I made the gain reduction (GR) an explicit signal, in three steps:

1. **Extract** it from dry/wet recordings as a level difference, using a 1024-sample RMS window (`dsp.py`).
2. **Predict** it from the dry input and the knobs with a small LSTM at 172 Hz (`GRPredictor`, about 16k parameters).
3. **Enforce** it: multiply the signal by the gain *before* a sample-rate LSTM, which adds only the colour (`DSPLSTM`, about 8k
   parameters). The network never sees the curve, so it cannot ignore it.

```text
dry + knobs -> GRPredictor -> GR curve -> dry * 10^(GR/20) -> DSPLSTM -> wet
```

Because the stages meet at a physical signal, the same model can also be a sidechain compressor or follow a curve you draw.

## Results

On the held-out test set of the SSL G-Bus compressor (unseen songs at unseen knob settings). Lower is better.

| Model | Params | GR MAE (dB) | MR-STE | MR-STFT | ESR (A-wt) |
|---|---:|---:|---:|---:|---:|
| `LSTM32TVC`, the retrained end-to-end baseline | 8.0k | 0.854 | 2.645 | 0.192 | 0.021 |
| `TFiLMLSTM`, GR as learned conditioning | 25.2k | 0.538 | 0.708 | 0.149 | 0.006 |
| `DSPLSTM`, GR as an explicit multiply | 8.0k | **0.313** | **0.073** | **0.090** | **0.002** |
| `DSPLSTM` with the predicted GR, the full cascade | 8.0k + 16.2k | 0.411 | 0.096 | 0.109 | 0.004 |

- With the same parameters as the baseline, the explicit multiply beats it on every metric above, and it stays stable on unseen settings.
- It obeys commands: told to apply 0 dB, `DSPLSTM` goes to about 0 dB while `TFiLMLSTM` stays near -5 dB, because it re-derives
  compression from the waveform (see the figure).
- **It has limits.** On the strongly coloured LA-2A, the full cascade falls behind the baseline (MR-STE 0.173 vs 0.132).
- There were no listening tests, and generalisation to unseen settings is only shown on the SSL device.

![Each model fed different GR curves](figures/gr_source_sweep.png)

## Reading the code

Start with `dsp.py`, then `models.py`. The rest is short.

| File | What it does |
|---|---|
| `vacomp/dsp.py` | GR extraction, the gain multiply, level detectors, A-weighting |
| `vacomp/models.py` | `GRPredictor` and `WaveformLSTM`, the only two models |
| `vacomp/data.py` | The two datasets and their train, validation and test splits |
| `vacomp/train.py` | The training loops, with the recorded hyperparameters of each model |
| `vacomp/metrics.py` | The evaluation metrics |
| `vacomp/inference.py` | Combining the two stages |
| `notebooks/evaluation.ipynb` | Evaluation and plots only |
| `tests/test_vacomp.py` | Tests, including outputs recorded from the original research code |
| `weights/` | The ten trained models of the thesis tables |

Every experiment is one switch on one of the two classes, so each difference can be blamed on one block:

| Thesis name | Code |
|---|---|
| `DetectorGRLSTM` | `GRPredictor()` |
| `BlackboxGRLSTM` | `GRPredictor(encoder="learned")` |
| `ConcatGRLSTM` | `GRPredictor(conditioning="concat")` |
| `BinsGRLSTM` | `GRPredictor(output="bins")` |
| `LSTM32TVC` | `WaveformLSTM()` |
| `TFiLMLSTM` | `WaveformLSTM(gr_route="tfilm")` |
| `DSPLSTM` | `WaveformLSTM(gr_route="multiply")` |

![The four predictors](figures/gr_predictors.png)

![The two colour models, drawn under their working names: GRTFiLMLSTM is TFiLMLSTM and ColorBlackboxLSTM is DSPLSTM](figures/colour_stage.png)

One pitfall is worth knowing: several runs converged on the *inverted* waveform, because the spectral loss cannot see polarity.
`tanh` is odd, so negating the last layer flips the output exactly, with no retraining (`fix_polarity` in `train.py`).

## Using it

```bash
uv sync                # or: pip install .
uv run pytest
```

```python
import torch
from vacomp.inference import compress

audio = torch.randn(44100) * 0.05     # mono, 44.1 kHz; the SSL models were trained on audio peaking at -12 dBFS
knobs = dict(threshold=-8, attack=3, release=0.4, ratio=4)

wet = compress(audio, knobs)                                     # emulate the device
wet = compress(audio, knobs, sidechain=audio.roll(1000))         # key it from another signal
wet = compress(audio, knobs, gr_db=torch.full_like(audio, -6.0)) # command the gain
```

Training needs [Diff-SSL-G-Comp](https://huggingface.co/datasets/amphion/SolidStateBusComp) or
[SignalTrain LA-2A](https://doi.org/10.5281/zenodo.3824876), and is run from the command line:

```bash
python -m vacomp.train blackbox_gr_lstm --device ssl --data-root /path/to/Diff-SSL-G-Comp
python -m vacomp.train dsp_lstm --device ssl --data-root /path/to/Diff-SSL-G-Comp
```

The published sample-rate models used batch 64 on a data-centre GPU. Lower it in `recipe()` for a laptop, as batch 64 can exhaust
the memory of a 16 GB machine.

## Status

The numbers above are from the thesis, computed with the original research code. This repository is a simplified rewrite for
reading. The tests confirm that its models give the same outputs as the original on the published weights, but the
full training and evaluation have not been re-run in this form, and the notebook has not been executed.

## License

The code is [MIT](LICENSE). The SSL weights are CC BY-NC 4.0 (non-commercial) and the LA-2A weights CC BY 4.0, following their
datasets. See [NOTICE.md](NOTICE.md).
