# Notices

## Code

The code in this repository is released under the MIT License (see `LICENSE`).

### NablaFX

`vacomp/models.py` contains `KnobConditioning`, adapted from `TVFiLMCond` in
[NablaFX](https://github.com/mcomunita/nablafx):

> MIT License. Copyright (c) 2025 Marco Comunità.
>
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software
> and associated documentation files (the "Software"), to deal in the Software without
> restriction, including without limitation the rights to use, copy, modify, merge, publish,
> distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
> Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or
> substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
> BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
> NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
> DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

That one component is copied rather than installed as a dependency: the `nablafx` package fails on
import without a module it does not declare, and it pulls in packages this project does not use.

## Model weights

The weights in `weights/` are **not** covered by the MIT License of the code,
because they were trained on third-party data:

| Weights | Trained on | Dataset license | License of the weights |
|---|---|---|---|
| `ssl/*` | [Diff-SSL-G-Comp](https://huggingface.co/datasets/amphion/SolidStateBusComp) | CC BY-NC 4.0, gated | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), non-commercial use only |
| `la2a/*` | [SignalTrain LA-2A](https://doi.org/10.5281/zenodo.3824876) | CC BY 4.0 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

Use of the Diff-SSL-G-Comp weights also has to respect the terms of the dataset and of the
Cambridge Multitrack Library it was recorded from.

## Data

This repository contains no audio from either dataset.
