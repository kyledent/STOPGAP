# STOPGAP-python

Faithful **Python + GPU (CuPy)** reimplementation of **STOPGAP 0.7.5** (William
Wan, wan-lab-vanderbilt) — a **derivative work for research purposes**.

> **License: GPL-3.0-or-later.** STOPGAP is GPL-3.0; this reimplementation inherits
> the copyleft. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). Not affiliated with
> or endorsed by the STOPGAP authors.

## What this is

A **parity-first** port of the whole STOPGAP subtomogram-averaging workflow —
template matching, subtomogram alignment, gold-standard averaging (FSC/FOM), PCA
classification, extraction, variance maps, tube power spectra — reproducing
STOPGAP's numerical conventions exactly, then GPU-accelerating the hot loops.

Development is structured as a rung-by-rung parity ladder tested against a MATLAB
oracle: each numerical routine is checked against reference arrays produced by the
upstream STOPGAP code (see [`parity/`](parity/)).

## Status

Early development. The geometry + I/O foundation (ZXZ Euler and the `tom_rotatec`
rotation engine, frequency/shift grids, MRC and STOPGAP motive-list / wedge-list I/O)
and the first filters (bandpass, CTF) are implemented and oracle-validated on both the
numpy (CPU) and cupy (GPU) backends. Later stages (full filters, FLCF scoring, template
matching, subtomogram alignment/averaging, classification) are in progress.

## Install

```bash
pip install -e .            # CPU (numpy)
pip install -e '.[gpu]'     # add cupy-cuda12x for the GPU backend
pip install -e '.[test]'    # pytest
```

Backend selection is automatic (GPU if a CUDA device is present); force it with
`STOPGAP_BACKEND=numpy` or `STOPGAP_BACKEND=cupy`.

```bash
stopgap --version           # prints the active backend + device
python -m pytest python/tests -q
```

## Layout

```
python/stopgap_py/
  backend.py        numpy|cupy selection, fp32
  constants.py      source-cited constant zoo (cardinal-trig table, motl fields, …)
  geom/euler.py     ZXZ Euler ↔ matrix (sg_euler2matrix / tom_rotatec / sg_matrix2euler)
  io/ filters/ score/ tm/ subtomo/ extract/ pca/ vmap/ tube_ps/   (M1+ rungs)
  cli.py            dispatch on the STAR data-block name (like stopgap.m)
python/tests/       parity + backend tests
parity/             oracle-dump protocol (MATLAB/MCR reference arrays)
```

## Provenance

Independent Python/CuPy implementation written from a source-level study of the
MATLAB code — no upstream source lines copied — validated for numerical parity
against a MATLAB oracle. See [`NOTICE`](NOTICE).
