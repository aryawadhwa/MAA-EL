# Background Removal in Surveillance Video (AI255TBC · Topic #1, Unit I)

First-principles Python + NumPy implementation and comparative benchmark of low-rank background
subtraction by projecting stacked video frames $X \in \mathbb{R}^{(HW)\times T}$ onto the top-$k$
left singular subspace $U_k$:

$$B = U_k (U_k^\top X), \qquad R = X - B, \qquad \hat{M} = \mathbb{I}(|R| > \tau).$$

## Core Methods Built from Scratch (`src/`)

Every core algorithm uses only elementary NumPy array and matrix-multiply operations (zero calls to
`np.linalg.svd`, `np.linalg.qr`, `np.linalg.eigh`, SciPy, or scikit-learn—those libraries are
called only inside `tests/` and validation checks):

- **Full SVD** (`src/linalg.py`, `src/methods.py`): Chan's R-SVD (thin Householder QR) +
  Householder bidiagonalization + implicit-shift Golub–Kahan QR.
- **Randomized SVD** (`src/methods.py`): Halko–Martinsson–Tropp Gaussian sketch, stabilized
  Householder QR power steps, and small-matrix SVD.
- **Power Iteration + Deflation** (`src/methods.py`): Sequential power iteration on $X^\top (X v)$
  with convergence tolerance `tol` and Hotelling deflation.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Check a CDnet sequence

```bash
python check_sequence.py data/cdnet2014/highway --start 470 --end 471
```

The shape check accepts any extracted sequence folder. It selects the intersection
of the inclusive frame range and the sequence's temporal ROI. Omit either bound
to use the corresponding edge of the ROI or available frames.

## One-Command Reproduction

Run all validation checks, method comparisons, log–log scaling sweeps (frame count and resolution),
stress tests, LaTeX tables (`outputs/tables/*.tex`), and plots (`outputs/figures/*.png`):

```bash
python run_all.py
```

By default `run_all.py` automatically uses any extracted CDnet 2014 sequence found in
`data/cdnet2014/<sequence>/`, or you can specify one explicitly:

```bash
python run_all.py --cdnet-dir data/cdnet2014/highway --k 3 --threshold 0.10 --seed 42
```

*(If `data/cdnet2014/` is empty, `run_all.py` runs on the built-in synthetic benchmark and prints a
reminder to download CDnet 2014 for final real-data results. See `data/README.md`.)*

## Live Demo

```bash
# On CDnet 2014 sequence
python -m src.demo --cdnet-dir data/cdnet2014/highway --method randomized_svd --k 3

# On your own phone video
python -m src.demo --video data/videos/corridor.mp4 --method randomized_svd --k 3 --save-video outputs/demo.mp4
```

## Running Tests

```bash
pytest -v
```

## LaTeX Deliverables (`latex/`)

Structural `.tex` templates (compile on Overleaf or locally with `pdflatex` + `bibtex`):
- `latex/progress_note/main.tex` — Review 1 progress note (2–3 pages)
- `latex/progress_note/slides.tex` — Review 1 Beamer deck (8–10 slides)
- `latex/report/main.tex` — Review 2 final report (10–15 pages)
- `latex/report/slides.tex` — Review 2 Beamer deck (12–15 slides)
- `latex/contribution_statement.tex` — Signed 1-page team contribution statement

## Repository Layout

```text
src/
  linalg.py        # Pure-NumPy Householder QR and Golub-Kahan SVD
  methods.py       # Full SVD, Randomized SVD, Power Iteration, projection/residual
  data.py          # CDnet 2014, OpenCV video, and synthetic sequence loaders
  metrics.py       # Precision, recall, F1-score, subspace projector error
  experiments.py   # Validation, scaling sweeps, stress tests, CSV/TeX/PNG generation
  demo.py          # Live side-by-side background/foreground demo
tests/             # Unit and validation tests against SciPy & scikit-learn
latex/             # Structural LaTeX & Beamer skeletons
run_all.py         # Single-command experiment & figure/table generator
AI_USE_LOG.md      # Mandatory AI-use tracking table
```
