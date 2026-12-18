# Low-Rank Background Removal (SVD vs Randomized SVD vs Power Iteration) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible, first-principles Python + NumPy codebase, validation suite, log-log scaling/stress-test benchmark, live demo, and structural LaTeX templates for AI255TBC Topic #1 (Unit I).

**Architecture:** All core algorithms (`householder_qr`, `golub_kahan_svd`, `full_svd_subspace`, `randomized_svd_subspace`, `power_iteration_subspace`) use only basic NumPy array/matmul operations (`np.linalg.svd`/`qr`/`eigh`, `scipy`, and `sklearn` appear exclusively in `tests/` and validation checks). A uniform evaluation pipeline measures pixel-level F1-score, subspace error, and runtime on CDnet 2014 sequences (plus a synthetic ground-truth generator and phone-video live demo).

**Tech Stack:** Python 3.12, NumPy, Matplotlib, OpenCV (`cv2`), Pillow (`PIL`), SciPy & scikit-learn (validation only), pytest, LaTeX/Beamer skeletons.

## Global Constraints
- Core algorithms must be implemented from first principles in Python + NumPy; library SVD/QR/eigensolvers are used strictly to validate outputs on small cases.
- Every method runs on the same data with consistent stopping rules, projection (`B = U_k (U_k^T X)`), residual (`R = X - B`), and F1 metric.
- Timing complexity across >= 5 problem sizes on log-log axes with fitted slope vs theoretical Big-O slope.
- Stress tests must include at least one mathematically explainable failure case (e.g., spectral gap collapse / poor initialization / noise floor).
- Fixed random seeds, `requirements.txt`, and `README.md` regenerating every figure and table via one command (`python run_all.py`).
- Respect AI-tool policy: no AI-written report prose, derivations, or fabricated numbers/interpretations; structural `.tex` skeletons and `AI_USE_LOG.md` only.

## Review Focus
- Zero, rank-deficient, wide (`m < n`), and repeated-singular-value matrices in `golub_kahan_svd` (bulge-chase zero-diagonal deflation).
- CDnet 2014 labels `85` (outside ROI) and `170` (unknown motion) must be excluded from F1 denominators, and `temporalROI.txt` frame ranges honored.
- Power iteration convergence on small singular gaps (`sigma_2 / sigma_1 -> 1`) or orthogonal initial vector (`v_0 _|_ v_1`) must terminate cleanly at `max_iter` without NaNs.
- Memory-safe projection `U_k @ (U_k.T @ X)` instead of forming dense `m x m` projector `U_k @ U_k.T`.
- `run_all.py` must run cleanly out-of-the-box on built-in synthetic data when `data/cdnet2014/` is absent, and automatically use CDnet 2014 when provided.

---

### Task 1: Pure-NumPy Linear Algebra Core (`src/linalg.py`)
- **Files:** `src/__init__.py`, `src/linalg.py`, `tests/test_linalg.py`
- **Produces:** `householder_qr(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]`, `golub_kahan_svd(A: np.ndarray, tol: float = 1e-12, max_sweeps: int = 80) -> tuple[np.ndarray, np.ndarray, np.ndarray]`
- TDD cycle: test thin QR orthogonality/reconstruction -> implement `householder_qr`; test SVD on tall/wide/square/rank-deficient/repeated-sigma/zero matrices against `np.linalg.svd` -> implement `golub_kahan_svd` (Chan's R-SVD + Householder bidiagonalization + implicit-shift Golub-Kahan QR).

### Task 2: Three Top-k Subspace Background-Removal Methods (`src/methods.py`)
- **Files:** `src/methods.py`, `tests/test_methods.py`
- **Produces:** `SubspaceResult`, `full_svd_subspace(X, k)`, `randomized_svd_subspace(X, k, oversampling=5, n_iter=2, seed=42)`, `power_iteration_subspace(X, k, max_iter=200, tol=1e-6, seed=42, init_vectors=None)`, `separate_background_foreground(X, U_k, threshold)`
- TDD cycle: test each method against `scipy.linalg.svd` and `sklearn.utils.extmath.randomized_svd` on small synthetic matrices, verify subspace projector closeness `||U_k U_k^T - U_ref U_ref^T||_F`, shared orthogonal projection `X - U_k (U_k^T X)`, and poor-init / zero-matrix handling.

### Task 3: CDnet 2014, Video, Synthetic Loaders & F1 Metrics (`src/data.py`, `src/metrics.py`)
- **Files:** `src/data.py`, `src/metrics.py`, `tests/test_data.py`
- **Produces:** `VideoSequence`, `load_cdnet_sequence(seq_dir, max_frames=None, resize_hw=None, use_temporal_roi=True)`, `load_video_file(video_path, max_frames=120, stride=1, resize_hw=None)`, `generate_synthetic_sequence(height=48, width=64, n_frames=60, bg_rank=2, noise_std=0.01, seed=42, tail_decay=None)`, `compute_foreground_metrics(pred_mask, gt_mask, valid_mask)`, `compute_subspace_error(X, U_k)`
- TDD cycle: test CDnet fixture with `temporalROI.txt`, `ROI.bmp`, and `0/50/85/170/255` labels; test F1/precision/recall edge cases (all-negative, empty valid mask); test synthetic data rank/mask properties.

### Task 4: Reproducible Benchmark, Log-Log Complexity, and Stress-Test Pipeline (`src/experiments.py`, `run_all.py`)
- **Files:** `src/experiments.py`, `run_all.py`, `tests/test_experiments.py`
- **Produces:** `fit_log_log_slope(sizes, times)`, `run_validation_suite()`, `run_method_comparison(...)`, `run_scaling_study(...)`, `run_stress_tests(...)`, `run_all.py` CLI generating CSVs, LaTeX tabular fragments (`outputs/tables/`), and PNG plots (`outputs/figures/`).
- TDD cycle: test log-log OLS slope recovery on synthetic quadratic/linear curves, test end-to-end deterministic output with fixed seed in a temporary output dir.

### Task 5: Live Demo, Structural LaTeX/Beamer Skeletons, and Repo Docs (`src/demo.py`, `latex/`, `README.md`, `AI_USE_LOG.md`)
- **Files:** `src/demo.py`, `latex/progress_note/main.tex`, `latex/progress_note/slides.tex`, `latex/report/main.tex`, `latex/report/slides.tex`, `latex/contribution_statement.tex`, `latex/references.bib`, `README.md`, `AI_USE_LOG.md`, `data/README.md`
- Verify `demo.py --headless --save-preview ...` works cleanly on synthetic and video inputs, verify `pytest` passes 100%, and verify `python run_all.py` regenerates all outputs cleanly.
