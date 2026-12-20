# AGENTS.md

Instructions for AI coding assistants (Claude, ChatGPT, Copilot, Gemini, etc.) working in this repository.

Project: **Topic 1, Background removal in surveillance video**, for Mathematical Algorithms for AI (AI255TBC), Semester V, CSE (AI & ML), Experiential Learning component. Read the AI-use policy below before doing anything.

## What this project is

Stack video frames as columns of a matrix `M` (pixels x frames). The static background is low-rank; moving objects are the residual.

- Background: `L = U_k U_k^T M`
- Residual: `F = M - L`
- Foreground mask: pixels where `|F| > threshold`

The three methods to build and compare, all of which find the top-k singular subspace `U_k`:

1. **Full SVD** (exact reference).
2. **Randomized SVD** (random sketch `Y = M Ω`, QR, small SVD; optional power iterations and oversampling).
3. **Power iteration** (block power / subspace iteration with re-orthonormalisation).

There is **no model training** in this project. These are linear-algebra computations. No GPU, Kaggle account or ML framework is needed. A normal laptop is enough if frames are downscaled (e.g. 160x120 grayscale).

## Data

- CDnet 2014 (changedetection.net): download only the sequences needed. Includes ground-truth masks.
- Optionally our own phone video of a campus corridor. If used, document camera setup, frame rate, and how ground-truth masks were made.
- Never commit large raw data. Provide a download script and instructions in `data/`.

## Metrics and experiments

- **Accuracy:** foreground F1-score against ground truth, for several values of k.
- **Speed:** wall-clock time vs problem size (frame count and resolution), at **least five sizes**, on **log-log axes**, with the fitted slope compared to theory.
- **Theoretical cost to state (m x n matrix, rank k):** full SVD about O(mn·min(m,n)); randomized SVD about O(mnk); power iteration O(mnk) per sweep times the number of sweeps. Also state memory.
- **Stress tests:** k too small or too large, noise, illumination change, camera shake, slow or stopped objects absorbed into the background, number of power iterations, oversampling.
- **At least one failure case** explained mathematically (for example, moving objects contaminating the learned subspace, which is why plain SVD/PCA is not robust and Robust PCA exists; or slow convergence when singular values are close).
- All methods use the same data, same stopping rules, same metric, same mean-centering choice (decide once and apply to every method).

## Engineering requirements

1. **Build from first principles** in Python with NumPy. The three methods above must be our own code. Basic NumPy operations (matmul, QR) may be used inside them.
2. **Libraries allowed only** for: video loading and decoding (OpenCV), computing F1, plotting, and **validation** (`numpy.linalg.svd`, `scipy.sparse.linalg.svds`) on small matrices. Whether `numpy.linalg.svd` may serve as our "full SVD" method is an open question for the instructor; until answered, do not assume it counts.
3. **Validate** every from-scratch routine against a library on a small case (compare singular values and subspace angles), as a test in `tests/`.
4. **Reproducible:** fixed random seeds set in one place, pinned `requirements.txt`, and a `README.md` with one command (e.g. `make all` or `python run_all.py`) that regenerates every plot and table.

## AI-use policy (non-negotiable — Chat-Only / No File Edits)

**Allowed (chat-only)**
- Debugging and explaining error messages in chat.
- Explaining library behaviour or a mathematical concept a member is studying.
- Reviewing code or LaTeX that a member wrote and pointing out bugs, edge cases, or mathematical errors in chat.

**Not allowed**
- Creating, editing, or deleting any code, test, experiment, or document file (`src/`, `tests/`, `experiments/`, `run_*.py`, `report/`, `slides/`, `*.tex`, etc.). Team members must write and edit all implementation, test, and LaTeX files themselves.
- Running `git commit`, `git merge`, `git rebase`, or `git push` (every commit must be authored and pushed by a human team member).
- Writing or drafting the report, slides, progress note or any derivation.
- Interpreting experimental results for the team.
- Generating, altering, estimating or tidying any number, plot or table. All figures and tables must come from code the team ran.

**Rules for the agent**
1. **Strict chat-only mode:** Never create, modify, or delete project code, tests, scripts, or LaTeX files (and never paste full drop-in solutions for a member to blindly copy). Provide explanations, diagnosis, and small conceptual/pseudocode hints in chat so the member implements and tests the code themselves.
2. **No git history writes:** Never stage, commit, merge, or push changes; leave all git commits and pushes to the team members.
3. If asked for something in the "not allowed" list, decline, say why, and offer a permitted alternative (explain the concept, point out where a member's own code or derivation seems wrong without rewriting it).
4. Keep explanations small, clear and grounded in the math. Any member may be asked in the viva to explain any line.
5. Never fabricate results, benchmark numbers, citations or dataset statistics.
6. After any session where guidance was used, remind the member to add a row to `AI_USE_LOG.md`.
7. If unsure whether a request crosses the line, treat it as not allowed, ask what the member is trying to learn or fix, and steer toward explanation and debugging.

### AI-use log

Maintain `AI_USE_LOG.md` with one row per use:

| Date | Member | Tool | What was asked | What was kept |
|------|--------|------|----------------|---------------|

Undisclosed AI use costs the team the marks for that component.

## Suggested repository layout

```
.
├── AGENTS.md
├── AI_USE_LOG.md
├── README.md
├── requirements.txt
├── Makefile                # or run_all.py: one command regenerates everything
├── src/
│   ├── data.py             # load video, grayscale, downscale, build M
│   ├── full_svd.py         # full SVD projection
│   ├── randomized_svd.py   # randomized SVD
│   ├── power_iteration.py  # block power iteration
│   └── metrics.py          # F1, subspace angle, timing helpers
├── experiments/            # accuracy, timing (5+ sizes), stress tests
├── tests/                  # validation against library results on small matrices
├── data/                   # download scripts and instructions only
├── results/                # generated tables and plots (regenerable)
├── report/                 # LaTeX report (PDF + source)
└── slides/                 # Beamer slides (PDF + source)
```

## Coding conventions

- Python 3, NumPy for all core numerics. Type hints, and docstrings stating the math (equation, array shapes, complexity).
- One function per method with a shared interface, e.g. `top_k_subspace(M, k, **opts) -> U_k`, so methods are interchangeable in the comparison harness.
- No hidden global state. Seeds, k, tolerances and iteration counts are explicit arguments.
- Timing: `time.perf_counter`, warm up first, repeat several times, report the median and spread.
- Save every figure and table from code into `results/`. Never hand-edit outputs.
- Small, frequent commits with meaningful messages. Every member needs visible commits.
- Keep memory in mind: use float32 where sensible, downscale frames, and cap the largest test size to what a laptop can hold.

## Documents

- **LaTeX only** for the progress note, report (10-15 pages) and Beamer slides (12-15 slides for the final review). Canva, PowerPoint and Keynote are not accepted.
- Agents must not write prose, derivations or results for these. Agents may help fix LaTeX compile errors and formatting problems.
- Cite everything: papers, code, datasets, tutorials. Uncited copied code scores zero for that component.

Key references to read and cite:
- Candès, Li, Ma, Wright, "Robust Principal Component Analysis?", J. ACM 58(3), 2011 (arXiv 0912.3599).
- Halko, Martinsson, Tropp, "Finding Structure with Randomness", SIAM Review 53(2), 2011 (arXiv 0909.4061).

## Derivations the report must contain (written by the team, in our own notation)

- Why a static-camera video gives a low-rank background matrix, and the M, L, F setup.
- The SVD and why truncation gives the best rank-k approximation (Eckart-Young); projection onto `U_k`.
- Full SVD: how it is computed, time and memory.
- Randomized SVD: sketch, QR, small SVD, why it captures the dominant subspace, oversampling, power iterations, cost.
- Power iteration: why it converges to top singular vectors, convergence rate via singular-value gaps, cost per sweep.
- Name the syllabus unit (Unit I) and the concepts used.

## Deliverables

- **Review 1 (15 Dec 2026): already passed.** Confirm status with the instructor, Dr. Arulalan Rajan.
- **Final submission: 14 Jan 2027.** Code, 10-15 page LaTeX report, 12-15 slide Beamer deck, repo with README and requirements.txt, complete AI-use log, one-page signed contribution statement.
- **Review 2: 16 Jan 2027.** Live demo on real data, comparison table (error, measured time, theoretical complexity, memory), log-log timing plots with fitted slopes, stress tests including one explained failure, a recommendation with conditions, individual viva.

## Open questions for the instructor

1. Does `numpy.linalg.svd` count as our own "full SVD", or must we implement it?
2. May we add one off-the-shelf baseline (e.g. OpenCV MOG2) to the F1 table as a reference only?
3. Current status of Review 1 materials.
