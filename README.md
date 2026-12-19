# Background Removal in Surveillance Video (AI255TBC)

This project compares full SVD, randomized SVD, and power iteration for
separating a static background from moving objects in surveillance video.

The team will write the algorithms, data loaders, metrics, tests, experiment
runner, and demo. See [AGENTS.md](AGENTS.md) for the requirements, deliverables,
and AI-use policy.

## Setup

```bash
python -m pip install -r requirements.txt
```

See [data/README.md](data/README.md) for dataset placement. The local dataset
archive and extracted sequences are ignored by Git.

## Project files

- `src/` holds the Python package and the blank `full_svd.py` starting file.
- `tests/` is reserved for the team's validation tests.
- [latex/references.bib](latex/references.bib) holds the existing bibliography.
- [AI_USE_LOG.md](AI_USE_LOG.md) records AI assistance.
