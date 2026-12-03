# Datasets

Use `combined/dataset.yaml` for the current seven-class detector.

| Dataset | Train | Validation | Purpose |
| --- | ---: | ---: | --- |
| combined | 805 | 367 | Active training/evaluation |
| training | 607 | 322 | Reviewed six-class source |
| obstacles | 198 | 47 | Additional seven-class source |

Source revisions are retained because the combined rebuild uses their labels
and reviewed corrections. Duplicate labels across revisions are intentional.
The images are local; Git stores labels, manifests, split lists and review
metadata. Never delete original screenshots or overwrite the existing model.

## Commands

```bash
.venv/bin/python scripts/train.py
.venv/bin/python scripts/distance.py
.venv/bin/python scripts/prepare.py combined
```

Training uses `models/class/seed.pt` and writes a new local run. It checks
the existing combined split and its recorded hashes before fitting. The
active model is `models/class/best.pt`; training never replaces it automatically.

Rebuilding the combined dataset requires both source image folders plus the
reviewed correction files in `models/evaluation/older_train_review/`
(`group0.json`, `group1.json`, `group2.json`). Those files are local and not
tracked in Git; they are not required to train the already prepared combined
dataset. The `legacy` subcommand also needs the original recordings and their
`review.json` files. The `new` subcommand needs the local
`models/evaluation/new_sessions_review/session_*/annotations.json` files.
Keep these review files and original images; do not replace them with guessed
annotations.

Classes: blocking train, ground barrier, overhead barrier, bush, small obstacle,
pillar, ramp train. Class order is fixed. Review labels are AI-assisted drafts;
same-session frames do not establish independent generalization.

See the [previous full dataset report](https://github.com/cx-57/subway-surfers-rl/blob/cd1d105b8d918241d8132f83b651dc52e10471a4/data/README.md) for recording
IDs, old six-class measurements, annotation definitions and provenance.
