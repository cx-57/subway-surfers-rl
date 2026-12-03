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
.venv/bin/python scripts/distance_map.py
.venv/bin/python scripts/prepare_data.py combined
```

Training uses `models/7class_seed/best.pt` and writes a new local run. It checks
the existing combined split and its recorded hashes before fitting. The
active model is `models/7class/best.pt`; training never replaces it automatically.

Rebuilding the combined dataset requires both source image folders plus the
reviewed correction files in `models/evaluation/older_train_review/`. This is
not required merely to train an already prepared combined dataset.
The `legacy` and `new` subcommands rebuild the source revisions and require
their original local recordings and annotation files.

Classes: blocking train, ground barrier, overhead barrier, bush, small obstacle,
pillar, ramp train. Class order is fixed. Review labels are AI-assisted drafts;
same-session frames do not establish independent generalization.

See the [previous full dataset report](https://github.com/cx-57/subway-surfers-rl/blob/cd1d105b8d918241d8132f83b651dc52e10471a4/data/README.md) for recording
IDs, old six-class measurements, annotation definitions and provenance.
