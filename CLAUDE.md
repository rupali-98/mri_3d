# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Hippocampus segmentation and volumetry on 3D T1 MRI. A MONAI 3D U-Net is trained on MSD Task04 (labels 0 = background, 1 = anterior, 2 = posterior) and scored with Dice and NSD (1 mm). It is also checked on an external dataset (MNI-HISUB25), served through an API, and shown in Streamlit pages. **Research use only, not for diagnosis.** Keep that line in user-facing text.

Dated results, experiment history and past decisions are in `.claude/project_history.md`. Read it when a task touches an earlier experiment or decision.

## Working with this user

- **Give pipeline commands, don't run them.** The user runs every `hippo.*` pipeline command: train, evaluate, external, compare, results, errors, visualize, manifest, cohort. That includes full-data passes into the scratchpad. Print the exact command instead. Running `python -m pytest -q` and quick checks on a few files is fine.
- The user also runs all `gcloud` commands. Ask before uploading any data. Don't download datasets; give the link.
- Don't commit, restore or reset git unless asked. The working tree usually has uncommitted work.
- Keep searches inside the project folder. Never change raw data in `data/`.
- Explain results in plain words, with numbers (Dice, p-values, case names), and say what was and wasn't verified.

## Environment

- macOS on Apple Silicon. Use the native venv, not Docker: Docker on macOS can't use the GPU (MPS). `defaults.pick_device()` tries cuda, then mps, then cpu.
- Venv: `.venv` (Python 3.11, uv). Run `.venv/bin/python -m ...` from the project root with `PYTHONPATH=src`.
- `requirements.txt` is the full stack. The smaller `requirements-*.txt` files are for the Docker images: `-api` has no viewers, `-webapp` has no torch. `anywidget` and `kaleido` aren't installed.
- Docker layout: `frontend/`, `backend/`, `model-service/` and `compose.yaml` (`docs/docker.md`). Cloud Run (europe-west1) uses `deploy/cloudbuild*.yaml` (`docs/deployment.md`). Secrets stay out of images and git, and the bucket stays private.

## Commands

```bash
python -m hippo.data [--folds 5]                        # download MSD, data/splits.json (+ data/folds/)
python -m hippo.explore                                 # MSD QC -> data/explore/
python -m hippo.manifest --splits data/splits.json --layout   # integrity + leak check -> data/manifest/
python -m hippo.cohort [--exclude hres] [--metadata FILE]      # data exploration -> data/cohort/
python -m hippo.clean                                   # cleaned labels -> data/clean/
python -m hippo.train --config configs/baseline.yaml [--fold 0] [--epochs 5] [--resume]
python -m hippo.evaluate --run runs/baseline            # metrics_test.csv, summary_test.json
python -m hippo.external --src data/mri_dataset --run runs/baseline [--largest-piece] [--resolution hres [--resample linear|bspline|area]]
python -m hippo.predict --run runs/baseline             # imagesTs masks, no scoring
python -m hippo.compare runs/baseline runs/clean_labels # paired Wilcoxon
python -m hippo.results --experiment runs/baseline      # fold table + Bland-Altman; --ablation for MLflow table
python -m hippo.errors --run runs/baseline              # worst 10, error buckets
python -m hippo.metrics_plot --runs runs/baseline ...   # figures; README figure commands are in its docstring
python -m hippo.visualize --case hippocampus_135 --run runs/baseline --save-nifti
python -m hippo.package_model --experiment runs/baseline --src data/mri_dataset --single   # -> deploy/model/
PYTHONPATH=src uvicorn hippo.api:app --port 8000
streamlit run streamlit_dashboard/compare_slices.py     # local research viewer
mlflow ui --backend-store-uri sqlite:///runs/mlflow.db --port 5001   # 5000 is taken by macOS AirPlay
scripts/run_cv.sh [config] [name]                       # 5-fold CV (DRY_RUN=1 prints only)

python -m pytest -q                                     # all tests, ~10 s
python -m pytest -q tests/test_cohort.py::test_exclude_skips_files   # one test
```

- `tests/conftest.py` puts `src/` on the path and sets `HIPPO_MLFLOW=0`. `tests/synthetic.py` builds a small fake MSD dataset, so the whole pipeline runs in seconds.
- There is no linter config. CI (`.github/workflows/tests.yml`) runs pytest on CPU.
- The data dir comes from the first of: `--data-dir`, `HIPPO_DATA_DIR`, `hippo.conf` / `~/.hippo.conf`, `data`. `train` saves it into the run folder.

## Architecture

- **One run folder, its own preprocessing.**
  - `hippo.train` writes `runs/<name>/` (`config.yaml`, `best.pt`, `last.pt`, `history.json`).
  - Every later step takes `--run` and rebuilds that run's transforms from its own `config.yaml`, through `data.base_transforms(normalize)`: load, RAS, z-score over non-zero voxels, pad to a multiple of 8. The steps are `evaluate`, `external`, `predict`, `visualize`, `errors` and the Streamlit page. New config keys are read with `.get(key, default)`, so old runs still load.
  - `best.pt` is picked by the mean of anterior and posterior validation Dice.
- **Ensembles:** `ensemble.load()` makes `<exp>/ensemble/` (`members.json` → `../fold0` …) act as one model.
- **Outputs and analysis:**
  - Outputs are `metrics_<split>.csv` / `summary_<split>.json` and `external/metrics_external.csv`.
  - Readers of these files: `compare`, `results`, `metrics_plot` and `errors`.
  - `tracking.py` links each run folder to one MLflow run in `runs/mlflow.db`.
- **External data:**
  - `external.py` cuts a 48×56×56 mm box around the SPAM atlas centre from whole-brain MNI scans into `data/external/`.
  - It scores the whole hippocampus only (pred > 0 vs label > 0), because the external labels are subfields, not anterior/posterior.
- **Serving:**
  - `package_model` writes `deploy/model/`, and `register_model` logs it to MLflow, with artifacts in GCS. The production alias is `champion`.
  - `model_catalog` writes a readable catalogue to the bucket.
  - `api.py` (FastAPI) loads one or more packages.
  - `streamlit_dashboard/upload_page.py` is the cloud page. It calls the API through `api_client.py` and must not import torch.
  - `compare_slices.py` is the local research page. It predicts in-process with `slices.py`, and changes to the upload page must not affect it.
- **Data audit:** `manifest.py` writes `data/manifest/`, then `cohort.py` writes `data/cohort/`. The training pipeline doesn't read their output yet.
- **Skills** (user-level since 2026-11-20, in `~/.claude/skills/`, shared by all projects):
  - `readme-writer/`: README rules.
  - `data-ingestion/`: manifest procedure, plus Table 1 of external datasets in `references/external_datasets.md`.
  - `data-exploration/`: the 11-question checklist.

## Data

- **MSD** `data/Task04_Hippocampus/`:
  - `imagesTr/`, `labelsTr/`, `imagesTs/` (no labels), named `hippocampus_NNN.nii.gz`.
  - 1 mm RAS crops of about 35×50×35 voxels.
  - Three intensity scales (p99 about 100, 1,000 and 400,000), so z-score is required.
  - No per-scan metadata.
  - Files `2k-1` and `2k` may be one person's left and right side.
- **External** `data/mri_dataset/s01–s25/`:
  - whole-brain MNI T1/T2 (1 mm, and `hres` at 0.4 mm);
  - `_L`/`_R` label files with subfields 1 ≈ CA1-3, 2 ≈ subiculum, 3 ≈ CA4-DG (inferred, not documented);
  - SPAM atlas maps.
- OVAL is MSD's source cohort, so it must never be used as an external test set.
- Predictions are uint8 NIfTI saved with the affine of the image they were made on.

## Fixed decisions (don't change unless the user asks)

- **Splits:** keep the file-level split, a documented leak (22 of 39 test cases may have their partner in train). Don't switch to subject splits or retrain.
- **Largest piece** post-processing is opt-in only: `--largest-piece`, the API's `largest` flag, the Streamlit checkbox. Never apply it to in-distribution (MSD) results.
- **External predictions:** don't shift them, and don't re-centre the box tuned on the external data. Fine-tuning on external labels is deferred; don't propose it.
- **HD95** stays out of the README, `docs/results.md` and `docs/methods.md`. The code still computes it.
- **README:**
  - It names the 3D U-Net single run as the main model. The deployed `champion` is the 5-fold ensemble.
  - User-facing text says "3D U-Net", not "baseline".
  - Keep the numbers the same in the README and `docs/`, and keep `docs/external_validation.md` in sync.
  - README figures use test cases, not training cases.
- **What not to add:** no Jupyter notebooks. Don't extend or suggest `archive/` (`render3d.py`, `shift.py`, external analyses).

## Viewer conventions (`slices.py`)

- 3D Slicer-style views: axial, coronal and sagittal, each with its own slider.
- Radiological orientation: the patient's right is on the screen's left, and every view has edge letters. Pixels are square in mm.
- Colours:
  - anterior orangered, posterior steelblue;
  - CA1-3 gold, subiculum mediumseagreen, CA4-DG orchid;
  - errors: green correct, yellow wrong part, blue missed, red extra.
- Whole brains aren't shown in the page; point the user to ITK-SNAP or 3D Slicer.

## Code style

- Every module starts with a docstring: what it does, its outputs, and `Usage:` lines. Keep it current.
- Short functions with one-line docstrings. Comments say why, not what. Use plain names and British spelling ("colour").
- Settings live in `configs/*.yaml`, with a comment per key. An experiment is a copy of `baseline.yaml` with a different `out_dir` and one changed setting.
- Every change gets a test in `tests/test_<module>.py`. Then run `python -m pytest -q`.
