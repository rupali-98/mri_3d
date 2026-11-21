# Data exploration: MSD Task04 and MNI-HISUB25

**Research use only, not for diagnosis.**

This page explores the training data (MSD Task04, *in distribution*) and the external test data
(MNI-HISUB25, *out of distribution*) side by side, before any modelling. It covers metadata,
geometry, orientation, intensity, labels and scanner/site variation.

How it was made:
- `python -m hippo.manifest --splits data/splits.json --layout`, then `python -m hippo.cohort --exclude hres`
  (run 2026-11-20).
- The 50 MNI-HISUB25 labels at 0.4 mm were left out of the label measures. Their images are included.
- Raw numbers are in `data/cohort/` (`summary.json`, `completeness.csv`, `subgroups.csv`, `files.csv`).

Each answer is marked:
- **Verified:** measured from the file headers or voxels.
- **Sourced:** taken from the dataset paper or page. It applies to the whole dataset, not to each scan.

## At a glance

| | MSD Task04 (training) | MNI-HISUB25 (external) |
|---|---|---|
| Files analysed | 390 images, 260 labels | 150 images, 50 labels (1 mm) |
| Voxel size | 1 × 1 × 1 mm, all files | 1 mm, 0.4 mm, 0.6 mm; T2 slab 0.4 × 2 × 0.4 mm |
| Orientation | RAS (crops) | RAS (MNI), LAS (native) |
| Oblique scans | 0 | 50 native high-resolution scans (12.8°–39°) |
| Intensity scale groups | 3 (p99 ≈ 110, 900, 430,000) | 1 (p99 71–100) |
| Label vs image affine | 260/260 match | 50/50 match |
| Per-scan scanner / diagnosis | none | none (healthy, 3 T: dataset-level) |
| Used by the model | 1 mm T1 crops | 1 mm T1 in MNI only |

## 1. Is the metadata complete?

**Verified** (`completeness.csv`):

| Field | MSD Task04 | MNI-HISUB25 |
|---|---|---|
| Shape, spacing, orientation | complete | complete |
| qform code set | 650/650 | 125/200 (37.5 % missing) |
| sform code set | 650/650 | 100/200 (50 % missing) |
| Subject ID | none (files numbered 001–390) | `s01`–`s25` |
| Side (left/right) | none | in label file names |
| Site | dataset-level (Vanderbilt) | dataset-level (MNI) |
| Vendor / model | dataset-level (Philips Achieva) | 100 % missing |
| Field strength | 100 % missing | dataset-level (3 T) |
| Diagnosis | 100 % missing (cohort: healthy + psychotic disorders) | dataset-level (healthy) |
| Age, sex | 100 % missing | 100 % missing (group figures in the paper) |

- Every MNI-HISUB25 file has at least one of qform and sform set, so the orientation is never missing.
- MSD has no per-scan metadata at all. "Dataset-level" values are from the papers (**sourced**) and are
  the same for every file.

## 2. Voxel spacing (in and out of distribution)

**Verified:**
- **MSD:** all 650 files are 1 × 1 × 1 mm.
- **MNI-HISUB25:**
  - 100 files at 1 mm: T1 MNI, T1 native, and the labels;
  - 50 at 0.4 mm (T1 and T2 MNI);
  - 25 at 0.6 mm (T1 native);
  - 25 at 0.4 × 2 × 0.4 mm (T2 native slab).

The model was trained on 1 mm only. The pipeline has no resampling step, and the API accepts 0.8–1.25 mm.
The external evaluation uses the 1 mm T1 in MNI, so it matches. Any other resolution would need
resampling to 1 mm first: linear for images, nearest-neighbour for labels.

## 3. Coordinate orientation

**Verified:**
- MSD crops: RAS (650).
- MNI-HISUB25: RAS in MNI space (125), LAS in native space (75).

The pipeline reorients every image to RAS when loading (`data.base_transforms`), so the two
conventions don't reach the model.

## 4. Variation across sequences, scanners and sites

`subgroups.csv` gives these counts:

| | MSD Task04 | MNI-HISUB25 |
|---|---|---|
| Sequence | T1w 390 | T1w 100, T2w 50 |
| Site | Vanderbilt (1 site) | MNI (1 site) |
| Vendor / model | Philips Achieva (sourced) | unknown |
| Field strength | unknown | 3 T (sourced) |
| Space | crops | MNI 75 images, native 75 |

- **A per-scanner or per-hospital subgroup analysis isn't possible.** Each dataset is one site, and
  neither gives the scanner per scan.
- Scanner and site differences therefore show up only *between* the two datasets, as differences in
  intensity scale, field of view and labelling protocol (sections 6–8).
- A real subgroup analysis needs a multi-site dataset with scanner metadata, e.g. EADC-ADNI HarP:
  3 vendors, 1.5 and 3 T.

## 5. Class balance

This is segmentation, so there are no classification classes. Labels are balanced across scans, but
each scan is dominated by background (**verified**):

| | MSD Task04 | MNI-HISUB25 (1 mm) |
|---|---|---|
| Labels with every class present | 260/260 | 50/50 |
| Share of foreground voxels | anterior 52 %, posterior 48 % | CA1–3 61 %, subiculum 28 %, CA4–DG 10 % |
| Foreground fraction of the volume | 3.8–7.5 % (median 5.3 %) | median 0.05 % (whole brain) |
| Left / right | unknown | 25 / 25 |

- The MSD crops are about 95 % background, which is why the model is trained with a Dice-based loss.
- On MNI-HISUB25 the model sees a 48 × 56 × 56 mm atlas box, not the whole brain. The 0.05 % is for the
  full MNI volume.
- MSD has 390 files but probably 195 people (one left and one right each; not documented).

## 6. Intensity range and normalisation

**Verified** (`intensity.png`):

![Raw intensity range per image](figures/data_exploration/intensity.png)

- **MSD has three intensity scales:**
  - 90 scans with p99 ≈ 84–146;
  - 246 scans with p99 ≈ 527–1,385;
  - 54 scans with p99 ≈ 300,000–510,000.

  The highest p99 is 6,066 times the lowest.
- **MNI-HISUB25 is on one scale:** p99 71–100, rescaled to about 0–100. Median p99 is 100 for T1 and
  79 for T2. One file, `s20_t1w_hires_defaced_MNI`, has a minimum of −0.00003 (a rounding effect,
  harmless).

**Normalisation:** the model uses a per-scan z-score over the non-zero voxels (`normalize: zscore`).
This is required: without it (`no_norm`) the model fails on MSD's highest scale group, and the external
Dice falls from 0.811 to 0.740.

Options if this were not enough:
- clip at the 0.5th and 99.5th percentiles before the z-score (bright outliers);
- N4 bias-field correction (uneven brightness across a whole head);
- histogram matching to the training data (only if the z-score fails).

## 7. Where the labels sit

**Verified** (`label_placement.png`):

![Where the label sits in its volume](figures/data_exploration/label_placement.png)

- **MSD:** the hippocampus is near the centre of every crop. Its centre is at 0.43 / 0.53 / 0.43 of the
  crop along x / y / z, varying by only 0.02–0.03. Median margins to the crop edge are 5–7 mm on each
  side. The smallest margin is 3 mm (12 labels), and no label touches the edge.
- **MNI-HISUB25 (whole brain, MNI):**
  - The two hippocampi sit at x ≈ 0.37 and 0.63 (left and right), y ≈ 0.48 and z ≈ 0.31.
  - Across the 25 people, the label centre varies by only 1.2–1.6 mm per side in MNI space. Mean
    centre: left (−25.9, −22.8, −13.3) mm, right (25.9, −21.3, −13.9) mm.
- **What it means for the model:**
  - MSD crops are tight boxes centred on the label's bounding box.
  - The external atlas box is larger (48 × 56 × 56 mm vs about 35 × 50 × 35 mm) and is centred on the
    atlas centre of mass. That puts the hippocampus about 2.5–3 mm high in the box.
  - This placement difference is part of the external gap. Moving the box 5 mm changed external Dice
    by about ±0.03 ([external_validation.md](external_validation.md)).

## 8. Voxel sizes and image shapes

**Verified** (`geometry.png`):

![Voxel size and image shape per image](figures/data_exploration/geometry.png)

- **Left panel:** all files lie on the isotropic line except the 25 native MNI-HISUB25 T2 slabs
  (0.4 × 2 × 0.4 mm: finest 0.4 mm, coarsest 2 mm). They are the only anisotropic scans, the kind
  typical of clinical coronal acquisitions.
- **Right panel:** MSD crops are about 0.05 million voxels, in 336 different shapes from 30 × 40 × 24 to
  43 × 59 × 47. MNI-HISUB25 whole-brain volumes are 9–110 million voxels, in 11 shapes. The T2 slab
  covers only 38–60 slices, so its long side is up to 13× its short side.

## 9. Do images and masks share the same affine?

**Verified:** every label was compared with its own image (affine within 0.001 mm, same shape):
- MSD: 260 of 260 match.
- MNI-HISUB25: 50 of 50 match (1 mm labels on the 1 mm MNI T1).

The affines of the two datasets are not meant to match each other (crops vs MNI space). Predictions are
saved with the affine of the image they were made on, so they line up with the scan by world position.

## 10. Oblique acquisitions

**Verified:**
- **MSD and all MNI-space files:** 0° (axis-aligned). No file has a qform and sform that disagree.
- **MNI-HISUB25 native high-resolution scans are oblique** (50 files):
  - T1 at 0.6 mm: 12.8° in all 25 subjects;
  - T2 slab: 20°–39° per subject, i.e. coronal slices tilted along the hippocampus's long axis.

  The native 1 mm T1 is not oblique.

None of the oblique files is used: the model only sees the 1 mm MNI T1. Using them would need
resampling to an axis-aligned 1 mm grid. Reorienting to RAS does not remove a tilt.

## 11. Are labels or diagnoses tied to one scanner or field strength?

- **Each dataset comes from a single site**, flagged by `hippo.cohort`: MSD only from Vanderbilt,
  MNI-HISUB25 only from MNI.
- The internal vs external gap (MSD test whole Dice 0.897 vs external 0.811, single run) therefore mixes
  four effects that can't be separated:
  - scanner and site;
  - population (MSD includes people with psychotic disorders; MNI-HISUB25 is healthy);
  - labelling protocol (MNI-HISUB25 includes the subiculum);
  - box placement (section 7).
- **Diagnosis vs scanner** can't be checked: MSD gives no diagnosis per scan. This matters most for
  classification, where a model could learn the scanner instead of the disease.

## Problems found

| File(s) | Severity | Note |
|---|---|---|
| `labelsTr/hippocampus_003`, `hippocampus_243` | low | Labels stored as float32. The values are still 0/1/2; the loader handles it |
| 12 macOS metadata files (`._*`, `.DS_Store`) in `Task04_Hippocampus/`, 2 in `mri_dataset/` | low | Not data; can be deleted |
| `s01_hippolabels_hres_R_MNI.nii` and `.nii 2` | low | Uncompressed copies of the `.gz` (221 MB each). Your decision |
| 50 native high-resolution MNI-HISUB25 scans | info | Oblique and/or anisotropic; not used |
| MSD leak groups across splits | known limitation | 22 possible left/right pairs span test and train (documented in the README) |

## Not covered

- The 50 MNI-HISUB25 labels at 0.4 mm were excluded from the label measures. Run `hippo.cohort`
  without `--exclude` to add them.
- Per-scan scanner, age, sex and diagnosis don't exist for either dataset. A `--metadata` CSV would add
  them if a source is found.
