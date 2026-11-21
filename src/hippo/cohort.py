"""Explore every dataset in the manifest together: metadata, geometry, intensities, labels, subgroups.

Reads the manifest written by `hippo.manifest` (one row per file) and answers the data-exploration
checklist across the training data and the external datasets:

- metadata completeness: missing values per field and dataset (header fields + scanner/site metadata)
- voxel spacing, image shapes, isotropic vs anisotropic, orientation codes
- affine checks: label vs its image (same grid?), qform vs sform, oblique acquisitions (degrees)
- intensity range per file and per scale group, with a normalisation proposal
- labels: voxels per value (class balance), position of the label in the volume (relative and margins
  in mm), centroid in world mm for template-space data
- subgroups: counts by site, vendor, model, field strength, sequence, diagnosis, side; a flag when a
  label or diagnosis comes from a single vendor or field strength (confounding)

Scanner metadata isn't in NIfTI headers. It comes from DATASET_METADATA (dataset-level facts from the
dataset papers) and, per file, from an optional --metadata CSV (columns: subject_id or path, plus any of
METADATA_FIELDS), which overrides the dataset-level values.

Outputs in data/cohort/ (raw data only read):
    files.csv          one row per image/label with the measurements
    completeness.csv   missing values per dataset and field
    subgroups.csv      counts per dataset, field and value
    summary.json       spacing/shape/orientation groups, affine problems, intensity groups and the
                       normalisation proposal, label balance and placement, confounding flags
    figures/geometry.png, intensity.png, label_placement.png

Usage:
    python -m hippo.cohort                                       # data/manifest/manifest.csv -> data/cohort/
    python -m hippo.cohort --manifest <dir>/manifest.csv --out <dir>
    python -m hippo.cohort --exclude hres                        # skip files whose path matches (big 0.4 mm labels)
    python -m hippo.cohort --metadata data/scanner_metadata.csv  # per-file site/vendor/field strength/diagnosis
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np

MANIFEST = "data/manifest/manifest.csv"
OUT_DIR = "data/cohort"
METADATA_FIELDS = ["site", "vendor", "model", "field_strength", "sequence", "diagnosis", "age", "sex"]
HEADER_FIELDS = ["shape", "spacing_mm", "orientation", "qform_code", "sform_code", "dtype", "header_text"]
# Dataset-level facts from the dataset papers (Table 1 in ~/.claude/skills/data-ingestion). Per scan these are
# unknown: a value here applies to the whole dataset, "" means the sources don't say.
DATASET_METADATA = {
    "msd_task04": {"site": "Vanderbilt", "vendor": "Philips", "model": "Achieva", "field_strength": "",
                   "sequence": "T1w", "diagnosis": "", "age": "", "sex": ""},
    "mni_hisub25": {"site": "MNI", "vendor": "", "model": "", "field_strength": "3T",
                    "sequence": "", "diagnosis": "healthy", "age": "", "sex": ""},
}
ANISOTROPY = 1.5          # max/min voxel size above this = anisotropic (e.g. 0.78 x 0.78 x 2 mm clinical scans)
OBLIQUE_DEG = 1.0         # voxel axes more than this off the world axes = oblique acquisition
AFFINE_TOL = 1e-3         # mm; label and image affines must agree to this
COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


def read_manifest(path: str, exclude: str | None = None) -> list[dict]:
    """Image and label rows of the manifest (atlas/template rows are reference maps, not data)."""
    # FAIL rows stay (an off-grid label is exactly what this report must show); only unreadable files go
    rows = [r for r in csv.DictReader(open(path)) if r["role"] in ("image", "label") and "unreadable" not in r["issues"]]
    return [r for r in rows if not (exclude and re.search(exclude, r["path"]))]


def read_metadata(path: str | None) -> dict:
    """Per-file metadata keyed by subject_id or path."""
    if not path:
        return {}
    return {(r.get("path") or r.get("subject_id")): r for r in csv.DictReader(open(path))}


def with_metadata(r: dict, per_file: dict) -> dict:
    """Dataset-level metadata, overridden by the per-file CSV; records where each value came from."""
    out = dict(DATASET_METADATA.get(r["dataset"], {}))
    src = {k: "dataset paper" for k, v in out.items() if v}
    extra = per_file.get(r["path"]) or per_file.get(r["subject_id"]) or {}
    for k in METADATA_FIELDS:
        if extra.get(k):
            out[k], src[k] = extra[k], "metadata file"
    out.setdefault("sequence", "")
    if not out["sequence"] and r["role"] == "image":
        out["sequence"], src["sequence"] = r["modality"], "manifest"
    return {**{k: out.get(k, "") for k in METADATA_FIELDS}, "metadata_source": ";".join(f"{k}={v}" for k, v in src.items())}


def obliquity_deg(affine: np.ndarray) -> float:
    """Largest angle (degrees) between a voxel axis and the nearest world axis."""
    return float(np.degrees(np.max(nib.affines.obliquity(affine))))


def geometry(img) -> dict:
    """Affine-derived fields: obliquity, qform/sform agreement, anisotropy."""
    h = img.header
    zooms = np.array(h.get_zooms()[:3], float)
    q, s = h.get_qform(), h.get_sform()
    both = int(h["qform_code"]) > 0 and int(h["sform_code"]) > 0
    return {"oblique_deg": round(obliquity_deg(img.affine), 3),
            "qform_sform_diff_mm": round(float(np.abs(q - s).max()), 4) if both else "",
            "anisotropy": round(float(zooms.max() / zooms.min()), 3),
            "isotropic": bool(zooms.max() / zooms.min() <= ANISOTROPY),
            "affine": " ".join(f"{v:.4g}" for v in img.affine[:3].ravel())}


def label_measures(img, ref) -> dict:
    """Label: voxels per value, foreground fraction, position in the volume and world centroid; affine vs image."""
    x = np.asarray(img.dataobj).astype(np.int64)
    x = x.reshape(x.shape[:3])
    values, counts = np.unique(x, return_counts=True)
    out = {"voxels_per_value": " ".join(f"{v}:{c}" for v, c in zip(values, counts)),
           "foreground_fraction": round(float((x > 0).mean()), 5)}
    fg = np.argwhere(x > 0)
    if len(fg):
        zooms = np.array(img.header.get_zooms()[:3], float)
        centre = fg.mean(0)
        lo, hi = fg.min(0), fg.max(0)
        shape = np.array(x.shape)
        out["centroid_relative"] = " ".join(f"{v:.3f}" for v in centre / (shape - 1))
        out["centroid_world_mm"] = " ".join(f"{v:.1f}" for v in nib.affines.apply_affine(img.affine, centre))
        out["margin_low_mm"] = " ".join(f"{v:.1f}" for v in lo * zooms)
        out["margin_high_mm"] = " ".join(f"{v:.1f}" for v in (shape - 1 - hi) * zooms)
        out["extent_mm"] = " ".join(f"{v:.1f}" for v in (hi - lo + 1) * zooms)
    if ref is not None:
        out["affine_diff_to_image_mm"] = round(float(np.abs(img.affine - ref.affine).max()), 5)
        out["same_shape_as_image"] = tuple(img.shape[:3]) == tuple(ref.shape[:3])
    return out


def measure(rows: list[dict], per_file: dict) -> list[dict]:
    """One output row per file: manifest fields + metadata + geometry (+ label measures)."""
    out = []
    for r in rows:
        img = nib.load(r["path"])
        m = {**{k: r.get(k, "") for k in ("dataset", "subject_id", "side", "role", "modality", "space",
                                          "path", "image_path", "dtype", "p1", "p99", "min", "max")},
             **{k: r.get(k, "") for k in HEADER_FIELDS}, **with_metadata(r, per_file), **geometry(img)}
        if r["role"] == "label":
            ref = nib.load(r["image_path"]) if r.get("image_path") and Path(r["image_path"]).exists() else None
            m.update(label_measures(img, ref))
        out.append(m)
    return out


def completeness(rows: list[dict]) -> list[dict]:
    """Missing values per dataset and field (header fields, intensity fields and scanner metadata)."""
    fields = HEADER_FIELDS[:5] + ["p1", "p99"] + METADATA_FIELDS
    table = []
    for ds in sorted({r["dataset"] for r in rows}):
        sub = [r for r in rows if r["dataset"] == ds]
        for f in fields:
            pool = [r for r in sub if r["role"] == "image"] if f in ("p1", "p99", "sequence") else sub
            missing = sum(1 for r in pool if str(r.get(f, "")).strip() in ("", "nan", "unknown"))
            if f in ("qform_code", "sform_code"):
                missing = sum(1 for r in pool if str(r.get(f)) == "0")
            table.append({"dataset": ds, "field": f, "n_files": len(pool), "missing": missing,
                          "missing_pct": round(100 * missing / len(pool), 1) if pool else ""})
    return table


SCALE_GAP = 0.5          # decades: sorted p99 values further apart than this start a new intensity scale group


def scale_groups(p99: np.ndarray) -> list[str]:
    """Intensity scale group per scan, split at gaps in log10(p99); named by the group's median p99.

    Gaps, not powers of ten: MSD's groups (p99 84-146, 527-1385, 3e5-5e5) straddle 100 and 1000.
    """
    logs = np.log10(np.maximum(p99, 1e-6))
    order = np.argsort(logs)
    group = np.zeros(len(p99), int)
    group[order] = np.concatenate([[0], np.cumsum(np.diff(logs[order]) > SCALE_GAP)])
    names = {g: f"p99~{np.median(p99[group == g]):.2g}" for g in set(group)}
    return [names[g] for g in group]


def intensity_summary(rows: list[dict]) -> dict:
    """Intensity range per dataset and scale group, and a normalisation proposal."""
    out = {}
    for ds in sorted({r["dataset"] for r in rows}):
        imgs = [r for r in rows if r["dataset"] == ds and r["role"] == "image" and r["p99"] not in ("", None)]
        if not imgs:
            out[ds] = {"note": "no intensity values (manifest run with --quick?)"}
            continue
        p99 = np.array([float(r["p99"]) for r in imgs])
        lo = np.array([float(r["min"]) for r in imgs])
        groups = Counter(scale_groups(p99))
        by_seq = {s: round(float(np.median([float(r["p99"]) for r in imgs if r["sequence"] == s])), 3)
                  for s in sorted({r["sequence"] for r in imgs})}
        spread = float(p99.max() / max(p99.min(), 1e-6))
        proposal = ["per-scan z-score over non-zero voxels (MRI has no absolute intensity unit)"]
        if spread > 10:
            proposal.append(f"required: p99 spans {spread:.0f}x across scans ({len(groups)} scale groups)")
        if (lo < 0).any():
            proposal.append(f"{int((lo < 0).sum())} scans have negative values: check the scaling/bias field")
        out[ds] = {"n_images": len(imgs), "p99_min": round(float(p99.min()), 3), "p99_median": round(float(np.median(p99)), 3),
                   "p99_max": round(float(p99.max()), 3), "scale_groups": dict(sorted(groups.items())),
                   "p99_median_by_sequence": by_seq, "proposal": proposal}
    return out


def geometry_summary(rows: list[dict]) -> dict:
    """Spacing, shape, orientation groups; anisotropic, oblique and affine problems."""
    out = {}
    for ds in sorted({r["dataset"] for r in rows}):
        sub = [r for r in rows if r["dataset"] == ds]
        labels = [r for r in sub if r["role"] == "label"]
        shapes = np.array([[int(v) for v in r["shape"].split("x")[:3]] for r in sub])
        out[ds] = {
            "spacing_mm": dict(Counter(r["spacing_mm"] for r in sub).most_common()),
            "orientation": dict(Counter(r["orientation"] for r in sub).most_common()),
            "space": dict(Counter(r["space"] for r in sub).most_common()),
            "shape_min": shapes.min(0).tolist(), "shape_max": shapes.max(0).tolist(),
            "n_distinct_shapes": len({r["shape"] for r in sub}),
            "anisotropic": [r["path"] for r in sub if not r["isotropic"]],
            "oblique": {r["path"]: r["oblique_deg"] for r in sub if r["oblique_deg"] > OBLIQUE_DEG},
            "oblique_deg_max": max(r["oblique_deg"] for r in sub),
            "qform_sform_disagree": {r["path"]: r["qform_sform_diff_mm"] for r in sub
                                     if r["qform_sform_diff_mm"] not in ("", None) and r["qform_sform_diff_mm"] > AFFINE_TOL},
            "label_affine_mismatch": {r["path"]: r.get("affine_diff_to_image_mm") for r in labels
                                      if r.get("affine_diff_to_image_mm") not in (None, "")
                                      and (r["affine_diff_to_image_mm"] > AFFINE_TOL or not r["same_shape_as_image"])},
            "labels_checked_against_image": sum(1 for r in labels if r.get("affine_diff_to_image_mm") not in (None, "")),
        }
        out[ds]["anisotropic"] = {"n": len(out[ds]["anisotropic"]), "examples": out[ds]["anisotropic"][:5]}
    return out


def label_summary(rows: list[dict]) -> dict:
    """Class balance (voxels per value) and label placement per dataset."""
    out = {}
    for ds in sorted({r["dataset"] for r in rows}):
        labels = [r for r in rows if r["dataset"] == ds and r["role"] == "label" and r.get("voxels_per_value")]
        if not labels:
            continue
        voxels, present = Counter(), Counter()
        for r in labels:
            for item in r["voxels_per_value"].split():
                v, c = item.split(":")
                voxels[v] += int(c)
                present[v] += 1
        fg = sum(c for v, c in voxels.items() if v != "0")
        placed = [r for r in labels if r.get("centroid_relative")]
        rel = np.array([[float(v) for v in r["centroid_relative"].split()] for r in placed])
        low = np.array([[float(v) for v in r["margin_low_mm"].split()] for r in placed])
        high = np.array([[float(v) for v in r["margin_high_mm"].split()] for r in placed])
        world = np.array([[float(v) for v in r["centroid_world_mm"].split()] for r in placed])
        out[ds] = {
            "n_labels": len(labels), "n_empty": len(labels) - len(placed),
            "foreground_share_by_value": {v: round(c / fg, 4) for v, c in sorted(voxels.items()) if v != "0"} if fg else {},
            "foreground_fraction_median": round(float(np.median([r["foreground_fraction"] for r in labels])), 5),
            "labels_containing_value": dict(sorted(present.items())),
            "by_side": dict(Counter(r["side"] or "none" for r in labels)),
            "centroid_relative_mean": rel.mean(0).round(3).tolist(), "centroid_relative_sd": rel.std(0).round(3).tolist(),
            "margin_low_mm_median": np.median(low, 0).round(1).tolist(), "margin_high_mm_median": np.median(high, 0).round(1).tolist(),
            "margin_min_mm": float(np.minimum(low, high).min()),
            # world centroids only compare across subjects in a shared space (MNI), not for crops
            "centroid_world_sd_mm": world.std(0).round(2).tolist() if {r["space"] for r in placed} == {"MNI"} else "crops: no shared space",
        }
    return out


def subgroups(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Counts per dataset, field and value; confounding flags (a diagnosis or label scheme from one vendor/field)."""
    imgs = [r for r in rows if r["role"] == "image"]
    counts = []
    for ds in sorted({r["dataset"] for r in imgs}):
        for f in METADATA_FIELDS + ["side", "space"]:
            for v, n in Counter((r.get(f) or "unknown") for r in imgs if r["dataset"] == ds).most_common():
                counts.append({"dataset": ds, "field": f, "value": v, "n_images": n})
    flags = []
    for what in ("diagnosis", "dataset"):
        for by in ("vendor", "field_strength", "site"):
            pairs = defaultdict(set)
            for r in imgs:
                if r.get(what) and r.get(by):
                    pairs[r[what]].add(r[by])
            for value, sources in pairs.items():
                if len(pairs) > 1 and len(sources) == 1:
                    flags.append({"field": what, "value": value, "only_from": by, "source": next(iter(sources))})
    return counts, flags


def plot(rows: list[dict], fig_dir: Path) -> list[str]:
    """Geometry, intensity and label placement figures; one colour per dataset, fixed order."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir.mkdir(parents=True, exist_ok=True)
    datasets = sorted({r["dataset"] for r in rows})
    colour = {ds: COLOURS[i % len(COLOURS)] for i, ds in enumerate(datasets)}
    style = dict(s=18, alpha=0.7, linewidths=0)
    made = []

    def finish(fig, name):
        for ax in fig.axes:
            ax.grid(alpha=0.25, linewidth=0.5)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        fig.tight_layout()
        fig.savefig(fig_dir / name, dpi=130)
        plt.close(fig)
        made.append(str(fig_dir / name))

    # geometry: voxel size (finest vs coarsest axis) and image size (voxels)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
    imgs = [r for r in rows if r["role"] == "image"]
    for ds in datasets:
        sub = [r for r in imgs if r["dataset"] == ds]
        sp = np.array([[float(v) for v in r["spacing_mm"].split("x")] for r in sub])
        sh = np.array([[int(v) for v in r["shape"].split("x")[:3]] for r in sub])
        a.scatter(sp.min(1), sp.max(1), color=colour[ds], label=f"{ds} ({len(sub)})", **style)
        b.scatter(sh.prod(1) / 1e6, sh.max(1) / sh.min(1), color=colour[ds], label=ds, **style)
    top = max(float(v) for r in imgs for v in r["spacing_mm"].split("x")) * 1.1
    a.plot([0, top], [0, top], color="#888", linewidth=1, linestyle="--")
    a.text(top * 0.55, top * 0.5, "isotropic", color="#666", fontsize=8, rotation=35)
    a.set(xlabel="finest voxel size (mm)", ylabel="coarsest voxel size (mm)", title="Voxel size per image")
    b.set(xscale="log", xlabel="image size (million voxels)", ylabel="longest / shortest side (voxels)", title="Image shape")
    a.legend(frameon=False, fontsize=8)
    finish(fig, "geometry.png")

    # intensity: 1st-99th percentile range of every image, per dataset, log scale
    fig, ax = plt.subplots(figsize=(10, 4.2))
    k = 0
    for ds in datasets:
        sub = sorted([r for r in imgs if r["dataset"] == ds and r["p99"] not in ("", None)], key=lambda r: float(r["p99"]))
        for r in sub:
            ax.plot([k, k], [max(float(r["p1"]), 1e-2), float(r["p99"])], color=colour[ds], linewidth=1)
            k += 1
        if sub:
            ax.plot([], [], color=colour[ds], label=f"{ds} ({len(sub)})")
    ax.set(yscale="log", xlabel="images, sorted by 99th percentile", ylabel="intensity, 1st to 99th percentile",
           title="Raw intensity range per image (different scales need per-scan normalisation)")
    ax.set_xticks([])
    ax.legend(frameon=False, fontsize=8)
    finish(fig, "intensity.png")

    # label placement: centroid as a fraction of the volume along each axis
    labels = [r for r in rows if r["role"] == "label" and r.get("centroid_relative")]
    if labels:
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
        for i, (ax, axis) in enumerate(zip(axes, "xyz")):
            for j, ds in enumerate(datasets):
                v = [float(r["centroid_relative"].split()[i]) for r in labels if r["dataset"] == ds]
                if v:
                    ax.scatter(v, np.full(len(v), j) + np.random.default_rng(j).uniform(-0.2, 0.2, len(v)),
                               color=colour[ds], **style)
            ax.set(xlim=(0, 1), xlabel=f"label centre along {axis}")
        axes[0].set_yticks(range(len(datasets)), datasets)
        fig.suptitle("Where the label sits in its volume (0 = first voxel, 1 = last)", fontsize=11)
        finish(fig, "label_placement.png")
    return made


def write_csv(rows: list[dict], path: Path) -> None:
    """CSV with the union of all keys, first-seen order."""
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def run(manifest: str = MANIFEST, out: str = OUT_DIR, metadata: str | None = None,
        exclude: str | None = None, figures: bool = True) -> dict:
    """Measure, summarise and write everything; returns the summary."""
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = measure(read_manifest(manifest, exclude), read_metadata(metadata))
    counts, flags = subgroups(rows)
    summary = {"manifest": manifest, "excluded": exclude, "n_files": len(rows),
               "geometry": geometry_summary(rows), "intensity": intensity_summary(rows),
               "labels": label_summary(rows), "confounding": flags,
               "thresholds": {"anisotropy": ANISOTROPY, "oblique_deg": OBLIQUE_DEG, "affine_tol_mm": AFFINE_TOL}}
    write_csv(rows, out_dir / "files.csv")
    write_csv(completeness(rows), out_dir / "completeness.csv")
    write_csv(counts, out_dir / "subgroups.csv")
    if figures:
        summary["figures"] = plot(rows, out_dir / "figures")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--manifest", default=MANIFEST, help="manifest.csv from hippo.manifest")
    p.add_argument("--out", default=OUT_DIR)
    p.add_argument("--metadata", help="CSV with subject_id or path + site/vendor/model/field_strength/... per file")
    p.add_argument("--exclude", help="regex: skip files whose path matches (e.g. hres)")
    p.add_argument("--no-figures", action="store_true")
    a = p.parse_args()
    s = run(a.manifest, a.out, a.metadata, a.exclude, not a.no_figures)
    print(f"{s['n_files']} files -> {a.out}")
    for ds, g in s["geometry"].items():
        print(f"  {ds}: spacing {g['spacing_mm']}, orientation {g['orientation']}, anisotropic {g['anisotropic']['n']}, "
              f"oblique {len(g['oblique'])}, label/image affine mismatches {len(g['label_affine_mismatch'])}")
    for f in s["confounding"]:
        print(f"  confounded: {f['field']} = {f['value']} only from {f['only_from']} {f['source']}")


if __name__ == "__main__":
    main()
