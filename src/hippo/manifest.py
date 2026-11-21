"""Data manifest: one index of every scan and label, with checks, metadata and subject links.

Each dataset has an adapter that reads its own file names once and returns rows in one shared
format, so downstream code filters the manifest (dataset, role, modality, space, side) instead of
knowing each dataset's paths. Raw data is only read, never changed.

Per file: identity (dataset, source, licence, subject, session, side, role, modality, space, label
scheme), technical metadata from the NIfTI header (shape, voxel size, dtype, orientation, qform /
sform codes, origin, header text), integrity checks after a full data load (unreadable or
truncated .nii.gz, NaN/Inf, all-zero, empty slices inside the volume, label values outside the
label scheme, label not on its image's grid) and an MD5 hash (exact duplicates).

Subjects: every row carries a global `subject_id` ("<dataset>:<id>") and a `leak_group`, the
unit a split must keep together. All sequences and sessions (longitudinal scans) of one person
share both. MSD records no subject IDs, so its leak group is the possible left/right pair of files
2k-1 and 2k (an assumption, not documented by MSD). `check_splits` reports subjects or leak groups
that appear in more than one split.

Outputs in data/manifest/:
    manifest.csv   one row per file
    subjects.csv   one row per subject: sessions, sequences, labels, leak group
    labels.csv     every label scheme in one table: value, name, whole-hippocampus part, documented
    checks.json    counts, problems per file, stray files, header-text (identifier) scan, split leaks
With --layout, data/standard/<dataset>/sub-<id>/ses-<n>/anat/ gets BIDS-style symlinks to the raw
files (e.g. sub-s01_ses-1_space-MNI_res-1mm_T1w.nii.gz, sub-s01_ses-1_hemi-L_space-MNI_res-1mm_dseg.nii.gz).

Usage:
    python -m hippo.manifest                                   # full check of MSD + MNI-HISUB25
    python -m hippo.manifest --quick                           # headers only, no full data load
    python -m hippo.manifest --layout                          # also the standard symlink tree
    python -m hippo.manifest --splits data/splits.json data/folds/fold0.json   # leak check
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np

from . import defaults

OUT_DIR = "data/manifest"
STANDARD_DIR = "data/standard"
HEADER_TEXT_FIELDS = ("descrip", "aux_file", "intent_name", "db_name")
# Header text that could identify a person or a visit: dates, long ID-like numbers, name-like keys.
IDENTIFIER_PATTERNS = [r"\b(19|20)\d{2}[-/.]?\d{2}[-/.]?\d{2}\b", r"\b\d{6,}\b",
                       r"(?i)patient|name|birth|dob|mrn|accession|subject"]

# Every label scheme in one table. `part` says how the value maps onto the whole hippocampus.
LABEL_SCHEMES = {
    "msd_anterior_posterior": {
        0: ("background", None, True), 1: ("anterior", "anterior", True), 2: ("posterior", "posterior", True)},
    # Names inferred from the SPAM atlas maps; the dataset doesn't document the values (3 is the weakest match).
    "hisub25_subfields": {
        0: ("background", None, True), 1: ("CA1-3", "subfield", False), 2: ("subiculum", "subfield", False),
        3: ("CA4-DG", "subfield", False)},
}

DATASETS = {
    "msd_task04": {
        "source": "Medical Segmentation Decathlon Task04 (Vanderbilt; http://medicaldecathlon.com/)",
        "licence": "CC BY-SA 4.0",
        "defaced": "not needed: hippocampus crops, no face",
        "metadata": "none (no subject ID, side, age, sex, diagnosis or scanner)",
    },
    "mni_hisub25": {
        "source": "MNI-HISUB25 (NITRC; https://www.nitrc.org/projects/mni-hisub25)",
        "licence": "CC BY-NC-SA 3.0",
        "defaced": "yes (file names say defaced)",
        "metadata": "subject number only in the files; demographics only in the paper (Kulaga-Yoskovitz 2015)",
    },
}

COLUMNS = ["dataset", "subject_id", "source_subject_id", "subject_id_known", "leak_group", "session",
           "side", "role", "modality", "space", "label_scheme", "image_path", "path", "standard_name",
           "status", "issues", "bytes", "md5", "shape", "spacing_mm", "dtype", "orientation", "qform_code",
           "sform_code", "origin_mm", "header_text", "n_extensions", "min", "max", "p1", "p99", "n_nan",
           "n_inf", "all_zero", "empty_slices_inside", "label_values", "on_image_grid"]


def row(dataset: str, path: Path, subject: str, **kw) -> dict:
    """One manifest row with the identity fields; checks are added later."""
    r = {"dataset": dataset, "path": str(path), "subject_id": f"{dataset}:{subject}",
         "source_subject_id": subject, "subject_id_known": True, "leak_group": f"{dataset}:{subject}",
         "session": "1", "side": "", "role": "image", "modality": "T1w", "space": "", "label_scheme": "",
         "image_path": ""}
    r.update(kw)
    return r


def msd_task04(root: Path) -> tuple[list[dict], list[str]]:
    """MSD Task04 rows from dataset.json, and files in its folders that aren't listed."""
    meta = json.loads((root / "dataset.json").read_text())
    rows, listed = [], {root / "dataset.json"}
    entries = [(c["image"], c.get("label")) for c in meta.get("training", [])]
    entries += [(c if isinstance(c, str) else c["image"], None) for c in meta.get("test", [])]
    for image, label in entries:
        img = root / image.lstrip("./")
        n = int(re.search(r"(\d+)", img.name).group(1))
        # Files 2k-1 and 2k may be one person's left and right side (undocumented), so they form one leak group.
        kw = dict(subject_id_known=False, leak_group=f"msd_task04:pair{(n + 1) // 2:03d}", side="unknown",
                  space="crop")
        sid = img.name.replace(".nii.gz", "")
        rows.append(row("msd_task04", img, sid, **kw))
        listed.add(img)
        if label:
            lbl = root / label.lstrip("./")
            rows.append(row("msd_task04", lbl, sid, role="label", modality="dseg",
                            label_scheme="msd_anterior_posterior", image_path=str(img), **kw))
            listed.add(lbl)
    stray = sorted(str(p) for p in root.rglob("*") if p.is_file() and p not in listed)
    return rows, stray


HISUB_IMAGE = re.compile(r"^(s\d+)_(t1w|t2w)_(standard|hires)_defaced_(MNI|native)\.nii\.gz$")
HISUB_LABEL = re.compile(r"^(s\d+)_hippolabels_(t1w_standard|hres)_([LR])_MNI\.nii\.gz$")
HISUB_ATLAS = re.compile(r"^SPAM_(.+)_([LR])_MNI\.nii\.gz$")


def mni_hisub25(root: Path) -> tuple[list[dict], list[str]]:
    """MNI-HISUB25 rows parsed from file names, and files that match no known pattern."""
    rows, stray = [], []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if m := HISUB_IMAGE.match(p.name):
            s, seq, res, space = m.groups()
            rows.append(row("mni_hisub25", p, s, modality=seq.upper().replace("W", "w"),
                            space=space, resolution=res))
        elif m := HISUB_LABEL.match(p.name):
            s, grid, side = m.groups()
            res = "standard" if grid == "t1w_standard" else "hires"
            rows.append(row("mni_hisub25", p, s, role="label", modality="dseg", space="MNI", side=side,
                            label_scheme="hisub25_subfields", resolution=res,
                            image_path=str(p.parent / f"{s}_t1w_{res}_defaced_MNI.nii.gz")))
        elif m := HISUB_ATLAS.match(p.name):
            rows.append(row("mni_hisub25", p, "atlas", role="atlas", modality=f"prob-{m.group(1)}",
                            space="MNI", side=m.group(2), leak_group="", subject_id_known=False))
        elif p.name == "MNI152_template.nii.gz":
            rows.append(row("mni_hisub25", p, "template", role="template", space="MNI", leak_group="",
                            subject_id_known=False))
        else:
            stray.append(str(p))
    return rows, stray


ADAPTERS = {"msd_task04": msd_task04, "mni_hisub25": mni_hisub25}


def header_info(img: nib.Nifti1Image) -> dict:
    """Technical metadata from the header alone."""
    h = img.header
    text = []
    for k in HEADER_TEXT_FIELDS:
        try:
            v = h[k].tobytes().rstrip(b"\0").decode("latin1").strip()
        except (KeyError, ValueError):
            continue
        if v and v != "none":
            text.append(f"{k}={v}")
    return {"shape": "x".join(map(str, img.shape)),
            "spacing_mm": "x".join(f"{z:.3g}" for z in h.get_zooms()[:3]),
            "dtype": str(h.get_data_dtype()), "orientation": "".join(nib.aff2axcodes(img.affine)),
            "qform_code": int(h["qform_code"]), "sform_code": int(h["sform_code"]),
            "origin_mm": " ".join(f"{v:.1f}" for v in img.affine[:3, 3]),
            "header_text": "; ".join(text), "n_extensions": len(h.extensions)}


def empty_slices_inside(x: np.ndarray) -> int:
    """All-zero slices with non-zero slices on both sides (a hint of missing slices), over the 3 axes."""
    n = 0
    for a in range(3):
        filled = np.flatnonzero(np.any(x != 0, axis=tuple(j for j in range(3) if j != a)))
        if filled.size:
            n += int((filled[-1] - filled[0] + 1) - filled.size)
    return n


def data_checks(r: dict, img: nib.Nifti1Image) -> tuple[dict, list[str]]:
    """Full data load: values, NaN/Inf, all-zero, interior gaps, label values. Returns fields and problems."""
    x = np.asarray(img.dataobj)
    x = x.reshape(x.shape[:3]) if x.ndim > 3 and x.shape[3] == 1 else x
    xf = x.astype(np.float32, copy=False)
    finite = np.isfinite(xf)
    out = {"n_nan": int(np.isnan(xf).sum()), "n_inf": int(np.isinf(xf).sum()),
           "all_zero": not bool(np.any(xf[finite]))}
    problems = []
    if out["n_nan"] or out["n_inf"]:
        problems.append(f"FAIL non-finite: {out['n_nan']} NaN, {out['n_inf']} Inf")
    if out["all_zero"]:
        problems.append("FAIL all-zero volume")
    if x.ndim != 3:
        problems.append(f"FAIL not 3D: shape {x.shape}")
        return out, problems
    vals = xf[finite]
    if vals.size:
        out.update(min=float(vals.min()), max=float(vals.max()))
    if r["role"] == "image":
        nz = xf[::2, ::2, ::2]
        nz = nz[np.isfinite(nz) & (nz != 0)]
        if nz.size:
            out.update(p1=float(np.percentile(nz, 1)), p99=float(np.percentile(nz, 99)))
        out["empty_slices_inside"] = empty_slices_inside(np.where(finite, xf, 0))
        if out["empty_slices_inside"]:
            problems.append(f"WARN {out['empty_slices_inside']} empty slice(s) inside the volume")
    if r["role"] == "label":
        values = np.unique(xf[finite])
        out["label_values"] = " ".join(str(int(v)) if v == int(v) else str(v) for v in values)
        allowed = set(LABEL_SCHEMES[r["label_scheme"]])
        if any(v != int(v) for v in values) or not {int(v) for v in values} <= allowed:
            problems.append(f"FAIL label values {out['label_values']} outside {sorted(allowed)}")
        # The stored type, not the loaded one: int16 labels with a scale factor load as float.
        stored = img.header.get_data_dtype()
        if np.issubdtype(stored, np.floating):
            problems.append(f"WARN label stored as {stored}")
        if not np.any(values > 0):
            problems.append("FAIL label has no foreground")
    return out, problems


def grid_check(r: dict) -> tuple[bool | None, list[str]]:
    """Is a label on its image's voxel grid (shape and affine)?"""
    if r["role"] != "label" or not r.get("image_path"):
        return None, []
    try:
        a, b = nib.load(r["path"]), nib.load(r["image_path"])
    except Exception as e:  # noqa: BLE001 - any read error is a finding, not a crash
        return False, [f"FAIL image for this label unreadable: {e}"]
    ok = a.shape[:3] == b.shape[:3] and np.allclose(a.affine, b.affine, atol=1e-3)
    return ok, [] if ok else ["FAIL label not on its image's grid"]


def check_file(r: dict, quick: bool = False) -> dict:
    """Fill a row's metadata and checks; any read error marks it unreadable instead of stopping."""
    p = Path(r["path"])
    problems = []
    r["bytes"] = p.stat().st_size if p.exists() else 0
    try:
        img = nib.load(p)
        r.update(header_info(img))
        if not quick:
            fields, problems = data_checks(r, img)
            r.update(fields)
            r["md5"] = hashlib.md5(p.read_bytes()).hexdigest()
    except Exception as e:  # noqa: BLE001 - truncated .gz raises EOFError/zlib errors, bad names ImageFileError
        problems = [f"FAIL unreadable: {type(e).__name__}: {e}"]
    r["on_image_grid"], grid_problems = grid_check(r) if not problems else (None, [])
    problems += grid_problems
    r["issues"] = " | ".join(problems)
    r["status"] = "FAIL" if any(s.startswith("FAIL") for s in problems) else "WARN" if problems else "OK"
    return r


def standard_name(r: dict) -> str:
    """BIDS-style path for the standard tree, e.g. mni_hisub25/sub-s01/ses-1/anat/sub-s01_ses-1_space-MNI_res-1mm_T1w.nii.gz."""
    sub = r["source_subject_id"]
    if r["role"] in ("atlas", "template"):
        return f"{r['dataset']}/{r['role']}/{Path(r['path']).name}"
    # From the header, not the file name: HISUB25's "hires" is 0.4 mm in MNI, 0.6 mm (T1) or 0.4x2x0.4 mm (T2) native.
    res = ""
    if r.get("resolution") and r.get("spacing_mm"):
        sizes = [f"{float(z):.1f}".rstrip("0").rstrip(".").replace(".", "p") for z in r["spacing_mm"].split("x")]
        res = (sizes[0] if len(set(sizes)) == 1 else "x".join(sizes)) + "mm"
    parts = [f"sub-{sub}", f"ses-{r['session']}"]
    if r["side"] in ("L", "R"):
        parts.append(f"hemi-{r['side']}")
    parts.append(f"space-{r['space']}")
    if res:
        parts.append(f"res-{res}")
    suffix = "dseg" if r["role"] == "label" else r["modality"]
    return f"{r['dataset']}/sub-{sub}/ses-{r['session']}/anat/{'_'.join(parts)}_{suffix}.nii.gz"


def identifier_hits(rows: list[dict]) -> list[dict]:
    """Header text or extensions that could identify a person (none expected in de-identified data)."""
    hits = []
    for r in rows:
        text = r.get("header_text", "")
        found = [pat for pat in IDENTIFIER_PATTERNS if re.search(pat, text)]
        if found or r.get("n_extensions"):
            hits.append({"path": r["path"], "header_text": text, "n_extensions": r.get("n_extensions", 0),
                         "patterns": found})
    return hits


def subjects_table(rows: list[dict]) -> list[dict]:
    """One row per subject: every session, sequence and label linked under one ID."""
    by = defaultdict(list)
    for r in rows:
        if r["role"] in ("image", "label"):
            by[r["subject_id"]].append(r)
    out = []
    for sid, rs in sorted(by.items()):
        out.append({"subject_id": sid, "dataset": rs[0]["dataset"], "leak_group": rs[0]["leak_group"],
                    "subject_id_known": rs[0]["subject_id_known"],
                    "sessions": " ".join(sorted({r["session"] for r in rs})),
                    "sequences": " ".join(sorted({f"{r['modality']}_{r['space']}_{r.get('resolution') or 'crop'}"
                                                  for r in rs if r["role"] == "image"})),
                    "labels": " ".join(sorted({r["label_scheme"] + (f"_{r['side']}" if r["side"] in ("L", "R") else "")
                                               for r in rs if r["role"] == "label"})),
                    "n_files": len(rs), "n_fail": sum(r["status"] == "FAIL" for r in rs)})
    return out


def check_splits(rows: list[dict], split_files: list[str]) -> list[dict]:
    """Subjects and leak groups found in more than one split of a split file (train/val/test)."""
    by_path = {str(Path(r["path"]).resolve()): r for r in rows}
    report = []
    for f in split_files:
        split = json.loads(Path(f).read_text())
        seen = {"subject_id": defaultdict(set), "leak_group": defaultdict(set)}
        unknown = 0
        for name, cases in split.items():
            if not isinstance(cases, list):
                continue
            for c in cases:
                path = c["image"] if isinstance(c, dict) else c
                r = by_path.get(str(Path(path).resolve()))
                if r is None:
                    unknown += 1
                    continue
                for key in seen:
                    if r[key]:
                        seen[key][r[key]].add(name)
        for key, groups in seen.items():
            shared = {g: sorted(s) for g, s in groups.items() if len(s) > 1}
            pairs = defaultdict(int)
            for s in shared.values():
                pairs[" + ".join(s)] += 1
            report.append({"split_file": f, "unit": key, "n_shared": len(shared), "by_splits": dict(pairs),
                           "examples": dict(list(shared.items())[:5]), "files_not_in_manifest": unknown})
    return report


def label_table() -> list[dict]:
    """Every label scheme as rows of one shared table."""
    return [{"scheme": s, "value": v, "name": n, "part": part or "", "whole_hippocampus": part is not None,
             "documented": doc} for s, vals in LABEL_SCHEMES.items() for v, (n, part, doc) in vals.items()]


def duplicates(rows: list[dict]) -> list[list[str]]:
    """Files with identical bytes (MD5)."""
    by = defaultdict(list)
    for r in rows:
        if r.get("md5"):
            by[r["md5"]].append(r["path"])
    return [ps for ps in by.values() if len(ps) > 1]


def write_csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    """CSV with a fixed column order (extra keys are dropped)."""
    columns = columns or list(rows[0]) if rows else (columns or [])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def make_layout(rows: list[dict], out: Path) -> int:
    """Symlink every readable file into the standard tree; returns the number of links."""
    n = 0
    for r in rows:
        if r["status"] == "FAIL" and "unreadable" in r["issues"]:
            continue
        dst = out / r["standard_name"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(Path(r["path"]).resolve())
        n += 1
    for name, info in DATASETS.items():
        if (out / name).exists():
            (out / name / "dataset_description.json").write_text(json.dumps({"Name": name, **info}, indent=2))
    return n


def build(sources: dict[str, str], out: str = OUT_DIR, quick: bool = False, splits: list[str] = (),
          layout: str | None = None) -> dict:
    """Run the adapters and checks, write the manifest files and return the checks summary."""
    rows, stray = [], {}
    for name, src in sources.items():
        if src and Path(src).exists():
            got, stray[name] = ADAPTERS[name](Path(src))
            rows += got
    for r in rows:
        check_file(r, quick)
        r["standard_name"] = standard_name(r)
    # A stray file is unreadable, a macOS copy (._*, .DS_Store) or an uncompressed duplicate of a listed .gz.
    listed = {r["path"] for r in rows}
    stray_info = {name: [{"path": p, "kind": ("macOS metadata" if Path(p).name.startswith("._") or Path(p).name == ".DS_Store"
                                              else "uncompressed copy of a listed file" if f"{p}.gz" in listed
                                              else "copy of an uncompressed copy" if re.search(r"\.nii \d+$", p)
                                              else "unknown")}
                         for p in ps] for name, ps in stray.items()}
    summary = {
        "datasets": {name: {**DATASETS[name], "n_files": sum(r["dataset"] == name for r in rows),
                            "n_subjects": len({r["subject_id"] for r in rows if r["dataset"] == name and r["role"] in ("image", "label")}),
                            "n_leak_groups": len({r["leak_group"] for r in rows if r["dataset"] == name and r["leak_group"]}),
                            "gb": round(sum(r["bytes"] for r in rows if r["dataset"] == name) / 1e9, 3),
                            "status": {s: sum(r["dataset"] == name and r["status"] == s for r in rows) for s in ("OK", "WARN", "FAIL")}}
                     for name in sources if name in stray},
        "quick": quick,
        "problems": {r["path"]: r["issues"] for r in rows if r["issues"]},
        "stray_files": stray_info,
        "duplicates": duplicates(rows),
        "identifier_scan": identifier_hits(rows),
        "split_leaks": check_splits(rows, list(splits)),
    }
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    write_csv(o / "manifest.csv", rows, COLUMNS + ["resolution"])
    write_csv(o / "subjects.csv", subjects_table(rows))
    write_csv(o / "labels.csv", label_table())
    (o / "checks.json").write_text(json.dumps(summary, indent=2, default=str))
    if layout:
        summary["layout_links"] = make_layout(rows, Path(layout))
    return summary


def main() -> None:
    p = defaults.make_parser(__doc__)
    p.add_argument("--msd", help="MSD Task04 folder (default <data-dir>/Task04_Hippocampus)")
    p.add_argument("--hisub25", help="MNI-HISUB25 folder (default <data-dir>/mri_dataset)")
    p.add_argument("--out", default=OUT_DIR)
    p.add_argument("--quick", action="store_true", help="Headers only: no full load, NaN or hash checks")
    p.add_argument("--splits", nargs="*", default=[], help="Split files to check for subject leaks")
    p.add_argument("--layout", nargs="?", const=STANDARD_DIR, help=f"Also build the symlink tree (default {STANDARD_DIR})")
    a = p.parse_args()
    d = Path(a.data_dir)
    s = build({"msd_task04": a.msd or str(d / "Task04_Hippocampus"), "mni_hisub25": a.hisub25 or str(d / "mri_dataset")},
              a.out, a.quick, a.splits, a.layout)
    for name, info in s["datasets"].items():
        print(f"{name}: {info['n_files']} files, {info['n_subjects']} subjects, {info['gb']} GB, {info['status']}")
    print(f"problems: {len(s['problems'])}, stray files: {sum(map(len, s['stray_files'].values()))}, "
          f"duplicates: {len(s['duplicates'])}, header-text hits: {len(s['identifier_scan'])}")
    for leak in s["split_leaks"]:
        print(f"{leak['split_file']} by {leak['unit']}: {leak['n_shared']} shared {leak['by_splits']}")
    print(f"-> {a.out}/")


if __name__ == "__main__":
    main()
