"""Tests for hippo.manifest: adapters, integrity checks, subject links, split leaks, layout."""
import csv
import gzip
import json

import nibabel as nib
import numpy as np

from hippo import manifest
from synthetic import make_fake_msd

AFFINE = np.diag([1.0, 1.0, 1.0, 1.0])


def make_fake_hisub(root, subjects=("s01", "s02")):
    """MNI-HISUB25-style folder: T1 MNI image, L/R labels, an atlas map and a stray uncompressed copy."""
    root.mkdir(parents=True, exist_ok=True)
    for i, s in enumerate(subjects):
        (root / s).mkdir()
        rng = np.random.default_rng(i)
        for seq in ("t1w_standard_defaced_MNI", "t2w_hires_defaced_native"):
            img = rng.normal(100, 10, (20, 24, 20)).astype(np.int16)
            nib.save(nib.Nifti1Image(img, AFFINE), root / s / f"{s}_{seq}.nii.gz")
        for side, x in (("L", 5), ("R", 14)):
            lbl = np.zeros((20, 24, 20), np.int16)
            lbl[x:x + 3, 8:14 - i, 8:12] = 1
            lbl[x:x + 3, 14:16, 8:12] = 3
            nib.save(nib.Nifti1Image(lbl, AFFINE), root / s / f"{s}_hippolabels_t1w_standard_{side}_MNI.nii.gz")
    nib.save(nib.Nifti1Image(np.ones((20, 24, 20), np.float32) * 0.5, AFFINE), root / "SPAM_SUB_L_MNI.nii.gz")
    (root / ".DS_Store").write_bytes(b"x")
    return root


def run(tmp_path, **kw):
    msd = make_fake_msd(tmp_path, n=6)
    hisub = make_fake_hisub(tmp_path / "hisub")
    out = tmp_path / "manifest"
    s = manifest.build({"msd_task04": str(msd), "mni_hisub25": str(hisub)}, str(out), **kw)
    rows = list(csv.DictReader(open(out / "manifest.csv")))
    return s, rows, msd, hisub, out


def test_clean_data_passes_and_links_subjects(tmp_path):
    s, rows, *_, out = run(tmp_path)
    assert s["problems"] == {} and s["duplicates"] == []
    assert s["datasets"]["msd_task04"]["n_subjects"] == 6
    assert s["datasets"]["msd_task04"]["n_leak_groups"] == 4   # files 0..5: pairs 000, 001, 002, 003
    assert s["datasets"]["mni_hisub25"]["n_subjects"] == 2
    subjects = {r["subject_id"]: r for r in csv.DictReader(open(out / "subjects.csv"))}
    s01 = subjects["mni_hisub25:s01"]
    # every sequence and both labels of one person sit under one ID
    assert s01["sequences"] == "T1w_MNI_standard T2w_native_hires"
    assert s01["labels"] == "hisub25_subfields_L hisub25_subfields_R"
    label = next(r for r in rows if r["path"].endswith("s01_hippolabels_t1w_standard_L_MNI.nii.gz"))
    assert label["image_path"].endswith("s01_t1w_standard_defaced_MNI.nii.gz") and label["on_image_grid"] == "True"
    assert label["label_values"] == "0 1 3"
    assert [x["kind"] for x in s["stray_files"]["mni_hisub25"]] == ["macOS metadata"]


def test_broken_files_are_reported_not_fatal(tmp_path):
    msd = make_fake_msd(tmp_path, n=4)
    img = msd / "imagesTr" / "hippocampus_000.nii.gz"
    img.write_bytes(img.read_bytes()[:200])                       # truncated .gz
    nan = np.full((32, 40, 32), np.nan, np.float32)
    nib.save(nib.Nifti1Image(nan, AFFINE), msd / "imagesTr" / "hippocampus_001.nii.gz")
    nib.save(nib.Nifti1Image(np.zeros((32, 40, 32), np.float32), AFFINE), msd / "imagesTr" / "hippocampus_002.nii.gz")
    bad = np.zeros((32, 40, 32), np.uint8)
    bad[10, 10, 10] = 7
    nib.save(nib.Nifti1Image(bad, AFFINE), msd / "labelsTr" / "hippocampus_003.nii.gz")
    s = manifest.build({"msd_task04": str(msd)}, str(tmp_path / "m"))
    p = {k.split("/")[-2] + "/" + k.split("/")[-1]: v for k, v in s["problems"].items()}
    assert "unreadable" in p["imagesTr/hippocampus_000.nii.gz"]
    assert "non-finite" in p["imagesTr/hippocampus_001.nii.gz"]
    assert "all-zero" in p["imagesTr/hippocampus_002.nii.gz"]
    assert "outside [0, 1, 2]" in p["labelsTr/hippocampus_003.nii.gz"]


def test_label_type_is_the_stored_one(tmp_path):
    msd = make_fake_msd(tmp_path, n=2)
    scaled = nib.load(msd / "labelsTr" / "hippocampus_000.nii.gz")
    img = nib.Nifti1Image(np.asarray(scaled.dataobj).astype(np.int16), AFFINE)
    img.header.set_slope_inter(1.0, 0.0)                           # int16 on disk, loads as float
    nib.save(img, msd / "labelsTr" / "hippocampus_000.nii.gz")
    as_float = nib.load(msd / "labelsTr" / "hippocampus_001.nii.gz")
    nib.save(nib.Nifti1Image(np.asarray(as_float.dataobj).astype(np.float32), AFFINE), msd / "labelsTr" / "hippocampus_001.nii.gz")
    s = manifest.build({"msd_task04": str(msd)}, str(tmp_path / "m"))
    assert [k.split("/")[-1] for k in s["problems"]] == ["hippocampus_001.nii.gz"]


def test_missing_slice_and_off_grid_label(tmp_path):
    msd = make_fake_msd(tmp_path, n=2)
    path = msd / "imagesTr" / "hippocampus_000.nii.gz"
    x = np.asarray(nib.load(path).dataobj).copy()
    x[:, 20, :] = 0                                                # a dropped slice in the middle
    nib.save(nib.Nifti1Image(x, AFFINE), path)
    lbl = msd / "labelsTr" / "hippocampus_001.nii.gz"
    y = nib.load(lbl)
    nib.save(nib.Nifti1Image(np.asarray(y.dataobj), np.diag([2.0, 1, 1, 1])), lbl)
    s = manifest.build({"msd_task04": str(msd)}, str(tmp_path / "m"))
    issues = " ".join(s["problems"].values())
    assert "1 empty slice(s) inside" in issues
    assert "not on its image's grid" in issues


def test_split_leaks_by_subject_and_pair(tmp_path):
    msd = make_fake_msd(tmp_path, n=4)
    case = lambda i: {"image": str(msd / "imagesTr" / f"hippocampus_{i:03d}.nii.gz")}
    split = tmp_path / "splits.json"
    # 001 and 002 are a possible left/right pair ((n + 1) // 2 == 1); 000 is in two splits
    split.write_text(json.dumps({"train": [case(0), case(1)], "test": [case(0), case(2), case(3)]}))
    s = manifest.build({"msd_task04": str(msd)}, str(tmp_path / "m"), splits=[str(split)])
    by = {r["unit"]: r for r in s["split_leaks"]}
    assert by["subject_id"]["n_shared"] == 1                       # hippocampus_000 itself
    assert by["leak_group"]["n_shared"] == 2                       # pair000 (file 000) and pair001 (files 001 + 002)
    assert by["leak_group"]["by_splits"] == {"test + train": 2}


def test_identifier_scan_flags_header_text(tmp_path):
    msd = make_fake_msd(tmp_path, n=2)
    path = msd / "imagesTr" / "hippocampus_000.nii.gz"
    img = nib.load(path)
    img.header["descrip"] = b"Patient DOE 20190314"
    nib.save(img, path)
    s = manifest.build({"msd_task04": str(msd)}, str(tmp_path / "m"), quick=True)
    assert len(s["identifier_scan"]) == 1 and len(s["identifier_scan"][0]["patterns"]) == 3   # date, long number, "patient"


def test_layout_and_label_table(tmp_path):
    s, rows, msd, hisub, out = run(tmp_path, layout=str(tmp_path / "standard"))
    std = tmp_path / "standard"
    t1 = std / "mni_hisub25/sub-s01/ses-1/anat/sub-s01_ses-1_space-MNI_res-1mm_T1w.nii.gz"
    lab = std / "mni_hisub25/sub-s01/ses-1/anat/sub-s01_ses-1_hemi-L_space-MNI_res-1mm_dseg.nii.gz"
    assert t1.is_symlink() and lab.is_symlink() and t1.resolve() == (hisub / "s01/s01_t1w_standard_defaced_MNI.nii.gz").resolve()
    assert (std / "msd_task04/sub-hippocampus_000/ses-1/anat/sub-hippocampus_000_ses-1_space-crop_dseg.nii.gz").is_symlink()
    assert (std / "mni_hisub25/atlas/SPAM_SUB_L_MNI.nii.gz").is_symlink()
    assert json.loads((std / "msd_task04/dataset_description.json").read_text())["licence"] == "CC BY-SA 4.0"
    labels = list(csv.DictReader(open(out / "labels.csv")))
    whole = {(r["scheme"], r["name"]) for r in labels if r["whole_hippocampus"] == "True"}
    assert ("msd_anterior_posterior", "anterior") in whole and ("hisub25_subfields", "CA4-DG") in whole
    assert s["layout_links"] == len(rows)


def test_gz_copy_is_named_as_stray(tmp_path):
    hisub = make_fake_hisub(tmp_path / "hisub", subjects=("s01",))
    src = hisub / "s01" / "s01_hippolabels_t1w_standard_L_MNI.nii.gz"
    (hisub / "s01" / "s01_hippolabels_t1w_standard_L_MNI.nii").write_bytes(gzip.decompress(src.read_bytes()))
    s = manifest.build({"mni_hisub25": str(hisub)}, str(tmp_path / "m"))
    kinds = {x["path"].split("/")[-1]: x["kind"] for x in s["stray_files"]["mni_hisub25"]}
    assert kinds["s01_hippolabels_t1w_standard_L_MNI.nii"] == "uncompressed copy of a listed file"
