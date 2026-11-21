"""Tests for hippo.cohort: completeness, geometry (anisotropy, obliquity, affines), intensity, labels, subgroups."""
import csv
import json

import nibabel as nib
import numpy as np

from hippo import cohort, manifest
from synthetic import make_fake_msd
from test_manifest import make_fake_hisub


def build(tmp_path, **kw):
    """Manifest over a fake MSD + fake MNI-HISUB25, then the cohort report."""
    msd = make_fake_msd(tmp_path, n=4)
    hisub = make_fake_hisub(tmp_path / "hisub")
    manifest.build({"msd_task04": str(msd), "mni_hisub25": str(hisub)}, str(tmp_path / "m"))
    return msd, hisub, tmp_path / "m" / "manifest.csv"


def test_report_covers_both_datasets(tmp_path):
    *_, man = build(tmp_path)
    s = cohort.run(str(man), str(tmp_path / "c"))
    assert set(s["geometry"]) == {"msd_task04", "mni_hisub25"}
    assert s["geometry"]["msd_task04"]["spacing_mm"] == {"1x1x1": 8}
    assert s["geometry"]["msd_task04"]["labels_checked_against_image"] == 4
    assert s["geometry"]["mni_hisub25"]["label_affine_mismatch"] == {}
    lab = s["labels"]["msd_task04"]
    assert set(lab["foreground_share_by_value"]) == {"1", "2"} and lab["n_empty"] == 0
    assert s["labels"]["mni_hisub25"]["by_side"] == {"L": 2, "R": 2}
    assert len(s["figures"]) == 3 and all((tmp_path / "c" / "figures" / f).exists()
                                          for f in ("geometry.png", "intensity.png", "label_placement.png"))
    comp = {(r["dataset"], r["field"]): r for r in csv.DictReader(open(tmp_path / "c" / "completeness.csv"))}
    assert comp[("msd_task04", "vendor")]["missing"] == "0"          # dataset-level metadata from the paper
    assert comp[("msd_task04", "field_strength")]["missing_pct"] == "100.0"


def test_anisotropic_oblique_and_off_grid_label(tmp_path):
    msd = make_fake_msd(tmp_path, n=2)
    img = msd / "imagesTr" / "hippocampus_000.nii.gz"
    x = np.asarray(nib.load(img).dataobj)
    c, s = np.cos(np.radians(10)), np.sin(np.radians(10))
    tilted = np.array([[0.8, 0, 0, 0], [0, 0.8 * c, -2 * s, 0], [0, 0.8 * s, 2 * c, 0], [0, 0, 0, 1]])
    nib.save(nib.Nifti1Image(x, tilted), img)                     # 0.8 x 0.8 x 2 mm, tilted 10 degrees
    manifest.build({"msd_task04": str(msd)}, str(tmp_path / "m"))
    s = cohort.run(str(tmp_path / "m" / "manifest.csv"), str(tmp_path / "c"), figures=False)
    g = s["geometry"]["msd_task04"]
    assert g["anisotropic"]["n"] == 1
    assert list(g["oblique"].values())[0] == 10.0
    assert len(g["label_affine_mismatch"]) == 1                   # its label kept the plain affine


def test_intensity_groups_and_proposal(tmp_path):
    msd = make_fake_msd(tmp_path, n=4)
    for i, scale in ((0, 1000), (1, 400000)):
        p = msd / "imagesTr" / f"hippocampus_{i:03d}.nii.gz"
        nib.save(nib.Nifti1Image(np.asarray(nib.load(p).dataobj) * scale, np.eye(4)), p)
    manifest.build({"msd_task04": str(msd)}, str(tmp_path / "m"))
    s = cohort.run(str(tmp_path / "m" / "manifest.csv"), str(tmp_path / "c"), figures=False)
    i = s["intensity"]["msd_task04"]
    assert len(i["scale_groups"]) == 3
    assert any(p.startswith("required") for p in i["proposal"])


def test_scale_groups_split_at_gaps_not_powers_of_ten():
    # MSD-like: two groups straddle 100 and 1000, a third near 4e5
    p99 = np.array([84, 146, 527, 1385, 302492, 509518], float)
    g = cohort.scale_groups(p99)
    assert len(set(g)) == 3 and g[0] == g[1] and g[2] == g[3] and g[4] == g[5]


def test_metadata_file_and_confounding(tmp_path):
    *_, man = build(tmp_path)
    meta = tmp_path / "meta.csv"
    meta.write_text("subject_id,vendor,diagnosis\n"
                    "mni_hisub25:s01,Siemens,healthy\nmni_hisub25:s02,Siemens,healthy\n")
    s = cohort.run(str(man), str(tmp_path / "c"), metadata=str(meta), figures=False)
    rows = list(csv.DictReader(open(tmp_path / "c" / "files.csv")))
    s01 = next(r for r in rows if r["subject_id"] == "mni_hisub25:s01")
    assert s01["vendor"] == "Siemens" and "vendor=metadata file" in s01["metadata_source"]
    # each dataset comes from one vendor: dataset is confounded with vendor
    assert {"field": "dataset", "value": "msd_task04", "only_from": "vendor", "source": "Philips"} in s["confounding"]
    sub = list(csv.DictReader(open(tmp_path / "c" / "subgroups.csv")))
    assert {"dataset": "mni_hisub25", "field": "vendor", "value": "Siemens", "n_images": "4"} in sub


def test_exclude_skips_files(tmp_path):
    *_, man = build(tmp_path)
    s = cohort.run(str(man), str(tmp_path / "c"), exclude="hippolabels", figures=False)
    assert "mni_hisub25" not in s["labels"]
    json.loads((tmp_path / "c" / "summary.json").read_text())
