"""Unit tests for the SAT 3D D6 confocal scripts (scripts/): LIF metadata, 3D measurement, counting frame,
benchmark scoring/anchoring detection and fine-tune model selection. All inputs are synthetic."""

from __future__ import annotations

import json
import struct
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.dont_write_bytecode = True
SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import cpsam_finetune as cf  # noqa: E402
import cpsam_tune as ct  # noqa: E402
import lif_reader as lr  # noqa: E402
import segment_lif_3d as sl  # noqa: E402

tifffile = pytest.importorskip("tifffile")


# ----------------------------------------------------------------------------- LIF reader
def _write_lif(path: Path, *, z_length_m: float, nz=4, ny=3, nx=5, stage=(0.04586, 0.03219), laser405=2.01,
              data=None):
    xml = f"""<LMSDataContainerHeader Version="2"><Element Name="root"><Children>
<Element Name="E-1"><Data><Image><ImageDescription>
<Channels>
<ChannelDescription Resolution="8" LUTName="Blue" BytesInc="0"/>
<ChannelDescription Resolution="8" LUTName="Green" BytesInc="{nx * ny}"/>
</Channels>
<Dimensions>
<DimensionDescription DimID="1" NumberOfElements="{nx}" Origin="0" Length="{(nx - 1) * 1.1375e-6}" Unit="m" BytesInc="1"/>
<DimensionDescription DimID="2" NumberOfElements="{ny}" Origin="0" Length="{(ny - 1) * 1.1375e-6}" Unit="m" BytesInc="{nx}"/>
<DimensionDescription DimID="3" NumberOfElements="{nz}" Origin="1.3443e-3" Length="{z_length_m}" Unit="m" BytesInc="{2 * nx * ny}"/>
</Dimensions></ImageDescription>
<Attachment Name="HardwareSetting" SystemTypeName="TCS SP8">
<ATLConfocalSettingDefinition ObjectiveName="HC PL APO 20x/0.75 DRY" Zoom="1" PinholeAiry="1"
  IsInverseMicroscopeModel="1" StagePosX="{stage[0]}" StagePosY="{stage[1]}">
<DetectorList><Detector Name="HyD 2" IsActive="1" Gain="81.5" Channel="2"/></DetectorList>
<Spectro><MultiBand Channel="2" TargetWaveLengthBegin="410" TargetWaveLengthEnd="556" DyeName=""/></Spectro>
<LDM_Block_Sequential><LDM_Block_Sequential_List>
<ATLConfocalSettingDefinition UserSettingName="Seq. 1">
<LaserLineSetting LaserLine="405" IntensityDev="{laser405}" IsLineChecked="1"/>
<DetectorList><Detector Name="HyD 2" IsActive="1" Channel="2"/></DetectorList>
</ATLConfocalSettingDefinition>
</LDM_Block_Sequential_List></LDM_Block_Sequential>
</ATLConfocalSettingDefinition></Attachment>
</Image></Data><Memory Size="{nz * 2 * ny * nx}" MemoryBlockID="MemBlock_1"/></Element>
</Children></Element></LMSDataContainerHeader>"""
    payload = (np.arange(nz * 2 * ny * nx, dtype=np.uint8) if data is None else np.asarray(data, np.uint8)).tobytes()
    bid = "MemBlock_1"
    with open(path, "wb") as f:
        x = xml.encode("utf-16-le")
        f.write(struct.pack("<ii", 0x70, 0) + b"\x2a" + struct.pack("<i", len(xml)) + x)
        f.write(struct.pack("<ii", 0x70, 0) + b"\x2a" + struct.pack("<q", len(payload)) + b"\x2a")
        f.write(struct.pack("<i", len(bid)) + bid.encode("utf-16-le") + payload)


@pytest.mark.parametrize("z_len, reversed_", [(-3 * 0.2017e-6, True), (3 * 0.2017e-6, False)])
def test_lif_reader_records_z_direction_stage_and_settings(tmp_path, z_len, reversed_):
    p = tmp_path / "t.lif"
    _write_lif(p, z_length_m=z_len)
    (im,) = lr.list_images(p)
    assert im["z_reversed"] is reversed_
    assert im["dz_um"] == pytest.approx(0.2017, rel=1e-6)  # step is |Length| / (N - 1) either way
    assert im["stage_x_mm"] == pytest.approx(45.86) and im["stage_y_mm"] == pytest.approx(32.19)
    assert im["laser_pct_by_line"] == {"405": 2.01}
    assert im["detector_gain_master"] == {"HyD 2": 81.5}
    assert im["inverted_stand"] is True
    assert lr.load_stack(im).shape == (4, 2, 3, 5)
    assert sl.acquisition_fields(im)["laser_405_pct"] == 2.01


# ----------------------------------------------------------------------------- measure()
def _box(shape, sl_):
    m = np.zeros(shape, np.uint16)
    m[sl_] = 1
    return m


def test_measure_orients_z_for_reversed_stacks():
    shape = (10, 30, 30)
    lab = _box(shape, np.s_[0:4, 10:20, 10:20])  # touches array plane 0
    img = np.zeros((shape[0], 2, *shape[1:]), np.float32)
    img[:, 0][lab > 0] = 100.0
    img[:, 1] = 1.0 + np.random.default_rng(0).normal(0, 0.1, shape)
    sp = (1.0, 1.0, 1.0)
    fwd = sl.measure(lab, img, sp, "nuclei").iloc[0]
    rev = sl.measure(lab, img, sp, "nuclei", z_reversed=True).iloc[0]
    assert fwd.touches_z_lo and not fwd.touches_z_hi
    assert rev.touches_z_hi and not rev.touches_z_lo  # plane 0 is the TOP of a top-down stack
    assert fwd.z_from_bottom_um == pytest.approx(1.5)
    assert rev.z_from_bottom_um == pytest.approx(9 - 1.5)
    assert fwd.touches_z_end and rev.touches_z_end  # legacy flag unchanged
    assert fwd.z_um == rev.z_um


def test_measure_counts_only_whole_nuclei_per_cell():
    shape = (12, 40, 40)
    cell = _box(shape, np.s_[1:11, 5:35, 5:35])
    nuc = np.zeros(shape, np.uint16)
    nuc[3:8, 10:18, 10:18] = 1  # whole nucleus
    nuc[3:5, 25:28, 25:28] = 2  # fragment, excluded by other_valid_ids
    img = np.ones((shape[0], 2, *shape[1:]), np.float32)
    img[:, 1][cell > 0] = 50.0
    df = sl.measure(cell, img, (1.0, 1.0, 1.0), "cells", other=nuc, other_valid_ids={1})
    assert df.loc[0, "n_nuclei"] == 1 and df.loc[0, "n_nuc_fragments"] == 1


def test_counting_frame_excludes_forbidden_faces_only():
    df = pd.DataFrame(dict(
        touches_x_lo=[1, 0, 0, 0], touches_x_hi=[0, 1, 0, 0], touches_y_hi=[0, 0, 0, 0],
        touches_z_lo=[0, 0, 1, 0], touches_z_hi=[0, 0, 0, 1],
    ))
    assert sl.counting_frame_mask(df).tolist() == [True, False, True, False]
    assert sl.counting_frame_mask(pd.DataFrame(dict(a=[1]))) is None  # old tables: no silent fallback


def test_binned_extent_drops_remainder_planes():
    s = dict(dz_um=0.2017, nz=192, ny=512, nx=512, dy_um=1.1375, dx_um=1.1375)
    ez, ey, ex = sl.binned_extent_um(s, 1.0)
    assert ez == pytest.approx(190 * 0.2017) and ey == ex == pytest.approx(512 * 1.1375)


# ----------------------------------------------------------------------------- scoring + anchoring
def _two_nuclei(shape=(12, 40, 40)):
    gt = np.zeros(shape, np.uint16)
    gt[2:10, 5:15, 5:15] = 1
    gt[2:10, 22:32, 22:32] = 2
    return gt


def test_score_identity_and_exact_fingerprint():
    gt = _two_nuclei()
    r = ct._score(gt, gt.copy(), (1.0, 1.0, 1.0))
    a = ct._agg([r])
    assert a["pq"] == pytest.approx(1.0) and r["n_exact"] == 2 and r["n_gt_all"] == 2
    shifted = np.roll(gt, 1, axis=2)
    r2 = ct._score(gt, shifted, (1.0, 1.0, 1.0))
    assert r2["n_exact"] == 0 and r2["tp"] == 2


def test_score_detects_split():
    gt = _two_nuclei()
    pr = gt.copy()
    pr[2:10, 5:15, 10:15][pr[2:10, 5:15, 10:15] == 1] = 3
    r = ct._score(gt, pr, (2.0, 2.0, 2.0))
    assert r["splits"] == 1


def test_classical_seed_is_neutral_and_separates_objects():
    img = np.zeros((16, 48, 48), np.float32)
    zz, yy, xx = np.mgrid[:16, :48, :48]
    for cy, cx in ((14, 14), (34, 34)):
        img[(zz - 8) ** 2 / 9 + ((yy - cy) ** 2 + (xx - cx) ** 2) / 36 <= 1] = 200.0
    lab = ct.classical_seed(img, (1.0, 1.0, 1.0), min_vol_um3=50)
    assert lab.max() == 2


def test_classical_seed_halfmax_trims_a_dim_cytoplasmic_halo():
    zz, yy, xx = np.mgrid[:24, :64, :64]
    r2 = (zz - 12) ** 2 / 16 + ((yy - 32) ** 2 + (xx - 32) ** 2) / 36  # nucleus: semi-axes 4 (z), 6 (xy) px
    img = np.where(r2 <= 1, 200.0, 0.0).astype(np.float32)
    img[(r2 > 1) & ((zz - 12) ** 2 / 25 + ((yy - 32) ** 2 + (xx - 32) ** 2) / 81 <= 1)] = 60.0  # cytoplasm halo
    nucleus_vol = int((r2 <= 1).sum())
    raw = ct.classical_seed(img, (1.0, 1.0, 1.0), min_vol_um3=50, edge="otsu")
    hm = ct.classical_seed(img, (1.0, 1.0, 1.0), min_vol_um3=50)
    assert raw.max() == hm.max() == 1
    assert (raw > 0).sum() > 1.5 * nucleus_vol  # Otsu takes the halo in
    assert abs(int((hm > 0).sum()) - nucleus_vol) < 0.25 * nucleus_vol  # half-max edge sits at the nucleus
    with pytest.raises(ValueError):
        ct.classical_seed(img, (1.0, 1.0, 1.0), edge="bogus")


def test_score_flags_anchored_settings_and_reports_unanchored(tmp_path):
    root = tmp_path / "tuning"
    grid = root / "grid_full"
    grid.mkdir(parents=True)
    gt = _two_nuclei()
    other = np.roll(gt, 1, axis=1)
    crops = []
    for cid, split, seed in (("A_dense_A-1", "tune", "setX"), ("B_sparse_B-1", "test", None),
                             ("C_dense_C-1", "tune", None)):
        d = root / "crops" / cid
        d.mkdir(parents=True)
        tifffile.imwrite(d / "gt_nuclei.tif", gt)
        (d / "gt_done").write_text("x")
        tifffile.imwrite(d / "pred_production.tif", other)
        if seed:
            (d / "gt_seed.json").write_text(json.dumps({"source": "grid", "setting": seed}))
        # setX reproduces the GT exactly on A and B (anchored there); on C nothing reproduces it (the neutral crop)
        setx = np.roll(gt, 1, axis=2) if cid.startswith("C") else gt
        np.savez_compressed(grid / f"{cid}.npz", setX=setx, setY=np.roll(gt, 2, axis=2))
        crops.append(dict(id=cid, split=split, cond=cid[0], kind="dense", dz_um=1.0, dy_um=1.0, dx_um=1.0))
    (root / "crops.json").write_text(json.dumps(dict(crops=crops)))
    ct.cmd_score(Namespace(tuning=str(root), grid=[str(grid)], gt_source="corrected", include_unfinished=False,
                           gt_tag=""))
    P = pd.read_csv(root / "scores" / "per_crop.csv")
    anch = P.set_index(["crop", "setting"]).anchored
    assert anch[("A_dense_A-1", "setX")] and anch[("B_sparse_B-1", "setX")]  # declared + fingerprint
    assert not anch[("A_dense_A-1", "setY")] and not anch[("B_sparse_B-1", "production")]
    T = pd.read_csv(root / "scores" / "ranking.csv", index_col=0)
    assert np.isnan(T.loc["setX", "pq_unanchored_test"]) and T.loc["setX", "n_crops_anchored_test"] == 1
    assert T.loc["setY", "pq_unanchored_tune"] == pytest.approx(T.loc["setY", "pq_tune"])
    # pq_neutral: one common crop set (C only) for every setting, unlike pq_unanchored
    assert (T.n_crops_neutral_tune == 1).all() and T.pq_neutral_test.isna().all()
    c_only = P[P.crop == "C_dense_C-1"].set_index("setting")
    for k in T.index:
        r = c_only.loc[k]
        assert T.loc[k, "pq_neutral_tune"] == pytest.approx(r.iou_sum / (r.tp + 0.5 * (r.fp + r.fn)) if r.tp else 0.0)
    seeds = pd.read_csv(root / "scores" / "gt_seed_detected.csv", index_col=0)
    assert set(seeds.loc[["A_dense_A-1", "B_sparse_B-1"], "detected_seed"]) == {"setX"}


def test_gt_tag_keeps_a_reannotation_beside_the_original_ground_truth(tmp_path):
    root = tmp_path / "tuning"
    grid = root / "grid_full"
    grid.mkdir(parents=True)
    gt = _two_nuclei()
    d = root / "crops" / "A_dense_A-1"
    d.mkdir(parents=True)
    tifffile.imwrite(d / "gt_nuclei.tif", gt)  # original (anchored) GT: setX reproduces it exactly
    (d / "gt_done").write_text("x")
    (d / "gt_seed.json").write_text(json.dumps({"source": "grid", "setting": "setX"}))
    tifffile.imwrite(d / "pred_production.tif", gt)
    np.savez_compressed(grid / "A_dense_A-1.npz", setX=gt)
    (root / "crops.json").write_text(json.dumps(dict(crops=[dict(id="A_dense_A-1", split="test", cond="A", kind="dense",
                                                                dz_um=1.0, dy_um=1.0, dx_um=1.0)])))
    assert ct.gt_paths(d, "neutral") == (d / "gt_nuclei_neutral.tif", d / "gt_done_neutral", d / "gt_seed_neutral.json")
    assert ct.gt_paths(d) == (d / "gt_nuclei.tif", d / "gt_done", d / "gt_seed.json")
    assert cf.gt_file(root, "A_dense_A-1", "neutral") == d / "gt_nuclei_neutral.tif"
    ns = dict(tuning=str(root), grid=[str(grid)], gt_source="corrected", include_unfinished=False)
    with pytest.raises(SystemExit):  # no finished neutral annotation yet: nothing to score, nothing written
        ct.cmd_score(Namespace(**ns, gt_tag="neutral"))
    assert not (root / "scores_neutral").exists()

    neutral = np.roll(gt, 2, axis=2)  # the re-annotation moves both nuclei: setX no longer matches voxel for voxel
    tifffile.imwrite(d / "gt_nuclei_neutral.tif", neutral)
    (d / "gt_done_neutral").write_text("x")
    (d / "gt_seed_neutral.json").write_text(json.dumps({"source": "classical", "setting": None}))
    ct.cmd_score(Namespace(**ns, gt_tag="neutral"))
    ct.cmd_score(Namespace(**ns, gt_tag=""))
    new = pd.read_csv(root / "scores_neutral" / "per_crop.csv").set_index("setting")
    old = pd.read_csv(root / "scores" / "per_crop.csv").set_index("setting")
    assert old.loc["setX", "anchored"] and old.loc["setX", "declared_seed"] == "setX"
    assert not new.loc["setX", "anchored"] and new.declared_seed.isna().all()
    assert np.array_equal(tifffile.imread(d / "gt_nuclei.tif"), gt)  # original untouched


# ----------------------------------------------------------------------------- fine-tune selection
def test_select_best_uses_training_crops_not_heldout():
    P = pd.DataFrame(
        dict(pq_train=[0.60, 0.50, 0.55], pq_heldout=[0.40, 0.70, 0.45]),
        index=pd.Index(["ep10_cp0_s0", "ep20_cp1_s0", "ep30_cp0_s1"], name="setting"),
    )
    assert cf.select_best(P, by="train") == "ep10_cp0_s0"
    assert cf.select_best(P, by="heldout") == "ep20_cp1_s0"  # the optimistic oracle, reported separately


def test_pick_settings_never_reports_the_frozen_baseline_as_the_finetuned_result():
    P = pd.DataFrame(
        dict(pq_train=[0.90, 0.50, 0.55, 0.80], pq_heldout=[0.95, 0.40, 0.45, 0.60]),
        index=pd.Index(["frozen_cp0_s0", "ep10_cp0_s0", "ep20_cp0_s0", "frozen_cp1_s0"], name="setting"),
    )
    best, oracle, frozen = cf.pick_settings(P, "train")
    assert (best, oracle, frozen) == ("ep20_cp0_s0", "ep20_cp0_s0", "frozen_cp0_s0")
    assert cf.pick_settings(P.drop(index=["frozen_cp0_s0", "frozen_cp1_s0"]))[2] is None


# ----------------------------------------------------------------------------- production-code contract and --remeasure-from
def test_scripts_match_the_production_engine_api():
    """The 3D scripts build CPSAMEngine(model_path=..., use_gpu=...) and read load_model / weights_sha256 /
    device_str. Guard that contract so a refactor of src/ cannot silently break them."""
    import inspect

    from matrix_mat.if_density.engine import CPSAMEngine

    params = inspect.signature(CPSAMEngine.__init__).parameters
    assert {"model_path", "use_gpu"} <= set(params)
    assert callable(CPSAMEngine.load_model)
    assert isinstance(inspect.getattr_static(CPSAMEngine, "weights_sha256"), property)
    eng = CPSAMEngine(model_path="does-not-exist", use_gpu=False)  # constructing must not load weights
    assert eng.device_str == "cpu"


def test_remeasure_from_reuses_masks_without_a_model(tmp_path, monkeypatch):
    nz, ny, nx = 8, 24, 24
    lif = tmp_path / "t.lif"
    nuc = _box((nz, ny, nx), np.s_[1:6, 4:12, 4:12])
    cel = _box((nz, ny, nx), np.s_[0:7, 2:18, 2:18])
    data = np.random.default_rng(0).integers(5, 15, (nz, 2, ny, nx))  # ZCYX, noisy dim background
    data[:, 0][nuc > 0] += 150
    data[:, 1][cel > 0] += 120
    _write_lif(lif, z_length_m=(nz - 1) * 1.0e-6, nz=nz, ny=ny, nx=nx, data=data)  # dz = 1 um -> no z-binning
    src = tmp_path / "src"
    (src / "masks").mkdir(parents=True)
    tifffile.imwrite(src / "masks" / "E-1_nuclei.tif", nuc)
    tifffile.imwrite(src / "masks" / "E-1_cells.tif", cel)
    out = tmp_path / "out"
    monkeypatch.setenv("MATRIX_MAT_GIT_COMMIT", "test")
    monkeypatch.setitem(sys.modules, "cellpose", None)  # keep the test light; the version probe tolerates it
    monkeypatch.setattr(sys, "argv", ["segment_lif_3d.py", str(lif), "-o", str(out), "--model-path", "does-not-exist",
                                      "--remeasure-from", str(src / "masks"), "--targets", "nuclei", "cells"])
    sl.main()
    assert np.array_equal(tifffile.imread(out / "masks" / "E-1_nuclei.tif"), nuc)
    assert np.array_equal(tifffile.imread(out / "masks" / "E-1_cells.tif"), cel)
    meta = json.loads((out / "run_metadata" / "E-1.json").read_text())
    assert meta["device"] == "cpu (no inference)" and meta["weights_sha256"] is None
    n = pd.read_csv(out / "features" / "E-1_nuclei.csv")
    assert len(n) == 1 and {"z_from_bottom_um", "touches_x_hi", "touches_z_hi"} <= set(n.columns)
    c = pd.read_csv(out / "features" / "E-1_cells.csv")
    assert c.n_nuclei.iloc[0] == 1
    summ = pd.read_csv(out / "summary_by_stack.csv")
    assert {"nuclei_per_mm3_counting_frame", "frac_nucleated_cells_z_end_cut", "laser_405_pct"} <= set(summ.columns)
    assert n.frac_saturated_raw.iloc[0] == 0.0 and summ.nuc_frac_voxels_saturated_raw.iloc[0] == 0.0


def test_saturation_is_counted_on_raw_planes_not_binned_means():
    labels = np.zeros((2, 4, 4), np.uint16)
    labels[:, :2, :2] = 1  # 2 binned planes x 4 px = 8 binned voxels -> 24 raw voxels at k=3
    labels[:, 2:, 2:] = 2
    raw = np.full((7, 4, 4), 100, np.uint8)  # 7 raw planes: the 7th is dropped by binning
    raw[0, :2, :2] = 255  # one raw plane clipped: the binned mean (~152) would hide it
    raw[6] = 255
    f = sl.saturated_fraction_per_label(labels, raw, k=3)
    assert f[1] == pytest.approx(4 / 24) and f[2] == 0.0


# ----------------------------------------------------------------------------- morphology statistics helpers
def _ama():
    pytest.importorskip("sklearn")
    pytest.importorskip("statsmodels")
    import analyze_morphology_advanced as ama

    return ama


def test_holm_adjust_matches_hand_computation_and_keeps_nan():
    ama = _ama()
    out = ama.holm_adjust([0.01, 0.04, 0.03, np.nan])
    assert out[:3] == pytest.approx([0.03, 0.06, 0.06])
    assert np.isnan(out[3])


def test_circle_rect_area_exact_cases_and_grid_check():
    ama = _ama()
    r = 3.0
    assert ama.circle_rect_area(5, 5, r, 0, 10, 0, 10) == pytest.approx(np.pi * r * r)
    assert ama.circle_rect_area(0, 5, r, 0, 10, 0, 10) == pytest.approx(np.pi * r * r / 2)  # centre on an edge
    assert ama.circle_rect_area(0, 0, r, 0, 10, 0, 10) == pytest.approx(np.pi * r * r / 4)  # centre on a corner
    assert ama.circle_rect_area(20, 20, r, 0, 10, 0, 10) == 0.0
    # off-centre, cut by two edges: compare with a fine grid
    cx, cy, x1, y1 = 1.2, 8.7, 10.0, 10.0
    g = np.linspace(0, 10, 2001)
    X, Y = np.meshgrid(g, g)
    grid = ((X - cx) ** 2 + (Y - cy) ** 2 <= r * r).mean() * 100.0
    assert ama.circle_rect_area(cx, cy, r, 0, x1, 0, y1) == pytest.approx(grid, rel=5e-3)


def test_sphere_box_volume_exact_cases():
    ama = _ama()
    r, box = 4.0, (20.0, 20.0, 20.0)
    ball = 4 / 3 * np.pi * r ** 3
    assert ama.sphere_box_volume((10, 10, 10), r, box) == pytest.approx(ball)
    assert ama.sphere_box_volume((10, 10, 0), r, box) == pytest.approx(ball / 2)  # cut by a z face (exact path)
    assert ama.sphere_box_volume((0, 10, 10), r, box) == pytest.approx(ball / 2, rel=1e-4)  # cut in x (sliced path)
    assert ama.sphere_box_volume((0, 0, 0), r, box) == pytest.approx(ball / 8, rel=1e-4)  # box corner
    assert ama.sphere_box_volume_fraction((10, 10, 10), r, box) == pytest.approx(1.0)


def test_containment_weight_is_miles_lantuejoul():
    ama = _ama()
    w = ama.containment_weight(np.array([0.0, 10.0, 15.0, 25.0]), 20.0, floor=0.05)
    assert w == pytest.approx([1.0, 2.0, 4.0, 20.0])  # 1 / ((L - extent) / L), floored


def test_stack_permutation_test_reaches_its_exact_minimum():
    ama = _ama()
    rng = np.random.default_rng(0)
    a = [rng.normal(0, 1, 30) for _ in range(5)]
    b = [rng.normal(10, 1, 30) for _ in range(3)]
    r = ama.stack_permutation_test(a, b)
    assert r["exact"] and r["n_perm"] == 56
    assert r["p"] == pytest.approx(1 / 56) and r["p_min"] == pytest.approx(1 / 56)
    r3 = ama.stack_permutation_test(a[:3], b)  # 3 vs 3, symmetric statistic: a split and its mirror tie
    assert r3["p_min"] == pytest.approx(0.1) and r3["p"] == pytest.approx(0.1)
    same = ama.stack_permutation_test([rng.normal(0, 1, 30) for _ in range(4)], [rng.normal(0, 1, 30) for _ in range(4)])
    assert same["p"] > 0.1  # no signal: stacks, not cells, are the unit, so p stays large


def test_fit_unit_mean_ols_uses_one_row_per_stack():
    ama = _ama()
    rows = []
    for cond, mu, n_st in (("E", 1.0, 5), ("VH", 2.0, 3), ("VM", 1.5, 3)):
        for s in range(n_st):
            for v in (-0.1, 0.0, 0.1):
                rows.append(dict(stack=f"{cond}-{s + 1}", condition=cond, y=mu + 0.05 * s + v))
    df = pd.DataFrame(rows + [dict(stack="VH-1", condition="VH", y=2.0)] * 50)  # 50 extra cells in one stack
    res, info = ama.fit_unit_mean_ols(df, "y", conds=["E", "VM", "VH"])
    assert info["n_units"] == 11 and info["df_resid"] == 11 - 3
    vh = res.set_index("condition").loc["VH"]
    stack_means = df.groupby("stack").y.mean()
    expect = stack_means[[s for s in stack_means.index if s.startswith("VH")]].mean() - \
        stack_means[[s for s in stack_means.index if s.startswith("E")]].mean()
    assert vh.coef == pytest.approx(expect)  # extra cells in VH-1 do not add weight
    assert (res.p_holm >= res.p).all()


def test_is_boundary_flags_negligible_stack_variance():
    ama = _ama()
    assert ama._is_boundary(1e-6, 1.0) and not ama._is_boundary(0.2, 1.0)


def test_gel_map_defaults_to_one_unit_per_condition(tmp_path):
    import plot_morphology_reference as pmr

    stacks = ["E-1", "E-2", "VH-1", "VH-2"]
    gm = pmr.load_gel_map(None, stacks)
    assert gm == {"E-1": "E", "E-2": "E", "VH-1": "VH", "VH-2": "VH"}
    scope = pmr.inference_scope(pmr.gels_per_condition(gm, ["E", "VH"]))
    assert pmr.scope_is_descriptive(scope) and "n_gels=1" in scope
    p = tmp_path / "gels.csv"
    p.write_text("stack,gel\nE-1,gE1\nE-2,gE2\nVH-1,gV1\nVH-2,gV2\n")
    gm2 = pmr.load_gel_map(p, stacks)
    assert pmr.gels_per_condition(gm2, ["E", "VH"]) == {"E": 2, "VH": 2}
    assert not pmr.scope_is_descriptive(pmr.inference_scope(pmr.gels_per_condition(gm2, ["E", "VH"])))
    # the same gel id in two conditions is two gels: units and clusters must never span conditions
    p.write_text("stack,gel\nE-1,g1\nE-2,g2\nVH-1,g1\nVH-2,g2\n")
    gm3 = pmr.load_gel_map(p, stacks)
    assert len(set(gm3.values())) == 4 and gm3["E-1"] != gm3["VH-1"]


def test_inference_scope_flags_unknown_field_to_gel_membership():
    import plot_morphology_reference as pmr

    one = {"E": 1, "VH": 1}
    latent = pmr.inference_scope(one, latent_gels=2)
    assert pmr.scope_is_descriptive(latent) and "2 gels/condition" in latent and "membership unknown" in latent
    assert "n_gels=1" in pmr.inference_scope(one)  # no latent gels: the single-gel label
    assert not pmr.scope_is_descriptive(pmr.inference_scope({"E": 2, "VH": 2}, latent_gels=2))  # a recorded map wins


def test_set_partitions_counts_are_stirling_numbers():
    ama = _ama()
    parts = list(ama.set_partitions(["a", "b", "c", "d", "e"], 2))
    assert len(parts) == 15 and len(list(ama.set_partitions(["a", "b", "c"], 2))) == 3
    assert len(list(ama.set_partitions(list("abcd"), 2))) == 7 and len(list(ama.set_partitions(list("abc"), 1))) == 1
    assert all(sorted(s for b in p for s in b) == list("abcde") and all(b for b in p) for p in parts)
    assert len({ama._assignment_key({"E": p}) for p in parts}) == 15  # no partition listed twice


def _gel_toy():
    rng = np.random.default_rng(3)
    rows = []
    for cond, mu, n_st in (("E", 1.0, 4), ("VM", 1.2, 3), ("VH", 1.6, 3)):
        for s in range(n_st):
            for _ in range(int(rng.integers(3, 9))):  # unequal cells per field
                rows.append(dict(stack=f"{cond}-{s + 1}", condition=cond, y=mu + 0.2 * rng.standard_normal()))
    return pd.DataFrame(rows)


def test_gel_assignment_bounds_refits_the_gel_mean_ols_under_every_assignment():
    ama = _ama()
    df = _gel_toy()
    conds = ["E", "VM", "VH"]
    per, summ = ama.gel_assignment_bounds(ama.stack_sums(df, ["y"]), 2, conds=conds)
    assert per.assignment_id.nunique() == 7 * 3 * 3 and (summ.df_resid == 6 - 3).all()
    for aid in per.assignment_id.unique():
        key = per.loc[per.assignment_id == aid, "assignment"].iloc[0]
        gel = {s: f"{part.split(':')[0]}:{i}" for part in key.split() for i, b in enumerate(part.split(":")[1].split("|"))
               for s in b.split("+")}
        ref, _ = ama.fit_unit_mean_ols(df.assign(gel=df["stack"].map(gel)), "y", "gel", conds=conds)
        got = per[per.assignment_id == aid].set_index("condition")
        for c in ("VM", "VH"):
            r = ref.set_index("condition").loc[c]
            assert (got.loc[c, "coef"], got.loc[c, "p"], got.loc[c, "p_holm"]) == pytest.approx((r.coef, r.p, r.p_holm))
    vh = summ.set_index("condition").loc["VH"]
    assert vh.p_min <= vh.p_median <= vh.p_max and 0 <= vh.frac_holm_lt_05 <= 1


def test_gel_assignment_bounds_weightings_and_candidate():
    ama = _ama()
    df = _gel_toy()
    conds = ["E", "VM", "VH"]
    cand = {"E-1": "E:a", "E-2": "E:a", "E-3": "E:b", "E-4": "E:b", "VM-1": "VM:a", "VM-2": "VM:b", "VM-3": "VM:b",
            "VH-1": "VH:a", "VH-2": "VH:a", "VH-3": "VH:b"}
    per, summ = ama.gel_assignment_bounds(ama.stack_sums(df, ["y"]), 2, conds=conds, candidate=cand)
    hit = per[per.is_candidate & (per.condition == "VH")]
    assert len(hit) == 1 and summ.set_index("condition").loc["VH", "candidate_p"] == pytest.approx(hit.p.iloc[0])
    # fields_equal: gel mean = mean of its field means, whatever the cell counts
    eq = ama.stack_sums(df, ["y"], equal_fields=True)
    fm = df.groupby("stack").y.mean()
    assert (eq.n == 1).all() and np.allclose(eq["sum"].to_numpy(), fm.loc[eq["stack"]].to_numpy())
    per_eq, _ = ama.gel_assignment_bounds(eq, 2, conds=conds, candidate=cand)
    gel_mean = {g: fm[[s for s, gg in cand.items() if gg == g]].mean() for g in set(cand.values())}
    expect = np.mean([gel_mean["VH:a"], gel_mean["VH:b"]]) - np.mean([gel_mean["E:a"], gel_mean["E:b"]])
    assert per_eq[per_eq.is_candidate & (per_eq.condition == "VH")].coef.iloc[0] == pytest.approx(expect)
    # fewer fields than gels in a condition: no bounds rather than a wrong design
    assert ama.gel_assignment_bounds(ama.stack_sums(df[~df["stack"].isin(["VM-2", "VM-3"])], ["y"]), 2,
                                     conds=conds)[1].empty


def test_digitized_sphere_ceiling_is_below_one():
    import plot_morphology_reference as pmr

    sol, sph = pmr.digitized_sphere_ceiling(12.0, (1.0, 1.1375, 1.1375))
    assert 0.8 < sol < 1.0 and 0.8 < sph < 1.0  # a perfectly round object cannot score 1 on this grid


def test_attach_nucleus_pairs_needs_exactly_one_pass_nucleus():
    import plot_morphology_reference as pmr

    cel = pd.DataFrame(dict(stack="E-1", label=[1, 2], n_nuclei=[1, 2], z_to_xy_ratio=[1.2, 1.0]))
    nuc = pd.DataFrame(dict(stack="E-1", label=[10, 11, 12], cell_label=[1, 2, 2], frac_in_cell=[0.9, 0.8, 0.7],
                            z_to_xy_ratio=[0.8, 0.9, 0.9], volume_um3=[500.0, 400.0, 400.0], qc="PASS"))
    out = pmr.attach_nucleus_pairs(cel, nuc).set_index("label")
    assert out.loc[1, "z_to_xy_rel_nucleus"] == pytest.approx(1.5)
    assert np.isnan(out.loc[2, "z_to_xy_rel_nucleus"])


# ----------------------------------------------------------------------------- documented numbers (real SAT 3D D6 outputs)
# Every number quoted in docs/findings/SAT_3D_D6_WORKFLOW.md, the README/CHANGELOG and the workflow SVG is re-derived
# here from the run outputs (output/ is not in git), so a re-run that changes them fails loudly. Skipped without data.
SAT3D = Path(__file__).resolve().parents[2] / "output" / "if3d_SAT_3D_D6"
V2 = SAT3D / "full_3d_final_v2"
MORPH = V2 / "morphology"


def _need(*paths):
    for p in paths:
        if not p.exists():
            pytest.skip(f"SAT 3D D6 outputs not present: {p}")


def _row(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k] == v).to_numpy()
    assert m.sum() == 1, kw
    return df[m].iloc[0]


@pytest.mark.realdata
def test_documented_segmentation_and_benchmark_numbers():
    sc = SAT3D / "tuning" / "scores"
    _need(sc / "ranking.csv", sc / "per_crop.csv", V2 / "summary_by_stack.csv", SAT3D / "full_3d" / "features")
    r = pd.read_csv(sc / "ranking.csv").set_index("setting")
    w, prod = r.loc["d11_ri1_cp1.5_s0_np1-99.95"], r.loc["production"]
    assert (w.pq_test, w.pq_tune, w.f1_iou05_test, w.mean_iou_matched_test) == pytest.approx((0.697, 0.515, 0.762, 0.915), abs=6e-4)
    assert (w.n_crops_anchored_tune, w.n_crops_anchored_test, w.n_gt_tune, w.n_gt_test) == (3, 5, 60, 47)
    assert w.pq_unanchored_tune == pytest.approx(0.208, abs=6e-4) and np.isnan(w.pq_unanchored_test)
    assert (prod.pq_test, prod.pq_tune, prod.f1_iou05_test, prod.vol_ratio_pred_gt_test) == pytest.approx((0.452, 0.383, 0.614, 1.216), abs=6e-4)
    assert r.index[0] == "d11_ri1_cp1.5_s0_np1-99.95"  # ranked first on tune PQ
    # pq_neutral: the only crop anchored to no setting is ER_sparse_ER-2 (8 GT nuclei)
    assert len(r) == 137 and (r.n_crops_neutral_tune == 1).all() and (r.n_gt_neutral_tune == 8).all()
    assert r.pq_neutral_test.isna().all()
    nr = r.pq_neutral_tune.rank(ascending=False, method="min")
    assert round(w.pq_neutral_tune, 3) == 0.135 and nr[w.name] == 2
    assert prod.pq_neutral_tune == 0 and (r.pq_neutral_tune == 0).sum() == 78
    assert r.loc[["d11_ri1_cp1_s0_np1-99.9", "d11_ri1_cp1.5_s0"], "pq_neutral_tune"].round(3).tolist() == [0.067, 0.062]
    near = r[r.index.str.match(r"d11_ri1_cp1(\.5)?_s\d")].pq_unanchored_test.dropna()  # "0.55-0.62" in Step 3
    assert (round(near.min(), 2), round(near.max(), 2)) == (0.55, 0.62)
    pc = pd.read_csv(sc / "per_crop.csv")
    sel = pc[pc.setting == "d11_ri1_cp1.5_s0_np1-99.95"]
    assert (sel.n_exact.sum(), sel.n_gt_all.sum()) == (56, 118)
    assert pc[pc.setting == "production"].n_exact.sum() == 5
    assert (sel.tp[sel.split == "tune"].sum(), sel.fp[sel.split == "tune"].sum(), sel.fn[sel.split == "tune"].sum()) == (38, 22, 22)

    s = pd.read_csv(V2 / "summary_by_stack.csv").set_index("stack")
    assert (s.n_nuclei.sum(), s.n_nuclei_whole.sum(), s.n_nuclei_pass.sum()) == (1301, 916, 779)
    assert (s.n_cells.sum(), s.n_cells_pass.sum(), s.n_cells_pass_with_nucleus.sum()) == (1375, 843, 613)
    e123 = s.loc[["E-1", "E-2", "E-3"]]
    assert (e123.laser_405_pct == 2.01).all() and (s.drop(e123.index).laser_405_pct == 1.01).all()
    assert e123.nuc_frac_voxels_saturated_raw.between(0.09, 0.11).all()
    assert s.drop(e123.index).nuc_frac_voxels_saturated_raw.between(0.004, 0.041).all()
    old = pd.read_csv(SAT3D / "full_3d_final" / "summary_by_stack.csv").set_index("stack")
    ratio = s.nuclei_per_mm3_counting_frame / old.nuclei_per_mm3_imaged
    assert ratio.min() >= 0.81 and ratio.max() <= 1.03

    def multinuc(run, recount):
        rows = []
        for f in sorted((SAT3D / run / "features").glob("*_cells.csv")):
            c = pd.read_csv(f)
            if recount:  # whole-nucleus rule applied to the baseline masks
                n = pd.read_csv(str(f).replace("_cells.csv", "_nuclei.csv"))
                wn = n[(n.volume_um3 >= 250) & ~n.qc_flags.fillna("").str.contains(sl.WHOLE_EXCLUDE)
                       & (n.cell_label > 0) & (n.frac_in_cell >= 0.5)]
                c["n_nuclei"] = c.label.map(wn.groupby("cell_label").size()).fillna(0)
            rows.append(c[(c.qc == "PASS") & (c.n_nuclei >= 1)])
        t = pd.concat(rows)
        return len(t), (t.n_nuclei > 1).mean()

    n0, f0 = multinuc("full_3d", False)
    n1, f1 = multinuc("full_3d", True)
    n2, f2 = multinuc("full_3d_final_v2", False)
    assert (n0, round(f0, 3)) == (787, 0.187) and round(f1, 3) == 0.093 and (n2, round(f2, 3)) == (613, 0.090)


@pytest.mark.realdata
def test_documented_height_trend_within_stacks():
    _need(V2 / "features")
    from scipy.stats import linregress

    sm = pytest.importorskip("statsmodels.formula.api")
    n = pd.concat([pd.read_csv(f) for f in sorted((V2 / "features").glob("*_nuclei.csv"))])
    whole = n[~n.qc_flags.fillna("").str.contains(sl.WHOLE_EXCLUDE)]
    iqr = whole.groupby("stack").z_from_bottom_um.agg(lambda x: np.subtract(*np.percentile(x, [75, 25])))
    rest = iqr.drop(["VH-1", "VH-3"])
    assert (round(rest.min(), 1), round(rest.max(), 1), round(rest.median(), 1)) == (2.7, 9.2, 5.9)
    assert iqr[["VH-1", "VH-3"]].round(0).tolist() == [13, 13]
    n = n[n.qc == "PASS"].copy()
    slopes = {st: linregress(g.z_from_bottom_um, g.z_to_xy_ratio).slope for st, g in n.groupby("stack")}
    assert sum(v > 0 for v in slopes.values()) == 15 and len(slopes) == 17
    n["h10"] = n.z_from_bottom_um / 10
    fit = sm.ols("z_to_xy_ratio ~ h10 + C(stack)", n).fit(
        cov_type="cluster", cov_kwds={"groups": n["stack"].astype("category").cat.codes})
    lo, hi = fit.conf_int().loc["h10"]
    assert (fit.params.h10, lo, hi) == pytest.approx((0.121, 0.066, 0.177), abs=6e-4)


@pytest.mark.realdata
def test_documented_morphology_statistics():
    _need(MORPH / "morphology_advanced_report.md", MORPH / "unit_mean_ols_primary.csv")
    rep = (MORPH / "morphology_advanced_report.md").read_text()
    assert "WARNING — unit of replication" in rep and "42.1% of all mask contacts" in rep
    assert not any(w in rep.lower() for w in ("proving", "proves", "intrinsic", "confirms"))

    z = pd.read_csv(MORPH / "zxy_cell_vs_nucleus_summary.csv").set_index("condition")
    assert z.loc[["E", "ER", "VL", "VM", "VH"], "cell_zxy_median"].round(3).tolist() == [0.854, 0.919, 1.020, 1.193, 1.243]
    assert z.loc[["E", "ER", "VL", "VM", "VH"], "nuc_zxy_median"].round(3).tolist() == [0.737, 0.745, 0.829, 0.988, 1.119]
    assert z.loc[["E", "ER", "VL", "VM", "VH"], "rel_median"].round(3).tolist() == [1.219, 1.265, 1.238, 1.242, 1.186]

    u = pd.read_csv(MORPH / "unit_mean_ols_primary.csv")
    vh = {o: _row(u, outcome=o, condition="VH") for o in u.outcome.unique()}
    assert (vh["z_to_xy_ratio"].coef, vh["z_to_xy_ratio"].ci_lo, vh["z_to_xy_ratio"].ci_hi) == pytest.approx((0.412, 0.326, 0.497), abs=6e-4)
    assert (vh["nuc_z_to_xy_ratio"].coef, vh["nuc_z_to_xy_ratio"].ci_lo) == pytest.approx((0.423, 0.343), abs=6e-4)
    assert (vh["z_to_xy_rel_nucleus"].coef, vh["z_to_xy_rel_nucleus"].p_holm, vh["z_to_xy_rel_nucleus"].f_p) == pytest.approx((-0.110, 0.132, 0.176), abs=6e-4)
    assert vh["z_to_xy_ratio_ml_weighted"].coef == pytest.approx(0.420, abs=6e-4)
    assert (vh["circularity_2d"].coef, vh["circularity_2d"].p_holm) == pytest.approx((-0.104, 0.049), abs=6e-4)
    assert (vh["solidity_3d"].p_holm, vh["solidity_rel"].coef, vh["solidity_rel"].p_holm) == pytest.approx((0.145, -0.064, 0.141), abs=6e-4)
    assert (vh["p_protrusive"].coef, vh["p_protrusive"].p_holm) == pytest.approx((0.314, 0.043), abs=6e-4)
    assert (u.df_resid == 12).all()

    gfit = json.loads((MORPH / "gmm_model_fit.json").read_text())
    gmm = gfit["ic_table"]
    bic = [gmm[f"k{k}"]["bic"] for k in range(1, 6)]
    assert bic == pytest.approx([4427.5, 4165.9, 4150.0, 4142.0, 4175.2], abs=0.06)
    assert int(np.argmin(bic)) + 1 == 4  # BIC does not pick two states
    sens = gfit["sensitivity_solidity_rel"]
    assert sens["features"][0] == "solidity_rel" and sens["bic_selected_k"] == 4
    assert [sens["bic"][f"k{k}"] for k in range(1, 6)] == pytest.approx([4422.9, 4158.6, 4153.1, 4140.9, 4173.5], abs=0.06)

    tl = pd.read_csv(MORPH / "tail_fractions_by_condition.csv")
    for rule, thr, e_frac, vh_frac, vh_holm in (("solidity_rel_lt_15sdE", 0.715, 0.080, 0.202, 0.14),
                                                ("sphericity_rel_lt_15sdE", 0.715, 0.057, 0.153, 0.29)):
        e, v = _row(tl, rule=rule, condition="E"), _row(tl, rule=rule, condition="VH")
        assert (round(e.threshold, 3), round(e.pooled_fraction, 3), round(v.pooled_fraction, 3)) == (thr, e_frac, vh_frac)
        assert round(v.p_stack_vs_E_holm, 2) == vh_holm
    assert "digitization-capped" in _row(tl, rule="solidity_3d_lt_fixed", condition="E").label
    assert "solidity_rel < 0.715" in rep and "Pfannenstill" not in rep

    zc = pd.read_csv(MORPH / "z_end_exclusion_by_stack.csv").set_index("stack").frac_z_end_cut
    s = pd.read_csv(V2 / "summary_by_stack.csv").set_index("stack").frac_nucleated_cells_z_end_cut
    assert np.allclose(zc.sort_index(), s.sort_index())  # the two z-end-cut definitions coincide

    wd = pd.read_csv(MORPH / "wasserstein_distances.csv")
    wvh = {m: _row(wd, metric=m, cond_a="E", cond_b="VH") for m in wd.metric.unique()}
    assert (wd.perm_unit == "stack").all() and (wd.p_holm_all > 0.99).all()
    assert wvh["z_to_xy_ratio"].p_perm == pytest.approx(1 / 56) and wvh["z_to_xy_ratio"].p_holm_vsE_within_metric == pytest.approx(0.0714, abs=1e-3)
    assert [round(wvh[m].p_perm, 3) for m in ("p_protrusive", "circularity_2d", "solidity_3d", "aspect_ratio_xy", "z_to_xy_rel_nucleus")] \
        == [0.054, 0.071, 0.071, 0.071, 0.089]

    g = pd.read_csv(MORPH / "mixed_effects_logistic_protrusive.csv")
    g = g[g.framework == "GEE_Exchangeable"]
    assert (g.cov_type == "bias_reduced").all() and (g.n_clusters == 17).all()
    m2, m3 = _row(g, model="adj_true_density_z", term="cond_VH"), _row(g, model="adj_density_touch_z", term="cond_VH")
    assert (round(m2.or_val, 2), round(m2.or_ci_lo, 2), round(m2.or_ci_hi, 2), round(m2.p, 3)) == (2.08, 1.00, 4.30, 0.049)
    assert (round(m3.or_val, 2), round(m3.p, 3)) == (1.79, 0.125)

    iso = pd.read_csv(MORPH / "isolated_vs_touching_summary.csv")
    iso = iso[(iso.contact_def == "nucleated_neighbour") & (iso.contact_state == "isolated")].set_index("condition")
    assert iso.n_cells.sum() == 247
    assert iso.loc[["E", "ER", "VL", "VM", "VH"], "w_protrusive"].round(3).tolist() == [0.222, 0.240, 0.323, 0.381, 0.408]
    ui = pd.read_csv(MORPH / "unit_mean_ols_isolated.csv")
    ui = ui[ui.outcome == "p_protrusive"].set_index("condition")
    assert (round(ui.loc["VH", "p"], 3), round(ui.loc["VH", "p_holm"], 3)) == (0.013, 0.051)
    assert ui.loc[["VM", "VL", "ER"], "p_holm"].round(2).tolist() == [0.12, 0.34, 0.68]
    assert (vh["z_to_xy_rel_nucleus"].ci_lo, vh["z_to_xy_rel_nucleus"].ci_hi) == pytest.approx((-0.210, -0.010), abs=6e-4)

    cel = pd.read_csv(MORPH / "cells_morphology.csv")
    assert cel.solidity_ceiling.between(0.879, 0.951).all() and cel.sphericity_ceiling.between(0.912, 0.939).all()
    assert len(cel) == 613 and int((cel.circularity_2d > 1).sum()) == 6


@pytest.mark.realdata
def test_documented_gel_assignment_bounds():
    """Two gels per condition, field membership unknown: the numbers SAT_3D_D6_WORKFLOW.md and the audit quote.
    Regenerate with --candidate-gel-map docs/findings/sat3d_d6_candidate_gel_map.csv."""
    _need(MORPH / "gel_assignment_bounds.csv")
    rep = (MORPH / "morphology_advanced_report.md").read_text()
    assert "## 5b. Gel-level bounds" in rep and "field-to-gel membership unknown" in rep
    g = pd.read_csv(MORPH / "gel_assignment_bounds.csv")
    assert (g.n_assignments == 1215).all() and (g.df_resid == 5).all() and not g.sampled.any()
    assert set(g.weighting) == {"cells_pooled", "fields_equal"}

    def frac(w, c, o):
        return round(_row(g, weighting=w, condition=c, outcome=o).frac_holm_lt_05, 3)

    for w in ("cells_pooled", "fields_equal"):
        for c in ("VM", "VH"):  # axial ratio: every assignment, both weightings, cells and nuclei
            assert frac(w, c, "z_to_xy_ratio") == 1.0 and frac(w, c, "nuc_z_to_xy_ratio") == 1.0
        for o in ("aspect_ratio_xy", "eq_diam_um"):
            assert frac(w, "VH", o) == 0.0
    vh = {(w, o): frac(w, "VH", o) for w in ("cells_pooled", "fields_equal")
          for o in ("p_protrusive", "circularity_2d", "solidity_3d", "shape_pc1", "z_to_xy_rel_nucleus")}
    assert vh == {("cells_pooled", "p_protrusive"): 0.416, ("cells_pooled", "circularity_2d"): 0.371,
                  ("cells_pooled", "solidity_3d"): 0.107, ("cells_pooled", "shape_pc1"): 0.165,
                  ("cells_pooled", "z_to_xy_rel_nucleus"): 0.021,
                  ("fields_equal", "p_protrusive"): 0.033, ("fields_equal", "circularity_2d"): 0.038,
                  ("fields_equal", "solidity_3d"): 0.0, ("fields_equal", "shape_pc1"): 0.0,
                  ("fields_equal", "z_to_xy_rel_nucleus"): 0.06}
    c = _row(g, weighting="cells_pooled", condition="VH", outcome="z_to_xy_ratio")
    assert (round(c.coef_median, 3), round(c.p_max, 4)) == (0.421, 0.0021)
    cand = {o: round(_row(g, weighting="cells_pooled", condition="VH", outcome=o).candidate_p_holm, 2)
            for o in ("z_to_xy_ratio", "nuc_z_to_xy_ratio", "circularity_2d", "p_protrusive")}
    assert cand == {"z_to_xy_ratio": 0.01, "nuc_z_to_xy_ratio": 0.0, "circularity_2d": 0.35, "p_protrusive": 0.38}


@pytest.mark.realdata
def test_documented_finetune_and_z_end_numbers():
    ft = SAT3D / "tuning"
    _need(ft / "finetune_ep30", ft / "finetune_v1", V2 / "summary_by_stack.csv")
    expect = {  # (held-out PQ chosen on held-out [as reported], held-out PQ chosen on the training crops)
        "finetune_ep30/foldA_lr1e5": (0.560, 0.560), "finetune_ep30/foldB_lr1e5": (0.367, 0.345),
        "finetune_ep30/split82_lr1e5": (0.595, 0.497), "finetune_v1/foldA_lr1e5": (0.529, 0.480),
        "finetune_v1/foldA_lr3e5": (0.474, 0.474), "finetune_v1/foldB_lr1e5": (0.385, 0.375),
        "finetune_v1/split82_lr1e5": (0.518, 0.486),
    }
    max_train = []
    for run, (oracle, honest) in expect.items():
        e = pd.read_csv(ft / run / "eval_ranking.csv")
        assert round(e.pq_heldout.max(), 3) == oracle, run
        ei = e.set_index("setting")
        assert round(ei.loc[cf.select_best(ei, by="train"), "pq_heldout"], 3) == honest, run
        max_train.append(e.pq_train.max())
    assert round(min(max_train), 2) == 0.43 and round(max(max_train), 2) == 0.66
    s = pd.read_csv(V2 / "summary_by_stack.csv")
    med = s.groupby("condition").frac_nucleated_cells_z_end_cut.median()
    assert med[["E", "ER", "VL", "VM", "VH"]].tolist() == pytest.approx([0.31, 0.10, 0.28, 0.16, 0.27], abs=0.006)
    top = s.set_index("stack").frac_nucleated_cells_z_end_cut
    assert top.idxmax() == "E-4" and round(top.max(), 2) == 0.65


@pytest.mark.slow
@pytest.mark.realdata
def test_documented_normalization_bounds_from_the_lif():
    lif = Path(__file__).resolve().parents[2] / "Experimental data " / "26_11_16 SAT 3D D6" / "26_11_16 SAT 3D D6.lif"
    _need(lif)
    hi = {}
    for s in lr.list_images(lif):
        if s["snapshot"] or s["nz"] < 2:
            continue
        img, _, _ = sl.zbin(lr.load_stack(s), s["dz_um"], 1.0)
        hi[s["name"]] = (float(np.percentile(img[:, 0], 99)), sl.norm_bounds(img[:, 0], "p1-99.95")[1][1])
    p99 = [v[0] for v in hi.values()]
    p9995 = [v[1] for v in hi.values()]
    assert (round(min(p99), 1), round(max(p99), 1)) == (13.2, 74.2)
    assert (round(min(p9995), 1), round(max(p9995), 1)) == (103.4, 255.0)
    assert round(hi["E-5"][1], 1) == 103.4 and round(hi["E-1"][1], 1) == 240.8
    assert min(hi[k][1] for k in ("E-1", "E-2", "E-3")) > 240


@pytest.mark.slow
@pytest.mark.realdata
def test_documented_cell_to_nucleus_volume_ratio():
    """Step 5 row `cell/nuc vol < 1.2`: cell voxels / voxels of the whole nuclei whose majority lies in that cell,
    over PASS nucleated cells holding at least one whole nucleus."""

    def frac_low(run):
        ratios = []
        for f in sorted((SAT3D / run / "features").glob("*_cells.csv")):
            st = f.name[: -len("_cells.csv")]
            c, n = pd.read_csv(f), pd.read_csv(f.with_name(f"{st}_nuclei.csv"))
            cm, nm = (tifffile.imread(SAT3D / run / "masks" / f"{st}_{k}.tif") for k in ("cells", "nuclei"))
            whole = set(n.label[(n.volume_um3 >= 250) & ~n.qc_flags.fillna("").str.contains(sl.WHOLE_EXCLUDE)])
            nvox, cvox = np.bincount(nm.ravel()), np.bincount(cm.ravel())
            m = (nm > 0) & (cm > 0)
            pair = pd.DataFrame({"n": nm[m], "c": cm[m]}).value_counts().reset_index(name="k")
            pair = pair.sort_values("k", ascending=False).drop_duplicates("n")
            pair = pair[pair.n.isin(whole)]
            nucv = pd.Series(nvox[pair.n.to_numpy()], index=pair.c.to_numpy()).groupby(level=0).sum()
            for lab in c.label[(c.qc == "PASS") & (c.n_nuclei >= 1)]:
                if lab in nucv.index:
                    ratios.append(cvox[lab] / nucv[lab])
        r = np.asarray(ratios)
        return len(r), round(float((r < 1.2).mean()), 3)

    _need(SAT3D / "full_3d" / "masks", V2 / "masks")
    assert frac_low("full_3d") == (636, 0.066)
    assert frac_low("full_3d_final_v2") == (613, 0.013)
