"""Fine-tune Cellpose-SAM (cpsam_v2) on 3D orthoslices with exact inference-norm parity and evaluate full-context 3D.

Model selection is done on the TRAINING crops only (checkpoint x cellprob x smooth), and the held-out crops are
scored once for that choice; the held-out-optimal setting is reported separately as an optimistic 'oracle'.
`--include-frozen` scores the frozen cpsam_v2 through the identical evaluation path (same crops, context and
settings grid), which is the only fair baseline: comparing against the grid-search test PQ mixes crop sets,
evaluation context and selection rules. GT objects that are voxel-identical to a prediction (anchored GT, see
cpsam_tune.py) are counted in `exact_frac_*`; a model scored on GT seeded from its own output is not comparable.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cpsam_tune as ct  # noqa: E402
from lif_reader import load_stack  # noqa: E402
from segment_lif_3d import norm_bounds, zbin  # noqa: E402

EXPERIMENTS = {
    "foldA_lr1e5": dict(heldout_split="test", lr=1e-5, nimg_per_epoch=256),
    "foldA_lr3e5": dict(heldout_split="test", lr=3e-5, nimg_per_epoch=256),
    "foldB_lr1e5": dict(heldout_split="tune", lr=1e-5, nimg_per_epoch=256),
    "split82_lr1e5": dict(heldout_ids=("ER_dense_ER-1", "VM_dense_VM-2"), lr=1e-5, nimg_per_epoch=320),
}

EVAL_CELLPROBS = (0.0, 0.5, 1.0, 1.5, 2.0)
EVAL_SMOOTHS = (0.0, 1.0)


def _split_crops(crops, exp_name: str):
    cfg = EXPERIMENTS[exp_name]
    if "heldout_ids" in cfg:
        held = set(cfg["heldout_ids"])
        train = [c for c in crops if c["id"] not in held]
        val = [c for c in crops if c["id"] in held]
    else:
        hs = cfg["heldout_split"]
        train = [c for c in crops if c["split"] != hs]
        val = [c for c in crops if c["split"] == hs]
    return train, val


def _relabel_2d_components(sl: np.ndarray, min_px: int = 15) -> np.ndarray:
    """Split disconnected 8-connected components per label ID and keep >= min_px as contiguous int32."""
    from scipy.ndimage import label as cc_label

    if sl.max() == 0:
        return np.zeros(sl.shape, dtype=np.int32)
    struct8 = np.ones((3, 3), dtype=int)
    out = np.zeros(sl.shape, dtype=np.int32)
    nxt = 1
    for lid in np.unique(sl):
        if lid == 0:
            continue
        sub, ncc = cc_label(sl == lid, structure=struct8)
        for c in range(1, ncc + 1):
            m = sub == c
            if int(m.sum()) >= min_px:
                out[m] = nxt
                nxt += 1
    return out


def _extract_orthoslices(img_3d: np.ndarray, gt_3d: np.ndarray):
    """Extract XY (step 2), XZ (step 8), and YZ (step 8) 2D slices with subsampled empty gel slices."""
    lz, ly, lx = img_3d.shape
    raw_pairs = []
    for z in range(0, lz, 2):
        raw_pairs.append((img_3d[z], gt_3d[z]))
    for y in range(0, ly, 8):
        raw_pairs.append((img_3d[:, y, :], gt_3d[:, y, :]))
    for x in range(0, lx, 8):
        raw_pairs.append((img_3d[:, :, x], gt_3d[:, :, x]))

    fg, bg = [], []
    for im_sl, gt_sl in raw_pairs:
        lbl = _relabel_2d_components(gt_sl, min_px=15)
        im_f = np.ascontiguousarray(im_sl, dtype=np.float32)
        if lbl.max() > 0:
            fg.append((im_f, lbl))
        else:
            bg.append((im_f, lbl))

    n_bg_keep = min(len(bg), max(4, int(round(0.25 * len(fg)))))
    if n_bg_keep > 0 and len(bg) > n_bg_keep:
        idx = np.linspace(0, len(bg) - 1, n_bg_keep, dtype=int)
        bg = [bg[i] for i in idx]
    else:
        bg = bg[:n_bg_keep]

    combined = fg + bg
    return [x[0] for x in combined], [x[1] for x in combined], len(fg), len(bg)


def gt_file(tuning_dir: Path, crop_id: str, gt_tag: str = "") -> Path:
    """GT volume of a crop; gt_tag selects a re-annotated version (cpsam_tune.py annotate --gt-tag)."""
    return tuning_dir / "crops" / crop_id / (f"gt_nuclei_{gt_tag}.tif" if gt_tag else "gt_nuclei.tif")


def _prepare_dataset(lif_path: str, tuning_dir: Path, crops: list[dict], norm_name: str, diameter: float,
                     gt_tag: str = ""):
    from scipy.ndimage import zoom

    stacks_meta = ct._binned_stacks(lif_path)
    needed = sorted({c["stack"] for c in crops})
    stack_cache = {}
    for name in needed:
        s = stacks_meta[name]
        img, _, dz = zbin(load_stack(s), s["dz_um"], 1.0)
        vol_ch0 = np.ascontiguousarray(img[:, 0], dtype=np.float32)
        norm_arg, lowhigh = norm_bounds(vol_ch0, norm_name)
        if lowhigh is None:
            lowhigh = [float(x) for x in np.percentile(vol_ch0, [1.0, 99.0])]
            lowhigh[1] = max(lowhigh[1], lowhigh[0] + 1.0)
        stack_cache[name] = dict(meta=s, vol_ch0=vol_ch0, dz=dz, norm_arg=norm_arg, lowhigh=lowhigh)

    rescale = 30.0 / diameter
    crop_slices = {}
    crop_stats = []
    for c in crops:
        cid = c["id"]
        st = stack_cache[c["stack"]]
        s = st["meta"]
        vol_ch0 = st["vol_ch0"]
        lo, hi = st["lowhigh"]
        W, y0, x0 = c["size"], c["y0"], c["x0"]
        raw_crop = vol_ch0[:, y0 : y0 + W, x0 : x0 + W]
        norm_crop = (raw_crop - lo) / (hi - lo)

        import tifffile

        gt = tifffile.imread(gt_file(tuning_dir, cid, gt_tag))
        assert gt.shape == raw_crop.shape, f"{cid}: gt {gt.shape} != crop {raw_crop.shape}"

        aniso = st["dz"] / s["dx_um"]
        lz, ly, lx = norm_crop.shape
        new_shape = (int(lz * aniso * rescale), int(ly * rescale), int(lx * rescale))
        factors = tuple(n / o for n, o in zip(new_shape, norm_crop.shape, strict=True))
        norm_rescaled = zoom(norm_crop, factors, order=1, mode="nearest")
        gt_rescaled = zoom(gt, factors, order=0, mode="nearest")
        assert norm_rescaled.shape == new_shape and gt_rescaled.shape == new_shape, (
            norm_rescaled.shape,
            gt_rescaled.shape,
            new_shape,
        )

        imgs, lbls, n_fg, n_bg = _extract_orthoslices(norm_rescaled, gt_rescaled)
        crop_slices[cid] = (imgs, lbls)
        crop_stats.append(
            dict(
                id=cid,
                split=c["split"],
                orig_shape=raw_crop.shape,
                rescaled_shape=new_shape,
                aniso=round(aniso, 4),
                lowhigh=(round(lo, 2), round(hi, 2)),
                norm_minmax=(round(float(norm_crop.min()), 3), round(float(norm_crop.max()), 3)),
                fg_slices=n_fg,
                bg_slices=n_bg,
            )
        )
    return stack_cache, crop_slices, crop_stats


def _discover_checkpoints(models_dir: Path, exp_name: str, final_epochs: int) -> list[tuple[str, Path]]:
    """Return sorted (tag, path) pairs for saved intermediate and final checkpoints."""
    ckpts: list[tuple[int, str, Path]] = []
    prefix = f"{exp_name}_epoch_"
    if models_dir.exists():
        for p in models_dir.iterdir():
            if p.is_file() and p.name.startswith(prefix):
                ep = int(p.name[len(prefix) :])
                ckpts.append((ep, f"ep{ep}", p))
        ckpts.sort(key=lambda x: x[0])
        final_p = models_dir / exp_name
        if final_p.is_file():
            ckpts.append((final_epochs, f"ep{final_epochs}", final_p))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints found for exp={exp_name!r} in {models_dir}")
    return [(tag, path) for _, tag, path in ckpts]


def select_best(P, by: str = "train") -> str:
    """Pick the setting with the highest PQ on `by` ('train' = in-sample crops, the honest choice; 'heldout' =
    oracle selection on the evaluation crops, optimistic). Ties broken by the other role's PQ, then by name."""
    other = "heldout" if by == "train" else "train"
    key = P.reset_index().rename(columns={"index": "setting"})
    if "setting" not in key.columns:
        key = key.rename(columns={key.columns[0]: "setting"})
    sort_cols = [f"pq_{by}"] + ([f"pq_{other}"] if f"pq_{other}" in key.columns else []) + ["setting"]
    asc = [False] * (len(sort_cols) - 1) + [True]
    return str(key.sort_values(sort_cols, ascending=asc).iloc[0]["setting"])


def pick_settings(P, select_on: str = "train") -> tuple[str, str, str | None]:
    """(fine-tuned choice, held-out oracle choice, frozen-baseline choice or None). The fine-tuned result must come
    from a fine-tuned checkpoint: frozen_* rows (from --include-frozen) are only the reference, chosen by the same rule."""
    frozen = P.index.str.startswith("frozen_")
    Pt, Pf = P[~frozen], P[frozen]
    return (select_best(Pt, by=select_on), select_best(Pt, by="heldout"),
            select_best(Pf, by=select_on) if len(Pf) else None)


def _evaluate_checkpoint(
    ckpt_path: Path,
    ckpt_tag: str,
    stack_cache: dict,
    crops: list[dict],
    heldout_ids: set[str],
    tuning_dir: Path,
    diameter: float,
    eval_batch_size: int,
    eval_context: str = "full",
    frozen_model_path: str | None = None,
    gt_tag: str = "",
):
    import tifffile
    from cellpose import models
    from scipy.ndimage import gaussian_filter

    if ckpt_path is None:  # the frozen cpsam_v2 baseline, scored through exactly the same path
        from matrix_mat.if_density.engine import CPSAMEngine

        model = CPSAMEngine(model_path=str(frozen_model_path), use_gpu=True).load_model()
    else:
        model = models.CellposeModel(pretrained_model=str(ckpt_path), gpu=True)
    niter = int(200 / (30.0 / diameter))

    flow_cache = {}
    if eval_context == "full":
        for name, st in stack_cache.items():
            s = st["meta"]
            aniso = st["dz"] / s["dx_um"]
            _, flows, _ = model.eval(
                np.array(st["vol_ch0"], dtype=np.float32, copy=True),
                z_axis=0,
                channel_axis=None,
                diameter=diameter,
                do_3D=True,
                anisotropy=aniso,
                batch_size=eval_batch_size,
                compute_masks=False,
                normalize=st["norm_arg"],
            )
            dP, cp = flows[1], flows[2]
            assert dP.shape == (3, *st["vol_ch0"].shape) and cp.shape == st["vol_ch0"].shape
            flow_cache[name] = (dP, cp)

    gt_map = {c["id"]: tifffile.imread(gt_file(tuning_dir, c["id"], gt_tag)) for c in crops}
    per_crop_rows = []
    setting_masks = {}

    for c in crops:
        cid = c["id"]
        st = stack_cache[c["stack"]]
        s = st["meta"]
        W, p, y0, x0 = c["size"], c["pad"], c["y0"], c["x0"]
        py0, px0 = max(0, y0 - p), max(0, x0 - p)
        py1, px1 = min(s["ny"], y0 + W + p), min(s["nx"], x0 + W + p)
        oy, ox = y0 - py0, x0 - px0
        sub_shape = (st["vol_ch0"].shape[0], py1 - py0, px1 - px0)

        if eval_context == "full":
            dP_full, cp_full = flow_cache[c["stack"]]
            dP_sub = np.ascontiguousarray(dP_full[:, :, py0:py1, px0:px1])
            cp_sub = np.ascontiguousarray(cp_full[:, py0:py1, px0:px1])
        else:
            sub = st["vol_ch0"][:, py0:py1, px0:px1]
            aniso = st["dz"] / s["dx_um"]
            _, flows, _ = model.eval(
                np.array(sub, dtype=np.float32, copy=True),
                z_axis=0,
                channel_axis=None,
                diameter=diameter,
                do_3D=True,
                anisotropy=aniso,
                batch_size=eval_batch_size,
                compute_masks=False,
                normalize=st["norm_arg"],
            )
            dP_sub = np.ascontiguousarray(flows[1])
            cp_sub = np.ascontiguousarray(flows[2])
            assert dP_sub.shape == (3, *sub.shape) and cp_sub.shape == sub.shape

        sp = (st["dz"], s["dy_um"], s["dx_um"])
        role = "heldout" if cid in heldout_ids else "train"

        for sm in EVAL_SMOOTHS:
            dPs = gaussian_filter(dP_sub, [0, sm, sm, sm]) if sm else dP_sub
            for t in EVAL_CELLPROBS:
                m = model._compute_masks(
                    sub_shape,
                    dPs,
                    cp_sub,
                    flow_threshold=0.4,
                    cellprob_threshold=t,
                    min_size=15,
                    max_size_fraction=0.4,
                    niter=niter,
                    do_3D=True,
                )
                pred = ct._relabel(np.asarray(m)[:, oy : oy + W, ox : ox + W])
                skey = f"{ckpt_tag}_cp{t:g}_s{sm:g}"
                setting_masks[(skey, cid)] = pred
                sc = ct._score(gt_map[cid], pred, sp)
                per_crop_rows.append(
                    dict(ckpt=ckpt_tag, setting=skey, cp=t, smooth=sm, crop=cid, role=role, split=c["split"], **sc)
                )

    return per_crop_rows, setting_masks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("lif")
    ap.add_argument("--tuning", default="output/if3d_SAT_3D_D6/tuning")
    ap.add_argument("--model-path", default="models/cpsam_v2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--exp", required=True, choices=sorted(EXPERIMENTS.keys()))
    ap.add_argument("--diameter", type=float, default=11.0)
    ap.add_argument("--norm", default="p1-99.95")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--eval-batch-size", type=int, default=32)
    ap.add_argument("--eval-context", choices=["crop", "full"], default="full",
                    help="'full' runs the network on the whole stack as production does (use it for comparisons)")
    ap.add_argument("--include-frozen", action="store_true",
                    help="also score frozen cpsam_v2 through the same evaluation path (fair baseline)")
    ap.add_argument("--select-on", choices=["train", "heldout"], default="train",
                    help="crops used to pick checkpoint/cellprob/smooth; 'heldout' is oracle selection (optimistic)")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--gt-tag", default="", help="GT version to train/evaluate on (e.g. 'neutral' = gt_nuclei_neutral.tif)")
    a = ap.parse_args()

    tuning_dir = Path(a.tuning)
    out_dir = Path(a.out)
    spec = json.loads((tuning_dir / "crops.json").read_text())
    crops = spec["crops"]
    train_crops, heldout_crops = _split_crops(crops, a.exp)
    heldout_ids = {c["id"] for c in heldout_crops}
    cfg = EXPERIMENTS[a.exp]

    t0 = time.time()
    stack_cache, crop_slices, crop_stats = _prepare_dataset(a.lif, tuning_dir, crops, a.norm, a.diameter, a.gt_tag)

    train_imgs, train_lbls = [], []
    for c in train_crops:
        im, lb = crop_slices[c["id"]]
        train_imgs.extend(im)
        train_lbls.extend(lb)

    val_imgs, val_lbls = [], []
    for c in heldout_crops:
        im, lb = crop_slices[c["id"]]
        val_imgs.extend(im)
        val_lbls.extend(lb)

    print(
        f"=== exp={a.exp} | lr={cfg['lr']} nimg_per_epoch={cfg['nimg_per_epoch']} "
        f"diameter={a.diameter} norm={a.norm} eval_context={a.eval_context} eval_only={a.eval_only} ==="
    )
    print(f"train crops ({len(train_crops)}): {[c['id'] for c in train_crops]} -> {len(train_imgs)} 2D slices")
    print(f"heldout crops ({len(heldout_crops)}): {[c['id'] for c in heldout_crops]} -> {len(val_imgs)} 2D slices")
    for st in crop_stats:
        role = "HELD" if st["id"] in heldout_ids else "TRN "
        print(
            f"  [{role}] {st['id']:18s} orig={st['orig_shape']} -> rescaled={st['rescaled_shape']} "
            f"aniso={st['aniso']} lh={st['lowhigh']} norm={st['norm_minmax']} slices(fg={st['fg_slices']}, bg={st['bg_slices']})"
        )

    if a.dry_run:
        print(f"[dry-run ok] prepared in {time.time() - t0:.1f}s")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    from matrix_mat.core.repro import set_determinism

    set_determinism(a.seed)
    models_dir = Path(a.ckpt_dir) if a.ckpt_dir else (out_dir / "models")

    if a.eval_only:
        train_sec = 0.0
        train_losses = None
        test_losses = None
        ckpts = _discover_checkpoints(models_dir, a.exp, a.epochs)
        print(f"[eval-only] checkpoints: {[(tag, str(p)) for tag, p in ckpts]}")
    else:
        from cellpose import train as cp_train
        from matrix_mat.if_density.engine import CPSAMEngine

        eng = CPSAMEngine(model_path=a.model_path, use_gpu=True)
        model = eng.load_model()

        t_train0 = time.time()
        final_ckpt, tr_losses, te_losses = cp_train.train_seg(
            model.net,
            train_data=train_imgs,
            train_labels=train_lbls,
            test_data=val_imgs,
            test_labels=val_lbls,
            batch_size=a.batch_size,
            learning_rate=cfg["lr"],
            weight_decay=0.1,
            n_epochs=a.epochs,
            nimg_per_epoch=cfg["nimg_per_epoch"],
            nimg_test_per_epoch=min(len(val_imgs), 128),
            normalize={"normalize": False},  # dict prevents train_seg mutating models.normalize_default
            rescale=False,
            scale_range=0.25,
            bsize=256,
            min_train_masks=0,
            save_path=str(out_dir),
            save_every=a.save_every,
            save_each=True,
            model_name=a.exp,
        )
        train_sec = round(time.time() - t_train0, 1)
        train_losses = [float(x) for x in tr_losses]
        test_losses = [float(x) for x in te_losses]
        print(f"[train done] {final_ckpt} in {train_sec}s")
        ckpts = _discover_checkpoints(models_dir, a.exp, a.epochs)

    if a.include_frozen:
        ckpts = [("frozen", None), *ckpts]
    all_rows = []
    all_masks = {}
    for tag, ckpt_path in ckpts:
        t_ev0 = time.time()
        rows, masks = _evaluate_checkpoint(
            ckpt_path,
            tag,
            stack_cache,
            crops,
            heldout_ids,
            tuning_dir,
            a.diameter,
            a.eval_batch_size,
            eval_context=a.eval_context,
            frozen_model_path=a.model_path,
            gt_tag=a.gt_tag,
        )
        all_rows.extend(rows)
        all_masks.update(masks)
        print(f"[eval {tag}] done in {time.time() - t_ev0:.1f}s")

    df = pd.DataFrame(all_rows)
    agg_rows = []
    for (skey, role), grp in df.groupby(["setting", "role"]):
        ag = ct._agg(grp.to_dict("records"))
        agg_rows.append(
            dict(
                setting=skey,
                ckpt=grp["ckpt"].iloc[0],
                cp=grp["cp"].iloc[0],
                smooth=grp["smooth"].iloc[0],
                role=role,
                **ag,
            )
        )
        agg_rows[-1]["exact_frac"] = float(grp["n_exact"].sum() / max(grp["n_gt_all"].sum(), 1))
    A = pd.DataFrame(agg_rows)
    P = A.pivot(
        index="setting",
        columns="role",
        values=["pq", "f1_iou05", "f1_iou03", "mean_iou_matched", "vol_ratio_pred_gt", "tp", "fp", "fn", "merges",
                "splits", "n_gt", "exact_frac"],
    )
    P.columns = [f"{m}_{r}" for m, r in P.columns]
    P = P.sort_values(f"pq_{a.select_on}", ascending=False)
    P.to_csv(out_dir / "eval_ranking.csv")

    best_setting, oracle_setting, frozen_best = pick_settings(P, a.select_on)
    per_best = df[df["setting"] == best_setting].drop(columns=["vol_ratios"]).copy()
    per_best.to_csv(out_dir / "per_crop_best.csv", index=False)

    best_masks = {c["id"]: all_masks[(best_setting, c["id"])] for c in crops}
    np.savez_compressed(out_dir / "preds_best.npz", **best_masks)

    best_row = P.loc[best_setting].to_dict()
    summary = dict(
        exp=a.exp,
        config=cfg,
        diameter=a.diameter,
        norm=a.norm,
        epochs=a.epochs,
        eval_context=a.eval_context,
        eval_only=a.eval_only,
        checkpoints=[tag for tag, _ in ckpts],
        seed=a.seed,
        n_train_crops=len(train_crops),
        n_heldout_crops=len(heldout_crops),
        train_crops=[c["id"] for c in train_crops],
        heldout_crops=[c["id"] for c in heldout_crops],
        n_train_slices=len(train_imgs),
        n_val_slices=len(val_imgs),
        train_seconds=train_sec,
        total_seconds=round(time.time() - t0, 1),
        selected_on=a.select_on,
        best_setting=best_setting,
        best_metrics={k: (None if pd.isna(v) else float(v)) for k, v in best_row.items()},
        oracle_best_heldout_setting=oracle_setting,
        oracle_best_heldout_pq=float(P.loc[oracle_setting, "pq_heldout"]),
        frozen_best_setting=frozen_best,
        frozen_best_metrics=(None if frozen_best is None else
                             {k: (None if pd.isna(v) else float(v)) for k, v in P.loc[frozen_best].to_dict().items()}),
        train_losses=train_losses,
        test_losses=test_losses,
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nselected on {a.select_on}: {best_setting} -> held-out PQ {P.loc[best_setting, 'pq_heldout']:.3f} "
          f"(oracle held-out best {oracle_setting}: {P.loc[oracle_setting, 'pq_heldout']:.3f}, optimistic)")
    if frozen_best is not None:
        print(f"frozen cpsam_v2 selected on {a.select_on}: {frozen_best} -> held-out PQ "
              f"{P.loc[frozen_best, 'pq_heldout']:.3f} (same crops, context and settings)")
    if "exact_frac_heldout" in P and float(P["exact_frac_heldout"].max()) >= 0.2:
        print("WARNING: some held-out GT objects are voxel-identical to a prediction (anchored GT); "
              "PQ/mIoU of the anchored setting are inflated. See cpsam_tune.py score.")
    print(f"\n=== TOP SETTINGS BY {a.select_on.upper()} PQ ({a.exp}) ===")
    cols = [c for c in ["pq_heldout", "f1_iou05_heldout", "f1_iou03_heldout", "vol_ratio_pred_gt_heldout", "merges_heldout", "splits_heldout", "pq_train", "f1_iou05_train"] if c in P.columns]
    print(P[cols].head(8).round(3).to_string())
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
