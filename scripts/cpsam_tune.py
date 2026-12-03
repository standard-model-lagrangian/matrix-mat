"""Small hand-corrected test set + scored parameter grid for the 3D cellpose-SAM nuclei on SAT 3D D6.

Subcommands
    crops     pick 2 full-depth crops per condition (one dense, one sparse; different stacks), split them
              into tune / test, and export the binned image + the production masks for each crop.
    annotate  open a crop in napari to correct the masks (run in a Python environment with napari installed).
    grid      run cellpose-SAM 3D on every crop for a grid of settings (GPU; run on cluster with cpsam_tune.pbs / cpsam_tune.sbatch).
    score     score every setting (and the production run) against the corrected masks, tune and test separately.

Typical use
    python scripts/cpsam_tune.py crops LIF --results output/if3d_SAT_3D_D6/full_3d --out output/if3d_SAT_3D_D6/tuning
    python scripts/cpsam_tune.py annotate output/if3d_SAT_3D_D6/tuning     # next unfinished crop (needs napari;
                                                                            # seeds from a neutral classical watershed)
    qsub -J 0-9 -v SAT3D_WORK_DIR=/path/to/work scripts/cpsam_tune.pbs     # on PBS cluster
    python scripts/cpsam_tune.py score output/if3d_SAT_3D_D6/tuning --grid output/if3d_SAT_3D_D6/tuning/grid
    # re-annotation from the neutral seed, kept beside the original GT (gt_nuclei_neutral.tif, scores_neutral/)
    python scripts/cpsam_tune.py annotate output/if3d_SAT_3D_D6/tuning --gt-tag neutral
    python scripts/cpsam_tune.py score output/if3d_SAT_3D_D6/tuning --gt-tag neutral

Correction protocol (what "correct" means, so every crop is judged the same way)
    * Seed from a NEUTRAL source (`--init-source classical`, the default) or from blank. Seeding from a candidate
      setting (production or a grid setting) anchors the ground truth to it: under "do not polish" the seed's
      boundaries survive, and that setting then scores high PQ/mIoU/volume-ratio for reasons unrelated to accuracy.
      The seed is recorded in crops/<id>/gt_seed.json (gt_seed_<tag>.json with --gt-tag) and `score` flags anchored
      (setting, crop) pairs. The classical seed's edges follow a rule, not a judgement: check them on every nucleus.
    * One label per nucleus. Separate nuclear pieces (e.g. apoptotic fragments) stay separate labels; do not merge them.
    * Fix splits (one nucleus in 2+ labels), merges (2+ nuclei in one label), false objects and missed nuclei first.
    * Edges: follow where the nuclear signal falls about halfway from nucleus to the surrounding cytoplasm. Fix an edge
      only when it is clearly off (more than ~1-2 px over several planes); do not polish.
    * Crescent nuclei around a dark core: label the bright nuclear signal only, not the dark core.
    * Skip objects touching the crop's x/y edge: scoring ignores them. Objects at the top or bottom of the stack count.
    * Scoring ignores objects under 250 um^3 (the pipeline's fragment cut-off), so tiny specks need no attention.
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

CONDITIONS = ["E", "ER", "VL", "VM", "VH"]
FRAG_FLAGS = "too_small|single_plane|low_signal"
MIN_VOL_UM3 = 250.0
BASELINE = "d13.3_ri1_cp0_s0"  # the production setting
# A (setting, crop) pair is "anchored" when this fraction of the crop's GT objects (>= MIN_VOL_UM3) is
# voxel-identical (IoU >= 0.99) to the setting's prediction: hand edits never reproduce a mask exactly by chance,
# so such objects were inherited from the seed. Anchored pairs are excluded from the *_unanchored scores.
ANCHOR_IOU = 0.99
ANCHOR_FRAC = 0.2


def _cond(stack: str) -> str:
    return stack.rsplit("-", 1)[0]


def _relabel(m: np.ndarray) -> np.ndarray:
    u, inv = np.unique(m, return_inverse=True)
    out = inv.reshape(m.shape).astype(np.uint16)
    return out if u[0] == 0 else out + 1


def _binned_stacks(lif):
    from lif_reader import list_images

    return {s["name"]: s for s in list_images(lif) if not s["snapshot"] and s["nz"] > 1}


# ---------------------------------------------------------------- crops
def cmd_crops(a):
    import pandas as pd
    import tifffile
    from scipy.spatial.distance import cdist

    from lif_reader import load_stack
    from segment_lif_3d import zbin

    res, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "crops.json").exists() and not a.overwrite:
        sys.exit(f"{out / 'crops.json'} exists (corrections may depend on it); pass --overwrite to redo")
    rng = np.random.default_rng(a.seed)
    S = _binned_stacks(a.lif)
    W, m = a.size, 6
    rows = []
    for name, s in S.items():
        f = pd.read_csv(res / "features" / f"{name}_nuclei.csv")
        w = f[~f.qc_flags.fillna("").str.contains(FRAG_FLAGS)]
        yx = np.c_[w.y_um / s["dy_um"], w.x_um / s["dx_um"]]
        p_um = w[["z_um", "y_um", "x_um"]].to_numpy()
        for y0 in range(0, s["ny"] - W + 1, 16):
            for x0 in range(0, s["nx"] - W + 1, 16):
                inside = (yx[:, 0] >= y0 + m) & (yx[:, 0] < y0 + W - m) & (yx[:, 1] >= x0 + m) & (yx[:, 1] < x0 + W - m)
                n = int(inside.sum())
                if n < 3:
                    continue
                d = cdist(p_um[inside], p_um[inside])
                np.fill_diagonal(d, np.inf)
                nn = d.min(1)
                rows.append(dict(stack=name, cond=_cond(name), y0=y0, x0=x0, n=n, nn_med=float(np.median(nn)),
                                 crowded=float((nn < 15).mean()), r=rng.random()))
    cand = pd.DataFrame(rows)
    crops = []
    for i, cond in enumerate(CONDITIONS):
        c = cand[cand.cond == cond]
        dense = c.sort_values(["n", "crowded", "r"], ascending=False).iloc[0]
        other = c[c["stack"] != dense["stack"]]
        sp = other[other.n.between(8, 14)]
        sparse = (sp.sort_values(["nn_med", "r"], ascending=False).iloc[0] if len(sp)
                  else other.assign(g=(other.n - 10).abs()).sort_values(["g", "r"]).iloc[0])
        # alternate which kind is held out, so tune and test both contain dense and sparse crops
        for kind, row, split in [("dense", dense, "tune" if i % 2 == 0 else "test"),
                                 ("sparse", sparse, "test" if i % 2 == 0 else "tune")]:
            crops.append(dict(id=f"{cond}_{kind}_{row['stack']}", stack=row["stack"], cond=cond, kind=kind, split=split,
                              y0=int(row.y0), x0=int(row.x0), size=W, pad=a.pad, n_whole_est=int(row.n),
                              crowded=round(float(row.crowded), 2)))
    crops.sort(key=lambda c: (c["split"] != "tune", CONDITIONS.index(c["cond"]), c["kind"]))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from skimage.segmentation import find_boundaries

    fig, axs = plt.subplots(2, 5, figsize=(20, 8.6))
    cache = {}
    for c, ax in zip(crops, axs.ravel(), strict=True):
        s = S[c["stack"]]
        if c["stack"] not in cache:
            cache = {c["stack"]: zbin(load_stack(s), s["dz_um"], 1.0)}
        img, k, dz = cache[c["stack"]]
        y0, x0 = c["y0"], c["x0"]
        crop = img[:, :, y0 : y0 + W, x0 : x0 + W]
        prod = tifffile.imread(res / "masks" / f"{c['stack']}_nuclei.tif")[:, y0 : y0 + W, x0 : x0 + W]
        prod = _relabel(prod)
        d = out / "crops" / c["id"]
        d.mkdir(parents=True, exist_ok=True)
        meta = dict(axes="ZCYX", spacing=dz, unit="um")
        tifffile.imwrite(d / "image.tif", crop.astype(np.float32), imagej=True, metadata=meta,
                         resolution=(1 / s["dx_um"], 1 / s["dy_um"]), compression="zlib")
        tifffile.imwrite(d / "pred_production.tif", prod, compression="zlib")
        c.update(dz_um=dz, dy_um=s["dy_um"], dx_um=s["dx_um"], zbin=k, nz=int(crop.shape[0]),
                 n_production_objects=int(prod.max()))
        mip = crop[:, 0].max(0)
        ax.imshow(mip, cmap="gray", vmax=np.percentile(mip, 99.8))
        ax.imshow(np.ma.masked_equal(find_boundaries(prod.max(0)), 0), cmap="autumn", alpha=0.9)
        ax.set_title(f"{c['id']}  [{c['split']}]  ~{c['n_whole_est']} nuclei", fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out / "crops_overview.png", dpi=70)
    json.dump(dict(lif=str(a.lif), results=str(res), seed=a.seed, size=W, pad=a.pad, min_vol_um3=MIN_VOL_UM3,
                   crops=crops), open(out / "crops.json", "w"), indent=1)
    for c in crops:
        print(f"{c['split']:5s} {c['id']:22s} y0={c['y0']:3d} x0={c['x0']:3d} ~{c['n_whole_est']:2d} whole nuclei"
              f" ({c['n_production_objects']} objects incl. fragments/edge)")
    print("wrote", out)


def _halfmax_edges(sm: np.ndarray, lab: np.ndarray, spacing, shell_um=(1.5, 4.0)) -> np.ndarray:
    """Move each object's edge to the protocol's definition: halfway between the nucleus (p90 inside) and its
    surround (median of unlabelled voxels 1.5-4 um outside). Only shrinks; uses no GT and no cellpose output.
    Otsu over a crop also takes in the dim 405 nm cytoplasmic signal (SAT 3D D6: seed volume ~1.4x the old GT;
    ~0.9x after this step), and under the do-not-polish rule an oversized seed would favour large-mask settings."""
    from scipy import ndimage as ndi

    out = np.zeros_like(lab)
    pad = [int(np.ceil(shell_um[1] / s)) + 1 for s in spacing]
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        sl = tuple(slice(max(s.start - p, 0), min(s.stop + p, n)) for s, p, n in zip(sl, pad, lab.shape, strict=True))
        L, S = lab[sl], sm[sl]
        obj = L == i
        dist = ndi.distance_transform_edt(~obj, sampling=spacing)
        shell = (dist > shell_um[0]) & (dist <= shell_um[1]) & (L == 0)
        if not shell.any():
            shell = (dist > 0) & (dist <= shell_um[1])
        thr = 0.5 * (float(np.percentile(S[obj], 90)) + float(np.median(S[shell])))
        out[sl][obj & (S >= thr)] = i
    return out


def classical_seed(nuc: np.ndarray, spacing, min_vol_um3: float = MIN_VOL_UM3, edge: str = "halfmax") -> np.ndarray:
    """Neutral GT initialisation independent of every cellpose setting: Gaussian smoothing -> Otsu foreground ->
    3D distance-transform seeds -> marker watershed -> (edge='halfmax') per-object half-max edges, objects
    < min_vol_um3 dropped. spacing (dz, dy, dx) um. edge='otsu' keeps the raw watershed regions."""
    from scipy import ndimage as ndi
    from skimage.feature import peak_local_max
    from skimage.filters import threshold_otsu
    from skimage.segmentation import watershed

    dz, dy, dx = spacing
    sm = ndi.gaussian_filter(nuc.astype(np.float32), sigma=(1.0 * dx / dz, 1.0, 1.0))
    if float(sm.max()) <= float(sm.min()):
        return np.zeros(nuc.shape, np.uint16)
    fg = sm > threshold_otsu(sm)
    fg = ndi.binary_opening(fg, iterations=1)
    dist = ndi.distance_transform_edt(fg, sampling=spacing)
    # nuclei ~12 um: seeds >= ~5 um apart and >= 2.5 um inside the foreground
    pk = peak_local_max(dist, min_distance=4, threshold_abs=2.5, labels=ndi.label(fg)[0], exclude_border=False)
    markers = np.zeros(nuc.shape, np.int32)
    markers[tuple(pk.T)] = np.arange(1, len(pk) + 1)
    lab = watershed(-dist, markers, mask=fg)
    if edge == "halfmax":
        lab = _halfmax_edges(sm, lab, spacing)
    elif edge != "otsu":
        raise ValueError(f"edge must be 'halfmax' or 'otsu', not {edge!r}")
    sizes = np.bincount(lab.ravel(), minlength=int(lab.max()) + 1) * float(np.prod(spacing))
    lab[np.isin(lab, np.nonzero(sizes < min_vol_um3)[0])] = 0
    return _relabel(lab)


def gt_paths(crop_dir: Path, tag: str = "") -> tuple[Path, Path, Path]:
    """(gt_nuclei, gt_done, gt_seed) for a GT version. tag '' is the original set; e.g. tag 'neutral' gives
    gt_nuclei_neutral.tif / gt_done_neutral / gt_seed_neutral.json beside it, so a re-annotation never overwrites
    the earlier ground truth."""
    sfx = f"_{tag}" if tag else ""
    return crop_dir / f"gt_nuclei{sfx}.tif", crop_dir / f"gt_done{sfx}", crop_dir / f"gt_seed{sfx}.json"


# ---------------------------------------------------------------- annotate (napari)
def _delete(data, v):
    idx = np.nonzero(data == v)
    old = data[idx].copy()
    data[idx] = 0
    return idx, old


def _join(data, v, target):
    idx = np.nonzero(data == v)
    old = data[idx].copy()
    data[idx] = target
    return idx, old


def _split(data, v, spacing, seed=0):
    from scipy.cluster.vq import kmeans2

    idx = np.nonzero(data == v)
    old = data[idx].copy()
    pts = np.stack(idx, 1) * np.asarray(spacing)
    if len(pts) < 4:
        return idx, old
    _, lab = kmeans2(pts.astype(float), 2, seed=seed, minit="++")
    new = data.max() + 1
    data[tuple(i[lab == 1] for i in idx)] = new
    return idx, old


def cmd_annotate(a):
    import tifffile

    root = Path(a.tuning)
    spec = json.load(open(root / "crops.json"))
    crops = spec["crops"]
    done = [c for c in crops if gt_paths(root / "crops" / c["id"], a.gt_tag)[1].exists()]
    print(f"{len(done)}/{len(crops)} crops finished" + (f" (GT version '{a.gt_tag}')" if a.gt_tag else ""))
    if a.crop:
        c = next(c for c in crops if c["id"] == a.crop)
    else:
        # test crops first: they decide the benchmark, so annotate them before any score is seen
        todo = sorted((c for c in crops if c not in done), key=lambda c: c["split"] != "test")
        if not todo:
            sys.exit("all crops finished; run `score`")
        c = todo[0]
    d = root / "crops" / c["id"]
    img = tifffile.imread(d / "image.tif")  # Z, C, Y, X
    gt_path, done_path, seed_path = gt_paths(d, a.gt_tag)
    sc = (c["dz_um"], c["dy_um"], c["dx_um"])
    if gt_path.exists():
        gt = tifffile.imread(gt_path).astype(np.int32)
    else:
        src = a.init_source
        if src == "grid":
            if not (a.init_grid and a.init_setting):
                sys.exit("--init-source grid needs --init-grid and --init-setting")
            gt = np.load(Path(a.init_grid) / f"{c['id']}.npz")[a.init_setting].astype(np.int32)
            seed = dict(source="grid", setting=a.init_setting, grid=str(a.init_grid))
        elif src == "production":
            gt = tifffile.imread(d / "pred_production.tif").astype(np.int32)
            seed = dict(source="production", setting="production")
        elif src == "empty":
            gt = np.zeros(img[:, 0].shape, np.int32)
            seed = dict(source="empty", setting=None)
        else:
            gt = classical_seed(img[:, 0], sc).astype(np.int32)
            seed = dict(source="classical", edge="halfmax", setting=None)
        if seed["setting"] is not None:
            print(f"WARNING: seeding the GT from candidate setting {seed['setting']!r} anchors the benchmark to it; "
                  "score will flag this crop as anchored for that setting.")
        seed["time"] = time.strftime("%Y-%m-%d %H:%M")
        if not a.no_show:  # the headless self-check saves nothing
            seed_path.write_text(json.dumps(seed, indent=1))

    import napari

    v = napari.Viewer(title=f"{c['id']}  [{c['split']}]", show=not a.no_show)
    nuc = img[:, 0]
    nuc_lo = float(np.median(nuc))
    nuc_hi = max(float(np.percentile(nuc, 99.95)), nuc_lo + 1.0)
    v.add_image(nuc, name="nuclear (ch0)", scale=sc, colormap="gray",
                contrast_limits=(nuc_lo, nuc_hi))
    act = img[:, 1]
    v.add_image(act, name="actin (ch1)", scale=sc, colormap="magenta", blending="additive", visible=False,
                contrast_limits=(float(np.percentile(act, 1)), float(np.percentile(act, 99.8))))
    lab = v.add_labels(gt, name="nuclei (edit)", scale=sc, opacity=0.4)
    lab.brush_size = 3
    undo: list = []

    def at_cursor():
        pos = v.cursor.position
        if v.dims.ndisplay == 3:
            val = lab.get_value(pos, view_direction=v.camera.view_direction, dims_displayed=list(v.dims.displayed),
                                world=True)
        else:
            val = lab.get_value(pos, world=True)
        if isinstance(val, tuple):
            val = val[-1]
        return int(val) if val is not None else 0

    def save(final=False):
        tifffile.imwrite(gt_path, _relabel(lab.data), compression="zlib")
        if final:
            done_path.write_text(time.strftime("%Y-%m-%d %H:%M"))
        v.status = f"saved {gt_path.name}" + (" and marked finished" if final else "")
        print(v.status)

    def apply(fn, *args):
        val = at_cursor()
        if val == 0:
            v.status = "no object under the cursor"
            return
        undo.append(fn(lab.data, val, *args))
        lab.refresh()
        v.status = f"{fn.__name__.strip('_')} {val}"

    @v.bind_key("Shift-D", overwrite=True)
    def _k_delete(_):
        apply(_delete)

    @v.bind_key("Shift-J", overwrite=True)
    def _k_join(_):
        if lab.selected_label == 0:
            v.status = "select the label to keep first (picker tool or type its id)"
            return
        apply(_join, lab.selected_label)

    @v.bind_key("Shift-X", overwrite=True)
    def _k_split(_):
        apply(_split, sc)

    @v.bind_key("Shift-N", overwrite=True)
    def _k_new(_):
        lab.selected_label = int(lab.data.max()) + 1
        lab.mode = "paint"

    @v.bind_key("Shift-U", overwrite=True)
    def _k_undo(_):
        if undo:
            idx, old = undo.pop()
            lab.data[idx] = old
            lab.refresh()
            v.status = "undid last Shift-key edit"

    @v.bind_key("Shift-S", overwrite=True)
    def _k_save(_):
        save()

    @v.bind_key("Shift-F", overwrite=True)
    def _k_finish(_):
        save(final=True)

    overlays = getattr(getattr(v, "canvas", None), "overlays", None)  # napari >= 0.9 moved the text overlay
    txt = overlays.text if overlays is not None and hasattr(overlays, "text") else v.text_overlay
    txt.visible = True
    txt.font_size = 9
    txt.text = (
        "Shift-D delete object under cursor | Shift-X split it in two | Shift-J merge it into the selected label\n"
        "Shift-N new label + paint | Shift-U undo last Shift-key edit | Shift-S save | Shift-F save + mark finished\n"
        "Paint/fill/erase are napari's own (P, F, E; Ctrl-Z). Skip objects on the crop's x/y edge. Saved on close."
    )
    print(__doc__.split("Correction protocol")[1])
    if a.no_show:  # headless self-check of the edit helpers on a copy, nothing saved
        t = lab.data.copy()
        ids = [i for i in np.unique(t) if i]
        n0 = len(ids)
        _split(t, ids[0], sc)
        _join(t, ids[1], ids[2])
        _delete(t, ids[3])
        print(f"self-check ok: {n0} labels -> {len(np.unique(t)) - 1} after split+join+delete (expect {n0 - 1})")
        v.close()
        return
    napari.run()
    save()


# ---------------------------------------------------------------- grid (GPU)
def cmd_grid(a):
    from scipy.ndimage import gaussian_filter

    from lif_reader import load_stack
    from matrix_mat.core.repro import set_determinism
    from matrix_mat.if_density.engine import CPSAMEngine
    from segment_lif_3d import norm_bounds, zbin

    spec = json.load(open(a.crops_json))
    crops = spec["crops"] if a.index is None else [spec["crops"][a.index]]
    S = _binned_stacks(a.lif)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    eng = CPSAMEngine(model_path=a.model_path, use_gpu=True)
    model = eng.load_model()
    diams, ris, cps, sms = a.diameters, a.ri, a.cellprob, a.smooth
    if a.smoke:
        diams, ris, cps, sms = [13.3], [1.0], [0.0, 1.0], [0.0]
        crops = crops[:1]
    for c in crops:
        f = out / f"{c['id']}.npz"
        if f.exists() and not a.overwrite:
            print("[skip]", c["id"])
            continue
        t0 = time.time()
        s = S[c["stack"]]
        img, k, dz = zbin(load_stack(s), s["dz_um"], 1.0)
        W, p, y0, x0 = c["size"], c["pad"], c["y0"], c["x0"]
        py0, px0 = max(0, y0 - p), max(0, x0 - p)
        sub = img[:, 0, py0 : min(s["ny"], y0 + W + p), px0 : min(s["nx"], x0 + W + p)]
        oy, ox = y0 - py0, x0 - px0
        # 'crop': the network sees only the padded crop, so cellpose's 1-99 percentile normalisation and its tiling
        # differ from production (crop p99 up to 2x the stack's). 'full': the network sees the whole stack exactly as
        # production did; masks then come from the padded crop of those flows (the pad covers interior pixels' travel).
        vol = img[:, 0] if a.context == "full" else sub
        ys, xs = slice(py0, py0 + sub.shape[1]), slice(px0, px0 + sub.shape[2])
        res, info = {}, {}
        for nm, d, ri in [(nm, d, ri) for nm in a.norm for d in diams for ri in ris]:
            if True:  # (kept one indent level so the loop body below is unchanged)
                # bounds come from the whole binned stack, so crop and full context see the same scaling
                normalize, lowhigh = norm_bounds(img[:, 0], nm)
                nsuf = "" if nm == "p1-99" else f"_n{nm}"
                aniso = dz / s["dx_um"] * ri
                set_determinism(42)
                _, flows, _ = model.eval(np.array(vol, dtype=np.float32, copy=True), z_axis=0, channel_axis=None,
                                         diameter=d, do_3D=True, anisotropy=aniso, batch_size=a.batch_size,
                                         compute_masks=False, normalize=normalize)
                dP, cp = flows[1], flows[2]
                flows = None
                assert dP.shape == (3, *vol.shape) and cp.shape == vol.shape, (dP.shape, cp.shape, vol.shape)
                if a.context == "full":
                    dP, cp = np.ascontiguousarray(dP[:, :, ys, xs]), np.ascontiguousarray(cp[:, ys, xs])
                niter = int(200 / (30.0 / d))  # what eval uses with resample=True
                for sm in sms:
                    dPs = gaussian_filter(dP, [0, sm, sm, sm]) if sm else dP
                    for t in cps:
                        m = model._compute_masks(sub.shape, dPs, cp, flow_threshold=0.4, cellprob_threshold=t,
                                                 min_size=15, max_size_fraction=0.4, niter=niter, do_3D=True)
                        key = f"d{d:g}_ri{ri:g}_cp{t:g}_s{sm:g}{nsuf}"
                        res[key] = _relabel(np.asarray(m)[:, oy : oy + W, ox : ox + W])
                info[f"d{d:g}_ri{ri:g}{nsuf}"] = dict(anisotropy=aniso, niter=niter, norm=nm, lowhigh=lowhigh)
        if a.smoke and a.context == "full":
            # the baseline setting must reproduce the production masks inside the crop
            import tifffile

            prod = tifffile.imread(Path(a.production_masks) / f"{c['stack']}_nuclei.tif")
            prod = _relabel(np.asarray(prod)[:, y0 : y0 + W, x0 : x0 + W])
            base = res["d13.3_ri1_cp0_s0"]
            r = _agg([_score(prod, base, (dz, s["dy_um"], s["dx_um"]))])
            fg = float(((prod > 0) == (base > 0)).mean())
            print(f"smoke: baseline vs production masks PQ {r['pq']:.4f} (tp {r['tp']} fp {r['fp']} fn {r['fn']}, "
                  f"merges {r['merges']} splits {r['splits']}), foreground voxel agreement {fg:.5f}")
            if r["pq"] < 0.95:
                sys.exit("smoke FAILED: the full-context baseline does not reproduce production; do not run the grid")
        elif a.smoke:
            # the flow-reuse path must reproduce a plain eval exactly
            set_determinism(42)
            ref, _, _ = model.eval(np.array(sub, dtype=np.float32, copy=True), z_axis=0, channel_axis=None,
                                   diameter=13.3, do_3D=True, anisotropy=dz / s["dx_um"], batch_size=a.batch_size,
                                   min_size=15, flow_threshold=0.4, cellprob_threshold=0.0)
            ref = _relabel(np.asarray(ref)[:, oy : oy + W, ox : ox + W])
            same = float((ref == res["d13.3_ri1_cp0_s0"]).mean())
            print(f"smoke: reuse path vs plain eval voxel agreement {same:.6f} "
                  f"({ref.max()} vs {res['d13.3_ri1_cp0_s0'].max()} objects)")
            if same < 0.999:
                sys.exit("smoke FAILED: the flow-reuse path does not reproduce a plain eval; do not run the grid")
        np.savez_compressed(f, **res)
        json.dump(dict(crop=c, context=a.context, settings=info, weights_sha256=eng.weights_sha256, device=eng.device_str,
                       seconds=round(time.time() - t0, 1)), open(out / f"{c['id']}.json", "w"), indent=1)
        print(f"[done] {c['id']}: {len(res)} settings in {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- score
def _score(gt, pr, spacing, min_vol=MIN_VOL_UM3):
    """Match objects >= min_vol (um^3) at IoU >= 0.5; objects touching the crop's x/y edge are ignored."""
    vox = float(np.prod(spacing))
    gt, pr = gt.astype(np.int64), pr.astype(np.int64)
    ng, npr = int(gt.max()) + 1, int(pr.max()) + 1
    ov = np.bincount((gt * npr + pr).ravel(), minlength=ng * npr).reshape(ng, npr)
    ag, ap = ov.sum(1), ov.sum(0)

    def edge_ids(m):
        e = np.concatenate([m[:, 0].ravel(), m[:, -1].ravel(), m[:, :, 0].ravel(), m[:, :, -1].ravel()])
        return set(np.unique(e)) - {0}

    eg, ep = edge_ids(gt), edge_ids(pr)
    keep_g = [i for i in range(1, ng) if ag[i] * vox >= min_vol]
    keep_p = [j for j in range(1, npr) if ap[j] * vox >= min_vol]
    iou = ov[np.ix_(keep_g, keep_p)] / (ag[keep_g][:, None] + ap[keep_p][None, :] - ov[np.ix_(keep_g, keep_p)])
    out = dict(tp=0, fp=0, fn=0, iou_sum=0.0, tp03=0, fp03=0, fn03=0, merges=0, splits=0, vol_ratios=[])
    for thr, tag in [(0.5, ""), (0.3, "03")]:
        matched_g, matched_p = {}, set()
        if iou.size:
            from scipy.optimize import linear_sum_assignment

            r, cidx = linear_sum_assignment(-iou)
            for i, j in zip(r, cidx, strict=True):
                if iou[i, j] >= thr:
                    matched_g[keep_g[i]] = (keep_p[j], iou[i, j])
                    matched_p.add(keep_p[j])
        for g, (p, v) in matched_g.items():
            if g in eg:
                continue
            out["tp" + tag] += 1
            if not tag:
                out["iou_sum"] += v
                out["vol_ratios"].append(ap[p] / ag[g])
        out["fn" + tag] += sum(1 for g in keep_g if g not in matched_g and g not in eg)
        for p in keep_p:
            if p in matched_p or p in ep:
                continue
            best_g = int(np.argmax(ov[:, p][1:])) + 1 if ng > 1 else 0
            if best_g in eg and ov[best_g, p] > 0.5 * ap[p]:
                continue  # sits mostly on an ignored edge object
            out["fp" + tag] += 1
    inner_g = [g for g in keep_g if g not in eg]
    # anchoring fingerprint: GT objects voxel-identical to some prediction (inherited from a seed, not drawn)
    out["n_gt_all"] = len(keep_g)
    out["n_exact"] = int((iou.max(1) >= ANCHOR_IOU).sum()) if iou.size else 0
    # merge: one prediction holding >= 50% of two or more inner nuclei; split: a nucleus spread over 2+ predictions
    # that each hold >= 20% of it
    frac = ov[:, 1:] / np.maximum(ag[:, None], 1)
    out["merges"] = int(sum((frac[inner_g, j] >= 0.5).sum() >= 2 for j in range(npr - 1)))
    out["splits"] = int(sum((frac[g] >= 0.2).sum() >= 2 for g in inner_g))
    out["n_gt"] = len(inner_g)
    return out


def _agg(rows):
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
    tp3, fp3, fn3 = (sum(r[k] for r in rows) for k in ("tp03", "fp03", "fn03"))
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    sq = sum(r["iou_sum"] for r in rows) / max(tp, 1)
    vr = [v for r in rows for v in r["vol_ratios"]]
    return dict(pq=f1 * sq, f1_iou05=f1, f1_iou03=2 * tp3 / max(2 * tp3 + fp3 + fn3, 1), mean_iou_matched=sq,
                vol_ratio_pred_gt=float(np.median(vr)) if vr else np.nan, tp=tp, fp=fp, fn=fn,
                merges=sum(r["merges"] for r in rows), splits=sum(r["splits"] for r in rows),
                n_gt=sum(r["n_gt"] for r in rows))


def cmd_score(a):
    import pandas as pd
    import tifffile

    root = Path(a.tuning)
    spec = json.load(open(root / "crops.json"))
    if a.grid:
        grids = [Path(g) for g in a.grid]
    else:
        grids = [root / g for g in ("grid_full", "grid_norm") if (root / g).exists()] or [root / "grid"]
    print("grid dirs:", ", ".join(str(g) for g in grids))
    has_grid = any((g / f"{c['id']}.npz").exists() for g in grids for c in spec["crops"])
    per = []
    for c in spec["crops"]:
        d = root / "crops" / c["id"]
        if has_grid and not all((g / f"{c['id']}.npz").exists() for g in grids):
            print(f"[no grid yet] {c['id']}: left out so every setting is scored on the same crops")
            continue
        if a.gt_source == "production":
            gt = tifffile.imread(d / "pred_production.tif")
        else:
            gt_f, done_f, _ = gt_paths(d, a.gt_tag)
            if not gt_f.exists() or not (done_f.exists() or a.include_unfinished):
                continue
            gt = tifffile.imread(gt_f)
        sp = (c["dz_um"], c["dy_um"], c["dx_um"])
        preds = {"production": tifffile.imread(d / "pred_production.tif")}
        for g in grids:
            if (g / f"{c['id']}.npz").exists():
                z = np.load(g / f"{c['id']}.npz")
                for k in z.files:
                    if k in preds and not np.array_equal(preds[k] > 0, z[k] > 0):
                        print(f"[note] {c['id']}: {k} differs between grid dirs; using {g.name}")
                    preds[k] = z[k]
        for k, pr in preds.items():
            per.append(dict(crop=c["id"], split=c["split"], cond=c["cond"], kind=c["kind"], setting=k,
                            **_score(gt, pr, sp)))
    if not per:
        sys.exit("no finished corrections yet (use --include-unfinished, or --gt-source production for a self-test)")
    P = pd.DataFrame(per)
    P["exact_frac"] = P.n_exact / P.n_gt_all.clip(lower=1)
    P["anchored"] = P.exact_frac >= ANCHOR_FRAC
    declared = {}
    for c in spec["crops"]:
        f = gt_paths(root / "crops" / c["id"], a.gt_tag)[2]
        if f.exists():
            declared[c["id"]] = json.loads(f.read_text()).get("setting")
    P["declared_seed"] = P.crop.map(declared)
    P.loc[P.setting == P.declared_seed, "anchored"] = True
    seeds = (P.sort_values("exact_frac", ascending=False).groupby("crop").head(1)
             .set_index("crop")[["setting", "exact_frac", "declared_seed"]]
             .rename(columns={"setting": "detected_seed"}))
    # pq_unanchored drops each setting's OWN anchored crops, so settings are scored on different crop sets.
    # pq_neutral uses only crops that no scored setting is anchored to: one common set, comparable across settings.
    neutral = set(P.groupby("crop").anchored.any().loc[lambda s: ~s].index)
    rows = []
    for (k, split), g in P.groupby(["setting", "split"]):
        un = g[~g.anchored]
        au = _agg(un.to_dict("records")) if len(un) else {}
        nt = g[g.crop.isin(neutral)]
        an = _agg(nt.to_dict("records")) if len(nt) else {}
        rows.append(dict(setting=k, split=split, **_agg(g.to_dict("records")),
                         n_crops_anchored=int(g.anchored.sum()),
                         pq_unanchored=au.get("pq", np.nan), n_gt_unanchored=au.get("n_gt", 0),
                         pq_neutral=an.get("pq", np.nan), n_gt_neutral=an.get("n_gt", 0),
                         n_crops_neutral=int(nt.crop.nunique())))
    A = pd.DataFrame(rows)
    T = A.pivot(index="setting", columns="split", values=["pq", "f1_iou05", "mean_iou_matched", "vol_ratio_pred_gt",
                                                          "merges", "splits", "n_gt", "n_crops_anchored",
                                                          "pq_unanchored", "n_gt_unanchored", "pq_neutral",
                                                          "n_gt_neutral", "n_crops_neutral"])
    T.columns = [f"{m}_{s}" for m, s in T.columns]
    sort_col = "pq_tune" if "pq_tune" in T else T.columns[0]
    T = T.sort_values(sort_col, ascending=False)
    out = root / ("scores_selftest" if a.gt_source == "production" else "scores" + (f"_{a.gt_tag}" if a.gt_tag else ""))
    out.mkdir(exist_ok=True)
    P.drop(columns="vol_ratios").to_csv(out / "per_crop.csv", index=False)
    seeds.to_csv(out / "gt_seed_detected.csv")
    A.to_csv(out / "by_setting_split.csv", index=False)
    T.to_csv(out / "ranking.csv")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(f"crops scored: {P.crop.nunique()}  (gt: {a.gt_source})")
    print(f"neutral crops (no setting anchored; pq_neutral): {sorted(neutral) or 'none'}\n")
    print("GT seed per crop (setting with the most voxel-identical GT objects):")
    print(seeds.round(2).to_string(), "\n")
    show = [c for c in T.columns if c.split("_")[-1] in ("tune", "test") and not c.startswith(("n_gt", "n_crops"))
            and not c.startswith("pq_neutral")]
    show += [c for c in T.columns if c.startswith("pq_neutral")]
    print(T[show].head(12).round(3).to_string())
    for ref in ("production", BASELINE):
        if ref in T.index:
            print(f"\n{ref}:\n" + T.loc[[ref], show].round(3).to_string(header=False))
    if "pq_tune" in T and "pq_test" in T:
        best = T.index[0]
        b, base = T.loc[best], T.loc[BASELINE] if BASELINE in T.index else T.loc["production"]
        dlt = b["pq_test"] - base["pq_test"]
        print(f"\nbest on tune: {best}; test PQ {b['pq_test']:.3f} vs baseline {base['pq_test']:.3f} (delta {dlt:+.3f})")
        if a.gt_source != "production":
            nb = int(T.loc[best, ["n_crops_anchored_tune", "n_crops_anchored_test"]].fillna(0).sum())
            if nb:
                print(f"WARNING: the GT of {nb} scored crop(s) was seeded from {best} (or a near-identical setting). "
                      "Its PQ/mIoU/volume ratio there measure how little the seed was edited, not accuracy. "
                      "Compare settings on pq_neutral (one common crop set no setting is anchored to), or "
                      "re-annotate those crops from a neutral seed.")
        print("rule of thumb: keep the production setting unless the test delta is above ~0.03 and the tune delta "
              "points the same way")
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("crops")
    p.add_argument("lif")
    p.add_argument("--results", required=True, help="full 3D run dir (features/, masks/)")
    p.add_argument("--out", required=True)
    p.add_argument("--size", type=int, default=160, help="crop width in px (1.137 um/px)")
    p.add_argument("--pad", type=int, default=32, help="context margin used when the grid segments a crop")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    p = sub.add_parser("annotate")
    p.add_argument("tuning")
    p.add_argument("--crop", help="crop id (default: next unfinished)")
    p.add_argument("--init-source", choices=["classical", "empty", "production", "grid"], default="classical",
                   help="GT seed when gt_nuclei.tif is missing; 'production'/'grid' anchor the benchmark to that setting")
    p.add_argument("--init-grid", help="dir of <crop>.npz (with --init-source grid)")
    p.add_argument("--init-setting", help="setting key inside --init-grid <crop>.npz (with --init-source grid)")
    p.add_argument("--no-show", action="store_true", help="headless self-check, saves nothing")
    p.add_argument("--gt-tag", default="", help="GT version: e.g. 'neutral' reads/writes gt_nuclei_neutral.tif, "
                                                "gt_done_neutral and gt_seed_neutral.json, leaving the original GT untouched")
    p = sub.add_parser("grid")
    p.add_argument("lif")
    p.add_argument("--crops-json", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model-path")
    p.add_argument("--index", type=int, help="one crop (array subjob)")
    p.add_argument("--diameters", type=float, nargs="+", default=[9, 11, 13.3, 16])
    p.add_argument("--ri", type=float, nargs="+", default=[1.0, 1.33], help="axial scale factor on dz/dx")
    p.add_argument("--cellprob", type=float, nargs="+", default=[-1, 0, 1, 2])
    p.add_argument("--smooth", type=float, nargs="+", default=[0, 1], help="flow3D_smooth sigma")
    p.add_argument("--norm", nargs="+", default=["p1-99"], choices=["p1-99", "p1-99.9", "p1-99.95", "bg-255"],
                   help="ch0 normalisation(s), see segment_lif_3d.NORMS; non-default ones add an _n<norm> key suffix")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--context", choices=["crop", "full"], default="crop",
                   help="network input: the padded crop, or the whole stack as in production (use full)")
    p.add_argument("--production-masks", help="dir of <stack>_nuclei.tif; the full-context smoke must reproduce it")
    p.add_argument("--smoke", action="store_true",
                   help="first crop, 2 settings; checks the baseline against production (full) or a plain eval (crop)")
    p.add_argument("--overwrite", action="store_true")
    p = sub.add_parser("score")
    p.add_argument("tuning")
    p.add_argument("--grid", nargs="+", help="dir(s) of <crop>.npz grid masks (default: TUNING/grid_full and "
                                            "TUNING/grid_norm when present, else TUNING/grid); later dirs win on key clashes")
    p.add_argument("--gt-source", choices=["corrected", "production"], default="corrected",
                   help="'production' scores against the uncorrected masks: a pipeline self-test only")
    p.add_argument("--include-unfinished", action="store_true")
    p.add_argument("--gt-tag", default="", help="GT version to score (see annotate); results go to scores_<tag>/")
    a = ap.parse_args()
    dict(crops=cmd_crops, annotate=cmd_annotate, grid=cmd_grid, score=cmd_score)[a.cmd](a)


if __name__ == "__main__":
    main()
