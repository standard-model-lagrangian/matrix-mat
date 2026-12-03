"""Cellpose-SAM (pinned cpsam_v2) 3D segmentation of Leica .lif z-stacks: nuclei and whole cells.

Each stack is z-binned to ~--zbin-um (mean of adjacent planes; the 0.2 um acquisition step oversamples
the ~1.5-2 um axial resolution of a 20x/0.75 dry objective), segmented plane by plane with Cellpose-SAM,
and the planes are stitched into 3D objects by IoU (cellpose stitch_threshold). The matrix-mat IF
engine is 2D-only, so this script reuses its model loader (checksum-verified weights, determinism)
and adds the z handling.

Channels (from the LIF metadata of 26_11_16 SAT 3D D6):
  ch0  405 nm -> HyD 2, 410-556 nm  : nuclear stain (DAPI/Hoechst-type)
  ch1  561 nm -> PMT 3, 566-725 nm  : F-actin (phalloidin, red dye; cortical rings and filopodia)

Outputs in --out:
  masks/<stack>_nuclei.tif, masks/<stack>_cells.tif   uint16 label volumes (Z,Y,X) on the binned grid
  features/<stack>_nuclei.csv, features/<stack>_cells.csv   per-object 3D measurements + QC flags
  overlays/<stack>.png                                  MIPs with mask outlines + orthogonal views
  summary_by_stack.csv, run_metadata.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lif_reader import list_images, load_stack  # noqa: E402

NUC, ACT = 0, 1

# ch0 intensity normalisation fed to cellpose. Cellpose's default maps the whole-volume 1st-99th percentile to 0-1
# without clipping. 97-99% of each stack is empty gel, so p99 lands at 13-74 of 255 (it scales with cell density):
# dim cytoplasmic 405-channel glow (~20-80) then reads like nucleus, and bright nuclei (~150-255) go to 3-19x the
# training range. The alternatives set explicit per-channel bounds from the full binned stack.
NORMS = ("p1-99", "p1-99.9", "p1-99.95", "bg-255", "g1.6", "g2.0", "f15", "unmix-g1.4")
_LINEAR_NORMS = ("p1-99", "p1-99.9", "p1-99.95", "bg-255")


def norm_bounds(vol: np.ndarray, norm: str, channel_axis=None):
    """cellpose `normalize` argument and the bounds used. 'p1-99' is cellpose's default (bit-identical to the
    production run); 'p1-99.9' / 'p1-99.95' take those percentiles of the full stack; 'bg-255' maps the channel's
    median (gel background) to 0 and the 8-bit maximum to 1, the same scale for every stack."""
    if norm == "p1-99":
        return True, None
    chans = [vol] if channel_axis is None else [np.take(vol, i, axis=channel_axis) for i in range(vol.shape[channel_axis])]
    lh = []
    for v in chans:
        if norm == "bg-255":
            lo, hi = float(np.median(v)), 255.0
        elif norm.startswith("p1-"):
            lo, hi = (float(x) for x in np.percentile(v, [1.0, float(norm[3:])]))
        else:
            raise ValueError(f"unknown norm {norm!r}; choose from {NORMS}")
        lh.append([lo, max(hi, lo + 1.0)])
    lowhigh = lh[0] if channel_axis is None else lh
    return {"lowhigh": lowhigh}, lowhigh


def prepare_ch0(img: np.ndarray, norm: str):
    """Prepare binned ch0 (Z,Y,X) volume and cellpose `normalize` argument for nuclear segmentation."""
    c0 = img[:, NUC]
    if norm in _LINEAR_NORMS:
        norm_arg, lowhigh = norm_bounds(c0, norm)
        return c0, norm_arg, {"norm": norm, "lowhigh": lowhigh}
    bg0 = float(np.median(c0))
    if norm in ("g1.6", "g2.0", "f15"):
        hi = max(float(np.percentile(c0, 99.95)), bg0 + 1.0)
        lin = np.clip((c0 - bg0) / (hi - bg0), 0.0, 1.0).astype(np.float32)
        if norm == "g1.6":
            vol = np.power(lin, 1.6, dtype=np.float32)
        elif norm == "g2.0":
            vol = np.power(lin, 2.0, dtype=np.float32)
        else:
            vol = np.clip((lin - 0.15) / 0.85, 0.0, 1.0).astype(np.float32)
        return vol, False, {"norm": norm, "bg0": bg0, "hi": hi}
    if norm == "unmix-g1.4":
        c1 = img[:, ACT]
        bg1 = float(np.median(c1))
        act_hi = c1 > max(float(np.percentile(c1, 99.0)), bg1 + 10.0)
        ratios = (c0[act_hi] - bg0) / np.maximum(c1[act_hi] - bg1, 1.0) if act_hi.any() else np.array([0.1])
        alpha = float(np.clip(np.percentile(ratios, 15.0), 0.05, 0.25))
        u = np.clip((c0 - bg0) - alpha * np.maximum(c1 - bg1, 0.0), 0.0, None)
        hi = max(float(np.percentile(u, 99.95)), 1.0)
        vol = np.power(np.clip(u / hi, 0.0, 1.0), 1.4, dtype=np.float32)
        return vol, False, {"norm": norm, "bg0": bg0, "bg1": bg1, "alpha": alpha, "hi": hi}
    raise ValueError(f"unknown norm {norm!r}; choose from {NORMS}")


def zbin(stack: np.ndarray, dz: float, target_um: float):
    k = max(1, int(round(target_um / dz)))
    nz = stack.shape[0] // k * k
    b = stack[:nz].astype(np.float32).reshape(nz // k, k, *stack.shape[1:]).mean(1)
    return b, k, dz * k


def segment(model, vol, *, diameter, stitch, batch_size, min_size, mode, anisotropy, channel_axis=None,
            norm="p1-99", cellprob=0.0, flow3d_smooth=0.0, normalize_override=None):
    """mode '3d': cellpose do_3D (flows from XY, XZ and YZ views, then 3D dynamics); 'stitch': 2D per plane + IoU stitch."""
    from matrix_mat.core.repro import set_determinism

    set_determinism(42)
    normalize = norm_bounds(vol, norm, channel_axis)[0] if normalize_override is None else normalize_override
    # cellpose normalises its input in place: pass a copy so the measured intensities stay raw
    masks, _, _ = model.eval(
        np.array(vol, dtype=np.float32, copy=True),
        z_axis=0,
        channel_axis=channel_axis,
        diameter=diameter,
        do_3D=(mode == "3d"),
        anisotropy=anisotropy if mode == "3d" else None,
        stitch_threshold=0.0 if mode == "3d" else stitch,
        batch_size=batch_size,
        min_size=min_size,
        flow_threshold=0.4,
        cellprob_threshold=cellprob,
        flow3D_smooth=flow3d_smooth,
        normalize=normalize,
    )
    return np.asarray(masks).astype(np.uint16)


def measure(labels, img, spacing, kind, other=None, other_valid_ids=None):
    """Per-object 3D features. img: binned (Z,C,Y,X) float; spacing (dz, dy, dx) um."""
    import pandas as pd
    from skimage.measure import regionprops

    dz, dy, dx = spacing
    Z, Y, X = labels.shape
    other_sizes = np.bincount(other.ravel()) if other is not None else None
    valid_other_ids = None
    if kind == "cells" and other is not None:
        if other_valid_ids is not None:
            valid_other_ids = set(int(i) for i in other_valid_ids)
        else:
            vox_um3 = dz * dy * dx
            valid_other_ids = {i for i in range(1, len(other_sizes)) if other_sizes[i] * vox_um3 >= 250.0}
    # background from voxels outside every mask: median and robust SD (1.4826 * MAD)
    outside = labels == 0
    if other is not None:
        outside &= other == 0
    bg = {}
    for ch in (NUC, ACT):
        v = img[:, ch][outside]
        med = float(np.median(v))
        bg[ch] = (med, 1.4826 * float(np.median(np.abs(v - med))) + 1e-6)
    rows = []
    for rp in regionprops(labels, spacing=spacing):
        z0, y0, x0, z1, y1, x1 = rp.bbox
        sl = rp.slice
        m = rp.image
        vox = int(m.sum())
        vol = vox * dz * dy * dx
        per_z = m.reshape(m.shape[0], -1).sum(1)
        max_area_um2 = float(per_z.max()) * dy * dx
        eqd_xy = 2 * np.sqrt(max_area_um2 / np.pi)
        z_ext = (z1 - z0) * dz
        row = dict(
            label=rp.label,
            volume_um3=vol,
            eq_diam_um=(6 * vol / np.pi) ** (1 / 3),
            max_xy_area_um2=max_area_um2,
            eq_diam_xy_um=eqd_xy,
            z_extent_um=z_ext,
            z_to_xy_ratio=z_ext / eqd_xy if eqd_xy > 0 else np.nan,
            n_planes=z1 - z0,
            z_um=rp.centroid[0],
            y_um=rp.centroid[1],
            x_um=rp.centroid[2],
            touches_xy_border=bool(y0 == 0 or x0 == 0 or y1 == Y or x1 == X),
            touches_z_end=bool(z0 == 0 or z1 == Z),
            mean_nuc=float(img[sl[0], NUC, sl[1], sl[2]][m].mean()),
            mean_act=float(img[sl[0], ACT, sl[1], sl[2]][m].mean()),
        )
        row["nuc_snr"] = (row["mean_nuc"] - bg[NUC][0]) / bg[NUC][1]
        row["act_snr"] = (row["mean_act"] - bg[ACT][0]) / bg[ACT][1]
        if kind == "cells":
            try:
                sol = float(rp.solidity)
                row["solidity"] = sol if np.isfinite(sol) and sol <= 1.0 else np.nan
            except Exception:  # degenerate hull (single plane)
                row["solidity"] = np.nan
            if other is not None:
                inside = other[sl][m]
                ids, cnt = np.unique(inside[inside > 0], return_counts=True)
                # count only whole nuclei (>=250 um^3 / non-fragment) with >=50% of their voxels inside this cell
                row["n_nuclei"] = int(
                    sum(1 for i, c in zip(ids, cnt, strict=True) if int(i) in valid_other_ids and c >= 0.5 * other_sizes[i])
                )
                row["n_nuc_fragments"] = int(
                    sum(1 for i, c in zip(ids, cnt, strict=True) if int(i) not in valid_other_ids and c >= 0.5 * other_sizes[i])
                )
        else:
            if other is not None:
                inside = other[sl][m]
                ids, cnt = np.unique(inside, return_counts=True)
                best = ids[np.argmax(cnt)]
                row["cell_label"] = int(best)
                row["frac_in_cell"] = float(cnt.max() / cnt.sum()) if best > 0 else 0.0
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # whole nuclei and whole cells are both expected >= 250 um^3; smaller objects are fragments / actin debris
    min_vol = 250.0
    max_vol = 4200.0 if kind == "nuclei" else 30000.0  # ~20 um / ~38 um equivalent diameter
    flags = []
    for _, r in df.iterrows():
        f = []
        if r.touches_xy_border:
            f.append("xy_border")
        if r.touches_z_end:
            f.append("z_end_cut")
        if r.volume_um3 < min_vol:
            f.append("too_small")
        if r.volume_um3 > max_vol:
            f.append("too_large_possible_merge")
        if r.n_planes < 2:
            f.append("single_plane")
        # the defining stain must stand clear of background (5 robust SDs above the outside-mask median)
        if (r.nuc_snr if kind == "nuclei" else r.act_snr) < 5:
            f.append("low_signal")
        flags.append(";".join(f))
    df["qc_flags"] = flags
    df["qc"] = np.where(df.qc_flags == "", "PASS", "REVIEW")
    return df


def overlay(name, img, nuc, cel, out_png, spacing):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from skimage.segmentation import find_boundaries

    def norm(x):
        a, b = np.percentile(x, [1, 99.8])
        return np.clip((x - a) / (b - a + 1e-6), 0, 1)

    def label_mip(lab):
        # label of the object with the most voxels along each ray, approximated by max label id seen
        return lab.max(0)

    dz, dy, dx = spacing
    mip_n, mip_a = norm(img[:, NUC].max(0)), norm(img[:, ACT].max(0))
    fig, ax = plt.subplots(1, 4, figsize=(26, 7), gridspec_kw=dict(width_ratios=[1, 1, 1, 1]))
    rgb = np.stack([mip_a * 0.7, mip_n * 0.2, mip_n], -1)
    for i, (lab, title) in enumerate([(nuc, "nuclei"), (cel, "cells")]):
        if lab is None:
            ax[i].axis("off")
            continue
        r = rgb.copy()
        bd = find_boundaries(label_mip(lab), mode="inner")
        r[bd] = [1, 1, 0] if title == "nuclei" else [0, 1, 0]
        ax[i].imshow(r)
        ax[i].set_title(f"{name} MIP + {title} label-MIP outlines (n={len(np.unique(lab)) - 1})")
        ax[i].axis("off")
    # orthogonal views through the plane with most nuclear signal
    ref = nuc if nuc is not None else cel
    z = int((ref > 0).sum((1, 2)).argmax())
    r = np.stack([norm(img[z, ACT]) * 0.7, norm(img[z, NUC]) * 0.2, norm(img[z, NUC])], -1)
    if nuc is not None:
        r[find_boundaries(nuc[z], mode="inner")] = [1, 1, 0]
    if cel is not None:
        r[find_boundaries(cel[z], mode="inner")] = [0, 1, 0]
    ax[2].imshow(r)
    ax[2].set_title(f"single plane z={z} (yellow nuclei, green cells)")
    ax[2].axis("off")
    # XZ through the row with most nuclear pixels
    # XZ through the centre of the largest object, cropped to a 120-px window so the z axis is visible
    sizes = np.bincount(ref.ravel())
    sizes[0] = 0
    zz, yy, xx = np.nonzero(ref == sizes.argmax())
    yrow, xc = int(np.median(yy)), int(np.median(xx))
    xs = slice(max(0, xc - 60), xc + 60)
    xz = np.stack([norm(img[:, ACT, yrow, xs]) * 0.7, norm(img[:, NUC, yrow, xs]) * 0.2, norm(img[:, NUC, yrow, xs])], -1)
    if nuc is not None:
        xz[find_boundaries(nuc[:, yrow, xs], mode="inner")] = [1, 1, 0]
    if cel is not None:
        xz[find_boundaries(cel[:, yrow, xs], mode="inner")] = [0, 1, 0]
    ax[3].imshow(xz, aspect=dz / dx, interpolation="nearest")
    ax[3].set_title(f"XZ at y={yrow}, x={xs.start}-{xs.start + xz.shape[1]} (true aspect, nominal dz)")
    ax[3].axis("off")
    plt.tight_layout()
    plt.savefig(out_png, dpi=70)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lif")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--series", nargs="*", help="stack names (default: every z-stack)")
    ap.add_argument("--zbin-um", type=float, default=1.0)
    ap.add_argument("--diameter", type=float, default=13.3,
                    help="cellpose diameter (px); 13.3 rescales 2.25x so nuclei match the ~23 px of the 0.505 um/px IF data")
    ap.add_argument("--mode", choices=["3d", "stitch"], default="3d",
                    help="3d: cellpose do_3D; stitch: 2D per plane + IoU stitching (fragments nuclei in z on this data)")
    ap.add_argument("--stitch", type=float, default=0.25)
    ap.add_argument("--index", type=int, help="process only the Nth z-stack (0-based; for PBS arrays)")
    ap.add_argument("--summary-only", action="store_true", help="rebuild summary_by_stack.csv from existing features")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--min-size", type=int, default=15)
    ap.add_argument("--targets", nargs="+", default=["nuclei", "cells"], choices=["nuclei", "cells"])
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--norm", choices=NORMS, default="p1-99",
                    help="intensity normalisation (see NORMS); p1-99 is cellpose's default and the production run")
    ap.add_argument("--cellprob", type=float, default=0.0, help="cellpose cellprob_threshold")
    ap.add_argument("--flow3d-smooth", type=float, default=0.0, help="cellpose flow3D_smooth sigma")
    ap.add_argument("--cell-diameter", type=float, default=None, help="override diameter (px) for whole-cell segmentation")
    ap.add_argument("--cell-norm", choices=_LINEAR_NORMS, default=None, help="override intensity norm for cells")
    ap.add_argument("--cell-cellprob", type=float, default=None, help="override cellprob_threshold for cells")
    ap.add_argument("--cell-flow3d-smooth", type=float, default=None, help="override flow3D_smooth for cells")
    ap.add_argument("--cell-channels", choices=["act_nuc", "act_only"], default="act_nuc",
                    help="channels fed to cellpose for whole cells")
    ap.add_argument("--reuse-nuclei-from", default=None,
                    help="directory of existing <stack>_nuclei.tif masks to reuse instead of running nuclear inference")
    ap.add_argument("--model-path", default="models/cpsam_v2")
    args = ap.parse_args()

    import pandas as pd
    import tifffile

    from matrix_mat.if_density.engine import CPSAMEngine

    out = Path(args.out)
    for d in ("masks", "features", "overlays"):
        (out / d).mkdir(parents=True, exist_ok=True)
    stacks = [s for s in list_images(args.lif) if not s["snapshot"] and s["nz"] > 1]
    if args.series:
        stacks = [s for s in stacks if s["name"] in set(args.series)]
    if args.index is not None:
        stacks = stacks[args.index : args.index + 1]
    if args.summary_only:
        stacks = []
    need_model = bool(stacks) and (("cells" in args.targets) or ("nuclei" in args.targets and not args.reuse_nuclei_from))
    eng = CPSAMEngine(model_path=args.model_path, use_gpu=True)
    model = eng.load_model() if need_model else None

    meta = dict(
        lif=str(Path(args.lif).resolve()),
        lif_bytes=Path(args.lif).stat().st_size,
        params=vars(args),
        weights_sha256=eng.weights_sha256 if need_model else None,
        device=eng.device_str,
        python=platform.python_version(),
        git_commit=os.environ.get("MATRIX_MAT_GIT_COMMIT")
        or subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        stacks={},
    )
    try:
        import cellpose

        meta["cellpose"] = cellpose.version if hasattr(cellpose, "version") else "unknown"
    except Exception:
        pass

    for s in stacks:
        name = s["name"]
        done = all((out / "features" / f"{name}_{t}.csv").exists() for t in args.targets)
        if done and not args.overwrite:
            print(f"[skip] {name}")
            continue
        t0 = time.time()
        raw = load_stack(s)
        img, k, dz_eff = zbin(raw, s["dz_um"], args.zbin_um)
        spacing = (dz_eff, s["dy_um"], s["dx_um"])
        common = dict(diameter=args.diameter, stitch=args.stitch, batch_size=args.batch_size, min_size=args.min_size,
                      mode=args.mode, anisotropy=dz_eff / s["dx_um"],
                      cellprob=args.cellprob, flow3d_smooth=args.flow3d_smooth)
        cell_diam = args.cell_diameter if args.cell_diameter is not None else args.diameter
        cell_cp = args.cell_cellprob if args.cell_cellprob is not None else args.cellprob
        cell_sm = args.cell_flow3d_smooth if args.cell_flow3d_smooth is not None else args.flow3d_smooth
        cell_norm = args.cell_norm if args.cell_norm is not None else (args.norm if args.norm in _LINEAR_NORMS else "p1-99")
        cell_common = dict(diameter=cell_diam, stitch=args.stitch, batch_size=args.batch_size, min_size=args.min_size,
                           mode=args.mode, anisotropy=dz_eff / s["dx_um"],
                           cellprob=cell_cp, flow3d_smooth=cell_sm)
        nuc = cel = None
        norm_info_nuc = None
        if "nuclei" in args.targets:
            if args.reuse_nuclei_from:
                nuc_path = Path(args.reuse_nuclei_from) / f"{name}_nuclei.tif"
                nuc = tifffile.imread(nuc_path).astype(np.uint16)
                assert nuc.shape == img[:, NUC].shape, f"{nuc_path}: {nuc.shape} != {img[:, NUC].shape}"
                norm_info_nuc = {"reused_from": str(args.reuse_nuclei_from)}
            else:
                vol_nuc, norm_arg_nuc, norm_info_nuc = prepare_ch0(img, args.norm)
                nuc = segment(model, vol_nuc, normalize_override=norm_arg_nuc, **common)
        if "cells" in args.targets:
            if args.cell_channels == "act_only":
                cel = segment(model, img[:, ACT], channel_axis=None, norm=cell_norm, **cell_common)
            else:
                # actin first, nuclei second: cpsam takes channels in any order; nuclei help split touching cells
                cel = segment(model, img[:, [ACT, NUC]], channel_axis=1, norm=cell_norm, **cell_common)

        whole_nuc_ids = None
        if nuc is not None:
            tifffile.imwrite(
                out / "masks" / f"{name}_nuclei.tif",
                nuc,
                imagej=True,
                resolution=(1 / s["dx_um"], 1 / s["dy_um"]),
                metadata={"axes": "ZYX", "spacing": dz_eff, "unit": "um"},
                compression="zlib",
            )
            df_nuc = measure(nuc, img, spacing, "nuclei", other=cel)
            df_nuc.insert(0, "stack", name)
            df_nuc.to_csv(out / "features" / f"{name}_nuclei.csv", index=False)
            if not df_nuc.empty:
                whole_mask = ~df_nuc.qc_flags.fillna("").str.contains("too_small|single_plane|low_signal")
                whole_nuc_ids = set(df_nuc.loc[whole_mask, "label"].astype(int))
            else:
                whole_nuc_ids = set()
        if cel is not None:
            tifffile.imwrite(
                out / "masks" / f"{name}_cells.tif",
                cel,
                imagej=True,
                resolution=(1 / s["dx_um"], 1 / s["dy_um"]),
                metadata={"axes": "ZYX", "spacing": dz_eff, "unit": "um"},
                compression="zlib",
            )
            df_cel = measure(cel, img, spacing, "cells", other=nuc, other_valid_ids=whole_nuc_ids)
            df_cel.insert(0, "stack", name)
            df_cel.to_csv(out / "features" / f"{name}_cells.csv", index=False)

        overlay(name, img, nuc, cel, out / "overlays" / f"{name}.png", spacing)
        lowhigh_cells = None
        if "cells" in args.targets:
            if args.cell_channels == "act_only":
                lowhigh_cells = norm_bounds(img[:, ACT], cell_norm)[1]
            else:
                lowhigh_cells = norm_bounds(img[:, [ACT, NUC]], cell_norm, channel_axis=1)[1]
        meta["stacks"][name] = dict(
            nz_raw=s["nz"], dz_raw_um=s["dz_um"], zbin=k, dz_um=dz_eff, dx_um=s["dx_um"],
            nz_binned=img.shape[0], depth_um=(img.shape[0]) * dz_eff,
            acquisition=s["acquisition"], seconds=round(time.time() - t0, 1), norm=args.norm,
            norm_info_nuclei=norm_info_nuc,
            lowhigh_nuclei=norm_info_nuc.get("lowhigh") if norm_info_nuc else None,
            cell_diameter=cell_diam,
            cell_norm=cell_norm,
            cell_cellprob=cell_cp,
            cell_flow3d_smooth=cell_sm,
            cell_channels=args.cell_channels,
            reuse_nuclei_from=args.reuse_nuclei_from,
            lowhigh_cells=lowhigh_cells,
        )
        print(f"[done] {name}: Z {s['nz']}->{img.shape[0]} (bin {k}, dz {dz_eff:.2f} um) "
              f"nuclei={0 if nuc is None else int(nuc.max())} cells={0 if cel is None else int(cel.max())} "
              f"in {time.time() - t0:.0f}s", flush=True)
        # one metadata file per stack, so PBS array subjobs never overwrite each other
        (out / "run_metadata").mkdir(exist_ok=True)
        with open(out / "run_metadata" / f"{name}.json", "w") as f:
            json.dump({**{k: v for k, v in meta.items() if k != "stacks"}, "stack": name, **meta["stacks"][name]},
                      f, indent=1, default=str)

    if args.index is not None:
        return  # array subjob: the summary is rebuilt once at the end with --summary-only

    # summary across all stacks that have outputs
    rows = []
    for s in [s for s in list_images(args.lif) if not s["snapshot"] and s["nz"] > 1]:
        name = s["name"]
        fn, fc = out / "features" / f"{name}_nuclei.csv", out / "features" / f"{name}_cells.csv"
        if not fn.exists():
            continue
        n = pd.read_csv(fn)
        c = pd.read_csv(fc) if fc.exists() else pd.DataFrame()
        cond = name.rsplit("-", 1)[0]
        depth = s["dz_um"] * (s["nz"] - 1)
        imaged_mm3 = (s["dx_um"] * s["nx"] / 1e3) * (s["dy_um"] * s["ny"] / 1e3) * depth / 1e3
        npass = n[n.qc == "PASS"] if len(n) else n
        # whole nuclei for density: drop fragments and dim objects, keep border/z-end ones (they are in the volume)
        nwhole = n[~n.qc_flags.fillna("").str.contains("too_small|single_plane|low_signal")] if len(n) else n
        cpass = c[c.qc == "PASS"] if len(c) else c
        # cell shape/size stats only from cells that contain a nucleus; nucleus-free PASS objects are actin fragments
        cnuc = cpass[cpass.n_nuclei >= 1] if len(cpass) and "n_nuclei" in cpass else cpass
        rows.append(dict(
            stack=name, condition=cond, depth_um=round(depth, 1),
            n_nuclei=len(n), n_nuclei_whole=len(nwhole), n_nuclei_pass=len(npass),
            n_nuclei_low_signal=int(n.qc_flags.fillna("").str.contains("low_signal").sum()) if len(n) else 0,
            n_nuclei_large=int(n.qc_flags.fillna("").str.contains("too_large_possible_merge").sum()) if len(n) else 0,
            nuclei_per_mm3_imaged=len(nwhole) / imaged_mm3 if imaged_mm3 else np.nan,
            nuc_vol_median_um3=npass.volume_um3.median() if len(npass) else np.nan,
            nuc_eqdiam_median_um=npass.eq_diam_um.median() if len(npass) else np.nan,
            nuc_z_to_xy_median=npass.z_to_xy_ratio.median() if len(npass) else np.nan,
            n_cells=len(c), n_cells_pass=len(cpass), n_cells_pass_with_nucleus=len(cnuc),
            n_cells_large=int(c.qc_flags.fillna("").str.contains("too_large_possible_merge").sum()) if len(c) else 0,
            cell_vol_median_um3=cnuc.volume_um3.median() if len(cnuc) else np.nan,
            cell_solidity_median=cnuc.solidity.median() if len(cnuc) and "solidity" in cnuc else np.nan,
            frac_cells_multinuc=(cnuc.n_nuclei > 1).mean() if len(cnuc) and "n_nuclei" in cnuc else np.nan,
            frac_cells_no_nuc=(cpass.n_nuclei == 0).mean() if len(cpass) and "n_nuclei" in cpass else np.nan,
            frac_nuclei_in_cell=(nwhole.cell_label > 0).mean() if len(nwhole) and "cell_label" in nwhole else np.nan,
        ))
    pd.DataFrame(rows).to_csv(out / "summary_by_stack.csv", index=False)
    print("summary ->", out / "summary_by_stack.csv")


if __name__ == "__main__":
    main()
