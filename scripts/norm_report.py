"""Compare 3D cellpose-SAM nuclei across ch0 normalisations (segment_lif_3d.py --norm) on the same stacks.

Expects RUNS/<norm>/masks/<stack>_nuclei.tif (+ features/, run_metadata/) for each norm. Writes to --out:
  norm_compare.csv   one row per stack x norm: object counts, volumes, ch0 inside masks, halo fraction, bounds used
  norm_compare.png   one plane per stack (rows) x norm (columns), ch0 on a fixed 0-255 grey scale, mask outlines

'halo_frac' is the share of mask voxels dimmer than 30% of their own object's 95th-percentile ch0: dim cytoplasmic
405 glow pulled into a nucleus raises it; a tight nuclear mask keeps it low.

    python scripts/norm_report.py LIF --runs out/normtest --out out/normtest/report
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lif_reader import list_images, load_stack  # noqa: E402
from segment_lif_3d import NORMS, zbin  # noqa: E402


def stats(lab, c0, vox_um3, min_vol=250.0):
    from scipy import ndimage as ndi

    ids = np.arange(1, int(lab.max()) + 1)
    if not len(ids):
        return dict(n_objects=0, n_whole=0)
    sz = ndi.sum(np.ones(lab.shape, np.float32), lab, ids)
    keep = ids[sz * vox_um3 >= min_vol]
    vol = sz[sz * vox_um3 >= min_vol] * vox_um3
    m = np.isin(lab, keep)
    p95 = {i: np.percentile(c0[lab == i], 95) for i in keep}
    ref = np.zeros(int(lab.max()) + 1, np.float32)
    for i, v in p95.items():
        ref[i] = v
    halo = (c0 < 0.3 * ref[lab]) & m
    return dict(
        n_objects=len(ids), n_whole=len(keep),
        vol_median_um3=float(np.median(vol)) if len(vol) else np.nan,
        eqdiam_median_um=float(np.median((6 * vol / np.pi) ** (1 / 3))) if len(vol) else np.nan,
        mask_frac=float(m.mean()),
        ch0_mean_in_masks=float(c0[m].mean()) if m.any() else np.nan,
        ch0_p25_in_masks=float(np.percentile(c0[m], 25)) if m.any() else np.nan,
        halo_frac=float(halo.sum() / max(m.sum(), 1)),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lif")
    ap.add_argument("--runs", required=True, help="dir holding one subdir per norm")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stacks", nargs="*", help="default: every stack with masks in the first norm dir")
    ap.add_argument("--configs", nargs="*", help="run subdir names under --runs (default: auto-detect)")
    ap.add_argument("--production", help="dir of production <stack>_nuclei.tif; p1-99 must reproduce it")
    a = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    import tifffile
    from skimage.segmentation import find_boundaries

    runs = Path(a.runs)
    if a.configs:
        norms = [c for c in a.configs if (runs / c / "masks").is_dir()]
    else:
        norms = [n for n in NORMS if (runs / n / "masks").is_dir()]
        extra = sorted(p.name for p in runs.iterdir() if p.is_dir() and p.name not in norms and (p / "masks").is_dir())
        norms.extend(extra)
    if not norms:
        sys.exit(f"no <config>/masks dirs under {runs}")
    S = {s["name"]: s for s in list_images(a.lif) if not s["snapshot"] and s["nz"] > 1}
    stacks = a.stacks or sorted({p.name.rsplit("_", 1)[0] for p in (runs / norms[0] / "masks").glob("*_nuclei.tif")})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    fig, ax = plt.subplots(len(stacks), len(norms), figsize=(4.2 * len(norms), 4.4 * len(stacks)), squeeze=False)
    for r, name in enumerate(stacks):
        s = S[name]
        img, _, dz = zbin(load_stack(s), s["dz_um"], 1.0)
        c0 = img[:, 0]
        vox = dz * s["dy_um"] * s["dx_um"]
        labs = {n: tifffile.imread(runs / n / "masks" / f"{name}_nuclei.tif") for n in norms
                if (runs / n / "masks" / f"{name}_nuclei.tif").exists()}
        # one plane for every column: the one with the most nuclear voxels under the first norm present
        z = int((next(iter(labs.values())) > 0).sum((1, 2)).argmax())
        for c, n in enumerate(norms):
            axc = ax[r, c]
            axc.axis("off")
            if n not in labs:
                axc.set_title(f"{name} {n}: missing")
                continue
            md = runs / n / "run_metadata" / f"{name}.json"
            if md.exists():
                mdata = json.load(open(md))
                lh = mdata.get("lowhigh_nuclei") or mdata.get("norm_info_nuclei")
            else:
                lh = None
            row = dict(stack=name, norm=n, lowhigh=lh, ch0_p99=float(np.percentile(c0, 99)),
                       **stats(labs[n], c0, vox))
            pf = Path(a.production or "") / f"{name}_nuclei.tif"
            if a.production and pf.exists():
                prod = tifffile.imread(pf) > 0
                # foreground Dice against the production run: p1-99 should be ~1.0 (same setting, same weights)
                row["fg_dice_production"] = float(2 * (prod & (labs[n] > 0)).sum() / max(prod.sum() + (labs[n] > 0).sum(), 1))
            rows.append(row)
            rgb = np.repeat(np.clip(c0[z] / 255.0 * 1.5, 0, 1)[..., None], 3, -1)
            rgb[find_boundaries(labs[n][z], mode="inner")] = [1, 0.85, 0]
            axc.imshow(rgb, interpolation="nearest")
            axc.set_title(f"{name} | {n} | z={z}\nwhole={row['n_whole']} medV={row['vol_median_um3']:.0f} "
                          f"halo={row['halo_frac']:.2f}", fontsize=9)
    plt.tight_layout()
    plt.savefig(out / "norm_compare.png", dpi=80)
    df = pd.DataFrame(rows)
    df.to_csv(out / "norm_compare.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.drop(columns=["lowhigh"]).round(3).to_string(index=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
