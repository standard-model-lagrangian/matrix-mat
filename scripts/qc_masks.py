"""Plausibility QC for the SAT 3D D6 cpsam outputs (run locally on pulled results).

usage: python scripts/qc_masks.py RESULTS_DIR [COMPARE_DIR] --lif FILE.lif
Writes RESULTS_DIR/qc/: contact_sheet.png, distributions.png, qc_report.csv, and prints a text summary.
Independent check: a classical 3D nuclear count (Gaussian smooth -> Otsu -> distance-transform peaks)
on the same binned stacks, compared with the cpsam nuclear count per stack.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def load_feats(d, kind):
    fs = sorted((Path(d) / "features").glob(f"*_{kind}.csv"))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def classical_count(img_nuc, spacing):
    from scipy import ndimage as ndi
    from skimage.feature import peak_local_max
    from skimage.filters import threshold_otsu

    sm = ndi.gaussian_filter(img_nuc, sigma=(1.0, 1.5, 1.5))
    fg = sm > threshold_otsu(sm)
    fg = ndi.binary_opening(fg, iterations=1)
    dist = ndi.distance_transform_edt(fg, sampling=spacing)
    # nuclei ~12 um: peaks at least ~6 um apart, inside >= 2.5 um from the edge
    pk = peak_local_max(dist, min_distance=4, threshold_abs=2.5, labels=ndi.label(fg)[0], exclude_border=False)
    return len(pk)


def main():
    import argparse

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("compare", nargs="?")
    ap.add_argument("--lif", required=True, help="Path to the input Leica .lif file")
    args = ap.parse_args()
    res = Path(args.results)
    qc = res / "qc"
    qc.mkdir(exist_ok=True)

    nuc, cel = load_feats(res, "nuclei"), load_feats(res, "cells")
    rows = []
    from lif_reader import list_images, load_stack
    from segment_lif_3d import zbin

    stacks = {s["name"]: s for s in list_images(args.lif) if not s["snapshot"] and s["nz"] > 1}
    for name in sorted(nuc["stack"].unique(), key=lambda n: (n.rsplit("-", 1)[0], int(n.rsplit("-", 1)[1]))):
        n = nuc[nuc["stack"] == name]
        c = cel[cel["stack"] == name] if not cel.empty else pd.DataFrame()
        s = stacks[name]
        img, k, dz = zbin(load_stack(s), s["dz_um"], 1.0)
        ncl = classical_count(img[:, 0], (dz, s["dy_um"], s["dx_um"]))
        good = n[~n.qc_flags.fillna("").str.contains("low_signal|too_small|single_plane")]
        inner = n[n.qc == "PASS"] if len(n) else n
        cpass = c[c.qc == "PASS"] if not c.empty else pd.DataFrame()
        cnuc = cpass[cpass.n_nuclei >= 1] if not cpass.empty and "n_nuclei" in cpass else cpass
        rows.append(dict(
            stack=name,
            cpsam_nuclei=len(n),
            cpsam_nuclei_good=len(good),
            classical_nuclei=ncl,
            low_signal=int(n.qc_flags.fillna("").str.contains("low_signal").sum()),
            fragments=int(n.qc_flags.fillna("").str.contains("too_small|single_plane").sum()),
            nuc_large=int(n.qc_flags.fillna("").str.contains("too_large_possible_merge").sum()),
            inner_nuclei=len(inner),
            nuc_eqdiam_med=inner.eq_diam_um.median() if len(inner) else np.nan,
            nuc_z_to_xy_med=inner.z_to_xy_ratio.median() if len(inner) else np.nan,
            nuc_vol_med=inner.volume_um3.median() if len(inner) else np.nan,
            cells_pass=len(cpass),
            cells_with_1_nuc=float((cpass.n_nuclei == 1).mean()) if not cpass.empty and "n_nuclei" in cpass else np.nan,
            cells_no_nuc=float((cpass.n_nuclei == 0).mean()) if not cpass.empty and "n_nuclei" in cpass else np.nan,
            cells_multi_nuc=float((cnuc.n_nuclei > 1).mean()) if not cnuc.empty and "n_nuclei" in cnuc else np.nan,
            nuclei_in_a_cell=float((good.cell_label > 0).mean()) if len(good) and "cell_label" in good else np.nan,
            cell_vol_med=cnuc.volume_um3.median() if not cnuc.empty else np.nan,
            cell_solidity_med=cnuc.solidity.median() if not cnuc.empty and "solidity" in cnuc else np.nan,
        ))
    rep = pd.DataFrame(rows)
    if args.compare:
        cn = load_feats(args.compare, "nuclei")
        cmp = cn.groupby("stack").apply(
            lambda d: pd.Series(dict(
                cmp_nuclei=len(d),
                cmp_z_to_xy_med=d[d.qc == "PASS"].z_to_xy_ratio.median(),
            )), include_groups=False)
        rep = rep.merge(cmp, left_on="stack", right_index=True, how="left")
    rep.to_csv(qc / "qc_report.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(rep.round(2).to_string(index=False))

    # distributions of PASS nuclei and PASS nucleated cells by condition (matching summary_by_stack.csv)
    good_n = nuc[nuc.qc == "PASS"].copy()
    if not cel.empty and "n_nuclei" in cel:
        good_c = cel[(cel.qc == "PASS") & (cel.n_nuclei >= 1)].copy()
    elif not cel.empty:
        good_c = cel[cel.qc == "PASS"].copy()
    else:
        good_c = pd.DataFrame()
    for d in (good_n, good_c):
        if not d.empty:
            d["condition"] = d["stack"].str.rsplit("-", n=1).str[0]
    conds = ["E", "ER", "VL", "VM", "VH"]
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.5))
    for i, (d, col, lab) in enumerate([(good_n, "eq_diam_um", "nucleus eq. diameter (um)"),
                                       (good_n, "z_to_xy_ratio", "nucleus z-extent / xy diameter"),
                                       (good_c, "eq_diam_um", "cell eq. diameter (um)"),
                                       (good_c, "solidity", "cell solidity (3D)")]):
        if d.empty or col not in d:
            ax[i].set_title(f"{lab} (none)")
            ax[i].axis("off")
            continue
        ax[i].boxplot([d[d.condition == c][col].dropna() for c in conds], tick_labels=conds, showfliers=False)
        for j, c in enumerate(conds):
            v = d[d.condition == c][col].dropna()
            ax[i].scatter(np.random.default_rng(0).normal(j + 1, 0.06, len(v)), v, s=6, alpha=0.4)
        ax[i].set_title(lab)
    plt.tight_layout()
    plt.savefig(qc / "distributions.png", dpi=80)

    # contact sheet of the per-stack overlays
    from PIL import Image

    ims = [Image.open(p) for p in sorted((res / "overlays").glob("*.png"))]
    if ims:
        w = max(i.width for i in ims)
        sheet = Image.new("RGB", (w, sum(i.height for i in ims)), "white")
        y = 0
        for im in ims:
            sheet.paste(im, (0, y))
            y += im.height
        sheet.save(qc / "contact_sheet.png")
    print("wrote", qc)


if __name__ == "__main__":
    main()
