"""Interactive napari viewer for inspecting nuclear-fragment and debris filtering in 3D cell masks.

Usage (run in a Python environment with napari installed):
    python scripts/view_filter_examples.py VH-2
    python scripts/view_filter_examples.py ER-1
    python scripts/view_filter_examples.py E-1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from lif_reader import list_images, load_stack  # noqa: E402
from segment_lif_3d import ACT, NUC, zbin  # noqa: E402

FRAG_PATTERN = "too_small|single_plane|low_signal"


def _mask_subset(labels: np.ndarray, keep_ids) -> np.ndarray:
    """Return a copy of labels keeping only IDs in keep_ids."""
    ids = np.asarray(sorted(int(i) for i in keep_ids if i > 0), dtype=np.int64)
    if ids.size == 0:
        return np.zeros_like(labels)
    lut = np.zeros(int(labels.max()) + 1, dtype=labels.dtype)
    lut[ids] = ids
    return lut[labels]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stack", help="stack name, e.g. VH-2, ER-1, E-1, E-5")
    ap.add_argument("--run-dir", default="output/if3d_SAT_3D_D6/cell_screen/d20_p999_cp0")
    ap.add_argument("--lif", default="Experimental data /26_11_16 SAT 3D D6/26_11_16 SAT 3D D6.lif")
    ap.add_argument("--no-show", action="store_true", help="headless smoke check: build layers, test jump, close")
    a = ap.parse_args()

    run_dir = Path(a.run_dir)
    stacks = {s["name"]: s for s in list_images(a.lif) if not s["snapshot"] and s["nz"] > 1}
    if a.stack not in stacks:
        sys.exit(f"Unknown stack {a.stack!r}; available: {sorted(stacks.keys())}")
    s = stacks[a.stack]

    img, _, dz_eff = zbin(load_stack(s), s["dz_um"], 1.0)
    sc = (dz_eff, s["dy_um"], s["dx_um"])

    nuc = tifffile.imread(run_dir / "masks" / f"{a.stack}_nuclei.tif")
    cel = tifffile.imread(run_dir / "masks" / f"{a.stack}_cells.tif")
    df_n = pd.read_csv(run_dir / "features" / f"{a.stack}_nuclei.csv")
    df_c = pd.read_csv(run_dir / "features" / f"{a.stack}_cells.csv")

    frag_mask = df_n.qc_flags.fillna("").str.contains(FRAG_PATTERN)
    whole_ids = set(df_n.loc[~frag_mask, "label"].astype(int))
    frag_ids = set(df_n.loc[frag_mask, "label"].astype(int))

    c_pass_ids = set(df_c.loc[df_c.qc == "PASS", "label"].astype(int))
    c_150_250_ids = set(df_c.loc[(df_c.volume_um3 >= 150.0) & (df_c.volume_um3 < 250.0), "label"].astype(int))

    nuc_whole = _mask_subset(nuc, whole_ids)
    nuc_frags = _mask_subset(nuc, frag_ids)
    cel_pass = _mask_subset(cel, c_pass_ids)
    cel_small = _mask_subset(cel, c_150_250_ids)

    cpass = df_c[df_c.qc == "PASS"].copy()
    has_frags = "n_nuc_fragments" in cpass.columns
    saved_multi = (
        cpass[(cpass.n_nuclei == 1) & (cpass.n_nuc_fragments >= 1)].sort_values("n_nuc_fragments", ascending=False)
        if has_frags
        else cpass.iloc[0:0]
    )
    frag_only = (
        cpass[(cpass.n_nuclei == 0) & (cpass.n_nuc_fragments >= 1)].sort_values("n_nuc_fragments", ascending=False)
        if has_frags
        else cpass.iloc[0:0]
    )

    examples = []
    for tag, sub in [("SAVED_MULTINUC", saved_multi), ("FRAG_ONLY_EXCLUDED", frag_only)]:
        for _, r in sub.iterrows():
            in_n = df_n[df_n.cell_label == r.label]
            fr = in_n[in_n.qc_flags.fillna("").str.contains(FRAG_PATTERN)]
            wh = in_n[~in_n.qc_flags.fillna("").str.contains(FRAG_PATTERN)]
            w_str = ", ".join(f"#{int(x.label)}:{x.volume_um3:.0f}" for _, x in wh.iterrows()) or "-"
            f_str = ", ".join(f"#{int(x.label)}:{x.volume_um3:.0f}({x.qc_flags})" for _, x in fr.iterrows())
            examples.append(
                dict(
                    tag=tag,
                    cell_id=int(r.label),
                    cell_vol=float(r.volume_um3),
                    z_um=float(r.z_um),
                    y_um=float(r.y_um),
                    x_um=float(r.x_um),
                    msg=(
                        f"[{tag}] cell={int(r.label)} ({r.volume_um3:.0f} um3) @ z={r.z_um:.1f}um "
                        f"| whole=[{w_str}] | EXCLUDED frags=[{f_str}]"
                    ),
                )
            )

    print(f"\n=== {a.stack} filter audit ({run_dir.name}) ===")
    print(
        f"Whole nuclei: {len(whole_ids)} | Excluded fragments: {len(frag_ids)} | "
        f"PASS cells: {len(c_pass_ids)} | Excluded 150-250 um3 cells: {len(c_150_250_ids)}"
    )
    print(f"Interactive jump targets (press N / P): {len(saved_multi)} saved-from-multinuc + {len(frag_only)} frag-only")
    for idx, ex in enumerate(examples):
        print(f"  [{idx + 1:2d}/{len(examples)}] {ex['msg']}")

    import napari

    v = napari.Viewer(title=f"{a.stack} — Fragment & Debris Filter Inspector ({run_dir.name})", show=not a.no_show)

    c0 = img[:, NUC]
    c0_lo = float(np.median(c0))
    c0_hi = max(float(np.percentile(c0, 99.95)), c0_lo + 1.0)
    v.add_image(c0, name="ch0 nuclei", scale=sc, colormap="cyan", contrast_limits=(c0_lo, c0_hi))

    c1 = img[:, ACT]
    c1_lo = float(np.median(c1))
    c1_hi = max(float(np.percentile(c1, 99.9)), c1_lo + 1.0)
    v.add_image(c1, name="ch1 actin", scale=sc, colormap="magenta", blending="additive", contrast_limits=(c1_lo, c1_hi))

    lyr_cel = v.add_labels(cel_pass, name="cells PASS (>=250 um3)", scale=sc, opacity=0.6)
    lyr_cel.contour = 2

    v.add_labels(cel_small, name="cells EXCLUDED (150-250 um3)", scale=sc, opacity=0.8)

    lyr_nuc = v.add_labels(nuc_whole, name="nuclei KEPT (whole >=250 um3)", scale=sc, opacity=0.7)
    lyr_nuc.contour = 1

    v.add_labels(nuc_frags, name="nuclei EXCLUDED (<250 um3 frags)", scale=sc, opacity=0.85)

    if len(saved_multi):
        v.add_points(
            saved_multi[["z_um", "y_um", "x_um"]].to_numpy(),
            name="saved_from_multinuc",
            face_color="lime",
            size=10,
            symbol="ring",
        )
    if len(frag_only):
        v.add_points(
            frag_only[["z_um", "y_um", "x_um"]].to_numpy(),
            name="frag_only_excluded",
            face_color="orange",
            size=10,
            symbol="ring",
        )

    state = {"idx": -1}

    def jump(delta: int):
        if not examples:
            v.status = "No filtered fragment examples in this stack"
            return
        state["idx"] = (state["idx"] + delta) % len(examples)
        ex = examples[state["idx"]]
        v.dims.set_point(0, ex["z_um"])
        v.camera.center = (ex["z_um"], ex["y_um"], ex["x_um"])
        v.camera.zoom = 2.5
        msg = f"({state['idx'] + 1}/{len(examples)}) {ex['msg']}"
        v.status = msg
        print("->", msg)

    @v.bind_key("n", overwrite=True)
    def _next(_):
        jump(+1)

    @v.bind_key("p", overwrite=True)
    def _prev(_):
        jump(-1)

    overlays = getattr(getattr(v, "canvas", None), "overlays", None)
    txt = overlays.text if overlays is not None and hasattr(overlays, "text") else v.text_overlay
    txt.visible = True
    txt.font_size = 9
    txt.text = (
        "N: next filtered example | P: prev example | Toggle 'nuclei EXCLUDED (<250 um3 frags)' to inspect cutoff\n"
        "Lime ring = saved from false multinuc (1 whole + frags) | Orange ring = frag-only excluded from nucleated cells"
    )

    if examples:
        jump(+1)

    if a.no_show:
        print(f"headless check ok: {len(v.layers)} layers, {len(examples)} jump targets")
        v.close()
        return
    napari.run()


if __name__ == "__main__":
    main()
