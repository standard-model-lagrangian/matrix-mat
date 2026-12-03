"""Compute enriched 3D/2D morphology descriptors and render publication-grade SuperPlot reference figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter
from scipy.ndimage import label as cc_label
from scipy.stats import gaussian_kde, kruskal
from skimage.measure import marching_cubes, mesh_surface_area, perimeter_crofton, regionprops

CONDS = ["E", "ER", "VL", "VM", "VH"]
PALETTE = {
    "E": "#3B7EA1",
    "ER": "#E69F00",
    "VL": "#009E73",
    "VM": "#CC79A7",
    "VH": "#D55E00",
}
REPLICATE_MARKERS = ["o", "s", "^", "D", "v"]


def _fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "n/a"
    if p < 1e-4:
        return "<1e-4"
    if p < 1e-3:
        return f"{p:.4f}"
    return f"{p:.3f}"


def _kruskal_p(groups: list[np.ndarray]) -> float:
    clean = [g[np.isfinite(g)] for g in groups if np.isfinite(g).sum() > 0]
    if len(clean) < 2:
        return np.nan
    try:
        # kruskal fails if all values across all groups are identical
        if np.ptp(np.concatenate(clean)) == 0:
            return 1.0
        return float(kruskal(*clean).pvalue)
    except ValueError:
        return np.nan


def _extract_kind(run_dir: Path, kind: str) -> pd.DataFrame:
    """Enrich filtered PASS features with 3D sphericity, solidity, 3D/2D aspect ratios, circularity, roundness."""
    meta_files = sorted((run_dir / "run_metadata").glob("*.json"))
    all_rows = []
    struct8 = np.ones((3, 3), dtype=int)

    for mf in meta_files:
        meta = json.loads(mf.read_text())
        stack = meta["stack"]
        dz = float(meta["dz_um"])
        dx = float(meta["dx_um"])
        spacing = (dz, dx, dx)

        df = pd.read_csv(run_dir / "features" / f"{stack}_{kind}.csv")
        if kind == "nuclei":
            df = df[df["qc"] == "PASS"].copy()
        else:
            df = df[(df["qc"] == "PASS") & (df["n_nuclei"] >= 1)].copy()
        if df.empty:
            continue

        labels = tifffile.imread(run_dir / "masks" / f"{stack}_{kind}.tif")
        rps = {rp.label: rp for rp in regionprops(labels, spacing=spacing)}

        extra = {}
        for _, r in df.iterrows():
            lid = int(r["label"])
            rp = rps[lid]
            m = rp.image
            vol = float(r["volume_um3"])

            # 3D solidity
            sol = r.get("solidity", np.nan)
            if not np.isfinite(sol):
                try:
                    s_val = float(rp.solidity)
                    sol = s_val if np.isfinite(s_val) and s_val <= 1.0 else np.nan
                except Exception:
                    sol = np.nan

            # 3D principal-axis elongation
            try:
                maj3 = float(rp.axis_major_length)
                min3 = float(rp.axis_minor_length)
                ar3 = maj3 / min3 if min3 > 1e-6 else np.nan
            except Exception:
                ar3 = np.nan

            # 3D sphericity via marching cubes surface area on zero-padded crop
            try:
                pad = np.pad(m.astype(np.uint8), 1)
                verts, faces, _, _ = marching_cubes(pad, level=0.5, spacing=spacing)
                area3 = float(mesh_surface_area(verts, faces))
                sph = min(1.0, (np.pi ** (1.0 / 3.0)) * ((6.0 * vol) ** (2.0 / 3.0)) / area3) if area3 > 0 else np.nan
            except Exception:
                sph = np.nan

            # 2D max-slice morphology (immune to axial PSF/RI scaling)
            z_best = int(np.argmax(m.reshape(m.shape[0], -1).sum(1)))
            sl2 = m[z_best]
            sub2, ncc = cc_label(sl2, structure=struct8)
            if ncc > 1:
                counts = np.bincount(sub2.ravel())
                counts[0] = 0
                cc2 = (sub2 == int(np.argmax(counts))).astype(np.uint8)
            else:
                cc2 = sl2.astype(np.uint8)

            area2 = float(cc2.sum()) * dx * dx
            perim2 = float(perimeter_crofton(cc2, directions=4)) * dx
            circ2 = min(1.0, 4.0 * np.pi * area2 / (perim2 ** 2)) if perim2 > 0 else np.nan
            rp2 = regionprops(cc2, spacing=(dx, dx))[0]
            try:
                maj2 = float(rp2.axis_major_length)
                min2 = float(rp2.axis_minor_length)
                rnd2 = min(1.0, 4.0 * area2 / (np.pi * (maj2 ** 2))) if maj2 > 1e-6 else np.nan
                ar_xy = maj2 / min2 if min2 > 1e-6 else np.nan
            except Exception:
                rnd2, ar_xy = np.nan, np.nan

            extra[lid] = dict(
                condition=stack.rsplit("-", 1)[0],
                solidity_3d=float(sol) if np.isfinite(sol) else np.nan,
                aspect_ratio_3d=float(ar3) if np.isfinite(ar3) else np.nan,
                sphericity_3d=float(sph) if np.isfinite(sph) else np.nan,
                circularity_2d=float(circ2) if np.isfinite(circ2) else np.nan,
                roundness_2d=float(rnd2) if np.isfinite(rnd2) else np.nan,
                aspect_ratio_xy=float(ar_xy) if np.isfinite(ar_xy) else np.nan,
            )

        edf = pd.DataFrame.from_dict(extra, orient="index")
        edf.index.name = "label"
        df = df.merge(edf.reset_index(), on="label", how="left")
        all_rows.append(df)

    out = pd.concat(all_rows, ignore_index=True)
    out["condition"] = pd.Categorical(out["condition"], categories=CONDS, ordered=True)
    return out.sort_values(["condition", "stack", "label"]).reset_index(drop=True)


def _compute_condition_summary(nuc: pd.DataFrame, cel: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        ("eq_diam_um", "Eq. 3D Diam (um)"),
        ("volume_um3", "3D Volume (um3)"),
        ("sphericity_3d", "3D Sphericity"),
        ("circularity_2d", "2D Circularity"),
        ("roundness_2d", "2D Roundness"),
        ("aspect_ratio_xy", "2D XY Aspect Ratio"),
        ("aspect_ratio_3d", "3D Aspect Ratio (Maj/Min)"),
        ("z_to_xy_ratio", "3D Axial Ratio (Z/XY)"),
        ("solidity_3d", "3D Solidity"),
    ]
    rows = []
    for target, df in [("nuclei", nuc), ("cells", cel)]:
        for col, label in metrics:
            obj_groups = [df.loc[df["condition"] == c, col].dropna().to_numpy() for c in CONDS]
            stack_meds = df.groupby(["condition", "stack"], observed=True)[col].median().reset_index()
            stk_groups = [stack_meds.loc[stack_meds["condition"] == c, col].dropna().to_numpy() for c in CONDS]
            p_obj = _kruskal_p(obj_groups)
            p_stk = _kruskal_p(stk_groups)
            for c in CONDS:
                v = df.loc[df["condition"] == c, col].dropna().to_numpy()
                sm = stack_meds.loc[stack_meds["condition"] == c, col].dropna().to_numpy()
                q25, q50, q75 = np.percentile(v, [25, 50, 75]) if v.size else (np.nan, np.nan, np.nan)
                rows.append(
                    dict(
                        target=target,
                        metric=col,
                        label=label,
                        condition=c,
                        n_objects=int(v.size),
                        n_stacks=int(sm.size),
                        median=float(q50),
                        q25=float(q25),
                        q75=float(q75),
                        iqr=float(q75 - q25),
                        stack_mean=float(np.mean(sm)) if sm.size else np.nan,
                        stack_sd=float(np.std(sm, ddof=1)) if sm.size > 1 else np.nan,
                        p_stack=p_stk,
                        p_obj=p_obj,
                    )
                )
    return pd.DataFrame(rows)


def _style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#444444")
    ax.spines["bottom"].set_color("#444444")
    ax.grid(axis="y", linestyle="--", alpha=0.25, color="#888888", zorder=0)
    ax.tick_params(colors="#222222", labelsize=9.5)


def _draw_superplot(
    ax,
    df: pd.DataFrame,
    col: str,
    title: str,
    ylabel: str,
    *,
    log_scale: bool = False,
    yticks: list[float] | None = None,
    ytick_labels: list[str] | None = None,
    ref_line: tuple[float, str] | None = None,
    rng_seed: int = 42,
):
    """Draw Lord et al. (2020) SuperPlot: left half-violin KDE + right jittered objects + q10-q90/IQR + replicate medians."""
    rng = np.random.default_rng(rng_seed)
    _style_axis(ax)

    obj_groups = [df.loc[df["condition"] == c, col].dropna().to_numpy() for c in CONDS]
    stack_med_df = df.groupby(["condition", "stack"], observed=True)[col].median().reset_index()
    stk_groups = [stack_med_df.loc[stack_med_df["condition"] == c, col].dropna().to_numpy() for c in CONDS]
    p_obj = _kruskal_p(obj_groups)
    p_stk = _kruskal_p(stk_groups)

    y_vals_for_lim = []
    cond_meds = []
    for i, cond in enumerate(CONDS):
        color = PALETTE[cond]
        sub = df[df["condition"] == cond].dropna(subset=[col])
        vals = sub[col].to_numpy()
        y_vals_for_lim.append(vals)

        # Left half-violin KDE across full unclipped range
        kde_in = np.log10(vals) if log_scale else vals
        if kde_in.size >= 5 and np.ptp(kde_in) > 1e-6:
            kde = gaussian_kde(kde_in, bw_method="scott")
            grid_in = np.linspace(kde_in.min(), kde_in.max(), 180)
            dens = kde(grid_in)
            if dens.max() > 0:
                w = 0.30 * dens / dens.max()
                grid_y = (10 ** grid_in) if log_scale else grid_in
                ax.fill_betweenx(grid_y, i - 0.04 - w, i - 0.04, facecolor=color, alpha=0.22, edgecolor=color, lw=0.9, zorder=1)

        # Right jittered object points (all points shown, zero clipping)
        jx = i + 0.19 + rng.uniform(-0.11, 0.11, size=len(vals))
        ax.scatter(jx, vals, s=11, color=color, alpha=0.22, edgecolors="none", zorder=2, rasterized=True)

        # Summary q10-q90 whiskers + IQR bar + median bar across all objects
        q10, q25, q50, q75, q90 = np.percentile(vals, [10, 25, 50, 75, 90])
        cond_meds.append(q50)
        ax.plot([i + 0.19, i + 0.19], [q10, q90], color="#333333", lw=1.0, alpha=0.55, zorder=3)
        ax.plot([i + 0.19, i + 0.19], [q25, q75], color="#222222", lw=2.2, zorder=4)
        ax.plot([i + 0.10, i + 0.28], [q50, q50], color="#111111", lw=2.6, zorder=4)

        # Replicate stack medians
        stacks_c = sorted(sub["stack"].unique(), key=lambda s: int(s.rsplit("-", 1)[1]))
        offsets = np.linspace(-0.045, 0.045, len(stacks_c)) if len(stacks_c) > 1 else [0.0]
        for s_idx, (st_name, off) in enumerate(zip(stacks_c, offsets)):
            sm = float(sub.loc[sub["stack"] == st_name, col].median())
            ax.scatter(
                [i + 0.19 + off],
                [sm],
                s=58,
                marker=REPLICATE_MARKERS[s_idx % len(REPLICATE_MARKERS)],
                color=color,
                edgecolors="white",
                linewidths=1.1,
                zorder=5,
            )

    if ref_line is not None:
        ref_val, ref_label = ref_line
        ax.axhline(ref_val, color="#555555", ls=":", lw=1.2, alpha=0.85, zorder=1)
        ax.text(
            len(CONDS) - 0.48,
            ref_val,
            f" {ref_label}",
            fontsize=7.6,
            color="#444444",
            va="bottom" if ref_val > 1.2 else "top",
            ha="right",
            bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7),
            zorder=6,
        )

    if log_scale:
        ax.set_yscale("log")
        ymin = max(100.0, float(np.min([v.min() for v in y_vals_for_lim])) * 0.85)
        ymax = float(np.max([v.max() for v in y_vals_for_lim])) * 1.35
        ax.set_ylim(ymin, ymax)
        if yticks:
            ax.yaxis.set_major_locator(FixedLocator(yticks))
            ax.set_yticklabels(ytick_labels if ytick_labels else [str(t) for t in yticks])
            ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ymin_raw = float(np.min([v.min() for v in y_vals_for_lim]))
        ymax_raw = float(np.max([v.max() for v in y_vals_for_lim]))
        span = max(ymax_raw - ymin_raw, 1e-3)
        lo = max(0.0, ymin_raw - 0.06 * span) if ymin_raw >= 0 else ymin_raw - 0.06 * span
        if col in ("sphericity_3d", "circularity_2d", "roundness_2d", "solidity_3d"):
            hi = min(1.04, ymax_raw + 0.10 * span)
        elif col in ("aspect_ratio_xy", "aspect_ratio_3d"):
            lo = 0.92
            hi = ymax_raw + 0.08 * (ymax_raw - 1.0)
        else:
            hi = ymax_raw + 0.10 * span
        ax.set_ylim(lo, hi)

    ax.set_xlim(-0.55, len(CONDS) - 0.45)
    ax.set_xticks(range(len(CONDS)))
    x_labels = [
        f"{c}\n({m:.0f})" if col == "volume_um3" else (f"{c}\n({m:.1f})" if col == "eq_diam_um" else f"{c}\n({m:.2f})")
        for c, m in zip(CONDS, cond_meds)
    ]
    ax.set_xticklabels(x_labels, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9.5, color="#222222")

    ax.set_title(title, fontsize=11, fontweight="bold", loc="left", pad=16, color="#111111")
    ax.text(
        0.0,
        1.02,
        f"KW p(stacks)={_fmt_p(p_stk)}  |  p(obj)={_fmt_p(p_obj)}",
        transform=ax.transAxes,
        fontsize=8.2,
        color="#555555",
        va="bottom",
        ha="left",
    )


def _render_suite(df: pd.DataFrame, suptitle: str, out_base: Path, *, is_cells: bool):
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 12.8))
    plt.subplots_adjust(wspace=0.26, hspace=0.34, left=0.06, right=0.98, top=0.89, bottom=0.06)

    n_obj = len(df)
    n_stk = df["stack"].nunique()
    fig.suptitle(suptitle, fontsize=14, fontweight="bold", y=0.965, color="#111111")
    fig.text(
        0.5,
        0.933,
        f"n = {n_obj} objects across {n_stk} z-stacks | Full unclipped half-violin + objects + q10-q90 whiskers + IQR/median + white-outlined stack medians",
        ha="center",
        fontsize=9.5,
        color="#444444",
    )

    vol_ticks = [500, 1000, 2000, 5000, 10000, 20000] if is_cells else [250, 500, 1000, 2000, 4000]
    vol_labels = ["500", "1k", "2k", "5k", "10k", "20k"] if is_cells else ["250", "500", "1k", "2k", "4k"]

    specs = [
        ("eq_diam_um", "A. Equivalent 3D Diameter", "Diameter (um)", dict(log_scale=False)),
        ("volume_um3", "B. 3D Volume", "Volume (um3, log10)", dict(log_scale=True, yticks=vol_ticks, ytick_labels=vol_labels)),
        ("sphericity_3d", "C. 3D Sphericity", "Sphericity (Psi)", dict(log_scale=False)),
        (
            "circularity_2d",
            "D. 2D Circularity (Max Z-Slice)",
            "4*pi*A / P^2",
            dict(log_scale=False, ref_line=(0.70, "thresh=0.70") if is_cells else None),
        ),
        (
            "aspect_ratio_xy",
            "E. 2D XY Aspect Ratio (Max Slice)",
            "Major / Minor (XY)",
            dict(log_scale=False, ref_line=(1.75, "thresh=1.75") if is_cells else None),
        ),
        (
            "solidity_3d",
            "F. 3D Solidity",
            "Volume / Convex Hull Vol",
            dict(log_scale=False, ref_line=(0.70, "thresh=0.70") if is_cells else None),
        ),
    ]
    for ax, (col, title, ylab, kw) in zip(axes.ravel(), specs):
        _draw_superplot(ax, df, col, title, ylab, **kw)

    fig.savefig(out_base.with_suffix(".png"), dpi=300)
    fig.savefig(out_base.with_suffix(".pdf"))
    plt.close(fig)


def _draw_paired_panel(ax, nuc: pd.DataFrame, cel: pd.DataFrame, col: str, title: str, ylabel: str, ref_line: float | None = None, legend_loc: str = "upper left"):
    rng = np.random.default_rng(7)
    _style_axis(ax)

    all_vals = np.concatenate([nuc[col].dropna().to_numpy(), cel[col].dropna().to_numpy()])
    y_hi = float(np.max(all_vals)) * 1.08

    for i, cond in enumerate(CONDS):
        color = PALETTE[cond]
        for sub_df, dx_off, filled_alpha, marker_edge, tag in [
            (nuc, -0.17, 0.22, "white", "Nuc"),
            (cel, +0.17, 0.14, "#222222", "Cell"),
        ]:
            sub = sub_df[sub_df["condition"] == cond].dropna(subset=[col])
            vals = sub[col].to_numpy()
            xp = i + dx_off
            ax.scatter(
                xp + rng.uniform(-0.07, 0.07, size=len(vals)),
                vals,
                s=9,
                color=color,
                alpha=filled_alpha,
                edgecolors="none",
                zorder=2,
                rasterized=True,
            )
            q10, q25, q50, q75, q90 = np.percentile(vals, [10, 25, 50, 75, 90])
            ax.plot([xp, xp], [q10, q90], color="#333333", lw=0.9, alpha=0.55, zorder=3)
            ax.plot([xp, xp], [q25, q75], color="#222222", lw=1.9, zorder=3)
            ax.plot([xp - 0.08, xp + 0.08], [q50, q50], color="#111111", lw=2.4, zorder=4)

            stacks_c = sorted(sub["stack"].unique(), key=lambda s: int(s.rsplit("-", 1)[1]))
            offsets = np.linspace(-0.03, 0.03, len(stacks_c)) if len(stacks_c) > 1 else [0.0]
            for st_name, off in zip(stacks_c, offsets):
                sm = float(sub.loc[sub["stack"] == st_name, col].median())
                ax.scatter(
                    [xp + off],
                    [sm],
                    s=46,
                    marker="o" if tag == "Nuc" else "D",
                    color=color if tag == "Nuc" else "white",
                    edgecolors=marker_edge if tag == "Nuc" else color,
                    linewidths=1.2 if tag == "Nuc" else 1.5,
                    zorder=5,
                )

    if ref_line is not None:
        ax.axhline(ref_line, color="#444444", ls=":", lw=1.2, zorder=1)
    ax.set_xlim(-0.55, len(CONDS) - 0.45)
    ax.set_ylim(0.3 if col == "z_to_xy_ratio" else 0.90, y_hi)
    ax.set_xticks(range(len(CONDS)))
    ax.set_xticklabels(CONDS, fontsize=9.5, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=9.5)
    ax.set_title(title, fontsize=11, fontweight="bold", loc="left", pad=16)

    p_nuc_stk = _kruskal_p(
        [nuc[nuc["condition"] == c].groupby("stack")[col].median().dropna().to_numpy() for c in CONDS]
    )
    p_cel_stk = _kruskal_p(
        [cel[cel["condition"] == c].groupby("stack")[col].median().dropna().to_numpy() for c in CONDS]
    )
    ax.text(
        0.0,
        1.02,
        f"KW p(stacks): Nuc={_fmt_p(p_nuc_stk)}, Cell={_fmt_p(p_cel_stk)}",
        transform=ax.transAxes,
        fontsize=8.3,
        color="#555555",
        va="bottom",
    )
    handles = [
        Line2D([0], [0], marker="o", color="w", label="Nuclei (left, filled)", markerfacecolor="#555555", markeredgecolor="white", markersize=7),
        Line2D([0], [0], marker="D", color="w", label="Cells (right, hollow)", markerfacecolor="white", markeredgecolor="#555555", markeredgewidth=1.4, markersize=6.5),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=8.2, loc=legend_loc)


def _draw_coupling_panel(ax, nuc: pd.DataFrame, cel: pd.DataFrame):
    _style_axis(ax)
    ax.grid(axis="x", linestyle="--", alpha=0.25, color="#888888", zorder=0)

    # Mononucleated PASS cells matched to their PASS whole nucleus
    mono = cel[cel["n_nuclei"] == 1][["stack", "label", "condition", "volume_um3"]].rename(
        columns={"label": "cell_label", "volume_um3": "v_cel"}
    )
    nuc_sub = nuc[["stack", "cell_label", "volume_um3"]].rename(columns={"volume_um3": "v_nuc"})
    j = mono.merge(nuc_sub, on=["stack", "cell_label"], how="inner")

    for cond in CONDS:
        sub = j[j["condition"] == cond]
        color = PALETTE[cond]
        ax.scatter(sub["v_nuc"], sub["v_cel"], s=18, color=color, alpha=0.35, edgecolors="none", label=f"{cond} (n={len(sub)})", zorder=2, rasterized=True)

    # Iso-ratio guides
    xs = np.array([250.0, 4200.0])
    for mult, lab_y in [(1.5, 4200 * 1.5), (3.0, 4200 * 3.0), (6.0, 3200 * 6.0)]:
        ax.plot(xs, xs * mult, ls="--", color="#666666", lw=1.0, alpha=0.7, zorder=1)
        tx = 3700 if mult < 6 else 2700
        ax.text(tx, tx * mult * 1.06, f"{mult:g}x", fontsize=8.2, color="#444444", fontweight="bold")

    # Condition median crosshairs on top with non-overlapping label offsets
    label_offsets = {
        "ER": (-18, -16),
        "VL": (-18, -16),
        "E": (-22, +14),
        "VM": (+14, -14),
        "VH": (+12, +14),
    }
    for cond in CONDS:
        sub = j[j["condition"] == cond]
        if sub.empty:
            continue
        mx, my = float(sub["v_nuc"].median()), float(sub["v_cel"].median())
        ax.scatter([mx], [my], s=115, color=PALETTE[cond], edgecolors="white", linewidths=1.6, zorder=5)
        ox, oy = label_offsets[cond]
        ax.annotate(
            cond,
            xy=(mx, my),
            xytext=(ox, oy),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color=PALETTE[cond],
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75),
            arrowprops=dict(arrowstyle="-", color=PALETTE[cond], lw=0.9, shrinkA=0, shrinkB=4),
            zorder=6,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(230, 4600)
    ax.set_ylim(450, 26000)
    ax.xaxis.set_major_locator(FixedLocator([250, 500, 1000, 2000, 4000]))
    ax.set_xticklabels(["250", "500", "1k", "2k", "4k"])
    ax.yaxis.set_major_locator(FixedLocator([500, 1000, 2000, 5000, 10000, 20000]))
    ax.set_yticklabels(["500", "1k", "2k", "5k", "10k", "20k"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Nucleus Volume (um3, log10)", fontsize=9.5)
    ax.set_ylabel("Cell Volume (um3, log10)", fontsize=9.5)
    ax.set_title("C. Cell-to-Nucleus Volume Coupling (Mononucleated)", fontsize=11, fontweight="bold", loc="left", pad=16)
    ax.text(
        0.0,
        1.02,
        f"n = {len(j)} mononucleated PASS pairs | Dashed lines show constant V_cell / V_nuc ratio",
        transform=ax.transAxes,
        fontsize=8.2,
        color="#555555",
        va="bottom",
    )
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)


def _draw_fingerprint_heatmap(ax, nuc: pd.DataFrame, cel: pd.DataFrame):
    rows_spec = [
        (nuc, "eq_diam_um", "Nuc Diam (um)", "{:.1f}"),
        (nuc, "volume_um3", "Nuc Vol (um3)", "{:.0f}"),
        (nuc, "z_to_xy_ratio", "Nuc Z/XY", "{:.2f}"),
        (nuc, "sphericity_3d", "Nuc Sphericity", "{:.2f}"),
        (nuc, "circularity_2d", "Nuc Circ 2D", "{:.2f}"),
        (nuc, "aspect_ratio_xy", "Nuc AR XY", "{:.2f}"),
        (nuc, "solidity_3d", "Nuc Solidity", "{:.2f}"),
        (cel, "eq_diam_um", "Cell Diam (um)", "{:.1f}"),
        (cel, "volume_um3", "Cell Vol (um3)", "{:.0f}"),
        (cel, "z_to_xy_ratio", "Cell Z/XY", "{:.2f}"),
        (cel, "sphericity_3d", "Cell Sphericity", "{:.2f}"),
        (cel, "circularity_2d", "Cell Circ 2D", "{:.2f}"),
        (cel, "aspect_ratio_xy", "Cell AR XY", "{:.2f}"),
        (cel, "solidity_3d", "Cell Solidity", "{:.2f}"),
    ]

    raw_mat = np.zeros((len(rows_spec), len(CONDS)), dtype=float)
    z_mat = np.zeros_like(raw_mat)
    labels = []
    fmts = []
    for r_i, (df, col, lab, fmt) in enumerate(rows_spec):
        labels.append(lab)
        fmts.append(fmt)
        stk = df.groupby(["condition", "stack"], observed=True)[col].median().reset_index()
        vals = [float(stk.loc[stk["condition"] == c, col].median()) for c in CONDS]
        raw_mat[r_i] = vals
        sd = float(np.std(vals, ddof=0))
        z_mat[r_i] = (np.asarray(vals) - np.mean(vals)) / (sd if sd > 1e-9 else 1.0)

    im = ax.imshow(z_mat, cmap="RdBu_r", vmin=-1.8, vmax=1.8, aspect="auto")
    for r_i in range(len(rows_spec)):
        for c_i in range(len(CONDS)):
            zv = z_mat[r_i, c_i]
            txt_col = "white" if abs(zv) > 1.05 else "#111111"
            ax.text(c_i, r_i, fmts[r_i].format(raw_mat[r_i, c_i]), ha="center", va="center", fontsize=8.0, color=txt_col, fontweight="normal")

    ax.axhline(6.5, color="#111111", lw=1.6)
    ax.set_xticks(range(len(CONDS)))
    ax.set_xticklabels(CONDS, fontsize=9.5, fontweight="bold")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.set_title("D. Condition Morphology Fingerprint (Z-Score of Stack Medians)", fontsize=11, fontweight="bold", loc="left", pad=16)
    ax.text(
        0.0,
        1.02,
        "Color = row-wise Z-score; tile text = median of stack medians",
        transform=ax.transAxes,
        fontsize=8.2,
        color="#555555",
        va="bottom",
    )
    cbar = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label("Z-score", fontsize=8.5)


def _render_synthesis(nuc: pd.DataFrame, cel: pd.DataFrame, out_base: Path):
    fig, axes = plt.subplots(2, 2, figsize=(16.2, 13.0))
    plt.subplots_adjust(wspace=0.25, hspace=0.30, left=0.06, right=0.97, top=0.90, bottom=0.06)
    fig.suptitle("SAT 3D D6 — 3D Anisotropy, Cell–Nucleus Size Coupling & Morphology Fingerprint", fontsize=14, fontweight="bold", y=0.965)
    fig.text(
        0.5,
        0.933,
        f"PASS nuclei (n = {len(nuc)}) & PASS nucleated cells (n = {len(cel)}) across 17 z-stacks | Full unclipped tails with q10-q90 whiskers",
        ha="center",
        fontsize=9.5,
        color="#444444",
    )

    _draw_paired_panel(axes[0, 0], nuc, cel, "z_to_xy_ratio", "A. 3D Axial Ratio (Z-Extent / XY Eq. Diam)", "Z / XY Ratio", ref_line=1.0, legend_loc="upper left")
    _draw_paired_panel(axes[0, 1], nuc, cel, "aspect_ratio_3d", "B. 3D Elongation (Major / Minor Axis)", "Major / Minor (3D)", legend_loc="upper right")
    _draw_coupling_panel(axes[1, 0], nuc, cel)
    _draw_fingerprint_heatmap(axes[1, 1], nuc, cel)

    fig.savefig(out_base.with_suffix(".png"), dpi=300)
    fig.savefig(out_base.with_suffix(".pdf"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", default="output/if3d_SAT_3D_D6/full_3d_final")
    ap.add_argument("--out", default=None)
    ap.add_argument("--from-csv", action="store_true", help="Load existing nuclei_morphology.csv and cells_morphology.csv instead of re-extracting from masks")
    a = ap.parse_args()

    run_dir = Path(a.run_dir)
    out_dir = Path(a.out) if a.out else (run_dir / "morphology")
    out_dir.mkdir(parents=True, exist_ok=True)

    nuc_csv = out_dir / "nuclei_morphology.csv"
    cel_csv = out_dir / "cells_morphology.csv"
    if a.from_csv and nuc_csv.exists() and cel_csv.exists():
        nuc = pd.read_csv(nuc_csv)
        cel = pd.read_csv(cel_csv)
        for df in (nuc, cel):
            df["condition"] = pd.Categorical(df["condition"], categories=CONDS, ordered=True)
    else:
        nuc = _extract_kind(run_dir, "nuclei")
        cel = _extract_kind(run_dir, "cells")
        nuc.to_csv(nuc_csv, index=False)
        cel.to_csv(cel_csv, index=False)

    summary = _compute_condition_summary(nuc, cel)
    summary.to_csv(out_dir / "condition_summary.csv", index=False)

    _render_suite(nuc, "SAT 3D D6 — Nuclei Morphology Reference (PASS Whole Nuclei)", out_dir / "fig1_nuclei_reference", is_cells=False)
    _render_suite(cel, "SAT 3D D6 — Whole-Cell Morphology Reference (PASS Nucleated Cells)", out_dir / "fig2_cells_reference", is_cells=True)
    _render_synthesis(nuc, cel, out_dir / "fig3_3d_anisotropy_and_coupling")

    print(f"Extracted: {len(nuc)} PASS nuclei, {len(cel)} PASS nucleated cells -> {out_dir}")
    for target, df in [("nuclei", nuc), ("cells", cel)]:
        nan_pct = 100.0 * df[["sphericity_3d", "circularity_2d", "aspect_ratio_xy", "aspect_ratio_3d", "solidity_3d"]].isna().mean()
        print(f"  {target} NaN%:", {k: round(float(v), 2) for k, v in nan_pct.items()})

    piv = summary.pivot(index=["target", "metric", "p_stack", "p_obj"], columns="condition", values="median")[CONDS]
    print("\n=== CONDITION MEDIANS & KRUSKAL-WALLIS P-VALUES ===")
    print(piv.round(3).to_string())


if __name__ == "__main__":
    main()
