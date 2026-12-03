"""Compute enriched 3D/2D morphology descriptors and render SuperPlot reference figures.

Replication: the stacks are fields. SAT 3D D6 had 2 gels per condition, but which field came from which gel is
unknown (--gels-per-condition 2, the default). Without a --gel-map the analysis stays on fields: condition p-values
are field-level and overstate precision, because fields of one gel are not independent. Figure and CSV labels say
so; analyze_morphology_advanced.py bounds the gel-level result over every possible field-to-gel assignment.

Shape metrics are measured on the nominal-dz voxel grid (dry 20x/0.75 objective, no refractive-index correction),
so absolute Z extents and Z/XY ratios are not axially calibrated. Solidity and sphericity are also reported relative
to the value a digitized sphere of the same equivalent diameter reaches on the same voxel grid (the digitization
ceiling), because the raw values are capped well below 1 and the cap depends on object size.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Mapping
from functools import lru_cache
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
NUC_PAIR_COLS = ["nuc_label", "nuc_z_to_xy_ratio", "nuc_volume_um3", "z_to_xy_rel_nucleus"]
Z_CALIBRATION_NOTE = (
    "Absolute Z extents and Z/XY ratios are not axially calibrated: dry 20x/0.75 objective imaging into hydrogel, "
    "nominal stage dz, no refractive-index (focal-shift) correction."
)


# ---------------------------------------------------------------------------
# Replication / gel bookkeeping (shared with analyze_morphology_advanced.py)
# ---------------------------------------------------------------------------

def stack_condition(stack: str) -> str:
    """Condition code of a stack name such as 'VH-2' -> 'VH'."""
    return str(stack).rsplit("-", 1)[0]


def load_gel_map(path: str | Path | None, stacks: Iterable[str]) -> dict[str, str]:
    """Map stack -> gel id. Default (no CSV): gel = condition, i.e. one unit per condition (used when the field-to-gel
    membership is unknown, as in SAT 3D D6; see inference_scope's latent_gels).

    The CSV needs columns `stack,gel`; stacks missing from it fall back to their condition. Gel ids from the CSV are
    namespaced by condition ("VH:g1"), because a gel belongs to exactly one condition: a CSV that reuses "g1" in
    every condition must not merge fields of different conditions into one unit or cluster.
    """
    stacks = list(stacks)
    gel = {s: stack_condition(s) for s in stacks}
    if path:
        gm = pd.read_csv(path, dtype=str)
        if not {"stack", "gel"} <= set(gm.columns):
            raise ValueError(f"--gel-map {path} needs columns 'stack,gel'; got {list(gm.columns)}")
        given = dict(zip(gm["stack"].str.strip(), gm["gel"].str.strip(), strict=True))
        missing = [s for s in stacks if s not in given]
        if missing:
            print(f"[gel-map] {len(missing)} stack(s) not in {path}; using gel = condition for: {missing}")
        gel.update({s: f"{stack_condition(s)}:{given[s]}" for s in stacks if s in given})
    return gel


def gels_per_condition(stack_gel: Mapping[str, str], conds: Iterable[str] = CONDS) -> dict[str, int]:
    """Number of distinct gels per condition (a gel id is counted within its stack's condition)."""
    out = {}
    for c in conds:
        out[c] = len({g for s, g in stack_gel.items() if stack_condition(s) == c})
    return out


def inference_scope(n_gels: Mapping[str, int], latent_gels: int | None = None) -> str:
    """Label for condition-contrast p-values/CIs given the number of independent gels per condition.

    n_gels counts the gels the stack->gel map distinguishes. latent_gels is the number of gels per condition the
    design actually had when the map cannot say which field came from which gel (SAT 3D D6: 2, membership unknown):
    the analysis then stays on fields, whose p-values are anti-conservative, and gel-level results are bounded over
    every possible assignment instead."""
    present = {c: int(v) for c, v in n_gels.items() if int(v) > 0}
    if present and min(present.values()) >= 2:
        return f"gel-level (n_gels {min(present.values())}-{max(present.values())} per condition)"
    if latent_gels and latent_gels >= 2 and present and all(v == 1 for v in present.values()):
        return (f"field-level ({latent_gels} gels/condition, field-to-gel membership unknown: overstates precision; "
                "see gel-level bounds)")
    if present and all(v == 1 for v in present.values()):
        detail = "n_gels=1 per condition"
    else:
        detail = "n_gels<2 in " + ", ".join(f"{c}={v}" for c, v in present.items() if v < 2)
    return f"field-level, descriptive ({detail}; gel effects confounded with condition)"


def scope_is_descriptive(scope: str) -> bool:
    return scope.startswith("field-level")


def short_scope(scope: str) -> str:
    return "field-level, descriptive" if scope_is_descriptive(scope) else "gel-level"


# ---------------------------------------------------------------------------
# Pure shape helpers (unit-testable)
# ---------------------------------------------------------------------------

def sphericity_from_mask(mask: np.ndarray, spacing: tuple[float, float, float], volume_um3: float | None = None) -> float:
    """Wadell sphericity pi^(1/3) (6V)^(2/3) / A with A from marching cubes on the zero-padded mask (anisotropic
    spacing honoured) and V the voxel volume (or `volume_um3`). Not clipped: values > 1 are digitization error."""
    m = np.asarray(mask, dtype=bool)
    if m.sum() == 0:
        return np.nan
    vol = float(volume_um3) if volume_um3 is not None else float(m.sum()) * float(np.prod(spacing))
    try:
        verts, faces, _, _ = marching_cubes(np.pad(m.astype(np.uint8), 1), level=0.5, spacing=tuple(spacing))
        area = float(mesh_surface_area(verts, faces))
    except (ValueError, RuntimeError):
        return np.nan
    return (np.pi ** (1.0 / 3.0)) * ((6.0 * vol) ** (2.0 / 3.0)) / area if area > 0 else np.nan


def circularity_crofton(mask2d: np.ndarray, dx: float) -> float:
    """2D circularity 4 pi A / P^2 with the 4-direction Crofton perimeter. Not clipped (small objects can exceed 1)."""
    m = np.asarray(mask2d, dtype=np.uint8)
    area = float(m.sum()) * dx * dx
    perim = float(perimeter_crofton(m, directions=4)) * dx
    return 4.0 * np.pi * area / (perim ** 2) if perim > 0 else np.nan


@lru_cache(maxsize=8192)
def _sphere_ceiling_cached(diam_um: float, sz: float, sy: float, sx: float, n_offsets: int) -> tuple[float, float]:
    spacing = (sz, sy, sx)
    r = diam_um / 2.0
    sols, sphs = [], []
    offsets = np.linspace(0.0, 0.5, n_offsets) if n_offsets > 1 else np.array([0.0])
    for off in offsets:
        axes = [(np.arange(-(int(np.ceil(r / s)) + 2), int(np.ceil(r / s)) + 3) - off) * s for s in spacing]
        gz, gy, gx = np.meshgrid(*axes, indexing="ij")
        mask = (gz ** 2 + gy ** 2 + gx ** 2) <= r * r
        if mask.sum() < 2:
            continue
        rp = regionprops(mask.astype(np.uint8), spacing=spacing)[0]
        try:
            sols.append(float(rp.solidity))
        except Exception:  # degenerate hull
            pass
        sphs.append(sphericity_from_mask(mask, spacing))
    sol = float(np.nanmean(sols)) if sols else np.nan
    sph = float(np.nanmean(sphs)) if sphs else np.nan
    return sol, sph


def digitized_sphere_ceiling(
    eq_diam_um: float,
    spacing: tuple[float, float, float],
    diam_step: float = 0.5,
    n_offsets: int = 3,
) -> tuple[float, float]:
    """(solidity, sphericity) of a digitized sphere with this equivalent diameter on this (dz, dy, dx) grid.

    The diameter is rounded to `diam_step` um (results cached); values are averaged over `n_offsets` sub-voxel
    centre offsets in [0, 0.5] voxel. Uses the same estimators as the per-object features (skimage regionprops
    solidity; marching-cubes sphericity), so value / ceiling is ~1 for a perfectly round object of that size."""
    if not np.isfinite(eq_diam_um) or eq_diam_um <= 0:
        return np.nan, np.nan
    d = max(diam_step, round(float(eq_diam_um) / diam_step) * diam_step)
    sz, sy, sx = (round(float(s), 5) for s in spacing)
    return _sphere_ceiling_cached(round(d, 4), sz, sy, sx, int(n_offsets))


def attach_nucleus_pairs(cel: pd.DataFrame, nuc: pd.DataFrame) -> pd.DataFrame:
    """Add the matched nucleus of each cell with exactly one whole nucleus and z_to_xy_rel_nucleus = cell Z/XY / nucleus Z/XY.

    A nucleus is matched when it is a PASS nucleus (whole and untruncated) with >= 50% of its voxels in the cell
    (`frac_in_cell` >= 0.5, the same rule as the cell's `n_nuclei` count); cells whose n_nuclei != 1 or that match
    zero or several PASS nuclei get NaN."""
    out = cel.drop(columns=[c for c in NUC_PAIR_COLS if c in cel.columns]).copy()
    need = {"stack", "label", "cell_label", "frac_in_cell", "z_to_xy_ratio", "volume_um3"}
    if not need <= set(nuc.columns) or "n_nuclei" not in out.columns:
        for c in NUC_PAIR_COLS:
            out[c] = np.nan
        return out
    n = nuc[(nuc["frac_in_cell"] >= 0.5) & (nuc["cell_label"] > 0)].copy()
    if "qc" in n.columns:
        n = n[n["qc"] == "PASS"]
    n["_k"] = n.groupby(["stack", "cell_label"])["label"].transform("size")
    single = n[n["_k"] == 1][["stack", "cell_label", "label", "z_to_xy_ratio", "volume_um3"]].rename(
        columns={"cell_label": "label", "label": "nuc_label", "z_to_xy_ratio": "nuc_z_to_xy_ratio", "volume_um3": "nuc_volume_um3"}
    )
    n_before = len(out)
    out = out.merge(single, on=["stack", "label"], how="left")
    assert len(out) == n_before, "nucleus pairing duplicated cell rows"
    ok = (out["n_nuclei"] == 1) & out["nuc_z_to_xy_ratio"].notna() & (out["nuc_z_to_xy_ratio"] > 0)
    for c in ("nuc_label", "nuc_z_to_xy_ratio", "nuc_volume_um3"):
        out.loc[~ok, c] = np.nan
    out["z_to_xy_rel_nucleus"] = np.where(ok, out["z_to_xy_ratio"] / out["nuc_z_to_xy_ratio"], np.nan)
    return out


def ensure_shape_ceilings(df: pd.DataFrame, spacing_by_stack: Mapping[str, tuple[float, float, float]]) -> pd.DataFrame:
    """Add solidity/sphericity digitization ceilings and *_rel columns if they are missing (e.g. old CSVs)."""
    df = df.copy()
    if "solidity_ceiling" not in df.columns or "sphericity_ceiling" not in df.columns:
        ceil = [
            digitized_sphere_ceiling(float(d), spacing_by_stack[s]) if s in spacing_by_stack else (np.nan, np.nan)
            for s, d in zip(df["stack"], df["eq_diam_um"], strict=True)
        ]
        df["solidity_ceiling"] = [c[0] for c in ceil]
        df["sphericity_ceiling"] = [c[1] for c in ceil]
    df["solidity_rel"] = df["solidity_3d"] / df["solidity_ceiling"]
    df["sphericity_rel"] = df["sphericity_3d"] / df["sphericity_ceiling"]
    if "circularity_2d_gt1" not in df.columns and "circularity_2d" in df.columns:
        df["circularity_2d_gt1"] = df["circularity_2d"] > 1.0
    return df


def read_spacing_by_stack(run_dir: Path) -> dict[str, tuple[float, float, float]]:
    out = {}
    for mf in sorted((run_dir / "run_metadata").glob("*.json")):
        meta = json.loads(mf.read_text())
        dx = float(meta["dx_um"])
        out[meta["stack"]] = (float(meta["dz_um"]), float(meta.get("dy_um", dx)), dx)
    return out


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
    """Enrich filtered PASS features with 3D sphericity, solidity, 3D/2D aspect ratios, circularity, roundness,
    bounding-box extents and digitization ceilings."""
    meta_files = sorted((run_dir / "run_metadata").glob("*.json"))
    all_rows = []
    struct8 = np.ones((3, 3), dtype=int)

    for mf in meta_files:
        meta = json.loads(mf.read_text())
        stack = meta["stack"]
        dz = float(meta["dz_um"])
        dx = float(meta["dx_um"])
        dy = float(meta.get("dy_um", dx))
        spacing = (dz, dy, dx)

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
            z0, y0, x0, z1, y1, x1 = rp.bbox

            # 3D solidity (convex hull is affine-invariant, so the anisotropic grid does not bias it; the
            # digitization ceiling below captures the voxelization cap)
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

            # 3D sphericity via marching cubes on the zero-padded crop (anisotropic spacing), unclipped
            sph = sphericity_from_mask(m, spacing, vol)

            # 2D max-slice morphology (in-plane; still subject to segmentation, not to axial scaling)
            z_best = int(np.argmax(m.reshape(m.shape[0], -1).sum(1)))
            sl2 = m[z_best]
            sub2, ncc = cc_label(sl2, structure=struct8)
            if ncc > 1:
                counts = np.bincount(sub2.ravel())
                counts[0] = 0
                cc2 = (sub2 == int(np.argmax(counts))).astype(np.uint8)
            else:
                cc2 = sl2.astype(np.uint8)

            area2 = float(cc2.sum()) * dx * dy
            circ2 = circularity_crofton(cc2, dx)
            rp2 = regionprops(cc2, spacing=(dy, dx))[0]
            try:
                maj2 = float(rp2.axis_major_length)
                min2 = float(rp2.axis_minor_length)
                rnd2 = min(1.0, 4.0 * area2 / (np.pi * (maj2 ** 2))) if maj2 > 1e-6 else np.nan
                ar_xy = maj2 / min2 if min2 > 1e-6 else np.nan
            except Exception:
                rnd2, ar_xy = np.nan, np.nan

            sol_ceil, sph_ceil = digitized_sphere_ceiling(float(r["eq_diam_um"]), spacing)
            extra[lid] = dict(
                condition=stack_condition(stack),
                solidity_3d=float(sol) if np.isfinite(sol) else np.nan,
                aspect_ratio_3d=float(ar3) if np.isfinite(ar3) else np.nan,
                sphericity_3d=float(sph) if np.isfinite(sph) else np.nan,
                circularity_2d=float(circ2) if np.isfinite(circ2) else np.nan,
                circularity_2d_gt1=bool(np.isfinite(circ2) and circ2 > 1.0),
                roundness_2d=float(rnd2) if np.isfinite(rnd2) else np.nan,
                aspect_ratio_xy=float(ar_xy) if np.isfinite(ar_xy) else np.nan,
                bbox_z_extent_um=(z1 - z0) * dz,
                bbox_y_extent_um=(y1 - y0) * dy,
                bbox_x_extent_um=(x1 - x0) * dx,
                solidity_ceiling=sol_ceil,
                sphericity_ceiling=sph_ceil,
            )

        edf = pd.DataFrame.from_dict(extra, orient="index")
        edf.index.name = "label"
        df = df.merge(edf.reset_index(), on="label", how="left")
        all_rows.append(df)

    out = pd.concat(all_rows, ignore_index=True)
    out["condition"] = pd.Categorical(out["condition"], categories=CONDS, ordered=True)
    out["solidity_rel"] = out["solidity_3d"] / out["solidity_ceiling"]
    out["sphericity_rel"] = out["sphericity_3d"] / out["sphericity_ceiling"]
    return out.sort_values(["condition", "stack", "label"]).reset_index(drop=True)


SUMMARY_METRICS = [
    ("eq_diam_um", "Eq. 3D Diam (um)"),
    ("volume_um3", "3D Volume (um3)"),
    ("sphericity_3d", "3D Sphericity"),
    ("sphericity_rel", "3D Sphericity / digitized-sphere ceiling"),
    ("circularity_2d", "2D Circularity"),
    ("roundness_2d", "2D Roundness"),
    ("aspect_ratio_xy", "2D XY Aspect Ratio"),
    ("aspect_ratio_3d", "3D Aspect Ratio (Maj/Min)"),
    ("z_to_xy_ratio", "3D Axial Ratio (Z/XY), not axially calibrated"),
    ("z_to_xy_rel_nucleus", "Cell Z/XY / own-nucleus Z/XY"),
    ("solidity_3d", "3D Solidity"),
    ("solidity_rel", "3D Solidity / digitized-sphere ceiling"),
]


def _compute_condition_summary(nuc: pd.DataFrame, cel: pd.DataFrame, scope: str) -> pd.DataFrame:
    """Per-condition medians/IQR (objects) and stack-median statistics; p_stack is Kruskal-Wallis on stack medians
    (field-level unless >= 2 gels per condition). p_obj is cell-level KW, pseudo-replicated: not inference."""
    rows = []
    for target, df in [("nuclei", nuc), ("cells", cel)]:
        for col, label in SUMMARY_METRICS:
            if col not in df.columns or df[col].notna().sum() == 0:
                continue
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
                        p_stack_test="Kruskal-Wallis on stack medians",
                        inference_scope=scope,
                        p_obj=p_obj,
                        p_obj_scope="cell-level, pseudo-replicated; not inference",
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
    scope: str,
    log_scale: bool = False,
    yticks: list[float] | None = None,
    ytick_labels: list[str] | None = None,
    ref_line: tuple[float, str] | None = None,
    rng_seed: int = 42,
):
    """Draw Lord et al. (2020) SuperPlot: left half-violin KDE + right jittered objects + q10-q90/IQR + per-stack medians."""
    rng = np.random.default_rng(rng_seed)
    _style_axis(ax)

    stack_med_df = df.groupby(["condition", "stack"], observed=True)[col].median().reset_index()
    stk_groups = [stack_med_df.loc[stack_med_df["condition"] == c, col].dropna().to_numpy() for c in CONDS]
    p_stk = _kruskal_p(stk_groups)

    y_vals_for_lim = []
    cond_meds = []
    for i, cond in enumerate(CONDS):
        color = PALETTE[cond]
        sub = df[df["condition"] == cond].dropna(subset=[col])
        vals = sub[col].to_numpy()
        if vals.size == 0:
            cond_meds.append(np.nan)
            continue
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
        offsets = np.linspace(-0.045, 0.045, len(stacks_c)) if len(stacks_c) > 1 else np.zeros(1)
        for s_idx, (st_name, off) in enumerate(zip(stacks_c, offsets, strict=True)):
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
            hi = max(1.04, ymax_raw + 0.02 * span) if ymax_raw > 1.0 else min(1.04, ymax_raw + 0.10 * span)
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
        for c, m in zip(CONDS, cond_meds, strict=True)
    ]
    ax.set_xticklabels(x_labels, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9.5, color="#222222")

    ax.set_title(title, fontsize=11, fontweight="bold", loc="left", pad=16, color="#111111")
    ax.text(
        0.0,
        1.02,
        f"KW on stack medians p={_fmt_p(p_stk)} ({short_scope(scope)})",
        transform=ax.transAxes,
        fontsize=8.2,
        color="#555555",
        va="bottom",
        ha="left",
    )


def _render_suite(df: pd.DataFrame, suptitle: str, out_base: Path, *, is_cells: bool, scope: str):
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 12.8))
    plt.subplots_adjust(wspace=0.26, hspace=0.34, left=0.06, right=0.98, top=0.88, bottom=0.06)

    n_obj = len(df)
    n_stk = df["stack"].nunique()
    fig.suptitle(suptitle, fontsize=14, fontweight="bold", y=0.965, color="#111111")
    fig.text(
        0.5,
        0.948,
        f"n = {n_obj} objects across {n_stk} z-stacks | half-violin + objects + q10-q90 whiskers + IQR/median + white-outlined stack medians\n"
        f"Condition p-values: {scope}",
        ha="center",
        va="top",
        fontsize=9.0,
        color="#444444",
    )

    vol_ticks = [500, 1000, 2000, 5000, 10000, 20000] if is_cells else [250, 500, 1000, 2000, 4000]
    vol_labels = ["500", "1k", "2k", "5k", "10k", "20k"] if is_cells else ["250", "500", "1k", "2k", "4k"]

    sph_cap = df["sphericity_ceiling"].dropna() if "sphericity_ceiling" in df.columns else pd.Series(dtype=float)
    sph_title = (f"C. 3D Sphericity (raw; sphere cap {sph_cap.min():.2f}-{sph_cap.max():.2f})"
                 if len(sph_cap) else "C. 3D Sphericity (raw; capped below 1 by digitization)")
    specs = [
        ("eq_diam_um", "A. Equivalent 3D Diameter", "Diameter (um)", dict(log_scale=False)),
        ("volume_um3", "B. 3D Volume", "Volume (um3, log10; nominal dz)", dict(log_scale=True, yticks=vol_ticks, ytick_labels=vol_labels)),
        ("sphericity_3d", sph_title, "Sphericity (Psi)", dict(log_scale=False)),
        (
            "circularity_2d",
            "D. 2D Circularity (Max Z-Slice, unclipped)",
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
            "F. 3D Solidity (raw; size-dependent digitization cap)",
            "Volume / Convex Hull Vol",
            dict(log_scale=False, ref_line=(0.70, "thresh=0.70") if is_cells else None),
        ),
    ]
    for ax, (col, title, ylab, kw) in zip(axes.ravel(), specs, strict=True):
        _draw_superplot(ax, df, col, title, ylab, scope=scope, **kw)

    fig.savefig(out_base.with_suffix(".png"), dpi=300)
    fig.savefig(out_base.with_suffix(".pdf"))
    plt.close(fig)


def _draw_paired_panel(
    ax,
    nuc: pd.DataFrame,
    cel: pd.DataFrame,
    col: str,
    title: str,
    ylabel: str,
    *,
    scope: str,
    ref_line: float | None = None,
    legend_loc: str = "upper left",
):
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
            if vals.size == 0:
                continue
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
            offsets = np.linspace(-0.03, 0.03, len(stacks_c)) if len(stacks_c) > 1 else np.zeros(1)
            for st_name, off in zip(stacks_c, offsets, strict=True):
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
        f"KW on stack medians: Nuc p={_fmt_p(p_nuc_stk)}, Cell p={_fmt_p(p_cel_stk)} ({short_scope(scope)})",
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
    for mult in (1.5, 3.0, 6.0):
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
    ax.set_xlabel("Nucleus Volume (um3, log10; nominal dz)", fontsize=9.5)
    ax.set_ylabel("Cell Volume (um3, log10; nominal dz)", fontsize=9.5)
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
        (cel, "z_to_xy_rel_nucleus", "Cell Z/XY / Nuc Z/XY", "{:.2f}"),
        (cel, "sphericity_3d", "Cell Sphericity", "{:.2f}"),
        (cel, "circularity_2d", "Cell Circ 2D", "{:.2f}"),
        (cel, "aspect_ratio_xy", "Cell AR XY", "{:.2f}"),
        (cel, "solidity_3d", "Cell Solidity", "{:.2f}"),
    ]
    rows_spec = [r for r in rows_spec if r[1] in r[0].columns and r[0][r[1]].notna().any()]
    n_nuc_rows = sum(1 for r in rows_spec if r[0] is nuc)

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
        sd = float(np.nanstd(vals, ddof=0))
        z_mat[r_i] = (np.asarray(vals) - np.nanmean(vals)) / (sd if sd > 1e-9 else 1.0)

    im = ax.imshow(z_mat, cmap="RdBu_r", vmin=-1.8, vmax=1.8, aspect="auto")
    for r_i in range(len(rows_spec)):
        for c_i in range(len(CONDS)):
            zv = z_mat[r_i, c_i]
            txt_col = "white" if abs(zv) > 1.05 else "#111111"
            ax.text(c_i, r_i, fmts[r_i].format(raw_mat[r_i, c_i]), ha="center", va="center", fontsize=8.0, color=txt_col, fontweight="normal")

    ax.axhline(n_nuc_rows - 0.5, color="#111111", lw=1.6)
    ax.set_xticks(range(len(CONDS)))
    ax.set_xticklabels(CONDS, fontsize=9.5, fontweight="bold")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.set_title("D. Condition Morphology Fingerprint (Z-Score of Stack Medians)", fontsize=11, fontweight="bold", loc="left", pad=16)
    ax.text(
        0.0,
        1.02,
        "Color = row-wise Z-score; tile text = median of stack medians (descriptive)",
        transform=ax.transAxes,
        fontsize=8.2,
        color="#555555",
        va="bottom",
    )
    cbar = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label("Z-score", fontsize=8.5)


def _render_synthesis(nuc: pd.DataFrame, cel: pd.DataFrame, out_base: Path, *, scope: str):
    fig, axes = plt.subplots(2, 2, figsize=(16.2, 13.0))
    plt.subplots_adjust(wspace=0.25, hspace=0.30, left=0.06, right=0.97, top=0.87, bottom=0.06)
    fig.suptitle("SAT 3D D6 — 3D Anisotropy, Cell–Nucleus Size Coupling & Morphology Fingerprint", fontsize=14, fontweight="bold", y=0.975)
    n_stk = len(set(nuc["stack"]).union(set(cel["stack"])))
    fig.text(
        0.5,
        0.955,
        f"PASS nuclei (n = {len(nuc)}) & PASS nucleated cells (n = {len(cel)}) across {n_stk} z-stacks | q10-q90 whiskers\n"
        f"{Z_CALIBRATION_NOTE}\nCondition p-values: {scope}",
        ha="center",
        va="top",
        fontsize=8.8,
        color="#444444",
    )

    _draw_paired_panel(axes[0, 0], nuc, cel, "z_to_xy_ratio", "A. 3D Axial Ratio (Z-Extent / XY Eq. Diam; nuclei share the shift)", "Z / XY Ratio (nominal dz)", scope=scope, ref_line=1.0, legend_loc="upper left")
    _draw_paired_panel(axes[0, 1], nuc, cel, "aspect_ratio_3d", "B. 3D Elongation (Major / Minor Axis)", "Major / Minor (3D)", scope=scope, legend_loc="upper right")
    _draw_coupling_panel(axes[1, 0], nuc, cel)
    _draw_fingerprint_heatmap(axes[1, 1], nuc, cel)

    fig.savefig(out_base.with_suffix(".png"), dpi=300)
    fig.savefig(out_base.with_suffix(".pdf"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", default="output/if3d_SAT_3D_D6/full_3d_final_v2")
    ap.add_argument("--out", default=None)
    ap.add_argument("--gel-map", default=None, help="CSV with columns stack,gel (default: gel = condition)")
    ap.add_argument("--gels-per-condition", type=int, default=2,
                    help="gels per condition in the design when --gel-map is not known (SAT 3D D6: 2, field membership "
                         "unknown); only changes labels here")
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
        spacing = read_spacing_by_stack(run_dir)
        nuc, cel = ensure_shape_ceilings(nuc, spacing), ensure_shape_ceilings(cel, spacing)
        for df in (nuc, cel):
            df["condition"] = pd.Categorical(df["condition"], categories=CONDS, ordered=True)
    else:
        nuc = _extract_kind(run_dir, "nuclei")
        cel = _extract_kind(run_dir, "cells")
    cel = attach_nucleus_pairs(cel, nuc)
    nuc.to_csv(nuc_csv, index=False)
    cel.to_csv(cel_csv, index=False)

    stacks = sorted(set(nuc["stack"]).union(set(cel["stack"])))
    gel_map = load_gel_map(a.gel_map, stacks)
    n_gels = gels_per_condition(gel_map)
    scope = inference_scope(n_gels, None if a.gel_map else a.gels_per_condition)

    summary = _compute_condition_summary(nuc, cel, scope)
    summary.to_csv(out_dir / "condition_summary.csv", index=False)

    _render_suite(nuc, "SAT 3D D6 — Nuclei Morphology Reference (PASS Whole Nuclei)", out_dir / "fig1_nuclei_reference", is_cells=False, scope=scope)
    _render_suite(cel, "SAT 3D D6 — Whole-Cell Morphology Reference (PASS Nucleated Cells)", out_dir / "fig2_cells_reference", is_cells=True, scope=scope)
    _render_synthesis(nuc, cel, out_dir / "fig3_3d_anisotropy_and_coupling", scope=scope)

    print(f"Extracted: {len(nuc)} PASS nuclei, {len(cel)} PASS nucleated cells -> {out_dir}")
    gel_desc = n_gels if a.gel_map else f"{a.gels_per_condition} (field-to-gel membership unknown)"
    print(f"Gels per condition: {gel_desc} -> condition p-values are {scope}")
    for target, df in [("nuclei", nuc), ("cells", cel)]:
        nan_pct = 100.0 * df[["sphericity_3d", "circularity_2d", "aspect_ratio_xy", "aspect_ratio_3d", "solidity_3d"]].isna().mean()
        print(f"  {target} NaN%:", {k: round(float(v), 2) for k, v in nan_pct.items()})
        n_gt1 = int((df["circularity_2d"] > 1.0).sum())
        print(f"  {target}: circularity_2d > 1 (Crofton digitization error, unclipped) in {n_gt1} objects; "
              f"sphericity_3d > 1 in {int((df['sphericity_3d'] > 1.0).sum())}")
    n_pair = int(cel["z_to_xy_rel_nucleus"].notna().sum())
    print(f"  cells with exactly one matched PASS nucleus (z_to_xy_rel_nucleus): {n_pair}")

    piv = summary.pivot(index=["target", "metric", "p_stack"], columns="condition", values="median")[CONDS]
    print(f"\n=== CONDITION MEDIANS & KRUSKAL-WALLIS ON STACK MEDIANS ({short_scope(scope)}) ===")
    print(piv.round(3).to_string())


if __name__ == "__main__":
    main()
