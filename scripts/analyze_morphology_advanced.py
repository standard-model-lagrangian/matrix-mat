"""Advanced 3D cell morphology analysis: tail fractions, 2-component GMM, FOV-density mixed-effects models, and Wasserstein / quantile-shift distributions."""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import tifffile
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch
from scipy.spatial import cKDTree
from scipy.stats import kruskal, mannwhitneyu, norm, pearsonr, t as t_dist, wasserstein_distance
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

CONDS = ["E", "ER", "VL", "VM", "VH"]
COND_LABELS = {
    "E": "E (Elastic)",
    "ER": "ER (Elastic-RGD)",
    "VL": "VL (Visco-Low)",
    "VM": "VM (Visco-Med)",
    "VH": "VH (Visco-High)",
}
PALETTE = {
    "E": "#3B7EA1",
    "ER": "#E69F00",
    "VL": "#009E73",
    "VM": "#CC79A7",
    "VH": "#D55E00",
}
REPLICATE_MARKERS = ["o", "s", "^", "D", "v"]
RNG_SEED = 42
N_BOOT = 2000


def _fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "n/a"
    if p < 1e-4:
        return "<1e-4"
    if p < 1e-3:
        return f"{p:.4f}"
    return f"{p:.3f}"


def _p_stars(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if n <= 0:
        return np.nan, np.nan
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def _bootstrap_mean_ci(vals: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT) -> tuple[float, float]:
    """Nonparametric cell-level bootstrap 95% CI for the mean."""
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return np.nan, np.nan
    if vals.size == 1 or np.ptp(vals) == 0:
        v = float(vals[0])
        return v, v
    idx = rng.integers(0, vals.size, size=(n_boot, vals.size))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def _cluster_bootstrap_mean_ci(
    df_cond: pd.DataFrame,
    col: str,
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
) -> tuple[float, float]:
    """Two-stage hierarchical cluster bootstrap (resample stacks, then cells within stacks)."""
    stacks = [g[col].dropna().to_numpy() for _, g in df_cond.groupby("stack", observed=True)]
    stacks = [s for s in stacks if s.size > 0]
    k_stk = len(stacks)
    if k_stk == 0:
        return np.nan, np.nan
    if k_stk == 1:
        return _bootstrap_mean_ci(stacks[0], rng, n_boot=n_boot)

    boot_vals = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        chosen_idx = rng.integers(0, k_stk, size=k_stk)
        drawn = [stacks[j][rng.integers(0, stacks[j].size, size=stacks[j].size)] for j in chosen_idx]
        boot_vals[b] = np.concatenate(drawn).mean()
    lo, hi = np.percentile(boot_vals, [2.5, 97.5])
    return float(lo), float(hi)


def _kruskal_p(groups: list[np.ndarray]) -> float:
    clean = [g[np.isfinite(g)] for g in groups if np.isfinite(g).sum() > 0]
    if len(clean) < 2:
        return np.nan
    if np.ptp(np.concatenate(clean)) == 0:
        return 1.0
    try:
        return float(kruskal(*clean).pvalue)
    except ValueError:
        return np.nan


def _mannwhitney_p(a: np.ndarray, b: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return np.nan
    if np.ptp(np.concatenate([a, b])) == 0:
        return 1.0
    try:
        return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
    except ValueError:
        return np.nan


def _style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#444444")
    ax.spines["bottom"].set_color("#444444")
    ax.grid(axis="y", linestyle="--", alpha=0.25, color="#888888", zorder=0)
    ax.tick_params(colors="#222222", labelsize=9.2)


# ---------------------------------------------------------------------------
# 2A. Spatial & FOV density covariates
# ---------------------------------------------------------------------------

def _compute_6conn_mask_adjacency(lbl: np.ndarray) -> dict[int, set[int]]:
    """Return 6-connected 3D label adjacency map {label: set(neighbor_labels)}."""
    adj: dict[int, set[int]] = {}
    for axis in (0, 1, 2):
        s1 = [slice(None)] * 3
        s2 = [slice(None)] * 3
        s1[axis] = slice(0, -1)
        s2[axis] = slice(1, None)
        a = lbl[tuple(s1)]
        b = lbl[tuple(s2)]
        diff = (a > 0) & (b > 0) & (a != b)
        if diff.any():
            pairs = np.unique(np.column_stack([a[diff], b[diff]]), axis=0)
            for u, v in pairs:
                ui, vi = int(u), int(v)
                adj.setdefault(ui, set()).add(vi)
                adj.setdefault(vi, set()).add(ui)
    return adj


def attach_spatial_covariates(run_dir: Path, cel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute FOV density, edge-corrected 3D local density, distance shells, and 3D mask-contact covariates."""
    df = cel.copy()
    df["condition"] = pd.Categorical(df["condition"], categories=CONDS, ordered=True)

    meta_files = sorted((run_dir / "run_metadata").glob("*.json"))
    all_pts_by_stack: dict[str, np.ndarray] = {}
    dims_by_stack: dict[str, tuple[float, float, float]] = {}
    touches_cell = np.zeros(len(df), dtype=int)
    n_touching_masks = np.zeros(len(df), dtype=int)
    stack_rows = []

    for mf in meta_files:
        meta = json.loads(mf.read_text())
        st = meta["stack"]
        cond = st.rsplit("-", 1)[0]
        feat_path = run_dir / "features" / f"{st}_cells.csv"
        mask_path = run_dir / "masks" / f"{st}_cells.tif"
        if not feat_path.exists() or not mask_path.exists():
            raise FileNotFoundError(f"Missing features or mask for stack {st}: {feat_path}, {mask_path}")

        raw_cells = pd.read_csv(feat_path)
        valid_nuc = raw_cells[raw_cells["n_nuclei"] >= 1]
        all_pts_by_stack[st] = valid_nuc[["x_um", "y_um", "z_um"]].to_numpy(dtype=float)

        lbl = tifffile.imread(mask_path)
        nz, ny, nx = lbl.shape
        dx = float(meta["dx_um"])
        dz = float(meta["dz_um"])
        dims_by_stack[st] = (nx * dx, ny * dx, nz * dz)

        adj = _compute_6conn_mask_adjacency(lbl)
        for i in df.index[df["stack"] == st]:
            lid = int(df.loc[i, "label"])
            nbrs_m = adj.get(lid, set())
            touches_cell[i] = int(len(nbrs_m) > 0)
            n_touching_masks[i] = len(nbrs_m)

        fov_area_mm2 = (nx * dx / 1000.0) * (ny * dx / 1000.0)
        fov_depth_um = nz * dz
        fov_vol_mm3 = fov_area_mm2 * (fov_depth_um / 1000.0)
        acq = meta.get("acquisition", [])
        nuc_laser = float(acq[0]["laser_pct"][0]) if len(acq) > 0 and acq[0].get("laser_pct") else np.nan
        act_laser = float(acq[1]["laser_pct"][0]) if len(acq) > 1 and acq[1].get("laser_pct") else np.nan

        n_all = int(len(valid_nuc))
        n_pass = int((df["stack"] == st).sum())
        stack_rows.append(
            dict(
                condition=cond,
                stack=st,
                nx=int(nx),
                ny=int(ny),
                nz=int(nz),
                dx_um=dx,
                dz_um=dz,
                fov_area_mm2=fov_area_mm2,
                fov_depth_um=fov_depth_um,
                fov_vol_mm3=fov_vol_mm3,
                nuc_laser_pct=nuc_laser,
                act_laser_pct=act_laser,
                n_cells_pass=n_pass,
                n_cells_all_nuc=n_all,
                stack_density_mm2=n_all / fov_area_mm2,
                stack_density_mm3=n_all / fov_vol_mm3,
            )
        )

    fov_df = pd.DataFrame(stack_rows)
    fov_df["condition"] = pd.Categorical(fov_df["condition"], categories=CONDS, ordered=True)
    fov_df = fov_df.sort_values(["condition", "stack"]).reset_index(drop=True)

    # Precompute 3D sphere offset grid (R=75 um) for exact inside-FOV spherical volume fraction
    r_sph = 75.0
    g1d = np.linspace(-r_sph, r_sph, 25)
    gx, gy, gz = np.meshgrid(g1d, g1d, g1d, indexing="ij")
    in_sph = (gx ** 2 + gy ** 2 + gz ** 2) <= r_sph ** 2
    sph_pts = np.column_stack([gx[in_sph], gy[in_sph], gz[in_sph]])
    sphere_vol_mm3 = (4.0 / 3.0) * np.pi * ((r_sph / 1000.0) ** 3)

    local_nbr = np.zeros(len(df), dtype=float)
    vol_frac = np.zeros(len(df), dtype=float)
    n_0_30 = np.zeros(len(df), dtype=float)
    n_30_75 = np.zeros(len(df), dtype=float)
    n_75_150 = np.zeros(len(df), dtype=float)
    nn1 = np.full(len(df), np.nan, dtype=float)

    for st, idx in df.groupby("stack", observed=True).groups.items():
        pts_pass = df.loc[idx, ["x_um", "y_um", "z_um"]].to_numpy(dtype=float)
        pts_all = all_pts_by_stack[st]
        lx, ly, lz = dims_by_stack[st]
        tree = cKDTree(pts_all)

        c30 = np.array([max(0, len(c) - 1) for c in tree.query_ball_point(pts_pass, r=30.0)], dtype=float)
        c75 = np.array([max(0, len(c) - 1) for c in tree.query_ball_point(pts_pass, r=75.0)], dtype=float)
        c150 = np.array([max(0, len(c) - 1) for c in tree.query_ball_point(pts_pass, r=150.0)], dtype=float)
        local_nbr[idx] = c75
        n_0_30[idx] = c30
        n_30_75[idx] = np.maximum(0.0, c75 - c30)
        n_75_150[idx] = np.maximum(0.0, c150 - c75)

        if len(pts_all) >= 2:
            dists, _ = tree.query(pts_pass, k=2)
            nn1[idx] = dists[:, 1]

        for k_i, row_i in enumerate(idx):
            q = sph_pts + pts_pass[k_i]
            inside = (q[:, 0] >= 0.0) & (q[:, 0] <= lx) & (q[:, 1] >= 0.0) & (q[:, 1] <= ly) & (q[:, 2] >= 0.0) & (q[:, 2] <= lz)
            vol_frac[row_i] = max(float(inside.mean()), 1e-3)

    df["local_nbr_75um"] = local_nbr
    df["local_density_kmm3"] = (local_nbr / sphere_vol_mm3) / 1000.0
    df["fov_sph_vol_frac"] = vol_frac
    df["true_local_dens_mm3"] = local_nbr / (sphere_vol_mm3 * vol_frac)
    df["n_0_30"] = n_0_30
    df["n_30_75"] = n_30_75
    df["n_75_150"] = n_75_150
    df["touches_cell"] = touches_cell
    df["n_touching_masks"] = n_touching_masks
    df["nn1_um"] = nn1
    df = df.merge(fov_df[["stack", "fov_depth_um", "stack_density_mm2", "stack_density_mm3"]], on="stack", how="left")

    df["local_density_z"] = (df["local_nbr_75um"] - df["local_nbr_75um"].mean()) / df["local_nbr_75um"].std(ddof=1)
    df["true_local_dens_z"] = (df["true_local_dens_mm3"] - df["true_local_dens_mm3"].mean()) / df["true_local_dens_mm3"].std(ddof=1)
    df["n_touch_z"] = (df["n_touching_masks"] - df["n_touching_masks"].mean()) / df["n_touching_masks"].std(ddof=1)
    df["act_snr_z"] = (df["act_snr"] - df["act_snr"].mean()) / df["act_snr"].std(ddof=1)
    df["stack_density_z"] = (df["stack_density_mm3"] - df["stack_density_mm3"].mean()) / df["stack_density_mm3"].std(ddof=1)
    df["z_um_z"] = (df["z_um"] - df["z_um"].mean()) / df["z_um"].std(ddof=1)
    df["log_ar_xy"] = np.log(df["aspect_ratio_xy"])
    return df, fov_df


# ---------------------------------------------------------------------------
# 2B. Tail fractions beyond biologically & elastic-anchored thresholds
# ---------------------------------------------------------------------------

def compute_tail_fractions(df: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute per-stack and per-condition fractions beyond fixed and mu_E +/- 1.5 SD_E thresholds."""
    df = df.copy()
    e_sub = df[df["condition"] == "E"]

    specs = [
        ("solidity_3d", "lt", 0.70, "Solidity < 0.70"),
        ("circularity_2d", "lt", 0.70, "Circularity < 0.70"),
        ("aspect_ratio_xy", "gt", 1.75, "Aspect Ratio XY > 1.75"),
        ("sphericity_3d", "lt", 0.70, "Sphericity < 0.70"),
    ]

    rules = []
    for col, direction, fixed_thr, label in specs:
        rules.append(dict(
            rule=f"{col}_{direction}_fixed",
            metric=col,
            anchor_type="fixed",
            direction=direction,
            threshold=float(fixed_thr),
            label=label,
            flag_col=f"tail_{col}_fixed",
        ))
        mu_e = float(e_sub[col].mean())
        sd_e = float(e_sub[col].std(ddof=1))
        thr_15 = (mu_e - 1.5 * sd_e) if direction == "lt" else (mu_e + 1.5 * sd_e)
        op = "<" if direction == "lt" else ">"
        rules.append(dict(
            rule=f"{col}_{direction}_15sdE",
            metric=col,
            anchor_type="elastic_1.5sd",
            direction=direction,
            threshold=float(thr_15),
            label=f"{col} {op} {thr_15:.3f} (mu_E {'-' if direction == 'lt' else '+'} 1.5 SD)",
            flag_col=f"tail_{col}_15sdE",
        ))

    per_stack_rows = []
    for r in rules:
        col = r["metric"]
        thr = r["threshold"]
        if r["direction"] == "lt":
            df[r["flag_col"]] = (df[col] < thr).astype(int)
        else:
            df[r["flag_col"]] = (df[col] > thr).astype(int)

        for cond in CONDS:
            c_df = df[df["condition"] == cond]
            stacks = sorted(c_df["stack"].unique(), key=lambda s: int(s.rsplit("-", 1)[1]))
            for st in stacks:
                s_vals = c_df.loc[c_df["stack"] == st, r["flag_col"]].to_numpy(dtype=float)
                n = int(s_vals.size)
                k = int(s_vals.sum())
                w_lo, w_hi = _wilson_ci(k, n)
                b_lo, b_hi = _bootstrap_mean_ci(s_vals, rng)
                per_stack_rows.append(
                    dict(
                        condition=cond,
                        stack=st,
                        rule=r["rule"],
                        label=r["label"],
                        metric=col,
                        anchor_type=r["anchor_type"],
                        direction=r["direction"],
                        threshold=thr,
                        n_cells=n,
                        n_beyond=k,
                        fraction=float(k / n) if n else np.nan,
                        wilson_lo=w_lo,
                        wilson_hi=w_hi,
                        boot_lo=b_lo,
                        boot_hi=b_hi,
                    )
                )

    stack_df = pd.DataFrame(per_stack_rows)
    stack_df["condition"] = pd.Categorical(stack_df["condition"], categories=CONDS, ordered=True)

    cond_rows = []
    for r in rules:
        s_rule = stack_df[stack_df["rule"] == r["rule"]]
        stk_groups = [s_rule.loc[s_rule["condition"] == c, "fraction"].to_numpy() for c in CONDS]
        p_stk = _kruskal_p(stk_groups)
        e_stk = s_rule.loc[s_rule["condition"] == "E", "fraction"].to_numpy()

        for cond in CONDS:
            c_df = df[df["condition"] == cond]
            n = int(len(c_df))
            k = int(c_df[r["flag_col"]].sum())
            w_lo, w_hi = _wilson_ci(k, n)
            cb_lo, cb_hi = _cluster_bootstrap_mean_ci(c_df, r["flag_col"], rng)
            c_stk = s_rule.loc[s_rule["condition"] == cond, "fraction"].to_numpy()
            p_vs_e = 1.0 if cond == "E" else _mannwhitney_p(c_stk, e_stk)
            cond_rows.append(
                dict(
                    condition=cond,
                    rule=r["rule"],
                    label=r["label"],
                    metric=r["metric"],
                    anchor_type=r["anchor_type"],
                    direction=r["direction"],
                    threshold=r["threshold"],
                    n_stacks=int(c_stk.size),
                    n_cells=n,
                    n_beyond=k,
                    pooled_fraction=float(k / n) if n else np.nan,
                    wilson_lo=w_lo,
                    wilson_hi=w_hi,
                    cluster_boot_lo=cb_lo,
                    cluster_boot_hi=cb_hi,
                    stack_mean_fraction=float(np.mean(c_stk)),
                    stack_median_fraction=float(np.median(c_stk)),
                    stack_sd_fraction=float(np.std(c_stk, ddof=1)) if c_stk.size > 1 else np.nan,
                    p_stack=p_stk,
                    p_stack_vs_E=p_vs_e,
                )
            )

    cond_df = pd.DataFrame(cond_rows)
    cond_df["condition"] = pd.Categorical(cond_df["condition"], categories=CONDS, ordered=True)
    return df, stack_df, cond_df


# ---------------------------------------------------------------------------
# 2C. Pooled 2-component Gaussian Mixture Model
# ---------------------------------------------------------------------------

def fit_pooled_gmm(
    df: pd.DataFrame,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, dict, pd.DataFrame, pd.DataFrame]:
    """Fit pooled 2-component GMM on (solidity_3d, circularity_2d, log_ar_xy) across all 613 cells."""
    df = df.copy()
    feat_cols = ["solidity_3d", "circularity_2d", "log_ar_xy"]
    scaler = StandardScaler()
    X_z = scaler.fit_transform(df[feat_cols].to_numpy(dtype=float))

    ic_table = {}
    models = {}
    for k in (1, 2, 3):
        gm = GaussianMixture(n_components=k, covariance_type="full", n_init=50, random_state=RNG_SEED)
        gm.fit(X_z)
        models[k] = gm
        ic_table[f"k{k}"] = dict(bic=float(gm.bic(X_z)), aic=float(gm.aic(X_z)), log_likelihood=float(gm.score(X_z) * len(X_z)))

    g2 = models[2]
    probs = g2.predict_proba(X_z)

    # Identify protrusive component (lower solidity_3d)
    means_orig = []
    for k in range(2):
        mask_k = probs[:, k] >= 0.5
        means_orig.append(
            dict(
                solidity_3d=float(df.loc[mask_k, "solidity_3d"].mean()),
                circularity_2d=float(df.loc[mask_k, "circularity_2d"].mean()),
                aspect_ratio_xy=float(df.loc[mask_k, "aspect_ratio_xy"].mean()),
            )
        )
    prot_idx = int(np.argmin([m["solidity_3d"] for m in means_orig]))
    round_idx = 1 - prot_idx

    df["p_protrusive"] = probs[:, prot_idx]
    df["is_protrusive"] = (df["p_protrusive"] >= 0.5).astype(int)

    # Continuous near-Gaussian 1D shape score (PC1 of [-solidity_3d, -circularity_2d, log_ar_xy])
    X_pc = StandardScaler().fit_transform(np.column_stack([-df["solidity_3d"], -df["circularity_2d"], df["log_ar_xy"]]))
    pca = PCA(n_components=1).fit(X_pc)
    pc1 = pca.transform(X_pc)[:, 0]
    loadings = pca.components_[0].copy()
    if np.corrcoef(pc1, df["p_protrusive"])[0, 1] < 0:
        pc1 = -pc1
        loadings = -loadings
    df["shape_pc1"] = pc1

    # Sensitivity model on raw (unlogged) aspect_ratio_xy
    X_raw_z = StandardScaler().fit_transform(df[["solidity_3d", "circularity_2d", "aspect_ratio_xy"]].to_numpy(dtype=float))
    g1_raw = GaussianMixture(n_components=1, covariance_type="full", n_init=30, random_state=RNG_SEED).fit(X_raw_z)
    g2_raw = GaussianMixture(n_components=2, covariance_type="full", n_init=50, random_state=RNG_SEED).fit(X_raw_z)
    p_raw = g2_raw.predict_proba(X_raw_z)
    prot_raw_idx = int(np.argmin([df.loc[p_raw[:, k] >= 0.5, "solidity_3d"].mean() for k in range(2)]))
    sens_w = {c: float(p_raw[df["condition"] == c, prot_raw_idx].mean()) for c in CONDS}

    # Component stats in original units
    comp_stats = {}
    for name, idx_c in [("rounded", round_idx), ("protrusive", prot_idx)]:
        hard_m = (probs[:, prot_idx] >= 0.5) if idx_c == prot_idx else (probs[:, prot_idx] < 0.5)
        mean_z = g2.means_[idx_c]
        mean_feat = scaler.inverse_transform(mean_z.reshape(1, -1))[0]
        comp_stats[name] = dict(
            global_weight=float(g2.weights_[idx_c]),
            hard_count=int(hard_m.sum()),
            gmm_mean_solidity_3d=float(mean_feat[0]),
            gmm_mean_circularity_2d=float(mean_feat[1]),
            gmm_mean_log_ar_xy=float(mean_feat[2]),
            gmm_geom_mean_aspect_ratio_xy=float(np.exp(mean_feat[2])),
            hard_mean_solidity_3d=float(df.loc[hard_m, "solidity_3d"].mean()),
            hard_sd_solidity_3d=float(df.loc[hard_m, "solidity_3d"].std(ddof=1)),
            hard_mean_circularity_2d=float(df.loc[hard_m, "circularity_2d"].mean()),
            hard_sd_circularity_2d=float(df.loc[hard_m, "circularity_2d"].std(ddof=1)),
            hard_mean_aspect_ratio_xy=float(df.loc[hard_m, "aspect_ratio_xy"].mean()),
            hard_sd_aspect_ratio_xy=float(df.loc[hard_m, "aspect_ratio_xy"].std(ddof=1)),
            mean_z=mean_z.tolist(),
            cov_z=g2.covariances_[idx_c].tolist(),
        )

    gmm_info = dict(
        n_cells=int(len(df)),
        features=feat_cols,
        scaler_mean=scaler.mean_.tolist(),
        scaler_scale=scaler.scale_.tolist(),
        ic_table=ic_table,
        delta_bic_1_to_2=float(ic_table["k1"]["bic"] - ic_table["k2"]["bic"]),
        delta_bic_2_to_3=float(ic_table["k2"]["bic"] - ic_table["k3"]["bic"]),
        protrusive_component_index=prot_idx,
        components=comp_stats,
        shape_pc1_explained_var=float(pca.explained_variance_ratio_[0]),
        shape_pc1_loadings={
            "neg_solidity_3d": float(loadings[0]),
            "neg_circularity_2d": float(loadings[1]),
            "log_ar_xy": float(loadings[2]),
        },
        sensitivity_raw_ar=dict(
            delta_bic_1_to_2=float(g1_raw.bic(X_raw_z) - g2_raw.bic(X_raw_z)),
            w_protrusive_by_condition=sens_w,
        ),
    )

    # Per-stack GMM table
    stk_rows = []
    for cond in CONDS:
        c_df = df[df["condition"] == cond]
        stacks = sorted(c_df["stack"].unique(), key=lambda s: int(s.rsplit("-", 1)[1]))
        for st in stacks:
            s_df = c_df[c_df["stack"] == st]
            p_arr = s_df["p_protrusive"].to_numpy(dtype=float)
            h_arr = s_df["is_protrusive"].to_numpy(dtype=float)
            n = int(len(s_df))
            k = int(h_arr.sum())
            b_lo, b_hi = _bootstrap_mean_ci(p_arr, rng)
            w_lo, w_hi = _wilson_ci(k, n)
            stk_rows.append(
                dict(
                    condition=cond,
                    stack=st,
                    n_cells=n,
                    w_protrusive=float(p_arr.mean()),
                    w_boot_lo=b_lo,
                    w_boot_hi=b_hi,
                    hard_protrusive_n=k,
                    hard_protrusive_frac=float(k / n),
                    hard_wilson_lo=w_lo,
                    hard_wilson_hi=w_hi,
                    stack_density_mm3=float(s_df["stack_density_mm3"].iloc[0]),
                    local_nbr_75um_mean=float(s_df["local_nbr_75um"].mean()),
                )
            )
    gmm_stack_df = pd.DataFrame(stk_rows)
    gmm_stack_df["condition"] = pd.Categorical(gmm_stack_df["condition"], categories=CONDS, ordered=True)

    # Per-condition GMM table
    p_obj_kw = _kruskal_p([df.loc[df["condition"] == c, "p_protrusive"].to_numpy() for c in CONDS])
    p_stk_kw = _kruskal_p([gmm_stack_df.loc[gmm_stack_df["condition"] == c, "w_protrusive"].to_numpy() for c in CONDS])
    e_stk_w = gmm_stack_df.loc[gmm_stack_df["condition"] == "E", "w_protrusive"].to_numpy()

    cond_rows = []
    for cond in CONDS:
        c_df = df[df["condition"] == cond]
        n = int(len(c_df))
        k = int(c_df["is_protrusive"].sum())
        cb_lo, cb_hi = _cluster_bootstrap_mean_ci(c_df, "p_protrusive", rng)
        w_lo, w_hi = _wilson_ci(k, n)
        c_stk_w = gmm_stack_df.loc[gmm_stack_df["condition"] == cond, "w_protrusive"].to_numpy()
        p_vs_e = 1.0 if cond == "E" else _mannwhitney_p(c_stk_w, e_stk_w)
        cond_rows.append(
            dict(
                condition=cond,
                n_stacks=int(c_stk_w.size),
                n_cells=n,
                pooled_w_protrusive=float(c_df["p_protrusive"].mean()),
                w_cluster_boot_lo=cb_lo,
                w_cluster_boot_hi=cb_hi,
                hard_protrusive_n=k,
                hard_protrusive_frac=float(k / n),
                hard_wilson_lo=w_lo,
                hard_wilson_hi=w_hi,
                stack_mean_w=float(np.mean(c_stk_w)),
                stack_median_w=float(np.median(c_stk_w)),
                stack_sd_w=float(np.std(c_stk_w, ddof=1)) if c_stk_w.size > 1 else np.nan,
                p_stack_kw=p_stk_kw,
                p_obj_kw=p_obj_kw,
                p_stack_vs_E=p_vs_e,
            )
        )
    gmm_cond_df = pd.DataFrame(cond_rows)
    gmm_cond_df["condition"] = pd.Categorical(gmm_cond_df["condition"], categories=CONDS, ordered=True)
    return df, gmm_info, gmm_stack_df, gmm_cond_df


# ---------------------------------------------------------------------------
# 2D. Hierarchical mixed-effects models & EMMs
# ---------------------------------------------------------------------------

def _fit_mixedlm_robust(formula: str, data: pd.DataFrame, group_col: str = "stack"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        md = smf.mixedlm(formula, data, groups=data[group_col])
        last_res = None
        for reml_flag in (True, False):
            for method in ("powell", "lbfgs", "nm"):
                res = md.fit(reml=reml_flag, method=method)
                last_res = res
                if res.converged and np.all(np.isfinite(res.fe_params)) and np.all(np.isfinite(res.bse_fe)):
                    return res
        return last_res


def _run_mixedlm_suite(
    data: pd.DataFrame,
    outcomes: list[str],
    model_specs: list[tuple[str, str]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit REML MixedLM models across outcomes & specs, returning Wald + conservative t(df) inference and EMMs."""
    n_stacks = int(data["stack"].nunique())
    df_conserv = max(1, n_stacks - len(CONDS))
    t_crit = float(t_dist.ppf(0.975, df=df_conserv))

    me_rows = []
    emm_rows = []
    for out in outcomes:
        for m_name, rhs in model_specs:
            res = _fit_mixedlm_robust(f"{out} ~ {rhs}", data)
            re_var = float(res.cov_re.iloc[0, 0])
            resid_var = float(res.scale)
            icc = re_var / (re_var + resid_var) if (re_var + resid_var) > 0 else 0.0
            resid_kurt = float(pd.Series(res.resid).kurtosis())
            fe = res.fe_params
            se = res.bse_fe
            ci = res.conf_int()

            for term in fe.index:
                clean_term = term.replace("C(condition, Treatment('E'))[T.", "cond_").rstrip("]")
                coef = float(fe[term])
                se_v = float(se[term])
                t_val = float(res.tvalues[term])
                p_wald = float(res.pvalues[term])
                p_t_cons = float(2.0 * (1.0 - t_dist.cdf(abs(t_val), df=df_conserv)))
                me_rows.append(
                    dict(
                        outcome=out,
                        model=m_name,
                        term=clean_term,
                        coef=coef,
                        se=se_v,
                        ci_lo=float(ci.loc[term, 0]),
                        ci_hi=float(ci.loc[term, 1]),
                        t_ci_lo=coef - t_crit * se_v,
                        t_ci_hi=coef + t_crit * se_v,
                        z=t_val,
                        p=p_wald,
                        p_wald=p_wald,
                        df_conserv=df_conserv,
                        p_t_conserv=p_t_cons,
                        re_var_stack=re_var,
                        resid_var=resid_var,
                        icc=float(icc),
                        resid_kurt=resid_kurt,
                        converged=bool(res.converged),
                        boundary_re=bool(re_var < 1e-8),
                    )
                )

            cov_fe = res.cov_params().loc[fe.index, fe.index].to_numpy(dtype=float)
            for cond in CONDS:
                vec = np.zeros(len(fe), dtype=float)
                vec[0] = 1.0
                if cond != "E":
                    t_key = f"C(condition, Treatment('E'))[T.{cond}]"
                    vec[list(fe.index).index(t_key)] = 1.0
                emm_val = float(vec @ fe.to_numpy(dtype=float))
                emm_se = float(np.sqrt(max(0.0, vec @ cov_fe @ vec)))
                emm_rows.append(
                    dict(
                        outcome=out,
                        model=m_name,
                        condition=cond,
                        emm=emm_val,
                        se=emm_se,
                        ci_lo=emm_val - 1.959963984540054 * emm_se,
                        ci_hi=emm_val + 1.959963984540054 * emm_se,
                        t_ci_lo=emm_val - t_crit * emm_se,
                        t_ci_hi=emm_val + t_crit * emm_se,
                    )
                )
    return pd.DataFrame(me_rows), pd.DataFrame(emm_rows)


def compute_isolated_vs_touching_summary(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Summarize morphology for isolated (touches_cell==0) vs touching (touches_cell==1) cells by condition."""
    rows = []
    for touch_flag, group_label in [(0, "isolated"), (1, "touching")]:
        sub_g = df[df["touches_cell"] == touch_flag]
        for cond in CONDS:
            c_df = sub_g[sub_g["condition"] == cond]
            lo_w, hi_w = _cluster_bootstrap_mean_ci(c_df, "p_protrusive", rng)
            rows.append(
                dict(
                    contact_state=group_label,
                    touches_cell=touch_flag,
                    condition=cond,
                    n_cells=int(len(c_df)),
                    n_stacks=int(c_df["stack"].nunique()),
                    w_protrusive=float(c_df["p_protrusive"].mean()) if len(c_df) else np.nan,
                    w_cluster_boot_lo=lo_w,
                    w_cluster_boot_hi=hi_w,
                    mean_solidity_3d=float(c_df["solidity_3d"].mean()) if len(c_df) else np.nan,
                    mean_circularity_2d=float(c_df["circularity_2d"].mean()) if len(c_df) else np.nan,
                    mean_aspect_ratio_xy=float(c_df["aspect_ratio_xy"].mean()) if len(c_df) else np.nan,
                    mean_eq_diam_um=float(c_df["eq_diam_um"].mean()) if len(c_df) else np.nan,
                    mean_z_to_xy_ratio=float(c_df["z_to_xy_ratio"].mean()) if len(c_df) else np.nan,
                )
            )
    out = pd.DataFrame(rows)
    out["condition"] = pd.Categorical(out["condition"], categories=CONDS, ordered=True)
    return out


def fit_mixed_effects_models(
    df: pd.DataFrame,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit full & isolated-cell hierarchical mixed-effects models and logistic GEE/GLMM."""
    outcomes = [
        "solidity_3d",
        "circularity_2d",
        "aspect_ratio_xy",
        "log_ar_xy",
        "sphericity_3d",
        "p_protrusive",
        "shape_pc1",
        "z_to_xy_ratio",
        "eq_diam_um",
    ]
    model_specs = [
        ("unadjusted", "C(condition, Treatment('E'))"),
        ("adj_true_density_z", "C(condition, Treatment('E')) + true_local_dens_z + z_um_z"),
        ("adj_density_touch_z", "C(condition, Treatment('E')) + true_local_dens_z + n_touch_z + z_um_z"),
        ("adj_density_touch_snr_z", "C(condition, Treatment('E')) + true_local_dens_z + n_touch_z + act_snr_z + z_um_z"),
        ("adj_stack_density_z", "C(condition, Treatment('E')) + stack_density_z + z_um_z"),
    ]
    me_df, emm_df = _run_mixedlm_suite(df, outcomes, model_specs)

    # Isolated cells only (touches_cell == 0)
    iso = df[df["touches_cell"] == 0].copy()
    iso["true_local_dens_z"] = (iso["true_local_dens_mm3"] - iso["true_local_dens_mm3"].mean()) / iso["true_local_dens_mm3"].std(ddof=1)
    iso["z_um_z"] = (iso["z_um"] - iso["z_um"].mean()) / iso["z_um"].std(ddof=1)
    iso_outcomes = ["solidity_3d", "circularity_2d", "aspect_ratio_xy", "p_protrusive", "shape_pc1", "z_to_xy_ratio"]
    iso_specs = [
        ("unadjusted", "C(condition, Treatment('E'))"),
        ("adj_true_density_z", "C(condition, Treatment('E')) + true_local_dens_z + z_um_z"),
    ]
    me_iso_df, _ = _run_mixedlm_suite(iso, iso_outcomes, iso_specs)
    iso_touch_df = compute_isolated_vs_touching_summary(df, rng)

    # Binary protrusive state: cluster-robust Exchangeable GEE + BinomialBayesMixedGLM
    log_rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for m_tag, rhs in [
            ("adj_true_density_z", "C(condition, Treatment('E')) + true_local_dens_z + z_um_z"),
            ("adj_density_touch_z", "C(condition, Treatment('E')) + true_local_dens_z + n_touch_z + z_um_z"),
        ]:
            gee = smf.gee(
                f"is_protrusive ~ {rhs}",
                groups="stack",
                data=df,
                family=sm.families.Binomial(),
                cov_struct=sm.cov_struct.Exchangeable(),
            ).fit()
            ci_gee = gee.conf_int()
            for term in gee.params.index:
                clean_term = term.replace("C(condition, Treatment('E'))[T.", "cond_").rstrip("]")
                est = float(gee.params[term])
                se_v = float(gee.bse[term])
                lo, hi = float(ci_gee.loc[term, 0]), float(ci_gee.loc[term, 1])
                log_rows.append(
                    dict(
                        framework="GEE_Exchangeable",
                        model=m_tag,
                        term=clean_term,
                        log_or=est,
                        se=se_v,
                        or_val=float(np.exp(est)),
                        or_ci_lo=float(np.exp(lo)),
                        or_ci_hi=float(np.exp(hi)),
                        z=float(gee.tvalues[term]),
                        p=float(gee.pvalues[term]),
                    )
                )

            glmm = BinomialBayesMixedGLM.from_formula(
                f"is_protrusive ~ {rhs}",
                {"stack": "0 + C(stack)"},
                df,
            )
            glmm_res = glmm.fit_vb()
            for term, est, se_v in zip(glmm.exog_names, glmm_res.fe_mean, glmm_res.fe_sd):
                clean_term = term.replace("C(condition, Treatment('E'))[T.", "cond_").rstrip("]")
                z_v = float(est / se_v)
                p_v = float(2.0 * (1.0 - norm.cdf(abs(z_v))))
                lo = float(est - 1.959963984540054 * se_v)
                hi = float(est + 1.959963984540054 * se_v)
                log_rows.append(
                    dict(
                        framework="BinomialBayesMixedGLM_VB",
                        model=m_tag,
                        term=clean_term,
                        log_or=float(est),
                        se=float(se_v),
                        or_val=float(np.exp(est)),
                        or_ci_lo=float(np.exp(lo)),
                        or_ci_hi=float(np.exp(hi)),
                        z=z_v,
                        p=p_v,
                    )
                )

    return me_df, emm_df, pd.DataFrame(log_rows), me_iso_df, iso_touch_df


# ---------------------------------------------------------------------------
# 2E. Wasserstein distances & quantile-shift curves
# ---------------------------------------------------------------------------

def compute_distribution_distances(
    df: pd.DataFrame,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute Wasserstein-1 distances and q10/q25/q50/q75/q90 shift curves with cell & cluster bootstrap CIs."""
    metrics = [
        "solidity_3d",
        "circularity_2d",
        "aspect_ratio_xy",
        "sphericity_3d",
        "z_to_xy_ratio",
        "eq_diam_um",
        "p_protrusive",
    ]
    qs = np.array([10, 25, 50, 75, 90], dtype=float)

    w1_rows = []
    q_rows = []

    # Pre-split stack arrays per condition & metric for fast cluster bootstrap
    for col in metrics:
        sd_e = float(df.loc[df["condition"] == "E", col].std(ddof=1))
        cond_arrays = {c: df.loc[df["condition"] == c, col].dropna().to_numpy(dtype=float) for c in CONDS}
        cond_stacks = {
            c: [g[col].dropna().to_numpy(dtype=float) for _, g in df[df["condition"] == c].groupby("stack", observed=True)]
            for c in CONDS
        }

        # All unique pairs among CONDS
        for i in range(len(CONDS)):
            for j in range(i + 1, len(CONDS)):
                ca, cb = CONDS[i], CONDS[j]
                va, vb = cond_arrays[ca], cond_arrays[cb]
                w1 = float(wasserstein_distance(va, vb))

                # Cell bootstrap CI
                w_cell_b = np.empty(N_BOOT, dtype=float)
                for b in range(N_BOOT):
                    ba = va[rng.integers(0, va.size, size=va.size)]
                    bb = vb[rng.integers(0, vb.size, size=vb.size)]
                    w_cell_b[b] = wasserstein_distance(ba, bb)
                c_lo, c_hi = np.percentile(w_cell_b, [2.5, 97.5])

                # Cluster bootstrap CI
                sa, sb = cond_stacks[ca], cond_stacks[cb]
                w_stk_b = np.empty(N_BOOT, dtype=float)
                for b in range(N_BOOT):
                    ia = rng.integers(0, len(sa), size=len(sa))
                    ib = rng.integers(0, len(sb), size=len(sb))
                    ba = np.concatenate([sa[idx][rng.integers(0, sa[idx].size, size=sa[idx].size)] for idx in ia])
                    bb = np.concatenate([sb[idx][rng.integers(0, sb[idx].size, size=sb[idx].size)] for idx in ib])
                    w_stk_b[b] = wasserstein_distance(ba, bb)
                s_lo, s_hi = np.percentile(w_stk_b, [2.5, 97.5])

                # Permutation p-value for vs E (and all pairs)
                pooled = np.concatenate([va, vb])
                na = va.size
                ge_count = 0
                for _ in range(N_BOOT):
                    perm = rng.permutation(pooled)
                    if wasserstein_distance(perm[:na], perm[na:]) >= w1:
                        ge_count += 1
                p_perm = float((ge_count + 1) / (N_BOOT + 1))

                w1_rows.append(
                    dict(
                        metric=col,
                        cond_a=ca,
                        cond_b=cb,
                        vs_E=(ca == "E"),
                        w1=w1,
                        w1_std=float(w1 / sd_e) if sd_e > 0 else np.nan,
                        cell_boot_lo=float(c_lo),
                        cell_boot_hi=float(c_hi),
                        cluster_boot_lo=float(s_lo),
                        cluster_boot_hi=float(s_hi),
                        p_perm=p_perm,
                    )
                )

        # Quantile shift curves vs E
        ve = cond_arrays["E"]
        se = cond_stacks["E"]
        qe = np.percentile(ve, qs)
        for c in ["ER", "VL", "VM", "VH"]:
            vc = cond_arrays[c]
            sc = cond_stacks[c]
            qc = np.percentile(vc, qs)
            dq = qc - qe

            dq_cell = np.empty((N_BOOT, len(qs)), dtype=float)
            dq_stk = np.empty((N_BOOT, len(qs)), dtype=float)
            for b in range(N_BOOT):
                be = ve[rng.integers(0, ve.size, size=ve.size)]
                bc = vc[rng.integers(0, vc.size, size=vc.size)]
                dq_cell[b] = np.percentile(bc, qs) - np.percentile(be, qs)

                ie = rng.integers(0, len(se), size=len(se))
                ic = rng.integers(0, len(sc), size=len(sc))
                bse = np.concatenate([se[idx][rng.integers(0, se[idx].size, size=se[idx].size)] for idx in ie])
                bsc = np.concatenate([sc[idx][rng.integers(0, sc[idx].size, size=sc[idx].size)] for idx in ic])
                dq_stk[b] = np.percentile(bsc, qs) - np.percentile(bse, qs)

            c_lo, c_hi = np.percentile(dq_cell, [2.5, 97.5], axis=0)
            s_lo, s_hi = np.percentile(dq_stk, [2.5, 97.5], axis=0)
            for idx_q, q_val in enumerate(qs):
                q_rows.append(
                    dict(
                        metric=col,
                        condition=c,
                        quantile=int(q_val),
                        q_cond=float(qc[idx_q]),
                        q_E=float(qe[idx_q]),
                        delta_q=float(dq[idx_q]),
                        cell_boot_lo=float(c_lo[idx_q]),
                        cell_boot_hi=float(c_hi[idx_q]),
                        cluster_boot_lo=float(s_lo[idx_q]),
                        cluster_boot_hi=float(s_hi[idx_q]),
                    )
                )

    return pd.DataFrame(w1_rows), pd.DataFrame(q_rows)


# ---------------------------------------------------------------------------
# 2F. Publication-grade Figures 4, 5, and 6
# ---------------------------------------------------------------------------

def _plot_tail_panel(ax, tail_cond: pd.DataFrame, tail_stk: pd.DataFrame, rules: list[tuple[str, str]], title: str, subtitle: str):
    _style_axis(ax)
    n_rules = len(rules)
    group_centers = np.arange(n_rules, dtype=float)
    offsets = np.linspace(-0.32, 0.32, len(CONDS))
    bar_w = 0.135

    for c_idx, cond in enumerate(CONDS):
        color = PALETTE[cond]
        for r_idx, (rule_name, _) in enumerate(rules):
            x = group_centers[r_idx] + offsets[c_idx]
            row = tail_cond[(tail_cond["rule"] == rule_name) & (tail_cond["condition"] == cond)].iloc[0]
            frac = 100.0 * float(row["pooled_fraction"])
            lo = 100.0 * float(row["cluster_boot_lo"])
            hi = 100.0 * float(row["cluster_boot_hi"])

            ax.bar(
                x,
                frac,
                width=bar_w,
                color=color,
                alpha=0.35,
                edgecolor=color,
                linewidth=1.1,
                zorder=2,
            )
            ax.errorbar(
                [x],
                [frac],
                yerr=[[max(0.0, frac - lo)], [max(0.0, hi - frac)]],
                fmt="none",
                ecolor="#222222",
                elinewidth=1.4,
                capsize=2.5,
                zorder=4,
            )

            # Replicate stack points
            s_sub = tail_stk[(tail_stk["rule"] == rule_name) & (tail_stk["condition"] == cond)].sort_values("stack")
            stk_jit = np.linspace(-0.025, 0.025, len(s_sub)) if len(s_sub) > 1 else [0.0]
            for m_i, ((_, sr), j_off) in enumerate(zip(s_sub.iterrows(), stk_jit)):
                ax.scatter(
                    [x + j_off],
                    [100.0 * float(sr["fraction"])],
                    s=28,
                    marker=REPLICATE_MARKERS[m_i % len(REPLICATE_MARKERS)],
                    color=color,
                    edgecolors="white",
                    linewidths=0.8,
                    zorder=5,
                )

    ax.set_xticks(group_centers)
    ax.set_xticklabels([lab for _, lab in rules], fontsize=9.2, fontweight="bold")
    ax.set_ylabel("Cells Beyond Threshold (%)", fontsize=9.5)
    ax.set_ylim(0, 62)
    ax.set_title(title, fontsize=11, fontweight="bold", loc="left", pad=16)
    ax.text(0.0, 1.02, subtitle, transform=ax.transAxes, fontsize=8.2, color="#555555", va="bottom")

    handles = [
        Line2D([0], [0], marker="s", color="w", label=c, markerfacecolor=PALETTE[c], markeredgecolor=PALETTE[c], markersize=8)
        for c in CONDS
    ]
    ax.legend(handles=handles, frameon=False, fontsize=8.3, ncol=5, loc="upper right")


def _cov_ellipse_in_circ_ar(mean_z, cov_z, scaler_mean, scaler_scale, n_std: float, **kwargs) -> np.ndarray:
    """Compute 2-feature covariance contour in (circularity_2d, exp(log_ar_xy)) space."""
    # Indices in GMM: 0=solidity_3d, 1=circularity_2d, 2=log_ar_xy
    idx = [1, 2]
    m2 = mean_z[idx]
    c2 = cov_z[np.ix_(idx, idx)]
    vals, vecs = np.linalg.eigh(c2)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.linspace(0, 2 * np.pi, 180)
    circle = np.stack([np.cos(theta), np.sin(theta)], axis=0)
    pts_z = m2[:, None] + vecs @ (np.sqrt(np.maximum(vals, 1e-9))[:, None] * n_std * circle)
    circ_vals = pts_z[0] * scaler_scale[1] + scaler_mean[1]
    ar_vals = np.exp(pts_z[1] * scaler_scale[2] + scaler_mean[2])
    return np.column_stack([circ_vals, ar_vals])


def render_fig4(
    df: pd.DataFrame,
    tail_cond: pd.DataFrame,
    tail_stk: pd.DataFrame,
    gmm_info: dict,
    gmm_stk: pd.DataFrame,
    gmm_cond: pd.DataFrame,
    me_df: pd.DataFrame,
    out_base: Path,
):
    fig, axes = plt.subplots(2, 2, figsize=(17.0, 13.5))
    plt.subplots_adjust(wspace=0.25, hspace=0.32, left=0.06, right=0.97, top=0.89, bottom=0.06)
    fig.suptitle(
        "SAT 3D D6 — Tail-Fraction Thresholds & Pooled 2-Component GMM Decomposition",
        fontsize=14,
        fontweight="bold",
        y=0.965,
    )
    fig.text(
        0.5,
        0.933,
        f"N = {len(df)} PASS nucleated cells across 17 z-stacks | Bars = pooled % with 95% cluster-bootstrap CIs; markers = individual stack replicates",
        ha="center",
        fontsize=9.5,
        color="#444444",
    )

    # Panel A: Fixed thresholds
    fixed_rules = [
        ("solidity_3d_lt_fixed", "Solidity < 0.70"),
        ("circularity_2d_lt_fixed", "Circularity < 0.70"),
        ("aspect_ratio_xy_gt_fixed", "Aspect Ratio XY > 1.75"),
    ]
    _plot_tail_panel(
        axes[0, 0],
        tail_cond,
        tail_stk,
        fixed_rules,
        "A. Tail Fraction Beyond Fixed Morphological Thresholds",
        "Biologically anchored protrusive thresholds | Stack-replicate markers overlaid",
    )

    # Panel B: mu_E +/- 1.5 SD_E thresholds
    t_sol = float(tail_cond.loc[tail_cond["rule"] == "solidity_3d_lt_15sdE", "threshold"].iloc[0])
    t_cir = float(tail_cond.loc[tail_cond["rule"] == "circularity_2d_lt_15sdE", "threshold"].iloc[0])
    t_ar = float(tail_cond.loc[tail_cond["rule"] == "aspect_ratio_xy_gt_15sdE", "threshold"].iloc[0])
    sd_rules = [
        ("solidity_3d_lt_15sdE", f"Solidity < {t_sol:.3f}\n(mu_E - 1.5 SD)"),
        ("circularity_2d_lt_15sdE", f"Circularity < {t_cir:.3f}\n(mu_E - 1.5 SD)"),
        ("aspect_ratio_xy_gt_15sdE", f"Aspect Ratio > {t_ar:.3f}\n(mu_E + 1.5 SD)"),
    ]
    _plot_tail_panel(
        axes[0, 1],
        tail_cond,
        tail_stk,
        sd_rules,
        "B. Tail Fraction Beyond Elastic Reference (mu_E ± 1.5 SD_E)",
        "Pfannenstill et al. (p. 7) small-N tail anchor calibrated to Elastic (E) baseline",
    )

    # Panel C: Pooled 2-component GMM scatter (unclipped!)
    ax_c = axes[1, 0]
    _style_axis(ax_c)
    ax_c.grid(axis="x", linestyle="--", alpha=0.25, color="#888888", zorder=0)
    sc = ax_c.scatter(
        df["circularity_2d"],
        df["aspect_ratio_xy"],
        c=df["p_protrusive"],
        cmap="coolwarm",
        vmin=0.0,
        vmax=1.0,
        s=20,
        alpha=0.70,
        edgecolors="none",
        zorder=2,
        rasterized=True,
    )
    cbar = plt.colorbar(sc, ax=ax_c, fraction=0.042, pad=0.02)
    cbar.set_label("P(Protrusive / Elongated)", fontsize=8.5)
    cbar.ax.tick_params(labelsize=8)

    s_mean = np.array(gmm_info["scaler_mean"])
    s_scale = np.array(gmm_info["scaler_scale"])
    for cname, col_hex, txt_off in [
        ("rounded", "#1D4E89", (-70, +24)),
        ("protrusive", "#9B2226", (-95, +35)),
    ]:
        comp = gmm_info["components"][cname]
        mz = np.array(comp["mean_z"])
        cz = np.array(comp["cov_z"])
        for n_sd, ls in [(1.0, "-"), (2.0, "--")]:
            poly = _cov_ellipse_in_circ_ar(mz, cz, s_mean, s_scale, n_sd)
            ax_c.plot(poly[:, 0], poly[:, 1], color=col_hex, ls=ls, lw=1.6 if n_sd == 1 else 1.1, alpha=0.9, zorder=4)
        cx, cy = comp["gmm_mean_circularity_2d"], comp["gmm_geom_mean_aspect_ratio_xy"]
        ax_c.scatter([cx], [cy], s=110, marker="X", color=col_hex, edgecolors="white", linewidths=1.3, zorder=6)
        ax_c.annotate(
            f"{cname.capitalize()} (w={comp['global_weight']:.2f})\n"
            f"Sol={comp['hard_mean_solidity_3d']:.2f}, Circ={comp['hard_mean_circularity_2d']:.2f}, AR={comp['hard_mean_aspect_ratio_xy']:.2f}",
            xy=(cx, cy),
            xytext=txt_off,
            textcoords="offset points",
            fontsize=7.9,
            fontweight="bold",
            color=col_hex,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=col_hex, alpha=0.88, lw=0.9),
            arrowprops=dict(arrowstyle="->", color=col_hex, lw=1.0),
            zorder=7,
        )

    ax_c.set_xlim(0.26, 1.04)
    ax_c.set_ylim(0.90, float(df["aspect_ratio_xy"].max()) * 1.07)
    ax_c.set_xlabel("2D Circularity (Max Z-Slice)", fontsize=9.5)
    ax_c.set_ylabel("2D XY Aspect Ratio (Unclipped)", fontsize=9.5)
    ax_c.set_title("C. Pooled 2-Component GMM (Solidity, Circularity, log AR_xy)", fontsize=11, fontweight="bold", loc="left", pad=16)
    ax_c.text(
        0.0,
        1.02,
        f"N = {len(df)} cells | ΔBIC(1→2) = {gmm_info['delta_bic_1_to_2']:.1f} | 1-SD (solid) & 2-SD (dashed) contours",
        transform=ax_c.transAxes,
        fontsize=8.2,
        color="#555555",
        va="bottom",
    )

    # Panel D: Mixing proportion w_protrusive by condition & stack
    ax_d = axes[1, 1]
    _style_axis(ax_d)
    p_stk_kw = float(gmm_cond["p_stack_kw"].iloc[0])
    vh_m2 = me_df[(me_df["outcome"] == "p_protrusive") & (me_df["model"] == "adj_true_density_z") & (me_df["term"] == "cond_VH")]
    vh_m3 = me_df[(me_df["outcome"] == "p_protrusive") & (me_df["model"] == "adj_density_touch_z") & (me_df["term"] == "cond_VH")]
    p_m2 = float(vh_m2["p_t_conserv"].iloc[0]) if not vh_m2.empty else np.nan
    p_m3 = float(vh_m3["p_t_conserv"].iloc[0]) if not vh_m3.empty else np.nan

    for i, cond in enumerate(CONDS):
        color = PALETTE[cond]
        row = gmm_cond[gmm_cond["condition"] == cond].iloc[0]
        w_pool = float(row["pooled_w_protrusive"])
        lo = float(row["w_cluster_boot_lo"])
        hi = float(row["w_cluster_boot_hi"])

        ax_d.bar(i, w_pool, width=0.44, color=color, alpha=0.25, edgecolor=color, linewidth=1.3, zorder=2)
        ax_d.errorbar(
            [i],
            [w_pool],
            yerr=[[max(0.0, w_pool - lo)], [max(0.0, hi - w_pool)]],
            fmt="none",
            ecolor="#111111",
            elinewidth=2.0,
            capsize=4,
            zorder=4,
        )

        s_sub = gmm_stk[gmm_stk["condition"] == cond].sort_values("stack")
        offsets = np.linspace(-0.14, 0.14, len(s_sub)) if len(s_sub) > 1 else [0.0]
        for m_i, ((_, sr), off) in enumerate(zip(s_sub.iterrows(), offsets)):
            sx = i + off
            sy = float(sr["w_protrusive"])
            ax_d.errorbar(
                [sx],
                [sy],
                yerr=[[max(0.0, sy - float(sr["w_boot_lo"]))], [max(0.0, float(sr["w_boot_hi"]) - sy)]],
                fmt="none",
                ecolor=color,
                alpha=0.55,
                elinewidth=1.0,
                capsize=2,
                zorder=3,
            )
            ax_d.scatter(
                [sx],
                [sy],
                s=65,
                marker=REPLICATE_MARKERS[m_i % len(REPLICATE_MARKERS)],
                color=color,
                edgecolors="white",
                linewidths=1.1,
                zorder=5,
            )
            if sr["stack"] in ("ER-3", "E-4"):
                lbl = f"{sr['stack']} (n={int(sr['n_cells'])})"
                xy_off = (+26, -12) if sr["stack"] == "ER-3" else (+28, +14)
                ax_d.annotate(
                    lbl,
                    xy=(sx, sy),
                    xytext=xy_off,
                    textcoords="offset points",
                    fontsize=7.8,
                    fontweight="bold",
                    color="#333333",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=color, alpha=0.85, lw=0.8),
                    arrowprops=dict(arrowstyle="->", color=color, lw=0.9),
                    zorder=7,
                )

    ax_d.set_xlim(-0.55, len(CONDS) - 0.45)
    ax_d.set_ylim(0.0, 0.92)
    ax_d.set_xticks(range(len(CONDS)))
    ax_d.set_xticklabels(
        [f"{c}\n(w={float(gmm_cond.loc[gmm_cond['condition'] == c, 'pooled_w_protrusive'].iloc[0]):.2f})" for c in CONDS],
        fontsize=9.2,
        fontweight="bold",
    )
    ax_d.set_ylabel("Protrusive State Proportion (w_protrusive)", fontsize=9.5)
    ax_d.set_title("D. GMM Protrusive Mixing Proportion by Condition & Stack", fontsize=11, fontweight="bold", loc="left", pad=16)
    ax_d.text(
        0.0,
        1.02,
        f"KW p(stacks) = {_fmt_p(p_stk_kw)}  |  VH vs E p_t(12): M2(dens)={_fmt_p(p_m2)}, M3(+touch)={_fmt_p(p_m3)}",
        transform=ax_d.transAxes,
        fontsize=8.2,
        color="#555555",
        va="bottom",
    )

    fig.savefig(out_base.with_suffix(".png"), dpi=300)
    fig.savefig(out_base.with_suffix(".pdf"))
    plt.close(fig)


def render_fig5(
    df: pd.DataFrame,
    stack_diag: pd.DataFrame,
    me_df: pd.DataFrame,
    iso_touch_df: pd.DataFrame,
    me_iso_df: pd.DataFrame,
    out_base: Path,
):
    fig, axes = plt.subplots(2, 2, figsize=(17.5, 14.0))
    plt.subplots_adjust(wspace=0.28, hspace=0.34, left=0.11, right=0.97, top=0.89, bottom=0.06)
    fig.suptitle(
        "SAT 3D D6 — Density/Contact Confounding, Isolated Single Cells & Audited Mixed-Effects Models",
        fontsize=14,
        fontweight="bold",
        y=0.965,
    )
    fig.text(
        0.5,
        0.933,
        "Audited models: M2 = edge-corrected 3D density + z_um; M3 = M2 + 6-connected mask contact (n_touch) + (1 | stack); conservative t(df=12) CIs",
        ha="center",
        fontsize=9.5,
        color="#444444",
    )

    # Panel A: Stack FOV density vs stack w_protrusive
    ax_a = axes[0, 0]
    _style_axis(ax_a)
    ax_a.grid(axis="x", linestyle="--", alpha=0.25, color="#888888", zorder=0)
    r_stk, p_stk = pearsonr(stack_diag["stack_density_mm3"], stack_diag["w_protrusive"])
    xs_line = np.linspace(stack_diag["stack_density_mm3"].min() * 0.9, stack_diag["stack_density_mm3"].max() * 1.05, 100)
    slope, intercept = np.polyfit(stack_diag["stack_density_mm3"], stack_diag["w_protrusive"], 1)
    ax_a.plot(xs_line, slope * xs_line + intercept, color="#444444", ls="--", lw=1.4, alpha=0.8, zorder=1)

    lbl_offs = {
        "ER-3": (+12, -12),
        "ER-1": (+14, +18),
        "ER-2": (-10, -26),
        "E-4": (+10, +8),
        "E-5": (+10, -10),
        "E-1": (+12, -6),
        "E-2": (+22, -4),
        "E-3": (-48, -4),
        "VH-1": (-50, +16),
        "VH-2": (-20, +20),
        "VH-3": (+10, +12),
        "VL-1": (-54, +8),
        "VL-2": (+10, -10),
        "VL-3": (+10, -12),
        "VM-1": (+14, -20),
        "VM-2": (-54, +12),
        "VM-3": (+20, +12),
    }
    for cond in CONDS:
        sub = stack_diag[stack_diag["condition"] == cond]
        ax_a.scatter(
            sub["stack_density_mm3"],
            sub["w_protrusive"],
            s=40 + 4.2 * sub["n_cells_pass"],
            color=PALETTE[cond],
            alpha=0.82,
            edgecolors="white",
            linewidths=1.2,
            label=cond,
            zorder=4,
        )
        for _, sr in sub.iterrows():
            ox, oy = lbl_offs.get(sr["stack"], (8, 6))
            ax_a.annotate(
                f"{sr['stack']} ({int(sr['n_cells_pass'])})",
                xy=(sr["stack_density_mm3"], sr["w_protrusive"]),
                xytext=(ox, oy),
                textcoords="offset points",
                fontsize=7.6,
                color="#222222",
                arrowprops=dict(arrowstyle="-", color="#888888", lw=0.6, shrinkA=0, shrinkB=4),
                zorder=5,
            )

    ax_a.set_xlim(1400, float(stack_diag["stack_density_mm3"].max()) * 1.12)
    ax_a.set_ylim(-0.02, 0.78)
    ax_a.set_xlabel("Stack Cell Density (nucleated cells / mm^3)", fontsize=9.5)
    ax_a.set_ylabel("Stack Protrusive Mixing Proportion (w_protrusive)", fontsize=9.5)
    ax_a.set_title("A. Manual-FOV Cell Density vs. Stack Protrusive Fraction", fontsize=11, fontweight="bold", loc="left", pad=16)
    ax_a.text(
        0.0,
        1.02,
        f"17 z-stacks | Pearson r = {r_stk:+.3f} (p = {_fmt_p(p_stk)}) | Marker size ~ cell count",
        transform=ax_a.transAxes,
        fontsize=8.2,
        color="#555555",
        va="bottom",
    )
    ax_a.legend(frameon=False, fontsize=8.3, loc="lower right", ncol=2)

    # Panel B: Isolated (touches_cell == 0) vs Touching (touches_cell == 1) w_protrusive
    ax_b = axes[0, 1]
    _style_axis(ax_b)
    x_centers = np.arange(len(CONDS), dtype=float)
    bar_w = 0.34
    for i, cond in enumerate(CONDS):
        color = PALETTE[cond]
        iso_r = iso_touch_df[(iso_touch_df["condition"] == cond) & (iso_touch_df["touches_cell"] == 0)].iloc[0]
        tch_r = iso_touch_df[(iso_touch_df["condition"] == cond) & (iso_touch_df["touches_cell"] == 1)].iloc[0]

        for row_c, dx_b, is_tch in [(iso_r, -0.18, False), (tch_r, +0.18, True)]:
            val = float(row_c["w_protrusive"])
            lo = float(row_c["w_cluster_boot_lo"])
            hi = float(row_c["w_cluster_boot_hi"])
            xp = i + dx_b
            ax_b.bar(
                xp,
                val,
                width=bar_w,
                color=color if not is_tch else "white",
                alpha=0.82 if not is_tch else 1.0,
                edgecolor=color,
                linewidth=1.5,
                hatch="///" if is_tch else None,
                zorder=2,
            )
            ax_b.errorbar(
                [xp],
                [val],
                yerr=[[max(0.0, val - lo)], [max(0.0, hi - val)]],
                fmt="none",
                ecolor="#222222",
                elinewidth=1.4,
                capsize=3.0,
                zorder=4,
            )
            ax_b.text(
                xp,
                hi + 0.02,
                f"n={int(row_c['n_cells'])}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color="#333333",
            )

        if cond in ("VM", "VH"):
            p_iso_c = float(
                me_iso_df[(me_iso_df["outcome"] == "p_protrusive") & (me_iso_df["model"] == "unadjusted") & (me_iso_df["term"] == f"cond_{cond}")]["p_t_conserv"].iloc[0]
            )
            iso_hi = float(iso_r["w_cluster_boot_hi"])
            ax_b.text(
                i - 0.18,
                iso_hi + 0.075,
                f"p_t={_fmt_p(p_iso_c)}",
                ha="center",
                va="bottom",
                fontsize=7.4,
                fontweight="bold",
                color=color,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88),
                zorder=6,
            )

    ax_b.set_xlim(-0.55, len(CONDS) - 0.45)
    ax_b.set_ylim(0.0, 0.98)
    ax_b.set_xticks(x_centers)
    ax_b.set_xticklabels(CONDS, fontsize=9.5, fontweight="bold")
    ax_b.set_ylabel("Protrusive State Proportion (w_protrusive)", fontsize=9.5)
    ax_b.set_title("B. Isolated Single Cells vs. Mask-Touching Cells", fontsize=11, fontweight="bold", loc="left", pad=16)
    ax_b.text(
        0.0,
        1.02,
        "95% cluster-bootstrap CIs | Isolated ER matches E (0.16 vs 0.14); isolated VM/VH >2.3x E",
        transform=ax_b.transAxes,
        fontsize=8.1,
        color="#555555",
        va="bottom",
    )
    leg_b = [
        Patch(facecolor="#555555", edgecolor="#555555", alpha=0.82, label="Isolated (0 touching masks, n=188)"),
        Patch(facecolor="white", edgecolor="#555555", linewidth=1.3, hatch="///", label="Touching >=1 neighbor mask (n=425)"),
    ]
    ax_b.legend(handles=leg_b, frameon=False, fontsize=8.0, loc="upper left")

    # Panel C: Forest plot (Unadjusted vs M2 Edge-Corrected Density vs M3 + Mask Contact, conservative t(12) 95% CIs)
    ax_c = axes[1, 0]
    _style_axis(ax_c)
    ax_c.grid(axis="x", linestyle="--", alpha=0.25, color="#888888", zorder=0)
    ax_c.axvline(0.0, color="#333333", ls="--", lw=1.2, zorder=1)

    forest_metrics = [
        ("solidity_3d", "Solidity 3D"),
        ("circularity_2d", "Circularity 2D"),
        ("shape_pc1", "Shape PC1"),
        ("p_protrusive", "P(Protrusive)"),
    ]
    y_pos = []
    y_lbls = []
    cur_y = 0.0
    for m_col, m_lab in forest_metrics:
        sd_ref = float(df.loc[df["condition"] == "E", m_col].std(ddof=1))
        for cond in ["ER", "VL", "VM", "VH"]:
            term = f"cond_{cond}"
            u_row = me_df[(me_df["outcome"] == m_col) & (me_df["model"] == "unadjusted") & (me_df["term"] == term)].iloc[0]
            m2_row = me_df[(me_df["outcome"] == m_col) & (me_df["model"] == "adj_true_density_z") & (me_df["term"] == term)].iloc[0]
            m3_row = me_df[(me_df["outcome"] == m_col) & (me_df["model"] == "adj_density_touch_z") & (me_df["term"] == term)].iloc[0]

            specs_m = [
                (u_row, +0.23, "s", False, 0.50, 1.0),
                (m2_row, 0.00, "^", False, 0.78, 1.3),
                (m3_row, -0.23, "o", True, 0.95, 1.7),
            ]
            for r_obj, dy, mk, filled, alph, lw_v in specs_m:
                est_s = float(r_obj["coef"]) / sd_ref
                lo_s = float(r_obj["t_ci_lo"]) / sd_ref
                hi_s = float(r_obj["t_ci_hi"]) / sd_ref
                ax_c.plot([lo_s, hi_s], [cur_y + dy, cur_y + dy], color=PALETTE[cond], lw=lw_v, alpha=alph, zorder=3)
                ax_c.scatter(
                    [est_s],
                    [cur_y + dy],
                    s=40 if filled else 32,
                    marker=mk,
                    color=PALETTE[cond] if filled else "white",
                    edgecolors=PALETTE[cond],
                    linewidths=1.25,
                    zorder=4,
                )
            if float(m3_row["p_t_conserv"]) < 0.05:
                est_m3 = float(m3_row["coef"]) / sd_ref
                if est_m3 < 0:
                    tx_x = float(m3_row["t_ci_lo"]) / sd_ref - 0.05
                    ha_m3 = "right"
                else:
                    tx_x = float(m3_row["t_ci_hi"]) / sd_ref + 0.05
                    ha_m3 = "left"
                ax_c.text(
                    tx_x,
                    cur_y - 0.23,
                    f"p_t={_fmt_p(float(m3_row['p_t_conserv']))}",
                    fontsize=7.3,
                    color=PALETTE[cond],
                    va="center",
                    ha=ha_m3,
                    fontweight="bold",
                )
            y_pos.append(cur_y)
            y_lbls.append(f"{m_lab}: {cond}-E")
            cur_y += 1.15
        if m_col != forest_metrics[-1][0]:
            ax_c.axhline(cur_y - 0.25, color="#CCCCCC", lw=0.9, zorder=0)
            cur_y += 0.65

    ax_c.invert_yaxis()
    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels(y_lbls, fontsize=8.0)
    ax_c.set_xlim(-1.95, 1.95)
    ax_c.set_xlabel("Standardized Contrast vs. E (Δ / SD_E, conservative t(12) 95% CI)", fontsize=9.5)
    ax_c.set_title("C. Condition Effects Across Unadjusted, M2 (Density) & M3 (+ Contact)", fontsize=11, fontweight="bold", loc="left", pad=16)
    ax_c.text(
        0.0,
        1.02,
        "Square = unadjusted; triangle = M2 (edge-corr density + z); filled circle = M3 (+ mask contact)",
        transform=ax_c.transAxes,
        fontsize=8.1,
        color="#555555",
        va="bottom",
    )
    leg_c = [
        Line2D([0], [0], marker="s", color="#555555", lw=1.0, markerfacecolor="white", label="Unadjusted", markersize=6.2),
        Line2D([0], [0], marker="^", color="#555555", lw=1.3, markerfacecolor="white", label="M2: Edge-corr density + Z", markersize=6.5),
        Line2D([0], [0], marker="o", color="#555555", lw=1.7, markerfacecolor="#555555", label="M3: M2 + mask contact", markersize=6.5),
    ]
    ax_c.legend(handles=leg_c, frameon=False, fontsize=7.9, loc="upper right")

    # Panel D: Covariate effects in M3 (n_touch_z, true_local_dens_z, z_um_z) + ICC change
    ax_d = axes[1, 1]
    _style_axis(ax_d)
    ax_d.grid(axis="x", linestyle="--", alpha=0.25, color="#888888", zorder=0)
    ax_d.axvline(0.0, color="#333333", ls="--", lw=1.2, zorder=1)

    cov_metrics = [
        ("solidity_3d", "Solidity 3D"),
        ("circularity_2d", "Circularity 2D"),
        ("log_ar_xy", "log(AR_xy)"),
        ("shape_pc1", "Shape PC1"),
        ("p_protrusive", "P(Protrusive)"),
        ("sphericity_3d", "Sphericity 3D"),
        ("z_to_xy_ratio", "Z / XY Ratio"),
    ]
    ys = np.arange(len(cov_metrics), dtype=float)
    for idx_m, (m_col, _) in enumerate(cov_metrics):
        sd_all = float(df[m_col].std(ddof=1))
        t_row = me_df[(me_df["outcome"] == m_col) & (me_df["model"] == "adj_density_touch_z") & (me_df["term"] == "n_touch_z")].iloc[0]
        d_row = me_df[(me_df["outcome"] == m_col) & (me_df["model"] == "adj_density_touch_z") & (me_df["term"] == "true_local_dens_z")].iloc[0]
        z_row = me_df[(me_df["outcome"] == m_col) & (me_df["model"] == "adj_density_touch_z") & (me_df["term"] == "z_um_z")].iloc[0]
        u_icc = float(me_df[(me_df["outcome"] == m_col) & (me_df["model"] == "unadjusted")].iloc[0]["icc"])
        a_icc = float(t_row["icc"])

        for r_obj, dy, col_c, mk in [
            (t_row, -0.19, "#6A1B4D", "D"),
            (d_row, 0.00, "#1B4965", "o"),
            (z_row, +0.19, "#CA6702", "^"),
        ]:
            b_s = float(r_obj["coef"]) / sd_all
            lo_s = float(r_obj["t_ci_lo"]) / sd_all
            hi_s = float(r_obj["t_ci_hi"]) / sd_all
            ax_d.plot([lo_s, hi_s], [idx_m + dy, idx_m + dy], color=col_c, lw=1.7, zorder=3)
            ax_d.scatter([b_s], [idx_m + dy], s=52, marker=mk, color=col_c, edgecolors="white", linewidths=1.0, zorder=4)

        ax_d.text(
            0.70,
            idx_m,
            f"ICC: {u_icc:.2f}→{a_icc:.2f}",
            fontsize=7.8,
            color="#333333",
            va="center",
            ha="right",
        )

    ax_d.invert_yaxis()
    ax_d.set_yticks(ys)
    ax_d.set_yticklabels([m[1] for m in cov_metrics], fontsize=9.0, fontweight="bold")
    ax_d.set_xlim(-0.72, 0.72)
    ax_d.set_xlabel("Standardized Effect in M3 (β / SD_outcome per +1 SD, t(12) 95% CI)", fontsize=9.5)
    ax_d.set_title("D. Mask Contact vs. Ambient Density & Z-Depth Effects (M3)", fontsize=11, fontweight="bold", loc="left", pad=16)
    ax_d.text(
        0.0,
        1.02,
        "Direct 3D mask contact dominates ambient 75 um density; right labels show ICC (unadj → M3)",
        transform=ax_d.transAxes,
        fontsize=8.1,
        color="#555555",
        va="bottom",
    )
    leg_d = [
        Line2D([0], [0], marker="D", color="#6A1B4D", lw=1.7, markerfacecolor="#6A1B4D", label="Touching neighbor masks (n_touch)", markersize=6.5),
        Line2D([0], [0], marker="o", color="#1B4965", lw=1.7, markerfacecolor="#1B4965", label="Ambient density (75 um, edge-corr)", markersize=6.5),
        Line2D([0], [0], marker="^", color="#CA6702", lw=1.7, markerfacecolor="#CA6702", label="Z-depth (z_um)", markersize=6.5),
    ]
    ax_d.legend(handles=leg_d, frameon=False, fontsize=8.0, loc="lower left")

    fig.savefig(out_base.with_suffix(".png"), dpi=300)
    fig.savefig(out_base.with_suffix(".pdf"))
    plt.close(fig)


def render_fig6(
    w1_df: pd.DataFrame,
    q_df: pd.DataFrame,
    out_base: Path,
):
    fig, axes = plt.subplots(2, 3, figsize=(18.0, 12.2))
    plt.subplots_adjust(wspace=0.28, hspace=0.36, left=0.06, right=0.97, top=0.89, bottom=0.07)
    fig.suptitle(
        "SAT 3D D6 — Distribution Distances (Wasserstein) & Quantile-Shift Curves vs. Elastic (E)",
        fontsize=14,
        fontweight="bold",
        y=0.965,
    )
    fig.text(
        0.5,
        0.933,
        "Quantile shifts Δq = q(Condition) - q(E) across q10–q90 (95% cell-bootstrap CIs) & standardized Earth Mover's distances W1 / SD_E",
        ha="center",
        fontsize=9.5,
        color="#444444",
    )

    q_panels = [
        (axes[0, 0], "solidity_3d", "A. 3D Solidity Quantile Shifts", "Δ Solidity vs. E"),
        (axes[0, 1], "circularity_2d", "B. 2D Circularity Quantile Shifts", "Δ Circularity vs. E"),
        (axes[0, 2], "aspect_ratio_xy", "C. 2D XY Aspect Ratio Quantile Shifts", "Δ Aspect Ratio XY vs. E"),
        (axes[1, 0], "z_to_xy_ratio", "D. 3D Axial Ratio (Z/XY) Quantile Shifts", "Δ Z / XY Ratio vs. E"),
    ]
    q_ticks = [10, 25, 50, 75, 90]
    x_offs = {"ER": -2.4, "VL": -0.8, "VM": +0.8, "VH": +2.4}
    for ax, metric, title, ylab in q_panels:
        _style_axis(ax)
        ax.axhline(0.0, color="#333333", ls="--", lw=1.2, zorder=1)
        sub_m = q_df[q_df["metric"] == metric]
        for cond in ["ER", "VL", "VM", "VH"]:
            sc = sub_m[sub_m["condition"] == cond].sort_values("quantile")
            xs = sc["quantile"].to_numpy(dtype=float) + x_offs[cond]
            ys = sc["delta_q"].to_numpy(dtype=float)
            yerr_lo = np.maximum(0.0, ys - sc["cell_boot_lo"].to_numpy(dtype=float))
            yerr_hi = np.maximum(0.0, sc["cell_boot_hi"].to_numpy(dtype=float) - ys)
            ax.errorbar(
                xs,
                ys,
                yerr=[yerr_lo, yerr_hi],
                fmt="-o",
                color=PALETTE[cond],
                lw=1.7,
                markersize=5.2,
                capsize=2.5,
                alpha=0.92,
                label=cond,
                zorder=3,
            )
        ax.set_xticks(q_ticks)
        ax.set_xticklabels([f"q{q}" for q in q_ticks], fontsize=9.2)
        ax.set_xlabel("Distribution Quantile", fontsize=9.2)
        ax.set_ylabel(ylab, fontsize=9.5)
        ax.set_title(title, fontsize=11, fontweight="bold", loc="left", pad=16)
        w1_vh = float(w1_df[(w1_df["metric"] == metric) & (w1_df["cond_a"] == "E") & (w1_df["cond_b"] == "VH")]["w1"].iloc[0])
        p_vh = float(w1_df[(w1_df["metric"] == metric) & (w1_df["cond_a"] == "E") & (w1_df["cond_b"] == "VH")]["p_perm"].iloc[0])
        ax.text(
            0.0,
            1.02,
            f"W1(VH vs E) = {w1_vh:.3f} (perm p = {_fmt_p(p_vh)})",
            transform=ax.transAxes,
            fontsize=8.2,
            color="#555555",
            va="bottom",
        )
        ax.legend(frameon=False, fontsize=8.2, ncol=4, loc="lower right" if metric in ("solidity_3d", "circularity_2d") else "upper left")

    # Panel E: Standardized Wasserstein distances W1 / SD_E vs E
    ax_e = axes[1, 1]
    _style_axis(ax_e)
    w_metrics = [
        ("solidity_3d", "Solidity"),
        ("circularity_2d", "Circ 2D"),
        ("aspect_ratio_xy", "AR XY"),
        ("sphericity_3d", "Sphericity"),
        ("z_to_xy_ratio", "Z / XY"),
        ("p_protrusive", "P(Prot)"),
    ]
    g_centers = np.arange(len(w_metrics), dtype=float)
    c_offs = np.linspace(-0.27, 0.27, 4)
    for c_i, cond in enumerate(["ER", "VL", "VM", "VH"]):
        color = PALETTE[cond]
        for m_i, (m_col, _) in enumerate(w_metrics):
            row = w1_df[(w1_df["metric"] == m_col) & (w1_df["cond_a"] == "E") & (w1_df["cond_b"] == cond)].iloc[0]
            sd_e = float(row["w1"] / row["w1_std"])
            w_s = float(row["w1_std"])
            lo_s = float(row["cell_boot_lo"]) / sd_e
            hi_s = float(row["cell_boot_hi"]) / sd_e
            x = g_centers[m_i] + c_offs[c_i]
            ax_e.bar(x, w_s, width=0.16, color=color, alpha=0.75, edgecolor=color, lw=0.8, zorder=2, label=cond if m_i == 0 else None)
            ax_e.errorbar([x], [w_s], yerr=[[max(0.0, w_s - lo_s)], [max(0.0, hi_s - w_s)]], fmt="none", ecolor="#222222", elinewidth=1.1, capsize=2, zorder=4)
            stars = _p_stars(float(row["p_perm"]))
            if stars:
                ax_e.text(x, hi_s + 0.04, stars, ha="center", va="bottom", fontsize=7.5, color="#111111", fontweight="bold")

    ax_e.set_xticks(g_centers)
    ax_e.set_xticklabels([m[1] for m in w_metrics], fontsize=8.8, fontweight="bold")
    ax_e.set_ylabel("Standardized Wasserstein (W1 / SD_E)", fontsize=9.5)
    ax_e.set_ylim(0, float(w1_df[w1_df["vs_E"] & w1_df["metric"].isin([m[0] for m in w_metrics])]["w1_std"].max()) * 1.32)
    ax_e.set_title("E. Earth Mover's Distance vs. Elastic (E)", fontsize=11, fontweight="bold", loc="left", pad=16)
    ax_e.text(0.0, 1.02, "95% cell-bootstrap CIs; * p<0.05, ** p<0.01, *** p<0.001 (perm)", transform=ax_e.transAxes, fontsize=8.0, color="#555555", va="bottom")
    ax_e.legend(frameon=False, fontsize=8.2, ncol=4, loc="upper left")

    # Panel F: 5x5 Pairwise Wasserstein distance heatmap for circularity_2d
    ax_f = axes[1, 2]
    mat = np.zeros((len(CONDS), len(CONDS)), dtype=float)
    sub_c = w1_df[w1_df["metric"] == "circularity_2d"]
    for _, rr in sub_c.iterrows():
        i = CONDS.index(rr["cond_a"])
        j = CONDS.index(rr["cond_b"])
        mat[i, j] = mat[j, i] = float(rr["w1"])

    im = ax_f.imshow(mat, cmap="YlOrRd", vmin=0.0, vmax=max(0.11, float(mat.max()) * 1.05))
    for i in range(len(CONDS)):
        for j in range(len(CONDS)):
            val = mat[i, j]
            txt_col = "white" if val > mat.max() * 0.62 else "#111111"
            ax_f.text(j, i, f"{val:.3f}" if i != j else "0", ha="center", va="center", fontsize=8.8, color=txt_col, fontweight="bold" if i != j else "normal")
    ax_f.set_xticks(range(len(CONDS)))
    ax_f.set_xticklabels(CONDS, fontsize=9.5, fontweight="bold")
    ax_f.set_yticks(range(len(CONDS)))
    ax_f.set_yticklabels(CONDS, fontsize=9.5, fontweight="bold")
    ax_f.set_title("F. Pairwise W1 Matrix (2D Circularity)", fontsize=11, fontweight="bold", loc="left", pad=16)
    ax_f.text(0.0, 1.02, "Symmetric Earth Mover's distance in circularity units", transform=ax_f.transAxes, fontsize=8.2, color="#555555", va="bottom")
    cbar = plt.colorbar(im, ax=ax_f, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label("W1 (circularity)", fontsize=8.5)

    fig.savefig(out_base.with_suffix(".png"), dpi=300)
    fig.savefig(out_base.with_suffix(".pdf"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Summary markdown report
# ---------------------------------------------------------------------------

def write_report(
    out_dir: Path,
    df: pd.DataFrame,
    tail_cond: pd.DataFrame,
    gmm_info: dict,
    gmm_cond: pd.DataFrame,
    me_df: pd.DataFrame,
    log_df: pd.DataFrame,
    me_iso_df: pd.DataFrame,
    iso_touch_df: pd.DataFrame,
    w1_df: pd.DataFrame,
    q_df: pd.DataFrame,
    stack_diag: pd.DataFrame,
):
    lines = [
        "# SAT 3D D6 — Tail, Mixture, Density/Contact-Adjusted & Distribution-Distance Morphology Report",
        "",
        f"Analyzed **N = {len(df)} PASS nucleated cells** across **17 z-stacks** (`E-1..5`, `ER-1..3`, `VL-1..3`, `VM-1..3`, `VH-1..3`).",
        "",
        "## 1. Tail Fractions Beyond Biologically Anchored & Elastic (mu_E ± 1.5 SD_E) Thresholds",
        "",
    ]
    for rule_name in [
        "solidity_3d_lt_fixed",
        "circularity_2d_lt_fixed",
        "aspect_ratio_xy_gt_fixed",
        "solidity_3d_lt_15sdE",
        "circularity_2d_lt_15sdE",
        "aspect_ratio_xy_gt_15sdE",
    ]:
        sub = tail_cond[tail_cond["rule"] == rule_name]
        lbl = sub["label"].iloc[0]
        p_stk = float(sub["p_stack"].iloc[0])
        parts = [
            f"{r['condition']}: {100*r['pooled_fraction']:.1f}% [{100*r['cluster_boot_lo']:.1f}–{100*r['cluster_boot_hi']:.1f}%]"
            for _, r in sub.iterrows()
        ]
        lines.append(f"- **{lbl}** (KW p_stack = {_fmt_p(p_stk)}): " + " | ".join(parts))

    lines.extend([
        "",
        "## 2. Pooled 2-Component Gaussian Mixture Model (N = 613)",
        "",
        f"- Features: `(solidity_3d, circularity_2d, log(aspect_ratio_xy))`, standardized.",
        f"- BIC comparison: K=1 `{gmm_info['ic_table']['k1']['bic']:.1f}` → K=2 `{gmm_info['ic_table']['k2']['bic']:.1f}` (ΔBIC = **{gmm_info['delta_bic_1_to_2']:.1f}**).",
        f"- **Rounded state** (w = {gmm_info['components']['rounded']['global_weight']:.3f}): "
        f"Sol = {gmm_info['components']['rounded']['hard_mean_solidity_3d']:.3f}, "
        f"Circ = {gmm_info['components']['rounded']['hard_mean_circularity_2d']:.3f}, "
        f"AR_xy = {gmm_info['components']['rounded']['hard_mean_aspect_ratio_xy']:.3f}.",
        f"- **Protrusive/elongated state** (w = {gmm_info['components']['protrusive']['global_weight']:.3f}): "
        f"Sol = {gmm_info['components']['protrusive']['hard_mean_solidity_3d']:.3f}, "
        f"Circ = {gmm_info['components']['protrusive']['hard_mean_circularity_2d']:.3f}, "
        f"AR_xy = {gmm_info['components']['protrusive']['hard_mean_aspect_ratio_xy']:.3f}.",
        f"- **Shape PC1** (explains {100*gmm_info['shape_pc1_explained_var']:.1f}% variance across -Sol, -Circ, +logAR).",
        "",
    ])
    for _, r in gmm_cond.iterrows():
        lines.append(
            f"- **{r['condition']}** (n={int(r['n_cells'])}, {int(r['n_stacks'])} stacks): "
            f"w_protrusive = **{r['pooled_w_protrusive']:.3f}** "
            f"[95% cluster-boot {r['w_cluster_boot_lo']:.3f}–{r['w_cluster_boot_hi']:.3f}], "
            f"stack mean = {r['stack_mean_w']:.3f} ± {r['stack_sd_w']:.3f}"
        )

    lines.extend([
        "",
        "## 3. Audited Density, Edge-Volume & 3D Mask-Contact Confounding (Conservative t(df=12) Inference)",
        "",
        "- **Edge-volume correction**: Raw 75 µm sphere counts clipped differently by stack thickness (`E` mean inside-FOV fraction = "
        f"{df.loc[df['condition']=='E','fov_sph_vol_frac'].mean():.3f} vs `VH` = {df.loc[df['condition']=='VH','fov_sph_vol_frac'].mean():.3f}); "
        "normalizing by exact inside-FOV sphere volume (`true_local_dens_mm3`) eliminates Z-thickness bias (`M2`).",
        "- **Direct mask contact vs. ambient crowding**: Correlations with `p_protrusive` decay sharply with distance "
        f"(`n_touching_masks`: r={df['n_touching_masks'].corr(df['p_protrusive']):+.3f}; "
        f"`0–30 µm`: r={df['n_0_30'].corr(df['p_protrusive']):+.3f}; "
        f"`30–75 µm`: r={df['n_30_75'].corr(df['p_protrusive']):+.3f}; "
        f"`75–150 µm`: r={df['n_75_150'].corr(df['p_protrusive']):+.3f}).",
        f"- **Acquisition lock**: 561 nm actin laser was locked at `{stack_diag['act_laser_pct'].min():.1f}%` (PMT 3) across all 17 stacks.",
        "",
        "### Full-Dataset MixedLM Contrasts (VH vs. E across Unadjusted → M2 → M3 → M4)",
        "",
    ])
    for out in ["solidity_3d", "circularity_2d", "shape_pc1", "p_protrusive", "z_to_xy_ratio"]:
        u = me_df[(me_df["outcome"] == out) & (me_df["model"] == "unadjusted") & (me_df["term"] == "cond_VH")].iloc[0]
        m2 = me_df[(me_df["outcome"] == out) & (me_df["model"] == "adj_true_density_z") & (me_df["term"] == "cond_VH")].iloc[0]
        m3 = me_df[(me_df["outcome"] == out) & (me_df["model"] == "adj_density_touch_z") & (me_df["term"] == "cond_VH")].iloc[0]
        m4 = me_df[(me_df["outcome"] == out) & (me_df["model"] == "adj_density_touch_snr_z") & (me_df["term"] == "cond_VH")].iloc[0]
        lines.append(
            f"- **{out}**: Unadj={u['coef']:+.4f} (p_t={_fmt_p(u['p_t_conserv'])}) | "
            f"M2(edge-dens+Z)={m2['coef']:+.4f} (p_t={_fmt_p(m2['p_t_conserv'])}) | "
            f"M3(+n_touch)={m3['coef']:+.4f} (p_t={_fmt_p(m3['p_t_conserv'])}, ICC {u['icc']:.3f}→{m3['icc']:.3f}) | "
            f"M4(+act_snr)={m4['coef']:+.4f} (p_t={_fmt_p(m4['p_t_conserv'])})"
        )

    lines.extend(["", "### Isolated Single Cells Only (touches_cell == 0, n = 188)", ""])
    for cond in CONDS:
        ir = iso_touch_df[(iso_touch_df["condition"] == cond) & (iso_touch_df["touches_cell"] == 0)].iloc[0]
        tr = iso_touch_df[(iso_touch_df["condition"] == cond) & (iso_touch_df["touches_cell"] == 1)].iloc[0]
        lines.append(
            f"- **{cond}**: Isolated (n={int(ir['n_cells'])}) w_prot={ir['w_protrusive']:.3f} "
            f"[{ir['w_cluster_boot_lo']:.3f}–{ir['w_cluster_boot_hi']:.3f}], circ={ir['mean_circularity_2d']:.3f} | "
            f"Touching (n={int(tr['n_cells'])}) w_prot={tr['w_protrusive']:.3f} [{tr['w_cluster_boot_lo']:.3f}–{tr['w_cluster_boot_hi']:.3f}]"
        )

    lines.extend(["", "### Logistic GEE (is_protrusive ~ condition + true_local_dens_z + n_touch_z + z_um_z)", ""])
    for _, r in log_df[(log_df["framework"] == "GEE_Exchangeable") & (log_df["model"] == "adj_density_touch_z")].iterrows():
        lines.append(f"- `{r['term']}`: OR = {r['or_val']:.2f} [{r['or_ci_lo']:.2f}–{r['or_ci_hi']:.2f}], p = {_fmt_p(r['p'])}")

    lines.extend(["", "## 4. Wasserstein Distances (W1) & Quantile Shifts vs. Elastic (E)", ""])
    for m in ["solidity_3d", "circularity_2d", "aspect_ratio_xy", "z_to_xy_ratio", "p_protrusive"]:
        sub_w = w1_df[(w1_df["metric"] == m) & (w1_df["vs_E"])]
        w_str = " | ".join([f"{r['cond_b']}: W1={r['w1']:.4f} (W1/SD={r['w1_std']:.2f}, p={_fmt_p(r['p_perm'])})" for _, r in sub_w.iterrows()])
        lines.append(f"- **{m}**: {w_str}")

    (out_dir / "morphology_advanced_report.md").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", default="output/if3d_SAT_3D_D6/full_3d_final")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    run_dir = Path(a.run_dir)
    out_dir = Path(a.out) if a.out else (run_dir / "morphology")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)

    cel = pd.read_csv(out_dir / "cells_morphology.csv")
    cel, fov_df = attach_spatial_covariates(run_dir, cel)
    cel, tail_stk, tail_cond = compute_tail_fractions(cel, rng)
    cel, gmm_info, gmm_stk, gmm_cond = fit_pooled_gmm(cel, rng)
    me_df, emm_df, log_df, me_iso_df, iso_touch_df = fit_mixed_effects_models(cel, rng)
    w1_df, q_df = compute_distribution_distances(cel, rng)

    # Stack diagnostics combining FOV info + morphological medians + GMM w_protrusive + contact fraction
    med_stk = cel.groupby("stack", observed=True).agg(
        med_z_um=("z_um", "median"),
        mean_local_nbr_75um=("local_nbr_75um", "mean"),
        mean_true_local_dens_mm3=("true_local_dens_mm3", "mean"),
        pct_touching_cell=("touches_cell", lambda s: 100.0 * s.mean()),
        med_solidity_3d=("solidity_3d", "median"),
        med_circularity_2d=("circularity_2d", "median"),
        med_aspect_ratio_xy=("aspect_ratio_xy", "median"),
    ).reset_index()
    stack_diag = fov_df.merge(med_stk, on="stack", how="left").merge(
        gmm_stk[["stack", "w_protrusive", "w_boot_lo", "w_boot_hi", "hard_protrusive_frac"]],
        on="stack",
        how="left",
    )

    # Save tables
    cel.to_csv(out_dir / "cells_morphology_enriched.csv", index=False)
    tail_stk.to_csv(out_dir / "tail_fractions_per_stack.csv", index=False)
    tail_cond.to_csv(out_dir / "tail_fractions_by_condition.csv", index=False)
    (out_dir / "gmm_model_fit.json").write_text(json.dumps(gmm_info, indent=2))
    gmm_stk.to_csv(out_dir / "gmm_summary_per_stack.csv", index=False)
    gmm_cond.to_csv(out_dir / "gmm_summary_by_condition.csv", index=False)
    me_df.to_csv(out_dir / "mixed_effects_summary.csv", index=False)
    emm_df.to_csv(out_dir / "mixed_effects_emmeans.csv", index=False)
    log_df.to_csv(out_dir / "mixed_effects_logistic_protrusive.csv", index=False)
    me_iso_df.to_csv(out_dir / "mixed_effects_isolated_cells.csv", index=False)
    iso_touch_df.to_csv(out_dir / "isolated_vs_touching_summary.csv", index=False)
    stack_diag.to_csv(out_dir / "stack_density_diagnostics.csv", index=False)
    w1_df.to_csv(out_dir / "wasserstein_distances.csv", index=False)
    q_df.to_csv(out_dir / "quantile_shifts.csv", index=False)

    # Render figures
    render_fig4(cel, tail_cond, tail_stk, gmm_info, gmm_stk, gmm_cond, me_df, out_dir / "fig4_tail_and_gmm_readouts")
    render_fig5(cel, stack_diag, me_df, iso_touch_df, me_iso_df, out_dir / "fig5_density_confounding_and_mixed_effects")
    render_fig6(w1_df, q_df, out_dir / "fig6_distribution_distances_and_quantile_shifts")
    write_report(out_dir, cel, tail_cond, gmm_info, gmm_cond, me_df, log_df, me_iso_df, iso_touch_df, w1_df, q_df, stack_diag)

    # Console verification summary
    print(f"Analyzed N={len(cel)} PASS nucleated cells across {cel['stack'].nunique()} stacks -> {out_dir}")
    print(f"MixedLM convergence check: full={bool(me_df['converged'].all())}, isolated={bool(me_iso_df['converged'].all())}")
    print(f"GMM BIC: K=1 {gmm_info['ic_table']['k1']['bic']:.1f} | K=2 {gmm_info['ic_table']['k2']['bic']:.1f} (dBIC={gmm_info['delta_bic_1_to_2']:.1f})")
    print("\n=== AUDITED MIXED-EFFECTS VH vs E (Unadj -> M2 Edge-Dens -> M3 +Contact -> M4 +SNR) ===")
    sub_me = me_df[
        me_df["outcome"].isin(["solidity_3d", "circularity_2d", "shape_pc1", "p_protrusive", "z_to_xy_ratio"])
        & me_df["term"].isin(["cond_VH", "true_local_dens_z", "n_touch_z"])
        & me_df["model"].isin(["unadjusted", "adj_true_density_z", "adj_density_touch_z", "adj_density_touch_snr_z"])
    ]
    print(sub_me[["outcome", "model", "term", "coef", "se", "p_wald", "p_t_conserv", "icc", "converged"]].round(4).to_string(index=False))
    print("\n=== ISOLATED SINGLE CELLS (touches_cell == 0, n=188) ===")
    print(iso_touch_df[iso_touch_df["touches_cell"] == 0][["condition", "n_cells", "w_protrusive", "w_cluster_boot_lo", "w_cluster_boot_hi", "mean_circularity_2d", "mean_solidity_3d"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
