"""Advanced 3D cell morphology analysis: tail fractions, Gaussian-mixture shape summary, density/contact-adjusted
models, and Wasserstein / quantile-shift distributions.

Replication. Stacks are fields within gels. SAT 3D D6 has 2 gels per condition but which field came from which gel
is not recorded, so by default (no --gel-map) the condition models run on fields (unit = stack) and every
condition-contrast p-value/CI is labelled "field-level": fields of one gel are not independent, so these p-values
overstate precision. Gel-level bounds replace them: the gel-mean OLS (df = n_gels - n_conditions) is refitted under
every possible field-to-gel assignment (--gels-per-condition; 1215 for SAT 3D D6) and the range of each contrast is
reported (gel_assignment_bounds.csv, report section 5b). With --gel-map and >= 2 gels in every condition the primary
model is the gel-mean OLS itself. MixedLM, GEE and the cell-level analyses are secondary/sensitivity analyses.
Permutation tests permute stack (unit) labels.

Contact (n_touching_masks) and actin SNR are post-treatment, partly outcome-linked variables; models adjusting for
them are sensitivity analyses, not confound removal. Absolute Z/XY is not axially calibrated (dry 20x/0.75, nominal dz,
no refractive-index correction); z_to_xy_rel_nucleus (cell Z/XY / own-nucleus Z/XY) separates a cell-specific axial
change from a z-stretch shared with the nucleus.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import warnings
from collections.abc import Callable, Mapping, Sequence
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
from matplotlib.patches import Patch
from scipy.spatial import cKDTree
from scipy.stats import kruskal, mannwhitneyu, norm, pearsonr, spearmanr, t as t_dist, wasserstein_distance
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_morphology_reference import (  # noqa: E402
    Z_CALIBRATION_NOTE,
    attach_nucleus_pairs,
    ensure_shape_ceilings,
    gels_per_condition,
    inference_scope,
    load_gel_map,
    read_spacing_by_stack,
    scope_is_descriptive,
    short_scope,
    stack_condition,
)

CONDS = ["E", "ER", "VL", "VM", "VH"]
REF = "E"
# outcomes refitted at gel level under every field-to-gel assignment (nuclear Z/XY is added from the nuclei table)
BOUND_OUTCOMES = ["z_to_xy_ratio", "z_to_xy_rel_nucleus", "p_protrusive", "shape_pc1", "solidity_3d", "solidity_rel",
                  "circularity_2d", "aspect_ratio_xy", "sphericity_rel", "eq_diam_um"]
COND_TERM = f"C(condition, Treatment('{REF}'))"
FORBIDDEN_WORDS = ("proving", "proves", "intrinsic", "confirms", "audited")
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
MAX_EXACT_PERMS = 20000
N_RANDOM_PERMS = 20000
SHELL_EDGES_UM = (30.0, 75.0, 150.0)


# ---------------------------------------------------------------------------
# Pure, unit-testable helpers
# ---------------------------------------------------------------------------

def holm_adjust(pvals: Sequence[float]) -> np.ndarray:
    """Holm step-down adjusted p-values (family = the finite entries of `pvals`; NaN stays NaN)."""
    p = np.asarray(pvals, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return out
    idx = np.flatnonzero(ok)
    order = idx[np.argsort(p[idx], kind="mergesort")]
    adj = np.minimum(1.0, (m - np.arange(m)) * p[order])
    out[order] = np.maximum.accumulate(adj)
    return out


def _disk_primitive(t: float, r: float) -> float:
    """Integral of sqrt(r^2 - u^2) du from -r to t (t clipped to [-r, r])."""
    t = min(max(t, -r), r)
    return 0.5 * (t * math.sqrt(max(r * r - t * t, 0.0)) + r * r * math.asin(t / r)) + 0.25 * math.pi * r * r


def circle_rect_area(cx: float, cy: float, r: float, x0: float, x1: float, y0: float, y1: float) -> float:
    """Exact area of the disk (centre cx, cy; radius r) intersected with the rectangle [x0, x1] x [y0, y1]."""
    if r <= 0 or x1 <= x0 or y1 <= y0:
        return 0.0
    a0, a1, b0, b1 = x0 - cx, x1 - cx, y0 - cy, y1 - cy
    if a0 <= -r and a1 >= r and b0 <= -r and b1 >= r:
        return math.pi * r * r
    lo, hi = max(a0, -r), min(a1, r)
    if hi <= lo or b1 <= -r or b0 >= r:
        return 0.0
    bps = {lo, hi}
    for b in (b0, b1):
        if abs(b) < r:
            t = math.sqrt(r * r - b * b)
            bps.update(tt for tt in (-t, t) if lo < tt < hi)
    pts = sorted(bps)
    area = 0.0
    for s, e in zip(pts[:-1], pts[1:], strict=True):
        if e <= s:
            continue
        mid = 0.5 * (s + e)
        h = math.sqrt(max(r * r - mid * mid, 0.0))
        up_const, lo_const = b1 < h, b0 > -h  # upper = min(b1, h), lower = max(b0, -h); constant between breakpoints
        if (b1 if up_const else h) - (b0 if lo_const else -h) <= 0:
            continue
        s_int = _disk_primitive(e, r) - _disk_primitive(s, r)
        area += (b1 * (e - s) if up_const else s_int) - (b0 * (e - s) if lo_const else -s_int)
    return area


def sphere_box_volume(
    center: Sequence[float],
    radius: float,
    box: Sequence[float],
    n_slices: int = 400,
) -> float:
    """Volume of the ball (centre, radius) inside the box [0, Lx] x [0, Ly] x [0, Lz] (same units as the input).

    Exact (spherical-segment formula) when the ball is not clipped in x/y; otherwise exact circle-rectangle slice
    areas integrated over z with the midpoint rule in theta (z = R sin theta), which is smooth at the poles."""
    cx, cy, cz = (float(v) for v in center)
    lx, ly, lz = (float(v) for v in box)
    rad = float(radius)
    z_lo, z_hi = max(-rad, -cz), min(rad, lz - cz)
    if rad <= 0 or z_hi <= z_lo:
        return 0.0
    if cx - rad >= 0 and cx + rad <= lx and cy - rad >= 0 and cy + rad <= ly:
        def seg(z: float) -> float:
            return math.pi * (rad * rad * z - z ** 3 / 3.0)

        return seg(z_hi) - seg(z_lo)
    th_lo, th_hi = math.asin(z_lo / rad), math.asin(z_hi / rad)
    edges = np.linspace(th_lo, th_hi, int(n_slices) + 1)
    d_th = edges[1] - edges[0]
    total = 0.0
    for th in 0.5 * (edges[:-1] + edges[1:]):
        rho = rad * math.cos(th)
        total += circle_rect_area(cx, cy, rho, 0.0, lx, 0.0, ly) * rad * math.cos(th)
    return total * d_th


def sphere_box_volume_fraction(center: Sequence[float], radius: float, box: Sequence[float], n_slices: int = 400) -> float:
    """Fraction of the ball's volume that lies inside the box."""
    v = (4.0 / 3.0) * math.pi * float(radius) ** 3
    return sphere_box_volume(center, radius, box, n_slices) / v if v > 0 else np.nan


def containment_weight(extent: np.ndarray | float, length: np.ndarray | float, floor: float = 0.05) -> np.ndarray:
    """Miles-Lantuejoul (minus-sampling) weight 1 / max((L - extent) / L, floor) for objects that must lie wholly
    inside a window of length L to be measured (larger objects are less likely to be fully contained)."""
    ext = np.asarray(extent, dtype=float)
    ln = np.asarray(length, dtype=float)
    frac = np.where(ln > 0, (ln - ext) / ln, np.nan)
    return 1.0 / np.maximum(frac, floor)


def stack_permutation_test(
    groups_a: Sequence[np.ndarray],
    groups_b: Sequence[np.ndarray],
    stat_fn: Callable[[np.ndarray, np.ndarray], float] = wasserstein_distance,
    *,
    symmetric: bool = True,
    max_exact: int = MAX_EXACT_PERMS,
    n_random: int = N_RANDOM_PERMS,
    rng: np.random.Generator | None = None,
) -> dict:
    """Permutation test that reassigns whole stacks (units) between two groups; cells stay with their stack.

    The statistic is computed on the pooled cells of each group; large values count as extreme. Exact enumeration
    of all C(n_a + n_b, n_a) splits when that is <= `max_exact` (p = #{stat >= observed} / C, observed included);
    otherwise `n_random` random splits with p = (#{>=} + 1) / (n_random + 1). `p_min` is the smallest attainable p
    (for a symmetric statistic with n_a == n_b each split and its mirror give the same value, so p_min = 2 / C)."""
    stacks = [np.asarray(g, dtype=float) for g in list(groups_a) + list(groups_b)]
    stacks = [s[np.isfinite(s)] for s in stacks]
    na, n = len(groups_a), len(stacks)
    if na == 0 or n - na == 0:
        return dict(stat=np.nan, p=np.nan, p_min=np.nan, n_perm=0, exact=False, n_a=na, n_b=n - na)
    obs = float(stat_fn(np.concatenate(stacks[:na]), np.concatenate(stacks[na:])))
    tol = 1e-12 * max(1.0, abs(obs))

    def stat_for(sel: np.ndarray) -> float:
        return float(stat_fn(np.concatenate([stacks[i] for i in range(n) if sel[i]]),
                             np.concatenate([stacks[i] for i in range(n) if not sel[i]])))

    n_comb = math.comb(n, na)
    if n_comb <= max_exact:
        ge = 0
        for idx in itertools.combinations(range(n), na):
            sel = np.zeros(n, dtype=bool)
            sel[list(idx)] = True
            ge += stat_for(sel) >= obs - tol
        p_min = (2.0 if (symmetric and 2 * na == n) else 1.0) / n_comb
        return dict(stat=obs, p=ge / n_comb, p_min=p_min, n_perm=n_comb, exact=True, n_a=na, n_b=n - na)
    rng = rng if rng is not None else np.random.default_rng(RNG_SEED)
    ge = 0
    for _ in range(int(n_random)):
        sel = np.zeros(n, dtype=bool)
        sel[rng.permutation(n)[:na]] = True
        ge += stat_for(sel) >= obs - tol
    return dict(stat=obs, p=(ge + 1) / (n_random + 1), p_min=1.0 / (n_random + 1), n_perm=int(n_random), exact=False,
                n_a=na, n_b=n - na)


def fit_unit_mean_ols(
    df: pd.DataFrame,
    outcome: str,
    unit_col: str = "stack",
    *,
    ref: str = REF,
    conds: Sequence[str] = CONDS,
    weight_col: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    """OLS on one row per unit (stack or gel): unit mean of `outcome` ~ condition (treatment coding vs `ref`).

    Residual df = n_units - n_conditions. Returns per-contrast rows (coef, se, t, p, t-based 95% CI, Holm-adjusted p
    across the condition contrasts) and an info dict (omnibus F p-value, Kruskal-Wallis p on unit means, n units)."""
    d = df[[unit_col, "condition", outcome] + ([weight_col] if weight_col else [])].dropna(subset=[outcome]).copy()
    d["condition"] = d["condition"].astype(str)
    if weight_col:
        d["_wy"] = d[outcome] * d[weight_col]
        g = d.groupby(unit_col, observed=True).agg(condition=("condition", "first"), _wy=("_wy", "sum"),
                                                     _w=(weight_col, "sum"), n_cells=(outcome, "size"))
        g["y"] = g["_wy"] / g["_w"]
    else:
        g = d.groupby(unit_col, observed=True).agg(condition=("condition", "first"), y=(outcome, "mean"),
                                                     n_cells=(outcome, "size"))
    g = g.reset_index()
    present = [c for c in conds if c in set(g["condition"])]
    info = dict(outcome=outcome, unit=unit_col, n_units=int(len(g)), n_conditions=len(present), f_p=np.nan, kw_p=np.nan,
                df_resid=np.nan)
    rows = []
    if ref not in present or len(present) < 2 or len(g) <= len(present):
        return pd.DataFrame(rows), info
    g["condition"] = pd.Categorical(g["condition"], categories=present)
    res = smf.ols(f"y ~ C(condition, Treatment('{ref}'))", data=g).fit()
    df_r = float(res.df_resid)
    tcrit = float(t_dist.ppf(0.975, df_r))
    info.update(f_p=float(res.f_pvalue), df_resid=df_r)
    grp = [g.loc[g["condition"] == c, "y"].to_numpy() for c in present]
    info["kw_p"] = _kruskal_p(grp)
    for c in present:
        if c == ref:
            continue
        term = f"C(condition, Treatment('{ref}'))[T.{c}]"
        coef, se = float(res.params[term]), float(res.bse[term])
        rows.append(dict(outcome=outcome, unit=unit_col, contrast=f"{c} vs {ref}", condition=c, coef=coef, se=se,
                         t=float(res.tvalues[term]), df_resid=df_r, p=float(res.pvalues[term]),
                         ci_lo=coef - tcrit * se, ci_hi=coef + tcrit * se,
                         n_units_cond=int((g["condition"] == c).sum()), n_units_ref=int((g["condition"] == ref).sum()),
                         ref_mean=float(g.loc[g["condition"] == ref, "y"].mean()),
                         cond_mean=float(g.loc[g["condition"] == c, "y"].mean())))
    out = pd.DataFrame(rows)
    out["p_holm"] = holm_adjust(out["p"].to_numpy())
    out["f_p"] = info["f_p"]
    out["kw_p_unit_means"] = info["kw_p"]
    return out, info


def set_partitions(items: Sequence, k: int):
    """Every partition of `items` into exactly k non-empty, unlabelled blocks (Stirling number S(n, k) of them)."""
    items = list(items)
    if k == 1:
        if items:
            yield [items]
        return
    if len(items) < k:
        return
    first, rest = items[0], items[1:]
    for p in set_partitions(rest, k - 1):  # `first` alone in a block
        yield [[first], *p]
    for p in set_partitions(rest, k):  # `first` joins one of the k blocks
        for i in range(len(p)):
            yield [*p[:i], [first, *p[i]], *p[i + 1:]]


def _assignment_key(blocks_by_cond: Mapping[str, Sequence[Sequence[str]]]) -> str:
    """Canonical text of a field-to-gel assignment, e.g. 'E:E-1+E-2|E-3 VH:VH-1|VH-2+VH-3'."""
    return " ".join(f"{c}:" + "|".join(sorted("+".join(sorted(b)) for b in blocks)) for c, blocks in blocks_by_cond.items())


def _pooled_mean(total: float, n: float) -> float:
    return float(total) / float(n) if n > 0 else np.nan


def gel_assignment_bounds(
    unit_values: pd.DataFrame,
    gels_per_condition: int,
    *,
    candidate: Mapping[str, str] | None = None,
    ref: str = REF,
    conds: Sequence[str] = CONDS,
    max_assignments: int = 200_000,
    rng: np.random.Generator | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Gel-level condition OLS under every possible field-to-gel assignment when each condition had
    `gels_per_condition` gels but which field came from which gel is unknown.

    unit_values: one row per (stack, outcome) with columns stack, condition, outcome, sum, n (sum and count of the
    cell values in that stack). Each assignment pools the stacks of a gel (gel mean = mean over its cells, as
    fit_unit_mean_ols with unit = gel would) and fits gel mean ~ condition (residual df = n_gels - n_conditions),
    reporting each contrast's coefficient, p and Holm p (across the contrasts of the outcome) and the omnibus F p.
    More than `max_assignments` assignments are sampled at random. `candidate` (stack -> gel id) marks one
    hypothesised assignment. Returns (per-assignment long table, summary per outcome x contrast)."""
    from scipy.stats import f as f_dist

    present = [c for c in conds if c in set(unit_values["condition"])]
    stacks = {c: sorted(unit_values.loc[unit_values["condition"] == c, "stack"].unique()) for c in present}
    k = int(gels_per_condition)
    if ref not in present or k < 2 or any(len(s) < k for s in stacks.values()):
        return pd.DataFrame(), pd.DataFrame()
    parts = {c: list(set_partitions(stacks[c], k)) for c in present}
    sizes = [len(parts[c]) for c in present]
    n_all = int(np.prod(sizes, dtype=float))
    if n_all <= max_assignments:
        idx = np.array(list(itertools.product(*[range(s) for s in sizes])), dtype=int)
        sampled = False
    else:
        rng = rng or np.random.default_rng(RNG_SEED)
        idx = np.column_stack([rng.integers(0, s, max_assignments) for s in sizes])
        sampled = True
    cand_row = None
    if candidate:
        want = _assignment_key({c: [[s for s in stacks[c] if candidate.get(s) == g]
                                    for g in sorted({candidate.get(s) for s in stacks[c]})] for c in present})
        keys = [_assignment_key({c: parts[c][j] for c, j in zip(present, row, strict=True)}) for row in idx]
        hits = [i for i, kk in enumerate(keys) if kk == want]
        cand_row = hits[0] if hits else None
    else:
        keys = None

    # fixed design: k gels per condition in condition order
    gel_cond = [c for c in present for _ in range(k)]
    X = np.zeros((len(gel_cond), len(present)))
    X[:, 0] = 1.0
    for i, c in enumerate(gel_cond):
        if c != ref:
            X[i, 1 + [cc for cc in present if cc != ref].index(c)] = 1.0
    n_g, n_p = X.shape
    dfr = n_g - n_p
    XtXi = np.linalg.inv(X.T @ X)
    H = XtXi @ X.T
    contrasts = [c for c in present if c != ref]

    long_rows, summ_rows = [], []
    for o, d in unit_values.groupby("outcome", sort=False):
        d = d.set_index("stack")
        cols = []
        for c_i, c in enumerate(present):
            # gel means of every partition of this condition: (n_partitions, k)
            gm = np.array([[_pooled_mean(d.loc[list(b), "sum"].sum(), d.loc[list(b), "n"].sum()) for b in part]
                           for part in parts[c]])
            cols.append(gm[idx[:, c_i]])
        Y = np.concatenate(cols, axis=1)  # (A, n_gels), gels in condition order
        B = Y @ H.T
        resid = Y - B @ X.T
        rss = (resid ** 2).sum(axis=1)
        s2 = rss / dfr
        se = np.sqrt(np.outer(s2, np.diag(XtXi)))
        with np.errstate(divide="ignore", invalid="ignore"):
            tt = B / se
            pv = 2 * t_dist.sf(np.abs(tt), dfr)
            rss0 = ((Y - Y.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
            fp = f_dist.sf(((rss0 - rss) / (n_p - 1)) / s2, n_p - 1, dfr)
        holm = np.vstack([holm_adjust(row) for row in pv[:, 1:]])
        for j, c in enumerate(contrasts):
            coef, p, ph = B[:, 1 + j], pv[:, 1 + j], holm[:, j]
            long_rows.append(pd.DataFrame(dict(assignment_id=np.arange(len(idx)), outcome=o, condition=c, coef=coef,
                                               p=p, p_holm=ph, f_p=fp)))
            summ = dict(outcome=o, condition=c, contrast=f"{c} vs {ref}", gels_per_condition=k, df_resid=dfr,
                        n_assignments=len(idx), n_assignments_total=n_all, sampled=sampled,
                        coef_min=float(np.nanmin(coef)), coef_median=float(np.nanmedian(coef)), coef_max=float(np.nanmax(coef)),
                        p_min=float(np.nanmin(p)), p_median=float(np.nanmedian(p)), p_max=float(np.nanmax(p)),
                        frac_p_lt_05=float(np.nanmean(p < 0.05)), p_holm_median=float(np.nanmedian(ph)),
                        p_holm_max=float(np.nanmax(ph)), frac_holm_lt_05=float(np.nanmean(ph < 0.05)))
            if cand_row is not None:
                summ.update(candidate_coef=float(coef[cand_row]), candidate_p=float(p[cand_row]),
                            candidate_p_holm=float(ph[cand_row]))
            summ_rows.append(summ)
    per = pd.concat(long_rows, ignore_index=True) if long_rows else pd.DataFrame()
    if keys is None:
        keys = [_assignment_key({c: parts[c][j] for c, j in zip(present, row, strict=True)}) for row in idx]
    if not per.empty:
        per["assignment"] = per["assignment_id"].map(dict(enumerate(keys)))
        per["is_candidate"] = per["assignment_id"] == cand_row if cand_row is not None else False
    return per, pd.DataFrame(summ_rows)


def stack_sums(df: pd.DataFrame, outcomes: Sequence[str], outcome_names: Mapping[str, str] | None = None,
               *, equal_fields: bool = False) -> pd.DataFrame:
    """(stack, condition, outcome, sum, n) of each outcome's non-missing cell values, for gel_assignment_bounds.

    equal_fields=True returns (field mean, 1) instead, so a gel mean is the mean of its field means (every field
    weighted equally) rather than the mean over its pooled cells."""
    rows = []
    for o in outcomes:
        if o not in df.columns:
            continue
        d = df[["stack", "condition", o]].dropna(subset=[o])
        g = d.groupby("stack", observed=True).agg(condition=("condition", "first"), sum=(o, "sum"), n=(o, "size")).reset_index()
        g["condition"] = g["condition"].astype(str)
        g["outcome"] = (outcome_names or {}).get(o, o)
        if equal_fields:
            g["sum"], g["n"] = g["sum"] / g["n"], 1
        rows.append(g)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["stack", "condition", "outcome", "sum", "n"])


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


WHOLE_EXCLUDE = "too_small|single_plane|low_signal"


def _meta_value(meta: dict, key: str, acq_idx: int | None = None) -> float:
    """Metadata scalar with fallback to the legacy `acquisition` list (laser % of sequence `acq_idx`)."""
    if meta.get(key) is not None:
        try:
            return float(meta[key])
        except (TypeError, ValueError):
            return np.nan
    if acq_idx is None:
        return np.nan
    acq = meta.get("acquisition") or (meta.get("source_run_metadata") or {}).get("acquisition") or []
    if len(acq) > acq_idx and acq[acq_idx].get("laser_pct"):
        return float(acq[acq_idx]["laser_pct"][0])
    return np.nan


def _flag_set(s) -> set[str]:
    return {f for f in str(s if isinstance(s, str) else "").split(";") if f}


def depth_column(df: pd.DataFrame) -> str:
    """Height covariate: z_from_bottom_um (orientation-corrected) when available, else array-order z_um."""
    if "z_from_bottom_um" in df.columns and df["z_from_bottom_um"].notna().all():
        return "z_from_bottom_um"
    return "z_um"


def attach_spatial_covariates(
    run_dir: Path,
    cel: pd.DataFrame,
    gel_map: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Edge-corrected local/shell densities, nucleated-neighbour mask contact, containment weights, and per-stack
    acquisition/exclusion diagnostics."""
    df = cel.copy().reset_index(drop=True)
    df["condition"] = pd.Categorical(df["condition"].astype(str), categories=CONDS, ordered=True)

    meta_files = sorted((run_dir / "run_metadata").glob("*.json"))
    all_pts_by_stack: dict[str, np.ndarray] = {}
    dims_by_stack: dict[str, tuple[float, float, float]] = {}
    half_vox_by_stack: dict[str, tuple[float, float, float]] = {}
    touches_cell = np.zeros(len(df), dtype=int)
    n_touching = np.zeros(len(df), dtype=int)
    n_touching_any = np.zeros(len(df), dtype=int)
    stack_rows = []
    zcut_rows = []

    for mf in meta_files:
        meta = json.loads(mf.read_text())
        st = meta["stack"]
        cond = stack_condition(st)
        feat_path = run_dir / "features" / f"{st}_cells.csv"
        mask_path = run_dir / "masks" / f"{st}_cells.tif"
        if not feat_path.exists() or not mask_path.exists():
            raise FileNotFoundError(f"Missing features or mask for stack {st}: {feat_path}, {mask_path}")

        raw_cells = pd.read_csv(feat_path)
        flags = raw_cells["qc_flags"].fillna("")
        # a "nucleated cell" neighbour: >= 1 whole nucleus and itself not a fragment / dim / single-plane object
        # (border- or z-cut cells still count: they are physically present)
        nucleated = (raw_cells["n_nuclei"] >= 1) & ~flags.str.contains(WHOLE_EXCLUDE)
        valid_nuc = raw_cells[raw_cells["n_nuclei"] >= 1]
        all_pts_by_stack[st] = valid_nuc[["x_um", "y_um", "z_um"]].to_numpy(dtype=float)
        nucleated_ids = set(raw_cells.loc[nucleated, "label"].astype(int))

        lbl = tifffile.imread(mask_path)
        nz, ny, nx = lbl.shape
        dx = float(meta["dx_um"])
        dy = float(meta.get("dy_um", dx))
        dz = float(meta["dz_um"])
        dims_by_stack[st] = (nx * dx, ny * dy, nz * dz)
        half_vox_by_stack[st] = (0.5 * dx, 0.5 * dy, 0.5 * dz)  # regionprops centroids sit at voxel centres i * s

        adj = _compute_6conn_mask_adjacency(lbl)
        for i in df.index[df["stack"] == st]:
            nbrs = adj.get(int(df.at[i, "label"]), set())
            n_touching_any[i] = len(nbrs)
            n_touching[i] = sum(1 for v in nbrs if v in nucleated_ids)
            touches_cell[i] = int(n_touching[i] > 0)

        # z-end truncation: eligible = nucleated cells that would be PASS but for z_end_cut. This is the same set as
        # segment_lif_3d.py summary `frac_nucleated_cells_z_end_cut` (whole, xy-interior, not oversized, nucleated).
        fl = flags.map(_flag_set)
        eligible = (raw_cells["n_nuclei"] >= 1) & fl.map(lambda s: not (s - {"z_end_cut"}))
        zc = eligible & fl.map(lambda s: "z_end_cut" in s)
        zrow = dict(condition=cond, stack=st, n_eligible=int(eligible.sum()), n_z_end_cut=int(zc.sum()),
                    frac_z_end_cut=float(zc.sum() / eligible.sum()) if eligible.sum() else np.nan, depth_um=nz * dz)
        if {"touches_z_lo", "touches_z_hi"} <= set(raw_cells.columns):
            zrow["n_z_cut_lo"] = int((zc & raw_cells["touches_z_lo"].astype(bool)).sum())
            zrow["n_z_cut_hi"] = int((zc & raw_cells["touches_z_hi"].astype(bool)).sum())
        zcut_rows.append(zrow)

        fov_area_mm2 = (nx * dx / 1000.0) * (ny * dy / 1000.0)
        fov_depth_um = nz * dz
        fov_vol_mm3 = fov_area_mm2 * (fov_depth_um / 1000.0)
        n_all = int(len(valid_nuc))
        n_pass = int((df["stack"] == st).sum())
        stack_rows.append(
            dict(
                condition=cond,
                stack=st,
                gel=gel_map.get(st, cond),
                nx=int(nx),
                ny=int(ny),
                nz=int(nz),
                dx_um=dx,
                dz_um=dz,
                fov_area_mm2=fov_area_mm2,
                fov_depth_um=fov_depth_um,
                fov_vol_mm3=fov_vol_mm3,
                nuc_laser_pct=_meta_value(meta, "laser_405_pct", 0),
                act_laser_pct=_meta_value(meta, "laser_561_pct", 1),
                hyd_gain_master=_meta_value(meta, "hyd_gain_master"),
                z_reversed=meta.get("z_reversed", np.nan),
                stage_x_mm=_meta_value(meta, "stage_x_mm"),
                stage_y_mm=_meta_value(meta, "stage_y_mm"),
                n_cells_pass=n_pass,
                n_cells_all_nuc=n_all,
                stack_density_mm2=n_all / fov_area_mm2,
                stack_density_mm3=n_all / fov_vol_mm3,
            )
        )

    fov_df = pd.DataFrame(stack_rows)
    fov_df["condition"] = pd.Categorical(fov_df["condition"], categories=CONDS, ordered=True)
    fov_df = fov_df.sort_values(["condition", "stack"]).reset_index(drop=True)
    zcut_df = pd.DataFrame(zcut_rows)
    zcut_df["condition"] = pd.Categorical(zcut_df["condition"], categories=CONDS, ordered=True)
    zcut_df = zcut_df.sort_values(["condition", "stack"]).reset_index(drop=True)

    r_in, r_mid, r_out = SHELL_EDGES_UM
    v_in = {r: np.zeros(len(df), dtype=float) for r in SHELL_EDGES_UM}
    counts = {r: np.zeros(len(df), dtype=float) for r in SHELL_EDGES_UM}
    nn1 = np.full(len(df), np.nan, dtype=float)
    w_z = np.ones(len(df), dtype=float)
    w_xy = np.ones(len(df), dtype=float)
    has_bbox_xy = {"bbox_x_extent_um", "bbox_y_extent_um"} <= set(df.columns)

    for st, idx in df.groupby("stack", observed=True).groups.items():
        idx = np.asarray(idx)
        pts_pass = df.loc[idx, ["x_um", "y_um", "z_um"]].to_numpy(dtype=float)
        pts_all = all_pts_by_stack[st]
        lx, ly, lz = dims_by_stack[st]
        hx, hy, hz = half_vox_by_stack[st]
        tree = cKDTree(pts_all)
        for r in SHELL_EDGES_UM:
            counts[r][idx] = [max(0, len(c) - 1) for c in tree.query_ball_point(pts_pass, r=r)]
        if len(pts_all) >= 2:
            dists, _ = tree.query(pts_pass, k=2)
            nn1[idx] = dists[:, 1]
        for k_i, row_i in enumerate(idx):
            ctr = (pts_pass[k_i, 0] + hx, pts_pass[k_i, 1] + hy, pts_pass[k_i, 2] + hz)
            for r in SHELL_EDGES_UM:
                v_in[r][row_i] = sphere_box_volume(ctr, r, (lx, ly, lz))
        w_z[idx] = containment_weight(df.loc[idx, "z_extent_um"].to_numpy(dtype=float), lz)
        if has_bbox_xy:
            bx = df.loc[idx, "bbox_x_extent_um"].to_numpy(dtype=float)
            by = df.loc[idx, "bbox_y_extent_um"].to_numpy(dtype=float)
            w_xy[idx] = 1.0 / np.maximum(((lx - bx) / lx) * ((ly - by) / ly), 0.05)

    um3_to_mm3 = 1e-9
    ball = {r: (4.0 / 3.0) * np.pi * r ** 3 for r in SHELL_EDGES_UM}
    df["local_nbr_75um"] = counts[r_mid]
    df["local_density_kmm3"] = (counts[r_mid] / (ball[r_mid] * um3_to_mm3)) / 1000.0
    df["fov_sph_vol_frac"] = v_in[r_mid] / ball[r_mid]
    df["true_local_dens_mm3"] = counts[r_mid] / np.maximum(v_in[r_mid] * um3_to_mm3, 1e-12)
    df["n_0_30"] = counts[r_in]
    df["n_30_75"] = np.maximum(0.0, counts[r_mid] - counts[r_in])
    df["n_75_150"] = np.maximum(0.0, counts[r_out] - counts[r_mid])
    df["shell_frac_0_30"] = v_in[r_in] / ball[r_in]
    df["shell_frac_30_75"] = (v_in[r_mid] - v_in[r_in]) / (ball[r_mid] - ball[r_in])
    df["shell_frac_75_150"] = (v_in[r_out] - v_in[r_mid]) / (ball[r_out] - ball[r_mid])
    df["dens_0_30_mm3"] = df["n_0_30"] / np.maximum(v_in[r_in] * um3_to_mm3, 1e-12)
    df["dens_30_75_mm3"] = df["n_30_75"] / np.maximum((v_in[r_mid] - v_in[r_in]) * um3_to_mm3, 1e-12)
    df["dens_75_150_mm3"] = df["n_75_150"] / np.maximum((v_in[r_out] - v_in[r_mid]) * um3_to_mm3, 1e-12)
    df["touches_cell"] = touches_cell
    df["n_touching_masks"] = n_touching
    df["n_touching_any"] = n_touching_any
    df["touches_any_mask"] = (n_touching_any > 0).astype(int)
    df["nn1_um"] = nn1
    df["w_ml_z"] = w_z
    df["w_ml_xy"] = w_xy
    df["w_ml"] = w_z * w_xy
    df["gel"] = df["stack"].map(lambda s: gel_map.get(s, stack_condition(s)))
    df = df.merge(fov_df[["stack", "fov_depth_um", "stack_density_mm2", "stack_density_mm3"]], on="stack", how="left")

    dcol = depth_column(df)
    df["depth_source"] = dcol

    def zs(s: pd.Series) -> pd.Series:
        return (s - s.mean()) / s.std(ddof=1)

    df["local_density_z"] = zs(df["local_nbr_75um"])
    df["true_local_dens_z"] = zs(df["true_local_dens_mm3"])
    df["n_touch_z"] = zs(df["n_touching_masks"])
    df["act_snr_z"] = zs(df["act_snr"])
    df["stack_density_z"] = zs(df["stack_density_mm3"])
    df["z_depth_z"] = zs(df[dcol])
    df["log_ar_xy"] = np.log(df["aspect_ratio_xy"])
    return df, fov_df, zcut_df


# ---------------------------------------------------------------------------
# 2B. Tail fractions beyond fixed and E-anchored (mean ± 1.5 SD) thresholds
# ---------------------------------------------------------------------------

def compute_tail_fractions(df: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute per-stack and per-condition fractions beyond fixed and mu_E +/- 1.5 SD_E thresholds."""
    df = df.copy()
    e_sub = df[df["condition"] == "E"]

    # Raw solidity/sphericity are capped by voxelization in a size-dependent way, so a fixed 0.70 cut on the raw scale
    # means different things for small and large cells. The *_rel specs (value / digitized-sphere ceiling) are the
    # size-adjusted versions; they get only the E-anchored rule (no fixed cut is defined on that scale).
    specs = [
        ("solidity_3d", "lt", 0.70, "Solidity < 0.70 (raw, digitization-capped)"),
        ("circularity_2d", "lt", 0.70, "Circularity < 0.70"),
        ("aspect_ratio_xy", "gt", 1.75, "Aspect Ratio XY > 1.75"),
        ("sphericity_3d", "lt", 0.70, "Sphericity < 0.70 (raw, digitization-capped)"),
        ("solidity_rel", "lt", None, None),
        ("sphericity_rel", "lt", None, None),
    ]
    specs = [s for s in specs if s[0] in df.columns and df[s[0]].notna().any()]

    rules = []
    for col, direction, fixed_thr, label in specs:
        if fixed_thr is not None:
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
    # Holm across the non-reference contrasts of each rule (exact Mann-Whitney on stack fractions)
    cond_df["p_stack_vs_E_holm"] = np.nan
    for _, g in cond_df.groupby("rule"):
        nonref = g.index[g["condition"] != REF]
        cond_df.loc[nonref, "p_stack_vs_E_holm"] = holm_adjust(cond_df.loc[nonref, "p_stack_vs_E"].to_numpy())
    cond_df["condition"] = pd.Categorical(cond_df["condition"], categories=CONDS, ordered=True)
    return df, stack_df, cond_df


# ---------------------------------------------------------------------------
# 2C. Pooled Gaussian mixtures (K = 1..5) and the two-component descriptive summary
# ---------------------------------------------------------------------------

GMM_K_RANGE = (1, 2, 3, 4, 5)


def fit_pooled_gmm(
    df: pd.DataFrame,
    rng: np.random.Generator,
    unit_col: str = "stack",
) -> tuple[pd.DataFrame, dict, pd.DataFrame, pd.DataFrame]:
    """Fit pooled GMMs (K = 1..5) on standardized (solidity_3d, circularity_2d, log_ar_xy) and report the BIC-selected K
    (plus the same scan with size-adjusted solidity_rel as a sensitivity check).

    The K = 2 fit is kept only as a two-component descriptive summary (rounded vs protrusive/elongated); a BIC gain of
    K = 2 over K = 1 is not evidence of discrete states (bounded, skewed features also produce it)."""
    df = df.copy()
    feat_cols = ["solidity_3d", "circularity_2d", "log_ar_xy"]
    scaler = StandardScaler()
    X_z = scaler.fit_transform(df[feat_cols].to_numpy(dtype=float))

    ic_table = {}
    models = {}
    for k in GMM_K_RANGE:
        gm = GaussianMixture(n_components=k, covariance_type="full", n_init=50, random_state=RNG_SEED)
        gm.fit(X_z)
        models[k] = gm
        ic_table[f"k{k}"] = dict(bic=float(gm.bic(X_z)), aic=float(gm.aic(X_z)), log_likelihood=float(gm.score(X_z) * len(X_z)),
                                 n_params=int(gm._n_parameters()), converged=bool(gm.converged_))
    bic_k = min(GMM_K_RANGE, key=lambda k: ic_table[f"k{k}"]["bic"])
    aic_k = min(GMM_K_RANGE, key=lambda k: ic_table[f"k{k}"]["aic"])

    # Sensitivity: the same K scan with size-adjusted solidity (solidity_rel = value / digitized-sphere ceiling)
    sens_rel = None
    if "solidity_rel" in df.columns and df["solidity_rel"].notna().all():
        X_rel = StandardScaler().fit_transform(df[["solidity_rel", "circularity_2d", "log_ar_xy"]].to_numpy(dtype=float))
        bic_rel = {}
        for k in GMM_K_RANGE:
            gm_r = GaussianMixture(n_components=k, covariance_type="full", n_init=50, random_state=RNG_SEED).fit(X_rel)
            bic_rel[f"k{k}"] = float(gm_r.bic(X_rel))
        sens_rel = dict(features=["solidity_rel", "circularity_2d", "log_ar_xy"], bic=bic_rel,
                        bic_selected_k=int(min(GMM_K_RANGE, key=lambda k: bic_rel[f"k{k}"])))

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
        bic_selected_k=int(bic_k),
        aic_selected_k=int(aic_k),
        delta_bic_1_to_2=float(ic_table["k1"]["bic"] - ic_table["k2"]["bic"]),
        delta_bic_2_to_3=float(ic_table["k2"]["bic"] - ic_table["k3"]["bic"]),
        two_component_note="two-component summary, not evidence of discrete states",
        protrusive_component_index=prot_idx,
        components=comp_stats,
        shape_pc1_explained_var=float(pca.explained_variance_ratio_[0]),
        shape_pc1_loadings={
            "neg_solidity_3d": float(loadings[0]),
            "neg_circularity_2d": float(loadings[1]),
            "log_ar_xy": float(loadings[2]),
        },
        sensitivity_solidity_rel=sens_rel,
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
    # unit-level (stack or gel) test of the protrusive weight across conditions: OLS on unit means
    ols_w, ols_info = fit_unit_mean_ols(df, "p_protrusive", unit_col)
    gmm_cond_df["p_unit_ols_F"] = ols_info["f_p"]
    gmm_cond_df["unit"] = unit_col
    gmm_cond_df = gmm_cond_df.merge(
        ols_w[["condition", "p", "p_holm"]].rename(columns={"p": "p_unit_ols_vs_E", "p_holm": "p_unit_ols_vs_E_holm"}),
        on="condition", how="left")
    p_mw = gmm_cond_df["condition"] != REF
    gmm_cond_df["p_stack_vs_E_holm"] = np.nan
    gmm_cond_df.loc[p_mw, "p_stack_vs_E_holm"] = holm_adjust(gmm_cond_df.loc[p_mw, "p_stack_vs_E"].to_numpy())
    gmm_cond_df["condition"] = pd.Categorical(gmm_cond_df["condition"], categories=CONDS, ordered=True)
    gmm_info["unit_ols_F_p_protrusive"] = float(ols_info["f_p"])
    gmm_info["unit_kw_p_protrusive"] = float(ols_info["kw_p"])
    return df, gmm_info, gmm_stack_df, gmm_cond_df


# ---------------------------------------------------------------------------
# 2D. Hierarchical mixed-effects models & EMMs
# ---------------------------------------------------------------------------

def _fit_mixedlm_robust(formula: str, data: pd.DataFrame, group_col: str = "stack"):
    """Fit MixedLM trying REML then ML with several optimizers; warnings are captured (not suppressed) per attempt.

    Returns (result, info) with info = {reml, method, warnings: [...] of the returned fit, n_attempts}."""
    attempts = 0
    last = None
    for reml_flag in (True, False):
        for method in ("powell", "lbfgs", "nm"):
            attempts += 1
            with warnings.catch_warnings(record=True) as wlist:
                warnings.simplefilter("always")
                md = smf.mixedlm(formula, data, groups=data[group_col])
                res = md.fit(reml=reml_flag, method=method)
            msgs = sorted({f"{w.category.__name__}: {str(w.message).splitlines()[0][:120]}" for w in wlist})
            last = (res, dict(reml=reml_flag, method=method, warnings=msgs, n_attempts=attempts))
            if res.converged and np.all(np.isfinite(res.fe_params)) and np.all(np.isfinite(res.bse_fe)):
                return last
    return last


def _is_boundary(re_var: float, resid_var: float) -> bool:
    icc = re_var / (re_var + resid_var) if (re_var + resid_var) > 0 else 0.0
    return bool(re_var < 1e-3 * resid_var or icc < 0.01)


def _run_mixedlm_suite(
    data: pd.DataFrame,
    outcomes: list[str],
    model_specs: list[tuple[str, str]],
    group_col: str = "stack",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """MixedLM (random intercept per `group_col`) across outcomes & specs: Wald and t(df = n_groups - n_conditions)
    inference, Holm across the condition contrasts of each outcome x model, captured warnings, boundary flags, EMMs."""
    n_groups = int(data[group_col].nunique())
    n_conds = int(data["condition"].astype(str).nunique())
    df_conserv = max(1, n_groups - n_conds)
    t_crit = float(t_dist.ppf(0.975, df=df_conserv))

    me_rows = []
    emm_rows = []
    for out in outcomes:
        if out not in data.columns or data[out].notna().sum() < n_groups + 2:
            continue
        d_out = data.dropna(subset=[out])
        for m_name, rhs in model_specs:
            res, info = _fit_mixedlm_robust(f"{out} ~ {rhs}", d_out, group_col)
            re_var = float(res.cov_re.iloc[0, 0])
            resid_var = float(res.scale)
            icc = re_var / (re_var + resid_var) if (re_var + resid_var) > 0 else 0.0
            resid_kurt = float(pd.Series(res.resid).kurtosis())
            fe = res.fe_params
            se = res.bse_fe
            ci = res.conf_int()
            boundary = _is_boundary(re_var, resid_var)

            block = []
            for term in fe.index:
                clean_term = term.replace(f"{COND_TERM}[T.", "cond_").rstrip("]")
                coef = float(fe[term])
                se_v = float(se[term])
                t_val = float(res.tvalues[term])
                p_wald = float(res.pvalues[term])
                p_t_cons = float(2.0 * (1.0 - t_dist.cdf(abs(t_val), df=df_conserv)))
                block.append(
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
                        re_var_group=re_var,
                        resid_var=resid_var,
                        icc=float(icc),
                        resid_kurt=resid_kurt,
                        converged=bool(res.converged),
                        boundary_re=boundary,
                        fit_reml=bool(info["reml"]),
                        fit_method=info["method"],
                        n_fit_attempts=int(info["n_attempts"]),
                        fit_warnings=" | ".join(info["warnings"]),
                        n_fit_warnings=len(info["warnings"]),
                        group_col=group_col,
                        n_groups=n_groups,
                        n_obs=int(res.nobs),
                    )
                )
            cond_idx = [i for i, r in enumerate(block) if r["term"].startswith("cond_")]
            adj = holm_adjust([block[i]["p_t_conserv"] for i in cond_idx])
            for i, pa in zip(cond_idx, adj, strict=True):
                block[i]["p_t_holm"] = float(pa)
            me_rows.extend(block)

            cov_fe = res.cov_params().loc[fe.index, fe.index].to_numpy(dtype=float)
            for cond in CONDS:
                t_key = f"{COND_TERM}[T.{cond}]"
                if cond != REF and t_key not in fe.index:
                    continue
                vec = np.zeros(len(fe), dtype=float)
                vec[0] = 1.0
                if cond != REF:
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


def compute_isolated_vs_touching_summary(df: pd.DataFrame, rng: np.random.Generator, unit_col: str = "stack") -> pd.DataFrame:
    """Morphology of isolated vs touching cells by condition, under the primary contact definition (nucleated-cell
    neighbours, `touches_cell`) and the legacy any-mask definition (`touches_any_mask`) for comparison."""
    rows = []
    for contact_def, col in [("nucleated_neighbour", "touches_cell"), ("any_mask", "touches_any_mask")]:
        if col not in df.columns:
            continue
        for touch_flag, group_label in [(0, "isolated"), (1, "touching")]:
            sub_g = df[df[col] == touch_flag]
            for cond in CONDS:
                c_df = sub_g[sub_g["condition"] == cond]
                per_unit = c_df.groupby(unit_col, observed=True).size()
                lo_w, hi_w = _cluster_bootstrap_mean_ci(c_df, "p_protrusive", rng)
                rows.append(
                    dict(
                        contact_def=contact_def,
                        contact_state=group_label,
                        touches_cell=touch_flag,
                        condition=cond,
                        n_cells=int(len(c_df)),
                        frac_of_condition_cells=float(len(c_df) / max(1, int((df["condition"] == cond).sum()))),
                        n_stacks=int(c_df["stack"].nunique()),
                        min_cells_per_stack=int(per_unit.min()) if len(per_unit) else 0,
                        max_cells_per_stack=int(per_unit.max()) if len(per_unit) else 0,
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


CELL_OUTCOMES = [
    "solidity_3d",
    "solidity_rel",
    "circularity_2d",
    "aspect_ratio_xy",
    "log_ar_xy",
    "sphericity_3d",
    "sphericity_rel",
    "p_protrusive",
    "shape_pc1",
    "z_to_xy_ratio",
    "z_to_xy_rel_nucleus",
    "eq_diam_um",
]
MODEL_SPECS = [
    ("unadjusted", COND_TERM),
    ("adj_true_density_z", f"{COND_TERM} + true_local_dens_z + z_depth_z"),
    ("adj_density_touch_z", f"{COND_TERM} + true_local_dens_z + n_touch_z + z_depth_z"),
    ("adj_density_touch_snr_z", f"{COND_TERM} + true_local_dens_z + n_touch_z + act_snr_z + z_depth_z"),
    ("adj_stack_density_z", f"{COND_TERM} + stack_density_z + z_depth_z"),
]
MODEL_ROLE = {
    "unadjusted": "secondary (cell-level MixedLM)",
    "adj_true_density_z": "secondary: adjusts local density + height (density may itself be condition-dependent)",
    "adj_density_touch_z": "sensitivity: adjusts post-treatment, outcome-linked mask contact (mediator), not confound removal",
    "adj_density_touch_snr_z": "sensitivity: adds per-mask actin SNR (post-treatment), not confound removal",
    "adj_stack_density_z": "secondary: adjusts stack density + height",
}


def fit_mixed_effects_models(
    df: pd.DataFrame,
    rng: np.random.Generator,
    unit_col: str = "stack",
) -> dict[str, pd.DataFrame]:
    """Primary unit-mean OLS, secondary MixedLM (full and isolated cells), and logistic GEE / Bayesian GLMM."""
    outcomes = [o for o in CELL_OUTCOMES if o in df.columns]

    # Primary: one row per unit (stack, or gel when every condition has >= 2 gels)
    ols_parts = [fit_unit_mean_ols(df, o, unit_col)[0] for o in outcomes]
    ols_df = pd.concat([p for p in ols_parts if not p.empty], ignore_index=True)
    ols_df["model"] = "unit_mean_ols"

    me_df, emm_df = _run_mixedlm_suite(df, outcomes, MODEL_SPECS, group_col=unit_col)
    me_df["model_role"] = me_df["model"].map(MODEL_ROLE)

    # Isolated cells only: no 6-connected contact with any nucleated cell mask
    iso = df[df["touches_cell"] == 0].copy()
    iso["true_local_dens_z"] = (iso["true_local_dens_mm3"] - iso["true_local_dens_mm3"].mean()) / iso["true_local_dens_mm3"].std(ddof=1)
    dcol = str(df["depth_source"].iloc[0]) if "depth_source" in df.columns else "z_um"
    iso["z_depth_z"] = (iso[dcol] - iso[dcol].mean()) / iso[dcol].std(ddof=1)
    iso_outcomes = [o for o in ["solidity_3d", "circularity_2d", "aspect_ratio_xy", "p_protrusive", "shape_pc1", "z_to_xy_ratio"]
                    if o in iso.columns]
    iso_specs = [
        ("unadjusted", COND_TERM),
        ("adj_true_density_z", f"{COND_TERM} + true_local_dens_z + z_depth_z"),
    ]
    me_iso_df, _ = _run_mixedlm_suite(iso, iso_outcomes, iso_specs, group_col=unit_col)
    iso_ols_parts = [fit_unit_mean_ols(iso, o, unit_col)[0] for o in iso_outcomes]
    ols_iso_df = pd.concat([p for p in iso_ols_parts if not p.empty], ignore_index=True)
    ols_iso_df["model"] = "unit_mean_ols_isolated"
    iso_touch_df = compute_isolated_vs_touching_summary(df, rng, unit_col)

    # Binary protrusive state (two-component dichotomy): GEE with small-sample (Mancl-DeRouen) SEs + Bayesian GLMM
    n_clusters = int(df[unit_col].nunique())
    gee_cov = "bias_reduced" if n_clusters < 50 else "robust"
    log_rows = []
    for m_tag, rhs in [
        ("adj_true_density_z", f"{COND_TERM} + true_local_dens_z + z_depth_z"),
        ("adj_density_touch_z", f"{COND_TERM} + true_local_dens_z + n_touch_z + z_depth_z"),
    ]:
        with warnings.catch_warnings(record=True) as wlist:
            warnings.simplefilter("always")
            gee = smf.gee(
                f"is_protrusive ~ {rhs}",
                groups=unit_col,
                data=df,
                family=sm.families.Binomial(),
                cov_struct=sm.cov_struct.Exchangeable(),
            ).fit(cov_type=gee_cov)
        gee_warn = " | ".join(sorted({f"{w.category.__name__}: {str(w.message).splitlines()[0][:120]}" for w in wlist}))
        ci_gee = gee.conf_int()
        block = []
        for term in gee.params.index:
            clean_term = term.replace(f"{COND_TERM}[T.", "cond_").rstrip("]")
            est = float(gee.params[term])
            lo, hi = float(ci_gee.loc[term, 0]), float(ci_gee.loc[term, 1])
            block.append(
                dict(
                    framework="GEE_Exchangeable",
                    model=m_tag,
                    model_role=MODEL_ROLE.get(m_tag, ""),
                    term=clean_term,
                    log_or=est,
                    se=float(gee.bse[term]),
                    or_val=float(np.exp(est)),
                    or_ci_lo=float(np.exp(lo)),
                    or_ci_hi=float(np.exp(hi)),
                    z=float(gee.tvalues[term]),
                    p=float(gee.pvalues[term]),
                    cov_type=gee_cov,
                    n_clusters=n_clusters,
                    cluster_col=unit_col,
                    fit_warnings=gee_warn,
                )
            )
        cond_idx = [i for i, r in enumerate(block) if r["term"].startswith("cond_")]
        for i, pa in zip(cond_idx, holm_adjust([block[i]["p"] for i in cond_idx]), strict=True):
            block[i]["p_holm"] = float(pa)
        log_rows.extend(block)

        with warnings.catch_warnings(record=True) as wlist:
            warnings.simplefilter("always")
            glmm = BinomialBayesMixedGLM.from_formula(f"is_protrusive ~ {rhs}", {"grp": f"0 + C({unit_col})"}, df)
            glmm_res = glmm.fit_vb()
        glmm_warn = " | ".join(sorted({f"{w.category.__name__}: {str(w.message).splitlines()[0][:120]}" for w in wlist}))
        block = []
        for term, est, se_v in zip(glmm.exog_names, glmm_res.fe_mean, glmm_res.fe_sd, strict=True):
            clean_term = term.replace(f"{COND_TERM}[T.", "cond_").rstrip("]")
            z_v = float(est / se_v)
            block.append(
                dict(
                    framework="BinomialBayesMixedGLM_VB",
                    model=m_tag,
                    model_role=MODEL_ROLE.get(m_tag, "") + "; variational posterior, approximate",
                    term=clean_term,
                    log_or=float(est),
                    se=float(se_v),
                    or_val=float(np.exp(est)),
                    or_ci_lo=float(np.exp(est - 1.959963984540054 * se_v)),
                    or_ci_hi=float(np.exp(est + 1.959963984540054 * se_v)),
                    z=z_v,
                    p=float(2.0 * (1.0 - norm.cdf(abs(z_v)))),
                    cov_type="vb_posterior_sd",
                    n_clusters=n_clusters,
                    cluster_col=unit_col,
                    fit_warnings=glmm_warn,
                )
            )
        cond_idx = [i for i, r in enumerate(block) if r["term"].startswith("cond_")]
        for i, pa in zip(cond_idx, holm_adjust([block[i]["p"] for i in cond_idx]), strict=True):
            block[i]["p_holm"] = float(pa)
        log_rows.extend(block)

    return dict(
        ols=ols_df,
        me=me_df,
        emm=emm_df,
        log=pd.DataFrame(log_rows),
        me_iso=me_iso_df,
        ols_iso=ols_iso_df,
        iso_touch=iso_touch_df,
    )


# ---------------------------------------------------------------------------
# 2E. Wasserstein distances & quantile-shift curves
# ---------------------------------------------------------------------------

def compute_distribution_distances(
    df: pd.DataFrame,
    rng: np.random.Generator,
    unit_col: str = "stack",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Wasserstein-1 distances with unit-label (stack/gel) permutation p-values (Holm-adjusted) and q10-q90 shift
    curves. Cell- and cluster-bootstrap CIs are descriptive only."""
    metrics = [
        m for m in [
            "solidity_3d",
            "circularity_2d",
            "aspect_ratio_xy",
            "sphericity_3d",
            "z_to_xy_ratio",
            "z_to_xy_rel_nucleus",
            "eq_diam_um",
            "p_protrusive",
        ] if m in df.columns
    ]
    qs = np.array([10, 25, 50, 75, 90], dtype=float)

    w1_rows = []
    q_rows = []

    # Pre-split stack arrays per condition & metric for fast cluster bootstrap
    for col in metrics:
        sd_e = float(df.loc[df["condition"] == "E", col].std(ddof=1))
        cond_arrays = {c: df.loc[df["condition"] == c, col].dropna().to_numpy(dtype=float) for c in CONDS}
        cond_stacks = {
            c: [a for a in (g[col].dropna().to_numpy(dtype=float)
                            for _, g in df[df["condition"] == c].groupby(unit_col, observed=True)) if a.size]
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

                # Permutation test over whole units (stack/gel labels), never over cells
                perm = stack_permutation_test(sa, sb, wasserstein_distance, rng=rng)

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
                        ci_note="bootstrap CIs descriptive only",
                        p_perm=float(perm["p"]),
                        p_perm_min_attainable=float(perm["p_min"]),
                        n_perm=int(perm["n_perm"]),
                        perm_exact=bool(perm["exact"]),
                        perm_unit=unit_col,
                        n_units_a=int(perm["n_a"]),
                        n_units_b=int(perm["n_b"]),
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

    w1_df = pd.DataFrame(w1_rows)
    # Holm families: (a) every W1 test in this table; (b) the vs-E contrasts of each metric
    w1_df["p_holm_all"] = holm_adjust(w1_df["p_perm"].to_numpy())
    w1_df["p_holm_vsE_within_metric"] = np.nan
    for _, g in w1_df[w1_df["vs_E"]].groupby("metric"):
        w1_df.loc[g.index, "p_holm_vsE_within_metric"] = holm_adjust(g["p_perm"].to_numpy())
    w1_df["holm_family_all"] = f"all {len(w1_df)} W1 tests"
    return w1_df, pd.DataFrame(q_rows)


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
            stk_jit = np.linspace(-0.025, 0.025, len(s_sub)) if len(s_sub) > 1 else [0.0] * len(s_sub)
            for m_i, ((_, sr), j_off) in enumerate(zip(s_sub.iterrows(), stk_jit, strict=True)):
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
    ctx: dict,
):
    fig, axes = plt.subplots(2, 2, figsize=(17.0, 13.5))
    plt.subplots_adjust(wspace=0.25, hspace=0.32, left=0.06, right=0.97, top=0.89, bottom=0.06)
    fig.suptitle(
        "SAT 3D D6 — Tail-Fraction Thresholds & Two-Component Shape Summary (descriptive)",
        fontsize=14,
        fontweight="bold",
        y=0.965,
    )
    fig.text(
        0.5,
        0.933,
        f"N = {len(df)} PASS nucleated cells across {ctx['n_stacks']} z-stacks | Bars = pooled % with 95% cluster-bootstrap CIs "
        f"(descriptive); markers = individual stacks (fields, not gel replicates)\nCondition p-values: {ctx['scope']}",
        ha="center",
        fontsize=9.0,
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
        "Fixed thresholds (not calibrated to an external reference) | per-stack markers overlaid",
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
        "Thresholds set from the Elastic (E) cells of this dataset (mean ± 1.5 SD); descriptive",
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
    ax_c.set_title("C. Two-Component GMM Summary (Solidity, Circularity, log AR_xy)", fontsize=11, fontweight="bold", loc="left", pad=16)
    ax_c.text(
        0.0,
        1.02,
        f"N = {len(df)} cells | BIC-selected K = {gmm_info['bic_selected_k']} (ΔBIC 1→2 = {gmm_info['delta_bic_1_to_2']:.1f}, "
        f"2→3 = {gmm_info['delta_bic_2_to_3']:.1f}) | two-component summary, not evidence of discrete states",
        transform=ax_c.transAxes,
        fontsize=8.2,
        color="#555555",
        va="bottom",
    )

    # Panel D: Mixing proportion w_protrusive by condition & stack
    ax_d = axes[1, 1]
    _style_axis(ax_d)
    p_stk_kw = float(gmm_cond["p_stack_kw"].iloc[0])
    p_f = float(gmm_cond["p_unit_ols_F"].iloc[0])
    vh_row = gmm_cond[gmm_cond["condition"] == "VH"]
    p_vh_holm = float(vh_row["p_unit_ols_vs_E_holm"].iloc[0]) if not vh_row.empty else np.nan
    small_n = float(np.percentile(gmm_stk["n_cells"], 20))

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
        offsets = np.linspace(-0.14, 0.14, len(s_sub)) if len(s_sub) > 1 else [0.0] * len(s_sub)
        for m_i, ((_, sr), off) in enumerate(zip(s_sub.iterrows(), offsets, strict=True)):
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
            if float(sr["n_cells"]) <= small_n:
                lbl = f"{sr['stack']} (n={int(sr['n_cells'])})"
                xy_off = (+26, -12) if m_i % 2 else (+28, +14)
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
    ax_d.set_ylabel("Protrusive-component weight (w_protrusive)", fontsize=9.5)
    ax_d.set_title("D. GMM Protrusive Mixing Proportion by Condition & Stack", fontsize=11, fontweight="bold", loc="left", pad=16)
    ax_d.text(
        0.0,
        1.02,
        f"{ctx['unit']}-mean OLS F p = {_fmt_p(p_f)}, KW p = {_fmt_p(p_stk_kw)}, VH vs E Holm p = {_fmt_p(p_vh_holm)} "
        f"({short_scope(ctx['scope'])}) | labelled: smallest-n stacks",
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
    ctx: dict,
):
    t_df = int(me_df["df_conserv"].iloc[0])
    iso_touch_df = iso_touch_df[iso_touch_df["contact_def"] == "nucleated_neighbour"]
    ols_iso = ctx["ols_iso"]
    fig, axes = plt.subplots(2, 2, figsize=(17.5, 14.0))
    plt.subplots_adjust(wspace=0.28, hspace=0.34, left=0.11, right=0.97, top=0.89, bottom=0.06)
    fig.suptitle(
        "SAT 3D D6 — Density/Contact Covariates, Isolated Cells & Mixed-Effects Sensitivity Models",
        fontsize=14,
        fontweight="bold",
        y=0.965,
    )
    fig.text(
        0.5,
        0.933,
        f"M2 = edge-corrected 3D density + height ({ctx['depth_source']}); M3 = M2 + contact with nucleated cell masks "
        f"(post-treatment, sensitivity only) + (1 | {ctx['unit']}); t(df={t_df}) CIs\nCondition p-values/CIs: {ctx['scope']}",
        ha="center",
        fontsize=9.0,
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
        f"{len(stack_diag)} z-stacks | Pearson r = {r_stk:+.3f} (p = {_fmt_p(p_stk)}, across stacks, descriptive) | Marker size ~ cell count",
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

        if cond != REF:
            sel = ols_iso[(ols_iso["outcome"] == "p_protrusive") & (ols_iso["condition"] == cond)]
            p_iso_c = float(sel["p_holm"].iloc[0]) if not sel.empty else np.nan
            iso_hi = float(iso_r["w_cluster_boot_hi"]) if np.isfinite(iso_r["w_cluster_boot_hi"]) else float(iso_r["w_protrusive"])
            ax_b.text(
                i - 0.18,
                iso_hi + 0.075,
                f"p_Holm={_fmt_p(p_iso_c)}",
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
    ax_b.set_ylabel("Protrusive-component weight (w_protrusive)", fontsize=9.5)
    ax_b.set_title("B. Isolated Single Cells vs. Mask-Touching Cells", fontsize=11, fontweight="bold", loc="left", pad=16)
    ax_b.text(
        0.0,
        1.02,
        f"Isolated = no nucleated-mask contact | cluster-boot CIs | p: {ctx['unit']}-mean OLS vs E, Holm (descriptive)",
        transform=ax_b.transAxes,
        fontsize=8.1,
        color="#555555",
        va="bottom",
    )
    leg_b = [
        Patch(facecolor="#555555", edgecolor="#555555", alpha=0.82,
              label=f"Isolated (0 nucleated neighbours, n={int(iso_touch_df.loc[iso_touch_df['touches_cell'] == 0, 'n_cells'].sum())})"),
        Patch(facecolor="white", edgecolor="#555555", linewidth=1.3, hatch="///",
              label=f"Touching >=1 nucleated neighbour (n={int(iso_touch_df.loc[iso_touch_df['touches_cell'] == 1, 'n_cells'].sum())})"),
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
                    f"p_t={_fmt_p(float(m3_row['p_t_conserv']))} (Holm {_fmt_p(float(m3_row['p_t_holm']))})",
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
    ax_c.set_xlabel(f"Standardized Contrast vs. E (Δ / SD_E, t({t_df}) 95% CI; {short_scope(ctx['scope'])})", fontsize=9.5)
    ax_c.set_title("C. Condition Contrasts: Unadjusted, M2 (Density) & M3 (+ Contact, sensitivity)", fontsize=11, fontweight="bold", loc="left", pad=16)
    ax_c.text(
        0.0,
        1.02,
        "Square = unadjusted; triangle = M2 (edge-corr density + height); filled circle = M3 (+ nucleated-mask contact, mediator)",
        transform=ax_c.transAxes,
        fontsize=8.1,
        color="#555555",
        va="bottom",
    )
    leg_c = [
        Line2D([0], [0], marker="s", color="#555555", lw=1.0, markerfacecolor="white", label="Unadjusted", markersize=6.2),
        Line2D([0], [0], marker="^", color="#555555", lw=1.3, markerfacecolor="white", label="M2: Edge-corr density + height", markersize=6.5),
        Line2D([0], [0], marker="o", color="#555555", lw=1.7, markerfacecolor="#555555", label="M3: M2 + mask contact (sensitivity)", markersize=6.5),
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
        z_row = me_df[(me_df["outcome"] == m_col) & (me_df["model"] == "adj_density_touch_z") & (me_df["term"] == "z_depth_z")].iloc[0]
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
    ax_d.set_xlabel(f"Standardized Effect in M3 (β / SD_outcome per +1 SD, t({t_df}) 95% CI)", fontsize=9.5)
    ax_d.set_title("D. Mask Contact vs. Ambient Density & Height Associations (M3)", fontsize=11, fontweight="bold", loc="left", pad=16)
    ax_d.text(
        0.0,
        1.02,
        "Associations only: contact is post-treatment and shares segmentation geometry with shape; right labels: ICC (unadj → M3)",
        transform=ax_d.transAxes,
        fontsize=8.1,
        color="#555555",
        va="bottom",
    )
    leg_d = [
        Line2D([0], [0], marker="D", color="#6A1B4D", lw=1.7, markerfacecolor="#6A1B4D", label="Touching nucleated cell masks (n_touch)", markersize=6.5),
        Line2D([0], [0], marker="o", color="#1B4965", lw=1.7, markerfacecolor="#1B4965", label="Ambient density (75 um, edge-corr)", markersize=6.5),
        Line2D([0], [0], marker="^", color="#CA6702", lw=1.7, markerfacecolor="#CA6702", label=f"Height ({ctx['depth_source']})", markersize=6.5),
    ]
    ax_d.legend(handles=leg_d, frameon=False, fontsize=8.0, loc="lower left")

    fig.savefig(out_base.with_suffix(".png"), dpi=300)
    fig.savefig(out_base.with_suffix(".pdf"))
    plt.close(fig)


def render_fig6(
    w1_df: pd.DataFrame,
    q_df: pd.DataFrame,
    out_base: Path,
    ctx: dict,
):
    fig, axes = plt.subplots(2, 3, figsize=(18.0, 12.2))
    plt.subplots_adjust(wspace=0.28, hspace=0.36, left=0.06, right=0.97, top=0.87, bottom=0.07)
    fig.suptitle(
        "SAT 3D D6 — Distribution Distances (Wasserstein) & Quantile-Shift Curves vs. Elastic (E)",
        fontsize=14,
        fontweight="bold",
        y=0.975,
    )
    fig.text(
        0.5,
        0.950,
        "Quantile shifts Δq = q(Condition) - q(E), q10–q90 (95% stack-cluster bootstrap CIs, descriptive) & standardized W1 / SD_E; "
        f"p = {ctx['unit']}-label permutation, Holm across {len(w1_df)} W1 tests\nCondition p-values: {ctx['scope']}",
        ha="center",
        va="top",
        fontsize=9.0,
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
            yerr_lo = np.maximum(0.0, ys - sc["cluster_boot_lo"].to_numpy(dtype=float))
            yerr_hi = np.maximum(0.0, sc["cluster_boot_hi"].to_numpy(dtype=float) - ys)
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
        vh = w1_df[(w1_df["metric"] == metric) & (w1_df["cond_a"] == "E") & (w1_df["cond_b"] == "VH")].iloc[0]
        ax.text(
            0.0,
            1.02,
            f"W1(VH vs E) = {float(vh['w1']):.3f}; {ctx['unit']}-perm p = {_fmt_p(float(vh['p_perm']))} "
            f"(min attainable {_fmt_p(float(vh['p_perm_min_attainable']))}), Holm = {_fmt_p(float(vh['p_holm_all']))}",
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
            stars = _p_stars(float(row["p_holm_all"]))
            if stars:
                ax_e.text(x, hi_s + 0.04, stars, ha="center", va="bottom", fontsize=7.5, color="#111111", fontweight="bold")

    ax_e.set_xticks(g_centers)
    ax_e.set_xticklabels([m[1] for m in w_metrics], fontsize=8.8, fontweight="bold")
    ax_e.set_ylabel("Standardized Wasserstein (W1 / SD_E)", fontsize=9.5)
    ax_e.set_ylim(0, float(w1_df[w1_df["vs_E"] & w1_df["metric"].isin([m[0] for m in w_metrics])]["w1_std"].max()) * 1.32)
    ax_e.set_title("E. Earth Mover's Distance vs. Elastic (E)", fontsize=11, fontweight="bold", loc="left", pad=16)
    ax_e.text(0.0, 1.02, f"cell-bootstrap CIs (descriptive); stars: Holm {ctx['unit']}-perm p <0.05/0.01/0.001",
              transform=ax_e.transAxes, fontsize=7.8, color="#555555", va="bottom")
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

def _range_str(vals: pd.Series, fmt: str = "{:.2f}") -> str:
    v = pd.to_numeric(vals, errors="coerce").dropna()
    if v.empty:
        return "not recorded"
    lo, hi = float(v.min()), float(v.max())
    return fmt.format(lo) if abs(hi - lo) < 1e-9 else f"{fmt.format(lo)}–{fmt.format(hi)}"


def _stack_list(stacks: Sequence[str]) -> str:
    return ", ".join(sorted(stacks, key=lambda s: int(s.rsplit("-", 1)[1])))


def _ols_line(ols_df: pd.DataFrame, outcome: str, fmt: str = "{:+.3f}") -> str:
    sub = ols_df[ols_df["outcome"] == outcome]
    if sub.empty:
        return f"- **{outcome}**: not estimable"
    parts = [
        f"{r['condition']}: {fmt.format(r['coef'])} [{fmt.format(r['ci_lo'])}, {fmt.format(r['ci_hi'])}], "
        f"p = {_fmt_p(r['p'])}, Holm = {_fmt_p(r['p_holm'])}"
        for _, r in sub.iterrows()
    ]
    r0 = sub.iloc[0]
    return (f"- **{outcome}** (E mean {r0['ref_mean']:.3f}; F p = {_fmt_p(r0['f_p'])}; KW on unit means p = "
            f"{_fmt_p(r0['kw_p_unit_means'])}; df = {int(r0['df_resid'])}): " + " | ".join(parts))


def _gel_bounds_section(gb: pd.DataFrame) -> list[str]:
    """Report section 5b from gel_assignment_bounds() output (one block per gel-mean weighting)."""
    if "weighting" not in gb.columns:
        gb = gb.assign(weighting="cells_pooled")
    r0 = gb.iloc[0]
    k, n_a, n_tot, dfr = int(r0["gels_per_condition"]), int(r0["n_assignments"]), int(r0["n_assignments_total"]), int(r0["df_resid"])
    has_cand = "candidate_p" in gb.columns and gb["candidate_p"].notna().any()
    w_text = {"cells_pooled": "gel mean = mean over the gel's pooled cells (what a recorded --gel-map would give)",
              "fields_equal": "gel mean = mean of its field means (every field weighted equally)"}
    lines = ["", f"## 5b. Gel-level bounds ({k} gels per condition, field-to-gel membership unknown)", "",
             f"Each condition's fields are split into {k} gels in every possible way ({n_tot} assignments"
             + (f", {n_a} sampled" if bool(r0["sampled"]) else "") + "). For each assignment the gel means are fitted by "
             f"OLS on condition (residual df = {dfr}), with Holm across the {gb['condition'].nunique()} contrasts of each "
             "outcome. Fields hold different numbers of cells, so the gel mean is computed two ways. Each entry gives the "
             "median estimate, the range of p over assignments and the share of assignments with Holm p < 0.05"
             + ("; `cand` is the hypothesised split in `--candidate-gel-map` (unconfirmed)" if has_cand else "") + "."]
    for w in list(dict.fromkeys(gb["weighting"])):
        g = gb[gb["weighting"] == w]
        lines += ["", f"**{w}** — {w_text.get(w, w)}", ""]
        for o in list(dict.fromkeys(g["outcome"])):
            parts = []
            for _, r in g[g["outcome"] == o].iterrows():
                s = (f"{r['condition']} {r['coef_median']:+.4f} (p {_fmt_p(r['p_min'])}–{_fmt_p(r['p_max'])}, "
                     f"Holm<0.05 in {100 * r['frac_holm_lt_05']:.0f}%")
                if has_cand and pd.notna(r.get("candidate_p")):
                    s += f"; cand p {_fmt_p(r['candidate_p'])}, Holm {_fmt_p(r['candidate_p_holm'])}"
                parts.append(s + ")")
            lines.append(f"- **{o}**: " + " | ".join(parts))
    vh = gb[gb["condition"] == "VH"].groupby("outcome", sort=False)["frac_holm_lt_05"]
    lo, hi = vh.min(), vh.max()
    robust = [o for o in lo.index if lo[o] >= 0.95]
    fragile = [o for o in lo.index if lo[o] < 0.95 and hi[o] > 0]
    oth = gb[gb["condition"] != "VH"].groupby(["condition", "outcome"], sort=False)["frac_holm_lt_05"]
    olo, ohi = oth.min(), oth.max()
    o_rob = [f"{c} {o}" for (c, o) in olo.index if olo[(c, o)] >= 0.95]
    o_dep = [f"{c} {o} ({100 * olo[(c, o)]:.0f}–{100 * ohi[(c, o)]:.0f}%)" for (c, o) in olo.index
             if olo[(c, o)] < 0.95 and ohi[(c, o)] >= 0.25]
    lines += ["", f"- **VH vs E** holds (Holm < 0.05) under ≥ 95% of assignments with both weightings for: "
              f"{', '.join(robust) or 'none'}. It depends on the assignment and the weighting for: "
              + (", ".join(f"{o} ({100 * lo[o]:.0f}–{100 * hi[o]:.0f}%)" for o in fragile) or "none")
              + ". The remaining VH contrasts fail under every assignment.",
              f"- **Other contrasts vs E** hold under ≥ 95% of assignments with both weightings for: {', '.join(o_rob) or 'none'}; "
              f"they depend on the assignment for: {', '.join(o_dep) or 'none'}. All others pass Holm in < 25% of "
              "assignments.",
              "- A record of which field came from which gel would replace these bounds with one answer."]
    return lines


def write_report(out_dir: Path, R: dict) -> str:
    """Write morphology_advanced_report.md from computed results only (no hard-coded numbers)."""
    df, scope, unit = R["df"], R["scope"], R["unit"]
    fov, zcut = R["fov"], R["zcut"]
    gmm_info, gmm_cond = R["gmm_info"], R["gmm_cond"]
    ols_df, ols_iso, me_df, me_iso = R["ols"], R["ols_iso"], R["me"], R["me_iso"]
    log_df, iso_touch, w1_df, tail_cond = R["log"], R["iso_touch"], R["w1"], R["tail_cond"]
    n_gels = R["n_gels"]
    stacks_by_cond = {c: sorted(df.loc[df["condition"] == c, "stack"].unique()) for c in CONDS}
    lines = ["# SAT 3D D6 — Morphology Report: Tail Fractions, Shape-Mixture Summary, Density/Contact Models & Distribution Distances", ""]

    latent = R.get("latent_gels")
    gel_bounds = R.get("gel_bounds")
    if scope_is_descriptive(scope) and latent and latent >= 2:
        lines += [
            f"> **WARNING — unit of replication.** Each condition had {latent} gels, but which field came from which gel is "
            f"not recorded. The {df['stack'].nunique()} stacks are fields within those gels and are analysed as if they were "
            f"independent, so every condition p-value and CI in sections 1–7 and the CSVs is **{scope}**. Fields of one gel "
            "share that gel's deviation. Section 5b gives the gel-level analysis: "
            "the gel-mean model refitted under every possible field-to-gel assignment. Treat a contrast as supported only "
            "if it holds across those assignments.",
            "",
        ]
    elif scope_is_descriptive(scope):
        lines += [
            "> **WARNING — unit of replication.** Gels per condition: "
            + ", ".join(f"{c} = {n_gels.get(c, 0)}" for c in CONDS)
            + f". The stacks are fields within a gel, so gel-to-gel variation cannot be separated from condition. Every "
            f"condition p-value and CI in this report and its CSVs is **{scope}**: it describes differences between the "
            "imaged fields of these particular gels, not properties of the hydrogel formulations.",
            "",
        ]
    lines += [f"> **Axial calibration.** {Z_CALIBRATION_NOTE}", ""]
    lines += [
        f"Analyzed **N = {len(df)} PASS nucleated cells** across **{df['stack'].nunique()} z-stacks** ("
        + "; ".join(f"{c}: {_stack_list(stacks_by_cond[c])}" for c in CONDS if stacks_by_cond[c]) + ").",
        f"Primary condition model: OLS on {unit} means (one row per {unit}; residual df = n_{unit}s − n_conditions). "
        "Cell-level MixedLM, GEE and bootstrap CIs are secondary/descriptive.",
        "",
        "## 0. Acquisition and sampling differences between conditions",
        "",
    ]
    for c in CONDS:
        f = fov[fov["condition"] == c]
        if f.empty:
            continue
        lines.append(
            f"- **{c}**: 405 nm laser {_range_str(f['nuc_laser_pct'])}%, HyD (nuclear) master gain {_range_str(f['hyd_gain_master'], '{:.1f}')}, "
            f"561 nm laser {_range_str(f['act_laser_pct'])}%, stack depth {_range_str(f['fov_depth_um'], '{:.1f}')} µm "
            f"(mean {f['fov_depth_um'].mean():.1f})"
        )
    lines += [
        "- The actin detector (PMT) gain is not recorded per sequence, so a constant 561 nm laser % does not establish identical actin "
        "acquisition. The nuclear channel feeds both the cell segmentation (act+nuc input) and the `n_nuclei >= 1` inclusion filter, "
        "so nuclear-channel acquisition differences between conditions can change which cells are analyzed.",
        "",
        "**Z-end truncation** (eligible = nucleated cells that would be PASS but for `z_end_cut`):",
        "",
    ]
    for c in CONDS:
        z = zcut[zcut["condition"] == c]
        if z.empty:
            continue
        ne, nc = int(z["n_eligible"].sum()), int(z["n_z_end_cut"].sum())
        side = ""
        if {"n_z_cut_lo", "n_z_cut_hi"} <= set(z.columns):
            side = f" (lowest-plane side {int(z['n_z_cut_lo'].sum())}, highest-plane side {int(z['n_z_cut_hi'].sum())})"
        lines.append(f"- {c}: {nc}/{ne} excluded = {100 * nc / max(ne, 1):.1f}% (per stack {_range_str(100 * z['frac_z_end_cut'], '{:.0f}')}%){side}")

    # ---- Z/XY
    zx = R["zxy"]
    lines += ["", "## 1. Z/XY of cells, their nuclei, and the cell-to-own-nucleus ratio", "",
              f"{Z_CALIBRATION_NOTE} Only between-condition comparisons on the same grid are reported.", "",
              "| Condition | Cell Z/XY median (n) | Nucleus Z/XY median (n) | Cell / own-nucleus Z/XY median (n pairs) |",
              "| :--- | :---: | :---: | :---: |"]
    for _, r in zx.iterrows():
        lines.append(f"| {r['condition']} | {r['cell_zxy_median']:.3f} ({int(r['n_cells'])}) | {r['nuc_zxy_median']:.3f} ({int(r['n_nuclei'])}) | "
                     f"{r['rel_median']:.3f} ({int(r['n_pairs'])}) |")
    lines += ["", f"{unit.capitalize()}-mean OLS vs E ({short_scope(scope)}):"]
    for o in ("z_to_xy_ratio", "nuc_z_to_xy_ratio", "z_to_xy_rel_nucleus", "z_to_xy_ratio_ml_weighted"):
        lines.append(_ols_line(ols_df, o))
    rel = ols_df[ols_df["outcome"] == "z_to_xy_rel_nucleus"]
    if not rel.empty:
        lines.append(
            f"- A Z/XY shift that the nucleus shares (cell / own-nucleus ratio F p = {_fmt_p(float(rel['f_p'].iloc[0]))}) is "
            "consistent with an axial scale common to cell and nucleus (optics, mounting, z calibration or a whole-cell change) "
            "and is not by itself evidence of cell-specific axial spreading."
        )
    tw = R["trunc"]
    lines += ["", "Containment (Miles–Lantuéjoul) weighting, w = 1/max((T − extent)/T, 0.05) in z (and x·y when bbox extents exist); "
              "condition means of cells (descriptive):", ""]
    for _, r in tw.iterrows():
        lines.append(f"- {r['condition']} `{r['metric']}`: unweighted {r['mean_unweighted']:.3f} | z-weighted {r['mean_w_z']:.3f} | "
                     f"z·xy-weighted {r['mean_w_zxy']:.3f}")

    # ---- Tail fractions
    lines += ["", "## 2. Tail fractions (descriptive; cluster-bootstrap CIs; Mann–Whitney on stack fractions, Holm within rule)", ""]
    for rule_name in ["solidity_3d_lt_fixed", "circularity_2d_lt_fixed", "aspect_ratio_xy_gt_fixed", "sphericity_3d_lt_fixed",
                      "solidity_3d_lt_15sdE", "circularity_2d_lt_15sdE", "aspect_ratio_xy_gt_15sdE", "sphericity_3d_lt_15sdE",
                      "solidity_rel_lt_15sdE", "sphericity_rel_lt_15sdE"]:
        sub = tail_cond[tail_cond["rule"] == rule_name]
        if sub.empty:
            continue
        parts = [
            f"{r['condition']}: {100 * r['pooled_fraction']:.1f}% [{100 * r['cluster_boot_lo']:.1f}–{100 * r['cluster_boot_hi']:.1f}%]"
            + ("" if r["condition"] == REF else f" (Holm p {_fmt_p(r['p_stack_vs_E_holm'])})")
            for _, r in sub.iterrows()
        ]
        lines.append(f"- **{sub['label'].iloc[0]}** (KW on stack fractions p = {_fmt_p(float(sub['p_stack'].iloc[0]))}): " + " | ".join(parts))
    lines += [
        f"- Raw solidity and sphericity are capped by voxelization: a digitized sphere of each cell's equivalent diameter on its own grid "
        f"reaches solidity {_range_str(df['solidity_ceiling'], '{:.3f}')} and sphericity {_range_str(df['sphericity_ceiling'], '{:.3f}')} "
        f"(observed maxima {df['solidity_3d'].max():.3f} / {df['sphericity_3d'].max():.3f}). Fixed thresholds such as 0.70 therefore sit on a "
        "compressed, size-dependent scale; `solidity_rel` / `sphericity_rel` (= value / ceiling) remove the size dependence of the cap.",
        f"- Circularity (4-direction Crofton perimeter) is no longer clipped; {int((df['circularity_2d'] > 1).sum())} cells exceed 1 "
        "(digitization error of small or pixel-aligned outlines).",
    ]

    # ---- GMM
    ic = gmm_info["ic_table"]
    lines += ["", "## 3. Gaussian mixtures on standardized (solidity_3d, circularity_2d, log AR_xy)", "",
              "| K | BIC | AIC | parameters |", "| :---: | :---: | :---: | :---: |"]
    for k in sorted(int(key[1:]) for key in ic):
        e = ic[f"k{k}"]
        lines.append(f"| {k} | {e['bic']:.1f} | {e['aic']:.1f} | {e['n_params']} |")
    lines += [
        "",
        f"- **BIC-selected K = {gmm_info['bic_selected_k']}** (AIC-selected K = {gmm_info['aic_selected_k']}); ΔBIC(1→2) = "
        f"{gmm_info['delta_bic_1_to_2']:.1f}, ΔBIC(2→3) = {gmm_info['delta_bic_2_to_3']:.1f} (positive = more components preferred).",
        "- The K = 2 split below is a **two-component summary, not evidence of discrete states**: bounded, skewed shape features also "
        "raise the BIC of extra Gaussian components.",
    ]
    sr = gmm_info.get("sensitivity_solidity_rel")
    if sr:
        lines.append(
            "- Sensitivity with size-adjusted solidity (`solidity_rel`): BIC "
            + " / ".join(f"{sr['bic'][f'k{k}']:.1f}" for k in GMM_K_RANGE)
            + f" for K = {GMM_K_RANGE[0]}–{GMM_K_RANGE[-1]}; BIC-selected K = {sr['bic_selected_k']}."
        )
    for name in ("rounded", "protrusive"):
        cs = gmm_info["components"][name]
        lines.append(f"- {name}: weight {cs['global_weight']:.3f}; hard-assigned means solidity {cs['hard_mean_solidity_3d']:.3f}, "
                     f"circularity {cs['hard_mean_circularity_2d']:.3f}, AR_xy {cs['hard_mean_aspect_ratio_xy']:.3f}")
    lines.append(f"- Shape PC1 explains {100 * gmm_info['shape_pc1_explained_var']:.1f}% of standardized (−Sol, −Circ, +logAR) variance.")
    for _, r in gmm_cond.iterrows():
        tail = "" if r["condition"] == REF else f", {unit}-mean OLS vs E p = {_fmt_p(r['p_unit_ols_vs_E'])} (Holm {_fmt_p(r['p_unit_ols_vs_E_holm'])})"
        lines.append(
            f"- {r['condition']} (n = {int(r['n_cells'])}, {int(r['n_stacks'])} stacks): mean P(protrusive) = {r['pooled_w_protrusive']:.3f} "
            f"[cluster-boot {r['w_cluster_boot_lo']:.3f}–{r['w_cluster_boot_hi']:.3f}], stack mean {r['stack_mean_w']:.3f} ± {r['stack_sd_w']:.3f}{tail}"
        )
    lines.append(f"- Across conditions: {unit}-mean OLS F p = {_fmt_p(float(gmm_cond['p_unit_ols_F'].iloc[0]))}, KW on stack weights "
                 f"p = {_fmt_p(float(gmm_cond['p_stack_kw'].iloc[0]))} ({short_scope(scope)}).")

    # ---- density & contact
    dc = R["dens_check"]
    lines += [
        "", "## 4. Local density, edge correction and mask contact (associations)", "",
        "- Edge correction: neighbour counts within 30/75/150 µm are divided by the exact volume of the ball (or shell) inside the "
        "imaged box (analytic circle–rectangle slices integrated over z). Mean inside fraction of the 75 µm ball: "
        + ", ".join(f"{c} {df.loc[df['condition'] == c, 'fov_sph_vol_frac'].mean():.3f}" for c in CONDS) + ".",
        f"- Across stacks, mean edge-corrected 75 µm density vs stack depth: Spearman ρ = {dc['rho_corrected']:+.2f} (p = {_fmt_p(dc['p_corrected'])}); "
        f"raw 75 µm count vs depth: ρ = {dc['rho_raw']:+.2f} (p = {_fmt_p(dc['p_raw'])}). A remaining correlation means the correction "
        "does not remove all depth-related differences (or denser fields were imaged deeper).",
        "- Correlation with P(protrusive) (cells): "
        f"nucleated-neighbour contacts r = {df['n_touching_masks'].corr(df['p_protrusive']):+.3f}; any-mask contacts r = "
        f"{df['n_touching_any'].corr(df['p_protrusive']):+.3f}; edge-corrected shell densities 0–30 µm r = "
        f"{df['dens_0_30_mm3'].corr(df['p_protrusive']):+.3f}, 30–75 µm r = {df['dens_30_75_mm3'].corr(df['p_protrusive']):+.3f}, "
        f"75–150 µm r = {df['dens_75_150_mm3'].corr(df['p_protrusive']):+.3f}.",
        f"- {100 * (1 - df['n_touching_masks'].sum() / max(df['n_touching_any'].sum(), 1)):.1f}% of all mask contacts are with objects that "
        "are not nucleated cells (fragments, split protrusions); contact now counts nucleated-cell neighbours only (`n_touching_masks`; "
        "legacy all-label count in `n_touching_any`). Fraction of cells touching a nucleated cell: "
        + ", ".join(f"{c} {df.loc[df['condition'] == c, 'touches_cell'].mean():.2f}" for c in CONDS) + ".",
        f"- Contact correlates with solidity (r = {df['n_touching_masks'].corr(df['solidity_3d']):+.2f}) and differs by condition: it is a "
        "post-treatment variable that shares segmentation geometry with shape. Models adjusting for it (M3) or for per-mask actin SNR (M4) "
        "are sensitivity analyses for a mediator, not removal of a confounder.",
    ]

    # ---- primary OLS
    lines += ["", f"## 5. Primary condition model: {unit}-mean OLS ({short_scope(scope)}; Holm across the {len(CONDS) - 1} contrasts of each outcome)", ""]
    for o in [o for o in ["z_to_xy_ratio", "nuc_z_to_xy_ratio", "z_to_xy_rel_nucleus", "p_protrusive", "shape_pc1", "solidity_3d",
                          "solidity_rel", "circularity_2d", "aspect_ratio_xy", "sphericity_rel", "eq_diam_um"]
              if o in set(ols_df["outcome"])]:
        lines.append(_ols_line(ols_df, o))
    if gel_bounds is not None and not gel_bounds.empty:
        lines += _gel_bounds_section(gel_bounds)

    # ---- MixedLM
    t_df = int(me_df["df_conserv"].iloc[0]) if not me_df.empty else 0
    n_fits = me_df.groupby(["outcome", "model"]).ngroups
    n_bound = int(me_df.groupby(["outcome", "model"])["boundary_re"].first().sum())
    n_warn = int((me_df.groupby(["outcome", "model"])["n_fit_warnings"].first() > 0).sum())
    lines += ["", f"## 6. Secondary: cell-level MixedLM with (1 | {unit}) — VH vs E, t(df = {t_df}), Holm across condition contrasts", "",
              f"- {n_bound}/{n_fits} fits have a boundary random effect (variance < 1e-3 × residual or ICC < 0.01) and {n_warn}/{n_fits} "
              "emitted fit warnings (recorded per fit in `mixed_effects_summary.csv`); with a boundary fit the standard errors are "
              "effectively cell-level.",
              "- Models: unadjusted; M2 = + edge-corrected density + height; M3 = M2 + nucleated-mask contact (sensitivity, mediator); "
              "M4 = M3 + actin SNR (sensitivity).", ""]
    for out in ["z_to_xy_ratio", "z_to_xy_rel_nucleus", "p_protrusive", "shape_pc1", "solidity_3d", "circularity_2d"]:
        parts = []
        for m_name, tag in [("unadjusted", "Unadj"), ("adj_true_density_z", "M2"), ("adj_density_touch_z", "M3"), ("adj_density_touch_snr_z", "M4")]:
            row = me_df[(me_df["outcome"] == out) & (me_df["model"] == m_name) & (me_df["term"] == "cond_VH")]
            if row.empty:
                continue
            r = row.iloc[0]
            parts.append(f"{tag} {r['coef']:+.4f} (p_t {_fmt_p(r['p_t_conserv'])}, Holm {_fmt_p(r['p_t_holm'])}, ICC {r['icc']:.3f}"
                         + (", boundary" if r["boundary_re"] else "") + ")")
        if parts:
            lines.append(f"- **{out}**: " + " | ".join(parts))

    # ---- isolated
    it = iso_touch[iso_touch["contact_def"] == "nucleated_neighbour"]
    n_iso = int(it.loc[it["touches_cell"] == 0, "n_cells"].sum())
    lines += ["", f"## 7. Isolated cells (no contact with a nucleated cell mask; n = {n_iso})", "",
              "Selecting on contact conditions on a post-treatment variable that differs by condition and is linked to shape, so these "
              "estimates can be biased in either direction; they are reported with their own stack counts.", ""]
    for c in CONDS:
        ir = it[(it["condition"] == c) & (it["touches_cell"] == 0)]
        tr = it[(it["condition"] == c) & (it["touches_cell"] == 1)]
        if ir.empty:
            continue
        ir, tr = ir.iloc[0], tr.iloc[0]
        lines.append(
            f"- {c}: isolated n = {int(ir['n_cells'])} ({100 * ir['frac_of_condition_cells']:.0f}% of the condition's cells; {int(ir['n_stacks'])} stacks, "
            f"{int(ir['min_cells_per_stack'])}–{int(ir['max_cells_per_stack'])} per stack), mean P(protrusive) = {ir['w_protrusive']:.3f} "
            f"[{ir['w_cluster_boot_lo']:.3f}–{ir['w_cluster_boot_hi']:.3f}] | touching n = {int(tr['n_cells'])}, {tr['w_protrusive']:.3f}"
        )
    lines.append(_ols_line(ols_iso, "p_protrusive").replace("- **p_protrusive**", f"- **p_protrusive, isolated, {unit}-mean OLS**"))
    for m_name, tag in [("unadjusted", "MixedLM unadjusted"), ("adj_true_density_z", "MixedLM + density + height")]:
        rows = me_iso[(me_iso["outcome"] == "p_protrusive") & (me_iso["model"] == m_name) & (me_iso["term"].str.startswith("cond_"))]
        if rows.empty:
            continue
        lines.append(f"- {tag}: " + " | ".join(
            f"{r['term'][5:]} {r['coef']:+.3f} (p_t {_fmt_p(r['p_t_conserv'])}, Holm {_fmt_p(r['p_t_holm'])}"
            + (", boundary" if r["boundary_re"] else "") + ")" for _, r in rows.iterrows()))
    ia = iso_touch[(iso_touch["contact_def"] == "any_mask") & (iso_touch["touches_cell"] == 0)]
    if not ia.empty:
        lines.append("- Legacy any-mask definition (isolated n = " + str(int(ia["n_cells"].sum())) + "): mean P(protrusive) "
                     + ", ".join(f"{r['condition']} {r['w_protrusive']:.3f}" for _, r in ia.iterrows()) + ".")

    # ---- GEE
    gee = log_df[log_df["framework"] == "GEE_Exchangeable"]
    if not gee.empty:
        cov, ncl = gee["cov_type"].iloc[0], int(gee["n_clusters"].iloc[0])
        lines += ["", f"## 8. Logistic GEE on the two-component dichotomy (exchangeable, {ncl} {unit} clusters, cov_type = `{cov}`)", ""]
        for m_name, tag in [("adj_true_density_z", "M2: + density + height"), ("adj_density_touch_z", "M3: + nucleated-mask contact (sensitivity)")]:
            rows = gee[gee["model"] == m_name]
            lines.append(f"- **{tag}**: " + " | ".join(
                f"`{r['term']}` OR {r['or_val']:.2f} [{r['or_ci_lo']:.2f}–{r['or_ci_hi']:.2f}], p = {_fmt_p(r['p'])}"
                + (f" (Holm {_fmt_p(r['p_holm'])})" if r["term"].startswith("cond_") else "")
                for _, r in rows.iterrows() if r["term"] != "Intercept"))

    # ---- W1
    lines += ["", f"## 9. Wasserstein-1 vs E with {unit}-label permutation tests", "",
              f"Whole {unit}s are permuted between the two conditions (exact enumeration when ≤ {MAX_EXACT_PERMS} splits); the smallest "
              f"attainable p is shown. Holm families: all {len(w1_df)} W1 tests (`p_holm_all`) and the vs-E tests within a metric. "
              "Bootstrap CIs in the CSV are descriptive.", ""]
    for m in [m for m in ["z_to_xy_ratio", "z_to_xy_rel_nucleus", "circularity_2d", "solidity_3d", "aspect_ratio_xy", "p_protrusive"]
              if m in set(w1_df["metric"])]:
        sub_w = w1_df[(w1_df["metric"] == m) & (w1_df["vs_E"])]
        lines.append(f"- **{m}**: " + " | ".join(
            f"{r['cond_b']}: W1 = {r['w1']:.4f} ({r['w1_std']:.2f} SD_E), p = {_fmt_p(r['p_perm'])} (min {_fmt_p(r['p_perm_min_attainable'])}), "
            f"Holm(all) = {_fmt_p(r['p_holm_all'])}, Holm(metric) = {_fmt_p(r['p_holm_vsE_within_metric'])}" for _, r in sub_w.iterrows()))

    text = "\n".join(lines) + "\n"
    bad = [w for w in FORBIDDEN_WORDS if w in text.lower()]
    if bad:
        raise RuntimeError(f"report contains overclaiming wording: {bad}")
    (out_dir / "morphology_advanced_report.md").write_text(text)
    return text


def _load_nuclei(run_dir: Path, out_dir: Path) -> pd.DataFrame:
    p = out_dir / "nuclei_morphology.csv"
    if p.exists():
        nuc = pd.read_csv(p)
    else:
        parts = []
        for f in sorted((run_dir / "features").glob("*_nuclei.csv")):
            d = pd.read_csv(f)
            parts.append(d[d["qc"] == "PASS"])
        nuc = pd.concat(parts, ignore_index=True)
        nuc["condition"] = nuc["stack"].map(stack_condition)
    nuc["condition"] = pd.Categorical(nuc["condition"].astype(str), categories=CONDS, ordered=True)
    return nuc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", default="output/if3d_SAT_3D_D6/full_3d_final_v2")
    ap.add_argument("--out", default=None, help="output dir; must contain cells_morphology.csv from plot_morphology_reference.py")
    ap.add_argument("--gel-map", default=None, help="CSV with columns stack,gel giving each field's gel (default: unknown, "
                                                    "gel = condition for the field-level analysis)")
    ap.add_argument("--gels-per-condition", type=int, default=2,
                    help="gels per condition in the design when --gel-map is not given (SAT 3D D6: 2, field membership "
                         "unknown): the gel-level model is refitted under every possible field-to-gel assignment")
    ap.add_argument("--candidate-gel-map", default=None,
                    help="CSV stack,gel of a hypothesised (unconfirmed) assignment to highlight among the bounds")
    a = ap.parse_args()

    run_dir = Path(a.run_dir)
    out_dir = Path(a.out) if a.out else (run_dir / "morphology")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)

    cel = pd.read_csv(out_dir / "cells_morphology.csv")
    nuc = _load_nuclei(run_dir, out_dir)
    spacing = read_spacing_by_stack(run_dir)
    cel = ensure_shape_ceilings(cel, spacing)
    if "z_to_xy_rel_nucleus" not in cel.columns:
        cel = attach_nucleus_pairs(cel, nuc)

    gel_map = load_gel_map(a.gel_map, sorted(set(cel["stack"]) | set(nuc["stack"])))
    n_gels = gels_per_condition(gel_map)
    latent = None if a.gel_map else a.gels_per_condition
    scope = inference_scope(n_gels, latent)
    unit_col = "stack" if scope_is_descriptive(scope) else "gel"
    nuc["gel"] = nuc["stack"].map(gel_map)

    cel, fov_df, zcut_df = attach_spatial_covariates(run_dir, cel, gel_map)
    dcol = str(cel["depth_source"].iloc[0])
    cel, tail_stk, tail_cond = compute_tail_fractions(cel, rng)
    cel, gmm_info, gmm_stk, gmm_cond = fit_pooled_gmm(cel, rng, unit_col)
    models = fit_mixed_effects_models(cel, rng, unit_col)

    # Primary unit-mean OLS: add nuclear Z/XY and the containment-weighted cell Z/XY sensitivity
    nuc_ols, _ = fit_unit_mean_ols(nuc, "z_to_xy_ratio", unit_col)
    nuc_ols["outcome"] = "nuc_z_to_xy_ratio"
    w_ols, _ = fit_unit_mean_ols(cel, "z_to_xy_ratio", unit_col, weight_col="w_ml")
    w_ols["outcome"] = "z_to_xy_ratio_ml_weighted"
    ols_df = pd.concat([models["ols"], nuc_ols.assign(model="unit_mean_ols"), w_ols.assign(model="unit_mean_ols_weighted")],
                       ignore_index=True)
    w1_df, q_df = compute_distribution_distances(cel, rng, unit_col)

    # Gel-level bounds when the design had >= 2 gels per condition but field membership is unknown
    gab_per, gab_sum = pd.DataFrame(), pd.DataFrame()
    if latent and latent >= 2 and unit_col == "stack":
        cand = load_gel_map(a.candidate_gel_map, sorted(set(cel["stack"]))) if a.candidate_gel_map else None
        pers, sums = [], []
        # gel mean = mean over the gel's pooled cells (as --gel-map would give), or mean of its field means
        for weighting, eq in (("cells_pooled", False), ("fields_equal", True)):
            uv = pd.concat([stack_sums(cel, BOUND_OUTCOMES, equal_fields=eq),
                            stack_sums(nuc, ["z_to_xy_ratio"], {"z_to_xy_ratio": "nuc_z_to_xy_ratio"}, equal_fields=eq)],
                           ignore_index=True)
            p_, s_ = gel_assignment_bounds(uv, latent, candidate=cand, rng=np.random.default_rng(RNG_SEED + 1))
            if not s_.empty:
                pers.append(p_.assign(weighting=weighting))
                sums.append(s_.assign(weighting=weighting))
        if sums:
            gab_per, gab_sum = pd.concat(pers, ignore_index=True), pd.concat(sums, ignore_index=True)
            gab_sum["inference_scope"] = f"gel-level bounds ({latent} gels/condition, every field-to-gel assignment)"

    # Z/XY summary: cells, nuclei, cell / own-nucleus
    zxy_rows = []
    for c in CONDS:
        cc, nn = cel[cel["condition"] == c], nuc[nuc["condition"] == c]
        zxy_rows.append(dict(condition=c, n_cells=int(cc["z_to_xy_ratio"].notna().sum()), cell_zxy_median=float(cc["z_to_xy_ratio"].median()),
                             n_nuclei=int(nn["z_to_xy_ratio"].notna().sum()), nuc_zxy_median=float(nn["z_to_xy_ratio"].median()),
                             n_pairs=int(cc["z_to_xy_rel_nucleus"].notna().sum()), rel_median=float(cc["z_to_xy_rel_nucleus"].median())))
    zxy_df = pd.DataFrame(zxy_rows)

    # Containment-weighted vs unweighted condition means
    trunc_rows = []
    for c in CONDS:
        cc = cel[cel["condition"] == c]
        for m in ("z_to_xy_ratio", "eq_diam_um", "volume_um3", "p_protrusive"):
            ok = cc[m].notna()
            trunc_rows.append(dict(condition=c, metric=m, n_cells=int(ok.sum()), mean_unweighted=float(cc.loc[ok, m].mean()),
                                   mean_w_z=float(np.average(cc.loc[ok, m], weights=cc.loc[ok, "w_ml_z"])),
                                   mean_w_zxy=float(np.average(cc.loc[ok, m], weights=cc.loc[ok, "w_ml"]))))
    trunc_df = pd.DataFrame(trunc_rows)

    med_stk = cel.groupby("stack", observed=True).agg(
        med_height_um=(dcol, "median"),
        mean_local_nbr_75um=("local_nbr_75um", "mean"),
        mean_true_local_dens_mm3=("true_local_dens_mm3", "mean"),
        pct_touching_cell=("touches_cell", lambda s: 100.0 * s.mean()),
        pct_touching_any=("touches_any_mask", lambda s: 100.0 * s.mean()),
        med_solidity_3d=("solidity_3d", "median"),
        med_circularity_2d=("circularity_2d", "median"),
        med_aspect_ratio_xy=("aspect_ratio_xy", "median"),
    ).reset_index()
    stack_diag = fov_df.merge(med_stk, on="stack", how="left").merge(
        gmm_stk[["stack", "w_protrusive", "w_boot_lo", "w_boot_hi", "hard_protrusive_frac"]], on="stack", how="left")
    stack_diag = stack_diag.merge(zcut_df[["stack", "n_eligible", "n_z_end_cut", "frac_z_end_cut"]], on="stack", how="left")
    rc = spearmanr(stack_diag["fov_depth_um"], stack_diag["mean_true_local_dens_mm3"])
    rr = spearmanr(stack_diag["fov_depth_um"], stack_diag["mean_local_nbr_75um"])
    dens_check = dict(rho_corrected=float(rc.statistic), p_corrected=float(rc.pvalue), rho_raw=float(rr.statistic), p_raw=float(rr.pvalue))

    for t in (tail_cond, gmm_cond, models["me"], models["emm"], models["log"], models["me_iso"], ols_df, models["ols_iso"],
              w1_df, q_df, models["iso_touch"], zxy_df):
        t["inference_scope"] = scope

    tables = {
        "cells_morphology_enriched.csv": cel,
        "tail_fractions_per_stack.csv": tail_stk,
        "tail_fractions_by_condition.csv": tail_cond,
        "gmm_summary_per_stack.csv": gmm_stk,
        "gmm_summary_by_condition.csv": gmm_cond,
        "unit_mean_ols_primary.csv": ols_df,
        "unit_mean_ols_isolated.csv": models["ols_iso"],
        "mixed_effects_summary.csv": models["me"],
        "mixed_effects_emmeans.csv": models["emm"],
        "mixed_effects_logistic_protrusive.csv": models["log"],
        "mixed_effects_isolated_cells.csv": models["me_iso"],
        "isolated_vs_touching_summary.csv": models["iso_touch"],
        "stack_density_diagnostics.csv": stack_diag,
        "z_end_exclusion_by_stack.csv": zcut_df,
        "truncation_weighted_means.csv": trunc_df,
        "zxy_cell_vs_nucleus_summary.csv": zxy_df,
        "wasserstein_distances.csv": w1_df,
        "quantile_shifts.csv": q_df,
    }
    if not gab_sum.empty:
        tables["gel_assignment_bounds.csv"] = gab_sum
        tables["gel_assignment_per_assignment.csv.gz"] = gab_per
    for name, t in tables.items():
        t.to_csv(out_dir / name, index=False)
    (out_dir / "gmm_model_fit.json").write_text(json.dumps(gmm_info, indent=2))

    ctx = dict(scope=scope, unit=unit_col, n_stacks=int(cel["stack"].nunique()), depth_source=dcol, ols_iso=models["ols_iso"])
    render_fig4(cel, tail_cond, tail_stk, gmm_info, gmm_stk, gmm_cond, models["me"], out_dir / "fig4_tail_and_gmm_readouts", ctx)
    render_fig5(cel, stack_diag, models["me"], models["iso_touch"], models["me_iso"], out_dir / "fig5_density_confounding_and_mixed_effects", ctx)
    render_fig6(w1_df, q_df, out_dir / "fig6_distribution_distances_and_quantile_shifts", ctx)
    write_report(out_dir, dict(df=cel, scope=scope, unit=unit_col, fov=fov_df, zcut=zcut_df, nuc=nuc, gmm_info=gmm_info, gmm_cond=gmm_cond,
                               ols=ols_df, ols_iso=models["ols_iso"], me=models["me"], me_iso=models["me_iso"], log=models["log"],
                               iso_touch=models["iso_touch"], w1=w1_df, tail_cond=tail_cond, n_gels=n_gels, zxy=zxy_df,
                               trunc=trunc_df, dens_check=dens_check, gel_bounds=gab_sum, latent_gels=latent))

    # Console summary
    me = models["me"]
    print(f"Analyzed N={len(cel)} PASS nucleated cells across {cel['stack'].nunique()} stacks -> {out_dir}")
    gel_desc = n_gels if a.gel_map else f"{a.gels_per_condition} (field-to-gel membership unknown)"
    print(f"Gels per condition {gel_desc}; unit = {unit_col}; scope: {scope}; height covariate: {dcol}")
    print(f"MixedLM: converged all={bool(me['converged'].all())}; boundary fits "
          f"{int(me.groupby(['outcome', 'model'])['boundary_re'].first().sum())}/{me.groupby(['outcome', 'model']).ngroups}")
    ic = gmm_info["ic_table"]
    print("GMM BIC: " + ", ".join(f"K={k[1:]} {v['bic']:.1f}" for k, v in ic.items()) + f" -> BIC-selected K={gmm_info['bic_selected_k']}")
    print(f"\n=== PRIMARY {unit_col.upper()}-MEAN OLS (Holm within outcome) ===")
    print(ols_df[ols_df["outcome"].isin(["z_to_xy_ratio", "nuc_z_to_xy_ratio", "z_to_xy_rel_nucleus", "p_protrusive", "circularity_2d", "solidity_3d"])]
          [["outcome", "condition", "coef", "ci_lo", "ci_hi", "p", "p_holm", "f_p"]].round(4).to_string(index=False))
    if not gab_sum.empty:
        print(f"\n=== GEL-LEVEL BOUNDS ({latent} gels/condition, {int(gab_sum['n_assignments'].iloc[0])} field-to-gel assignments, "
              f"df {int(gab_sum['df_resid'].iloc[0])}) ===")
        print(gab_sum[gab_sum["condition"] == "VH"][["weighting", "outcome", "coef_median", "p_min", "p_median", "p_max",
                                                     "frac_holm_lt_05"]
                                                    + [c for c in ("candidate_p", "candidate_p_holm") if c in gab_sum]]
              .round(4).to_string(index=False))
    it = models["iso_touch"]
    n_iso = int(it.loc[(it["contact_def"] == "nucleated_neighbour") & (it["touches_cell"] == 0), "n_cells"].sum())
    print(f"\n=== ISOLATED CELLS (no nucleated-cell contact; n = {n_iso}) ===")
    print(it[(it["contact_def"] == "nucleated_neighbour") & (it["touches_cell"] == 0)]
          [["condition", "n_cells", "n_stacks", "min_cells_per_stack", "w_protrusive", "w_cluster_boot_lo", "w_cluster_boot_hi"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
