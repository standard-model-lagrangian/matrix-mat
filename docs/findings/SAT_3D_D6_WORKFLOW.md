# SAT 3D D6 — 3D Confocal Segmentation, Tuning, Fine-Tuning & Morphology Workflow

*Comprehensive, reproducible record of the 3D Leica `.lif` confocal workflow, software/package pins, chronological experiment log, parameter-tuning and fine-tuning benchmarks, whole-cell QC fixes, and 3D morphology statistical findings.*

![SAT 3D D6 End-to-End Workflow](../assets/sat3d_d6_workflow.svg)

---

## 1. Dataset & Acquisition Summary

- **Input container:** Leica LAS X `.lif` (`SAT3D_D6.lif`, `1,669,330,699` bytes; `17` 3D confocal z-stacks across `5` hydrogel conditions; `.lifext` sidecars contain only viewer pyramids and are ignored).
- **Experimental design (biological replicates = z-stacks):**
  - `E` (Elastic): `E-1` .. `E-5` (`5` stacks)
  - `ER` (Elastic-RGD): `ER-1` .. `ER-3` (`3` stacks)
  - `VL` (Viscoelastic-Low): `VL-1` .. `VL-3` (`3` stacks)
  - `VM` (Viscoelastic-Medium): `VM-1` .. `VM-3` (`3` stacks)
  - `VH` (Viscoelastic-High): `VH-1` .. `VH-3` (`3` stacks)
- **Channels:**
  - `ch0` — **405 nm** (`HyD 2`, `410–556 nm`, `2.01%` laser): nuclear stain (DAPI/Hoechst-type)
  - `ch1` — **561 nm** (`PMT 3`, `566–725 nm`, `1.0%` laser): F-actin (phalloidin)
- **Sampling & z-binning:**
  - Lateral voxel pitch: `dx = dy = 1.1375 µm/px`.
  - Raw axial step: `0.2017 µm` (`5×` mean-binned to `1.008 µm/slice` for 16 stacks) and `0.3006 µm` (`3×` mean-binned to `0.902 µm/slice` for `VM-2`), yielding `30–59` binned planes per stack (`26.0–53.2 µm` depth).

---

## 2. Exact Software, Package Versions & Model Provenance

### 2.1 GPU HPC Segmentation & Fine-Tuning Environment

Defined in [`scripts/nemo/setup_env.sbatch`](../../scripts/nemo/setup_env.sbatch) and pinned in [`scripts/nemo/requirements-cx3.txt`](../../scripts/nemo/requirements-cx3.txt) (Slurm GPU nodes: NVIDIA L40 and A100-SXM4-80GB; PBS cluster: NVIDIA L40S with Python `3.12.3`).

| Component | Exact Version / Pin | Role in Pipeline |
| :--- | :--- | :--- |
| Python | `3.13.1` (Slurm) / `3.12.3` (PBS) | Runtime |
| `torch` / `torchvision` | `2.6.0+cu124` / `0.21.0` | CUDA 12.4 deep learning inference & fine-tuning |
| `cellpose` | `4.2.1.1` | 3D flow prediction (`do_3D=True`), `_compute_masks`, `train.train_seg` |
| `segment-anything` | `1.0` | SAM backbone required by Cellpose-SAM |
| `cpsam_v2` weights | `sha256: 0f1cc3f7ecdd8a037a57c6c48d9d8921391be4cbce3fa9f13c3e3a2e1253c667` | Pinned Cellpose-SAM model (see [`models.lock.json`](../../models.lock.json)) |
| `numpy` | `2.5.5` | Array operations & percentile normalization |
| `scipy` | `1.18.1` | `ndimage.zoom`, Gaussian flow smoothing, distance transforms |
| `scikit-image` | `0.26.0` | Region properties & boundary overlays |
| `pandas` | `3.1.1` | Per-object feature tables & stack summaries |
| `tifffile` | `2026.11.26` | ImageJ hyperstack & mask I/O (`zlib`-compressed `uint16`) |
| `opencv-python-headless` | `5.1.0.95` | Image/flow backend dependency |
| `fastremap` / `fill_voids` / `roifile` | `1.21.0` / `2.1.2` / `2026.11.6` | Label relabeling, hole filling, ROI handling |
| `matplotlib` | `3.11.2` | Overlay & QC figure rendering |

### 2.2 Local QC, Interactive Curation & Morphology / Statistical Environment

| Component | Exact Version / Pin | Role in Pipeline |
| :--- | :--- | :--- |
| Python | `3.13.3` | Local analysis runtime |
| `scripts/lif_reader.py` | Pure Python (`stdlib` + `numpy`) | Binary `.lif` XML header & block parser (no external `readlif` dependency) |
| `napari` | Interactive Python environment | 3D GT crop correction (`cpsam_tune.py annotate`) & fragment QC (`view_filter_examples.py`) |
| `scikit-image` | `0.26.0` | Marching-cubes 3D surface area (`sphericity_3d`), 3D convex-hull solidity, 2D max-slice shape |
| `scipy` | `1.18.1` | `cKDTree` 75 µm 3D neighbor density, Kruskal–Wallis, Mann–Whitney U, Wasserstein-1 (`W1`) |
| `scikit-learn` | `1.9.0` | `StandardScaler` & 2-component `GaussianMixture` (`n_init=50`) |
| `statsmodels` | `0.15.0` | `mixedlm` (REML), cluster-robust Exchangeable `gee`, `BinomialBayesMixedGLM` (VB) |
| `pandas` / `matplotlib` | `3.0.5` / `3.11.1` | CSV aggregation & publication Figures 1–6 (PNG + PDF) |

---

## 3. Chronological Run Order & Discoveries

### Step 1 — LIF Ingestion & Baseline 3D Run (`full_3d`)

- **Scripts:** [`scripts/lif_reader.py`](../../scripts/lif_reader.py) → [`scripts/segment_lif_3d.py`](../../scripts/segment_lif_3d.py) ([`scripts/segment_lif_3d.pbs`](../../scripts/segment_lif_3d.pbs))
- **What ran:** All 17 z-stacks were z-binned to ~`1.0 µm` and segmented in 3D (`do_3D=True`, frozen `cpsam_v2`) using Cellpose's default normalization (`p1-99`), `diameter=13.3`, `cellprob=0.0`, `flow_threshold=0.4`, `stitch_threshold=0.25`.
- **Two critical bugs / failure modes discovered:**
  1. **Empty-gel `p99` normalization drift:** `97–99%` of each z-stack is empty hydrogel. Consequently, the whole-stack 99th percentile (`ch0_p99`) drifted dramatically across stacks with cell density (`13.2` in `E-5`, `27.4` in `ER-1`, `36.4` in `E-1`, `74.2` in `VH-2` out of 255). Dim cytoplasmic 405 nm bleed-through (`~20–80`) was stretched into the nuclear intensity band, inflating nuclear volumes and creating halo artifacts (`15.6–22.3%` halo fraction).
  2. **Whole-cell fragment & SNR contamination:** `measure()` counted sub-`250 µm³` nuclear fragments inside `n_nuclei`, cell `min_vol` was `150 µm³` (letting debris pass), and `act_snr >= 5` was not enforced on `PASS` cells—yielding **18.7%** pooled false multinucleation (`787` PASS nucleated cells) and **7.6%** 1:1 cell-to-nucleus collapse (`cell/nuc vol < 1.2`).
- **Baseline benchmark score (on 10-crop GT):** Test PQ = `0.445`, F1@0.5 = `0.602`, matched mIoU = `0.739`, predicted/GT volume ratio = `1.209`.

---

### Step 2 — Stratified 10-Crop 3D Ground-Truth Benchmark (`cpsam_tune.py`)

- **Scripts:** `python scripts/cpsam_tune.py crops` and `annotate` ([`scripts/cpsam_tune.py`](../../scripts/cpsam_tune.py))
- **Sampling strategy:** Selected `10` full-depth `160 × 160 px` crops (`+ 32 px` evaluation padding = `224 × 224` padded window) from distinct stacks: **1 dense + 1 sparse crop per condition**, split `5` tune / `5` test with dense and sparse crops balanced across both splits.
- **Manual curation & GT hygiene (`napari`):**
  - Preserved raw initializations as `gt_nuclei_raw.tif`.
  - Corrected splits, merges, missed nuclei, and false objects (excluding touching `x/y` borders during scoring and ignoring fragments `< 250 µm³`).
  - Cleaned disconnected 26-connected label-ID collisions, removed `< 50`-voxel brush specks, and audited oversized labels.
  - Total curated GT objects: **141 labeled nuclei** (**106 interior whole GT nuclei ≥ 250 µm³** scored by `cpsam_tune.py score`: `60` tune / `46` test; `cpsam_finetune.py` matches `107` non-edge nuclei: `60` tune / `47` test).

| Split | Crop ID | Stack | Density | Binned Shape `(Z, Y, X)` | Rescaled Shape (`30/11 × aniso`) | Total GT Labels | FG Slices | BG Slices | Total 2D Frames |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `tune` | `E_dense_E-1` | `E-1` | dense | `(38, 160, 160)` | `(91, 436, 436)` | 22 | 118 | 30 | 148 |
| `tune` | `ER_sparse_ER-2` | `ER-2` | sparse | `(32, 160, 160)` | `(77, 436, 436)` | 9 | 70 | 18 | 88 |
| `tune` | `VL_dense_VL-3` | `VL-3` | dense | `(38, 160, 160)` | `(91, 436, 436)` | 13 | 102 | 26 | 128 |
| `tune` | `VM_sparse_VM-3` | `VM-3` | sparse | `(35, 160, 160)` | `(84, 436, 436)` | 6 | 76 | 19 | 95 |
| `tune` | `VH_dense_VH-3` | `VH-3` | dense | `(41, 160, 160)` | `(99, 436, 436)` | 28 | 144 | 16 | 160 |
| `test` | `E_sparse_E-2` | `E-2` | sparse | `(30, 160, 160)` | `(72, 436, 436)` | 11 | 102 | 26 | 128 |
| `test` | `ER_dense_ER-1` | `ER-1` | dense | `(42, 160, 160)` | `(101, 436, 436)` | 17 | 113 | 28 | 141 |
| `test` | `VL_sparse_VL-2` | `VL-2` | sparse | `(36, 160, 160)` | `(87, 436, 436)` | 9 | 87 | 22 | 109 |
| `test` | `VM_dense_VM-2` | `VM-2` | dense | `(59, 160, 160)` | `(127, 436, 436)` | 15 | 139 | 35 | 174 |
| `test` | `VH_sparse_VH-1` | `VH-1` | sparse | `(52, 160, 160)` | `(125, 436, 436)` | 11 | 122 | 30 | 152 |
| **Total** | **10 crops** | **10 stacks** | **5d / 5s** | — | — | **141** | **1,073** | **250** | **1,323** |

---

### Step 3 — Nuclear Normalization Screens & Full-Context 3D Parameter Grid

- **Scripts:** [`scripts/nemo/norm_test.sbatch`](../../scripts/nemo/norm_test.sbatch), [`scripts/nemo/norm_test_v2.sbatch`](../../scripts/nemo/norm_test_v2.sbatch), [`scripts/norm_report.py`](../../scripts/norm_report.py), [`scripts/nemo/cpsam_tune.sbatch`](../../scripts/nemo/cpsam_tune.sbatch)
- **Why crop-context tuning failed and how it was fixed:**
  - The initial parameter grid (`tuning/grid/`, crop-only context) normalized and tiled each `224 × 224` crop in isolation. Because dense crops had `p99` up to `2×` higher than the full stack, even the production-equivalent setting only reached `PQ = 0.71` against production masks.
  - **Fix:** Switched to `--context full` in `cpsam_tune.py grid` (runs `model.eval` on the whole binned stack, then extracts the padded crop of flows `dP` and `cp` for mask reconstruction) gated by a mandatory smoke test (`baseline vs production PQ >= 0.95`).
- **4-stack normalization screens (`E-1`, `E-5`, `ER-1`, `VH-2`):**
  - `normtest` (4 linear bounds: `p1-99`, `p1-99.9`, `p1-99.95`, `bg-255`): raising the upper percentile from `p99` to `p99.95` stabilized normalization across sparse (`E-5`, `hi=103.4`) and dense (`E-1`, `hi=240.8`) stacks.
  - `normtest_v2` (5 configs: `p9995_d11_cp15`, `g16_d11_cp05`, `g20_d11_cp0`, `f15_d11_cp05`, `unmix_g14_d11_cp05`): `p9995_d11_cp15` preserved the highest agreement with baseline foreground (`fg_dice_production` `0.833–0.903`) while tightening nuclear masks (`halo_frac` dropped from `0.156–0.223` down to `0.080–0.167`).
- **Full-context 3D parameter grid (`grid_full` 64 settings + `grid_norm` 90 settings = 154 evaluated / 136 unique settings; 91 ranked in `ranking.csv`):**

| Rank | Setting | Norm | Diam (`px`) | `cellprob` | Smooth | Test PQ | Tune PQ | Test F1@0.5 | Test mIoU | Test Vol Ratio | Test Merges / Splits |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | **`d11_ri1_cp1.5_s0_np1-99.95`** | **`p1-99.95`** | **11.0** | **1.5** | **0** | **0.699** | **0.515** | **0.769** | **0.909** | **1.000** | **0 / 1** |
| #2 | `d11_ri1_cp1.5_s0_np1-99.9` | `p1-99.9` | 11.0 | 1.5 | 0 | 0.681 | 0.514 | — | — | — | — |
| #5 | `d11_ri1_cp1.5_s1_np1-99.9` | `p1-99.9` | 11.0 | 1.5 | 1 | 0.644 | 0.483 | — | — | — | — |
| #6 | `d11_ri1_cp1.5_s1_np1-99.95` | `p1-99.95` | 11.0 | 1.5 | 1 | 0.656 | 0.481 | — | — | — | — |
| #9 | `d11_ri1_cp1.5_s0` | `p1-99` | 11.0 | 1.5 | 0 | 0.583 | 0.450 | — | — | — | — |
| #47 | `production` (baseline) | `p1-99` | 13.3 | 0.0 | 0 | 0.445 | 0.383 | 0.602 | 0.739 | 1.209 | 0 / 5 |

- **Locked Nuclear Winner:** `--norm p1-99.95 --diameter 11 --cellprob 1.5` (frozen `cpsam_v2`, `ri=1.0`, `flow3d_smooth=0.0`), improving Test PQ by **+0.254** (`0.445 → 0.699`) and Test mIoU from `0.739 → 0.909` with exact volume calibration (`1.000`).
- **17-stack nuclear rerun:** [`scripts/nemo/segment_full_17.sbatch`](../../scripts/nemo/segment_full_17.sbatch) wrote `full_3d_p9995_d11_cp15` (`1,301` raw nuclei, `916` whole, **`779` PASS nuclei**).

---

### Step 4 — 2D Orthoslice Fine-Tuning Benchmark (Evaluated, Frozen Weights Retained)

- **Scripts:** [`scripts/cpsam_finetune.py`](../../scripts/cpsam_finetune.py), [`scripts/nemo/finetune_cpsam.sbatch`](../../scripts/nemo/finetune_cpsam.sbatch), [`scripts/nemo/finetune_ep30.sbatch`](../../scripts/nemo/finetune_ep30.sbatch), [`scripts/nemo/finetune_eval_v1.sbatch`](../../scripts/nemo/finetune_eval_v1.sbatch)
- **Hardware:** NVIDIA A100-SXM4-80GB (`ga100` partition).
- **Exact frame extraction & normalization parity:**
  1. Each binned crop volume (`ch0`) was normalized using the **full-stack** `p1-99.95` `(lo, hi)` bounds (`(raw_crop - lo) / (hi - lo)`) so training matched inference scaling.
  2. Crops were isotropically rescaled to Cellpose's internal `30 px` scale (`rescale = 30.0 / 11.0`, axial factor `anisotropy × 30.0 / 11.0`, `order=1` for image, `order=0` nearest-neighbor for GT labels).
  3. 2D orthoslices were sampled along **XY** (`z` step `2`), **XZ** (`y` step `8`), and **YZ** (`x` step `8`). Each 2D label slice was split into 8-connected components (`>= 15 px` contiguous `int32` IDs).
  4. Empty-gel negative slices (`bg_slices`) were subsampled evenly up to `min(len(bg), max(4, round(0.25 * len(fg))))` to suppress background false positives.
  5. **Total frames across all 10 crops:** **1,323 2D frames** (**1,073 foreground** + **250 empty-gel background**).
- **Training hyperparameters (`cellpose.train.train_seg`):**
  - `batch_size=8`, `bsize=256`, `weight_decay=0.1`, `scale_range=0.25`, `normalize={"normalize": False}`, `rescale=False`, `min_train_masks=0`, `seed=42`.
  - Swept `lr ∈ {1e-5, 3e-5}`, `nimg_per_epoch ∈ {256 (5/5 CV), 320 (8/2 split)}`, evaluating checkpoints at `ep10`, `ep20`, `ep30`, `ep50`, `ep100` across `cellprob ∈ {0, 0.5, 1, 1.5, 2}` and `smooth ∈ {0, 1}` with exact full-stack `p1-99.95` bounds.

| Suite / Experiment | Train / Held-Out Crops | Train / Val 2D Frames | Epochs (`lr`) | Best Checkpoint & Setting | Held-Out PQ | Held-Out F1@0.5 | Held-Out F1@0.3 | Held-Out mIoU | Held-Out Merges / Splits |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `finetune_ep30 / foldA_lr1e5` | 5 tune / 5 test | **619 / 704** | 30 (`1e-5`) | `ep30_cp0_s1` | 0.560 | 0.760 | 0.900 | 0.737 | 0 / 0 |
| `finetune_ep30 / foldB_lr1e5` | 5 test / 5 tune | **704 / 619** | 30 (`1e-5`) | `ep20_cp1_s1` | 0.367 | 0.539 | 0.783 | 0.681 | 1 / 0 |
| `finetune_ep30 / split82_lr1e5` | 8 train / 2 dense | **1,008 / 315** | 30 (`1e-5`) | `ep10_cp0_s0` | **0.595** | **0.792** | 0.906 | **0.751** | 0 / 0 |
| `finetune_v1 / foldA_lr1e5` | 5 tune / 5 test | **619 / 704** | 100 (`1e-5`) | `ep100_cp0_s0` | 0.529 | 0.769 | 0.901 | 0.687 | 1 / 0 |
| `finetune_v1 / foldA_lr3e5` | 5 tune / 5 test | **619 / 704** | 100 (`3e-5`) | `ep100_cp0_s1` | 0.474 | 0.696 | 0.891 | 0.682 | 1 / 0 |
| `finetune_v1 / foldB_lr1e5` | 5 test / 5 tune | **704 / 619** | 100 (`1e-5`) | `ep50_cp0_s1` | 0.385 | 0.561 | 0.800 | 0.686 | 1 / 0 |
| `finetune_v1 / split82_lr1e5` | 8 train / 2 dense | **1,008 / 315** | 100 (`1e-5`) | `ep100_cp0_s1` | 0.518 | 0.694 | **0.939** | 0.746 | 0 / 0 |
| **Frozen Winner (Reference)** | **—** | **—** | **0 (frozen)** | **`d11_ri1_cp1.5_s0_np1-99.95`** | **0.699** | **0.769** | — | **0.909** | **0 / 1** |

- **Decision (Why frozen weights were kept):** 2D orthoslice fine-tuning reduced merges (`5 → 0–1`) and eliminated splits (`3 → 0`) while boosting coarse object detection (`F1@0.3` up to `0.939`), **but** training on 2D `XY/XZ/YZ` slices with `bsize=256` softened boundary sharpness (`mIoU 0.681–0.751` vs `0.909` frozen) and reduced held-out `PQ` (`0.367–0.595` vs `0.699` frozen). Therefore, frozen `cpsam_v2` weights with `p1-99.95 / d=11 / cp=1.5` were retained for production nuclei.

---

### Step 5 — Whole-Cell Fixes, 6-Config Screen, Napari QC & Final 17-Stack Run (`full_3d_final`)

- **Whole-cell pipeline fixes in [`scripts/segment_lif_3d.py`](../../scripts/segment_lif_3d.py):**
  1. `measure()` now counts only whole nuclei (`volume_um3 >= 250 µm³` and not `too_small|single_plane|low_signal`) in `n_nuclei`, logging nuclear fragments separately as `n_nuc_fragments`.
  2. Raised whole-cell minimum volume gate from `150 µm³` to `250 µm³`.
  3. Enforced `act_snr >= 5` directly for `PASS` cells.
  4. Added `--cell-diameter`, `--cell-norm`, `--cell-cellprob`, `--cell-channels`, and `--reuse-nuclei-from` so cell tuning reuses the locked nuclear masks without re-running nuclear inference.
  5. Aligned [`scripts/qc_masks.py`](../../scripts/qc_masks.py) definitions with `summary_by_stack.csv`.
- **6-config × 4-stack whole-cell screen ([`scripts/nemo/cell_screen.sbatch`](../../scripts/nemo/cell_screen.sbatch) on `E-1`, `E-5`, `ER-1`, `VH-2`):**

| Config | Cell Params | PASS Cells | PASS w/ Nuc | Mean Multinuc | Mean No-Nuc | Nuc-in-Cell | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `d13_p99_cp0` | `d=13.3, p1-99, cp=0, act_nuc` | 235 | 163 | 6.5% | 27.1% | 99.8% | Over-splits larger spread cells |
| `d16_p99_cp0` | `d=16, p1-99, cp=0, act_nuc` | 215 | 153 | 8.3% | 24.4% | 99.4% | Tighter `p99` drops dimmer cortex |
| `d16_p999_cp0` | `d=16, p1-99.9, cp=0, act_nuc` | 229 | 166 | 9.3% | 24.2% | 99.4% | Strong candidate |
| `d16_p999_cp05` | `d=16, p1-99.9, cp=0.5, act_nuc` | 232 | 169 | 9.1% | 23.8% | 99.4% | Slightly tighter boundary |
| **`d20_p999_cp0`** | **`d=20, p1-99.9, cp=0, act_nuc`** | **228** | **165** | **9.2%** | **24.3%** | **100.0%** | **Selected winner (100% containment)** |
| `d16_p999_cp0_actonly` | `d=16, p1-99.9, cp=0, act_only` | 163 | 138 | 21.4% | 13.4% | 99.6% | Fails: merges adjacent cells (`21.4%` multinuc) |

- **Interactive `napari` fragment audit:** [`scripts/view_filter_examples.py`](../../scripts/view_filter_examples.py) verified across `VH-2`, `ER-1`, `E-1`, and `E-5` that excluded nuclear fragments and `150–250 µm³` specks were true debris/apical cuts rather than intact cells.
- **Final 17-stack run (`full_3d_final` via [`scripts/nemo/segment_final_17.sbatch`](../../scripts/nemo/segment_final_17.sbatch)):**

| Metric (17 stacks) | Baseline (`full_3d`) | Final (`full_3d_final`) | Impact |
| :--- | :---: | :---: | :--- |
| Total / Whole / PASS Nuclei | `1,388` / `983` / `797` | `1,301` / `916` / **`779`** | Tighter, drift-free nuclear boundaries |
| Total / PASS / PASS Nucleated Cells | `1,678` / `997` / `787` | `1,375` / `843` / **`613`** | Removes debris & uncoupled artifacts |
| Pooled False Multinucleation (`PASS` w/ nuc) | `18.7%` | **`9.0%`** | **>2× reduction** (stack mean `18.4% → 8.3%`) |
| 1:1 Nuclear Collapse (`cell/nuc vol < 1.2`) | `7.6%` (`8.5%` `nuc/cell > 0.8`) | **`1.4%`** (`1.8%` `nuc/cell > 0.8`) | **>5× reduction** |
| Median Cell Volume (`PASS` nucleated) | `2,824.8 µm³` | **`3,885.2 µm³`** | Recovers true cytoplasmic extent |
| Nuclear Containment (`frac_nuclei_in_cell`) | `99.0%` | **`99.8%`** | Near-complete nuclear–cell pairing |

---

### Step 6 — 3D Morphology Reference & Statistical Discoveries (Figures 1–6)

- **Scripts:** [`scripts/plot_morphology_reference.py`](../../scripts/plot_morphology_reference.py) (Figs 1–3) & [`scripts/analyze_morphology_advanced.py`](../../scripts/analyze_morphology_advanced.py) (Figs 4–6)
- **Cohort:** `779` PASS nuclei and `613` PASS nucleated cells across all `17` z-stacks.
- **Key biological & methodological discoveries:**
  1. **3D Axial Elongation (`Z/XY`) Tracks Viscoelasticity Independently of Density & Contact:**
     - Cell `z_to_xy_ratio` median rises monotonically from Elastic (`E: 0.85`, `ER: 0.92`) through Viscoelastic (`VL: 1.02`, `VM: 1.19`, `VH: 1.24`; stack-level Kruskal–Wallis `p = 0.0061`).
     - Under conservative `t(df=12)` `MixedLM` inference across edge-density (`M2`), mask-contact (`M3`), and actin-SNR (`M4`) adjustments (with 561 nm actin laser locked at `1.0%` across all `17` stacks), `VH vs E` retains `+0.411` (`M2`), `+0.409` (`M3`), and `+0.355` (`M4`, all `p_t < 1e-4`, unadjusted `+0.422`, stack `ICC 0.003 → 0.001`), proving axial spreading is not a density or contact artifact.
  2. **2-State Morphology Mixture (`ΔBIC = 264.4`):**
     - Pooled 2-component GMM on standardized `(solidity_3d, circularity_2d, log(aspect_ratio_xy))` strongly favors 2 states (`BIC 4427.4 → 4163.1`; `shape_pc1` explains `74.3%` variance across `-Sol, -Circ, +logAR`):
       - **Rounded state** (`w = 0.477`): `solidity = 0.839`, `circularity = 0.884`, `AR_xy = 1.272`
       - **Protrusive / elongated state** (`w = 0.523`): `solidity = 0.697`, `circularity = 0.695`, `AR_xy = 1.657`
     - Protrusive mixture weight increases from `E: 0.342` → `VL: 0.500` → `VM: 0.519` → `ER: 0.552` → `VH: 0.640`.
  3. **Edge-Volume Correction & Direct 3D Mask-Contact Confounding (`M2–M4`):**
     - Raw `75 µm` sphere counts clipped differently by stack thickness (`E` mean inside-FOV sphere fraction = `0.294` vs `VH` = `0.400`); normalizing by exact inside-FOV sphere volume (`true_local_dens_mm3`, `M2`) removes Z-thickness bias.
     - Direct 3D mask contact (`n_touching_masks`) dominates ambient crowding: correlation with `p_protrusive` decays sharply with distance (`n_touching_masks`: `r = +0.534`; `0–30 µm`: `r = +0.362`; `30–75 µm`: `r = +0.232`; `75–150 µm`: `r = +0.027`).
     - In Logistic GEE (`is_protrusive ~ condition + true_local_dens_z + n_touch_z + z_um_z`), `n_touch_z` carries `OR = 3.96 [3.09–5.06], p < 1e-4` while `true_local_dens_z` drops to `OR = 1.04, p = 0.742`; **`VH` (`OR = 2.37 [1.40–4.00], p = 0.001`)** and **`VM` (`OR = 2.06 [1.14–3.72], p = 0.016`)** retain independent protrusive enrichment.
     - In conservative `t(df=12)` `MixedLM`, `VH vs E` on `p_protrusive` remains significant across `M2` (`+0.170, p_t = 0.042`), `M3` (`+0.145, p_t = 0.016, ICC 0.076 → 0.003`), and `M4` (`+0.130, p_t = 0.040`).
  4. **Isolated Single Cells Only (`touches_cell == 0`, `n = 188`):**
     - Removing all cell–cell contact confirms the intrinsic viscoelasticity effect: `w_protrusive` increases from Elastic (`E: 0.139 [0.057–0.247]`, `ER: 0.157 [0.067–0.337]`) and low-viscoelasticity (`VL: 0.206 [0.091–0.331]`) to **`VM: 0.327 [0.170–0.483]`** and **`VH: 0.321 [0.189–0.457]`** (while touching cells show `w_protrusive` `0.570–0.712`).
  5. **Distributional Shifts (`Wasserstein-1` vs `E`):** `VH` exhibits the strongest distribution-wide shifts on `z_to_xy_ratio` (`W1 = 0.423`, `2.25 SD_E`, `p = 0.0005`), `circularity_2d` (`W1 = 0.097`, `0.80 SD_E`, `p = 0.0005`), `p_protrusive` (`W1 = 0.298`, `0.75 SD_E`, `p = 0.0005`), and `solidity_3d` (`W1 = 0.058`, `0.65 SD_E`, `p = 0.0005`).

---

## 4. End-to-End Reproduction Commands

> All paths below are relative to the repository root (`matrix-mat`). Cluster scripts require setting `SAT3D_WORK_DIR` to your scratch/work directory containing `data/SAT3D_D6.lif`, `models/cpsam_v2`, `code/`, and `logs/`.

```bash
# 1. Inspect Leica .lif series and metadata
python scripts/lif_reader.py path/to/SAT3D_D6.lif --channels

# 2. (Optional) Nuclear normalization & parameter tuning benchmark on GPU cluster
python scripts/cpsam_tune.py crops path/to/SAT3D_D6.lif \
  --results output/if3d_SAT_3D_D6/full_3d --out output/if3d_SAT_3D_D6/tuning
python scripts/cpsam_tune.py annotate output/if3d_SAT_3D_D6/tuning   # requires napari
SAT3D_WORK_DIR=/path/to/cluster_work bash scripts/nemo/submit.sh
python scripts/cpsam_tune.py score output/if3d_SAT_3D_D6/tuning

# 3. (Optional) 2D orthoslice fine-tuning benchmark (dry-run locally, train on A100)
python scripts/cpsam_finetune.py path/to/SAT3D_D6.lif \
  --tuning output/if3d_SAT_3D_D6/tuning --out output/if3d_SAT_3D_D6/tuning/finetune_test \
  --exp split82_lr1e5 --dry-run
SAT3D_WORK_DIR=/path/to/cluster_work sbatch --array=0-2 scripts/nemo/finetune_ep30.sbatch

# 4. Production 3D nuclei + whole-cell segmentation across all 17 z-stacks
#    (Single-stack local/GPU example; on Slurm use scripts/nemo/submit_full_17.sh + segment_final_17.sbatch)
python scripts/segment_lif_3d.py path/to/SAT3D_D6.lif \
  -o output/if3d_SAT_3D_D6/full_3d_final \
  --targets nuclei cells \
  --norm p1-99.95 --diameter 11 --cellprob 1.5 \
  --cell-diameter 20 --cell-norm p1-99.9 --cell-cellprob 0.0 --cell-channels act_nuc \
  --model-path models/cpsam_v2 --batch-size 32

# 5. Plausibility QC & interactive fragment inspection
python scripts/qc_masks.py output/if3d_SAT_3D_D6/full_3d_final output/if3d_SAT_3D_D6/full_3d --lif path/to/SAT3D_D6.lif
python scripts/view_filter_examples.py VH-2 --run-dir output/if3d_SAT_3D_D6/full_3d_final --lif path/to/SAT3D_D6.lif

# 6. Generate 3D morphology reference (Figs 1-3) & advanced statistical report (Figs 4-6)
python scripts/plot_morphology_reference.py --run-dir output/if3d_SAT_3D_D6/full_3d_final
python scripts/analyze_morphology_advanced.py --run-dir output/if3d_SAT_3D_D6/full_3d_final
```
