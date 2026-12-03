# SAT 3D D6 — 3D Confocal Segmentation, Tuning, Fine-Tuning & Morphology Workflow

*Reproducible record of the 3D Leica `.lif` confocal workflow, software/package pins, chronological experiment log, parameter-tuning and fine-tuning benchmarks, whole-cell QC, and descriptive 3D morphology. Revised after the December 2026 audit: claims that the data cannot support were removed or qualified, and each section says what the numbers can and cannot show.*

![SAT 3D D6 End-to-End Workflow](../assets/sat3d_d6_workflow.svg)

> **Read this first — what this dataset can and cannot show** (management summary and re-annotation plan: [SAT 3D D6 audit, 2026-12-03](SAT_3D_D6_AUDIT_2026-12-03.md))
>
> 1. **Two gels per condition; which field came from which gel is not recorded.** The 17 z-stacks are fields within 10 gels. Treating fields as independent overstates precision, so the field-level p-values below (df = 12) are anti-conservative. The gel-level model (10 gel means, df = 5) was refitted under all 1,215 possible field-to-gel assignments (§3, Step 6). Only the Z/XY rise (VM and VH vs E, in cells and nuclei) holds under every assignment. The shape differences (circularity, protrusive weight, solidity) pass Holm under 0–42% of assignments, depending on the assignment and on how fields are weighted. Stage positions and acquisition settings suggest one split (`sat3d_d6_candidate_gel_map.csv`, unconfirmed); under it no shape contrast passes. Recording the actual split would replace the bounds with one answer. Even then, 2 gels per condition leave little power.
> 2. **The nuclear tuning benchmark is anchored to the setting it selected.** 8 of 10 ground-truth crops (all 5 test crops) were seeded from the selected setting's masks and edited without polishing edges, so its scores measure how little was edited. The benchmark does not show that the selected nuclear setting is more accurate than production (§3, Step 2–3).
> 3. **Z/XY is not axially calibrated.** A 20x/0.75 dry objective imaged into hydrogel with nominal z steps and no refractive-index correction. Nuclei show the same Z/XY rise as their cells, and nuclear Z/XY rises with height above the lowest imaged plane in 15 of 17 stacks (pooled within-stack slope +0.12 per 10 µm, 95% CI 0.07–0.18). The condition trend is real in these images but its cause (cell shape, gel optics, cell position in the gel) is unresolved without a per-gel axial reference such as beads (§3, Step 6).
> 4. **The nuclear channel was acquired differently in the reference condition.** 405 nm laser 2.01% on E-1..3 vs 1.01% elsewhere; master HyD gain 74.7–90.4 on all E fields vs 100.2 on every other field. Nuclear intensities are not comparable across stacks, and E-1..3 have 9–11% of raw nuclear voxels saturated at 255 (0.4–4% elsewhere; `nuc_frac_voxels_saturated_raw`). This does not explain the Z/XY trend (E-1..3 and E-4/5 have the same nuclear Z/XY), but E differs from all other conditions in acquisition as well as in material.

---

## 1. Dataset & Acquisition Summary

- **Input container:** Leica LAS X `.lif` (`SAT3D_D6.lif`, `1,669,330,699` bytes; `17` 3D confocal z-stacks across `5` hydrogel conditions; `.lifext` sidecars contain only viewer pyramids and are ignored). Leica TCS SP8 on an inverted DMI8 stand, HC PL APO CS2 20x/0.75 **dry**, zoom 1, pinhole 1 AU.
- **Design (2 gels per condition; stacks = fields within them; which field came from which gel is not recorded):**
  - `E` (Elastic): `E-1` .. `E-5` (`5` fields)
  - `ER` (Elastic-RGD): `ER-1` .. `ER-3` (`3` fields; ER-3 imaged last in the session, ~12 mm from ER-1/2)
  - `VL` (Viscoelastic-Low): `VL-1` .. `VL-3` (`3` fields)
  - `VM` (Viscoelastic-Medium): `VM-1` .. `VM-3` (`3` fields)
  - `VH` (Viscoelastic-High): `VH-1` .. `VH-3` (`3` fields)
- **Channels:**
  - `ch0` — **405 nm** → `HyD 2` (`410–556 nm`): nuclear stain (DAPI/Hoechst-type). Laser **2.01%** on `E-1..3`, **1.01%** on all other stacks; master HyD gain `74.7–90.4` on the E stacks, `100.2` on all others (per-sequence gain is not stored in this LIF).
  - `ch1` — **561 nm** (`1.0%` on all stacks) → `PMT 3` (`566–725 nm`): F-actin (phalloidin). PMT gain is not recorded per sequence.
- **Sampling & z-binning:**
  - Lateral voxel pitch: `dx = dy = 1.1375 µm/px` (512 × 512 px fields).
  - Raw axial step: `0.2017 µm` (`5×` mean-binned to `1.008 µm/slice` for 16 stacks) and `0.3006 µm` (`3×` mean-binned to `0.902 µm/slice` for `VM-2`), yielding `30–59` binned planes per stack (`26.0–53.2 µm` depth). z steps are **nominal** (no correction for the dry-objective / aqueous-gel refractive-index mismatch).
  - `E-1` was acquired top-down (negative z length): its plane 0 is the highest focal plane. `lif_reader.py` now records `z_reversed`; `measure()` reports `z_from_bottom_um` and per-face border flags oriented physically.
- **Stack depth differs by condition** (median E 30 µm, VH 41 µm; operator-chosen ranges). Cells sit in thin layers: the z-IQR of whole nuclei (≥ 250 µm³, multi-plane, not dim; border-touching included) is `2.7–9.2 µm` (median `5.9`) in 15 stacks and `13 µm` in VH-1/VH-3.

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
| `scikit-learn` | `1.9.0` | `StandardScaler` & full-covariance `GaussianMixture`, K = 1–5 scanned by BIC/AIC (`n_init=50`); K = 2 kept as a summary |
| `statsmodels` | `0.15.0` | `OLS` on stack means (primary, df = 12), `mixedlm` (REML; boundary fits flagged), Exchangeable `gee` with bias-reduced (Mancl–DeRouen) covariance, `BinomialBayesMixedGLM` (VB; not for inference) |
| `pandas` / `matplotlib` | `3.0.5` / `3.11.1` | CSV aggregation & publication Figures 1–6 (PNG + PDF) |

---

## 3. Chronological Run Order & Findings

### Step 1 — LIF Ingestion & Baseline 3D Run (`full_3d`)

- **Scripts:** [`scripts/lif_reader.py`](../../scripts/lif_reader.py) → [`scripts/segment_lif_3d.py`](../../scripts/segment_lif_3d.py) ([`scripts/segment_lif_3d.pbs`](../../scripts/segment_lif_3d.pbs))
- **What ran:** All 17 z-stacks were z-binned to ~`1.0 µm` and segmented in 3D (`do_3D=True`, frozen `cpsam_v2`) with Cellpose's default normalization (`p1-99`), `diameter=13.3`, `cellprob=0.0`, `flow_threshold=0.4` (`stitch_threshold` is ignored in 3D mode).
- **Issues found:**
  1. **Percentile normalization varies between stacks.** `97–99%` of each stack is empty gel, so the whole-stack `p99` of `ch0` ranged `13.2–74.2` (of 255) across stacks. Dim cytoplasmic 405 nm signal was then stretched into the nuclear range (visible halos). The spread reflects cell density **and** acquisition: `E-1..3` were imaged with twice the 405 nm power, and HyD gain differs between E and the other stacks (§1).
  2. **Fragment counting in cells.** `measure()` counted sub-`250 µm³` nuclear fragments in `n_nuclei`, cell `min_vol` was `150 µm³`, and `act_snr >= 5` was not enforced for `PASS` cells. Under that definition `18.7%` of nucleated PASS cells (`787`) had more than one "nucleus". Counting only whole nuclei, the **same baseline masks give `9.3%`** (see Step 5).
- **Baseline benchmark score:** test PQ `0.452`, F1@0.5 `0.614`, matched mIoU `0.736`, predicted/GT volume ratio `1.216` (re-scored on the final ground truth; see the anchoring caveat in Step 2).

---

### Step 2 — 10-Crop 3D Ground-Truth Set (`cpsam_tune.py crops` / `annotate`)

- **Scripts:** `python scripts/cpsam_tune.py crops` and `annotate` ([`scripts/cpsam_tune.py`](../../scripts/cpsam_tune.py))
- **Sampling:** `10` full-depth `160 × 160 px` crops (`+ 32 px` context pad) from 10 different stacks: one dense and one sparse crop per condition, split `5` tune / `5` test with dense and sparse crops in both splits.
- **Correction:** hand-corrected in `napari` (splits, merges, missed and false nuclei; edges fixed only when clearly off, "do not polish"). Disconnected label collisions and `< 50`-voxel specks were cleaned afterwards; `gt_nuclei_raw.tif` keeps the pre-cleaning version.
- **Ground-truth seeds (detected after the fact from voxel-identical objects; `scores/gt_seed_detected.csv`):**

| Split | Crop | GT seeded from | GT nuclei voxel-identical to the selected setting |
| :--- | :--- | :--- | :---: |
| tune | `E_dense_E-1` | production (`p1-99/d13.3/cp0`) | 0 / 15 (production: 5 / 15) |
| tune | `ER_sparse_ER-2` | not detectable | 0 / 8 |
| tune | `VL_dense_VL-3` | selected setting | 3 / 11 |
| tune | `VM_sparse_VM-3` | selected setting | 2 / 5 |
| tune | `VH_dense_VH-3` | selected setting | 16 / 26 |
| test | `E_sparse_E-2` | selected setting | 5 / 9 |
| test | `ER_dense_ER-1` | selected setting | 11 / 14 |
| test | `VL_sparse_VL-2` | selected setting | 3 / 8 |
| test | `VM_dense_VM-2` | selected setting | 9 / 13 |
| test | `VH_sparse_VH-1` | selected setting | 7 / 9 |

  The selected setting is `p1-99.95 / d=11 / cp=1.5`. Its masks existed (normalization screen and `grid_norm`, 2026-12-01) before the crops were annotated (2026-12-02). In total `56 / 118` scored GT nuclei are voxel-identical to it, versus `5 / 118` for production. Hand edits never reproduce a mask voxel for voxel, so these objects were inherited from the seed. **All five test crops are anchored to the selected setting.**
- **Current GT size:** `107` interior whole GT nuclei ≥ `250 µm³` are scored (`60` tune / `47` test).
- **Code changes:** `annotate` now seeds from a neutral classical watershed by default (`--init-source classical`; object edges moved to the protocol's half-way point between nucleus and surround, because plain Otsu also takes in cytoplasmic 405 nm signal and made the seed ~1.4× too large; `production`, `grid` and `empty` are opt-in, and a candidate-setting seed prints a warning) and writes `crops/<id>/gt_seed.json`. `--gt-tag neutral` (in `annotate`, `score` and `cpsam_finetune.py`) keeps a re-annotation beside the original GT and scores it into `scores_neutral/`; test crops are offered first. `score` flags (setting, crop) pairs where ≥ 20% of GT objects are voxel-identical to the prediction (or the declared seed), reports `pq_unanchored_*` on the remaining crops (a per-setting crop set, so settings are not compared on the same crops) and `pq_neutral_*` on the crops anchored to **no** setting (one common crop set), and warns when the top setting is anchored.

| Split | Crop ID | Stack | Density | Binned Shape `(Z, Y, X)` | Rescaled Shape (`30/11 × aniso`) | FG Slices | BG Slices | Total 2D Frames |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `tune` | `E_dense_E-1` | `E-1` | dense | `(38, 160, 160)` | `(91, 436, 436)` | 118 | 30 | 148 |
| `tune` | `ER_sparse_ER-2` | `ER-2` | sparse | `(32, 160, 160)` | `(77, 436, 436)` | 70 | 18 | 88 |
| `tune` | `VL_dense_VL-3` | `VL-3` | dense | `(38, 160, 160)` | `(91, 436, 436)` | 102 | 26 | 128 |
| `tune` | `VM_sparse_VM-3` | `VM-3` | sparse | `(35, 160, 160)` | `(84, 436, 436)` | 76 | 19 | 95 |
| `tune` | `VH_dense_VH-3` | `VH-3` | dense | `(41, 160, 160)` | `(99, 436, 436)` | 144 | 16 | 160 |
| `test` | `E_sparse_E-2` | `E-2` | sparse | `(30, 160, 160)` | `(72, 436, 436)` | 102 | 26 | 128 |
| `test` | `ER_dense_ER-1` | `ER-1` | dense | `(42, 160, 160)` | `(101, 436, 436)` | 113 | 28 | 141 |
| `test` | `VL_sparse_VL-2` | `VL-2` | sparse | `(36, 160, 160)` | `(87, 436, 436)` | 87 | 22 | 109 |
| `test` | `VM_dense_VM-2` | `VM-2` | dense | `(59, 160, 160)` | `(127, 436, 436)` | 139 | 35 | 174 |
| `test` | `VH_sparse_VH-1` | `VH-1` | sparse | `(52, 160, 160)` | `(125, 436, 436)` | 122 | 30 | 152 |
| **Total** | **10 crops** | **10 stacks** | **5d / 5s** | — | — | **1,073** | **250** | **1,323** |

---

### Step 3 — Nuclear Normalization Screens & Full-Context 3D Parameter Grid

- **Scripts:** [`scripts/nemo/norm_test.sbatch`](../../scripts/nemo/norm_test.sbatch), [`scripts/nemo/norm_test_v2.sbatch`](../../scripts/nemo/norm_test_v2.sbatch), [`scripts/norm_report.py`](../../scripts/norm_report.py), [`scripts/nemo/cpsam_tune.sbatch`](../../scripts/nemo/cpsam_tune.sbatch)
- **Crop vs full context:** the first grid (`tuning/grid/`) ran the network on each `224 × 224` padded crop alone; dense crops had `p99` up to `2×` the stack's and the production-equivalent setting reached only PQ `0.71` against production masks. `--context full` runs the network on the whole binned stack and builds masks from the padded crop of its flows, gated by a smoke test (baseline vs production PQ ≥ `0.95`). The final 17-stack masks reproduce the grid masks of the selected setting inside every crop (PQ `0.97–0.99`).
- **Normalization screens (4 stacks: `E-1`, `E-5`, `ER-1`, `VH-2`):** raising the upper percentile from `p99` to `p99.95` puts the bound in the nuclear rather than the cytoplasmic intensity range and reduced halo fraction (`0.156–0.223` → `0.080–0.167`). It does **not** equalize stacks: across all 17 stacks the `p99.95` bound still spans `103–255`. The `E-5` (`103.4`) vs `E-1` (`240.8`) gap is mostly the 2× 405 nm power on `E-1`, not density. `E-1..3` reach the 8-bit ceiling (`p99.95` = `241–255`; 9–11% of raw nuclear voxels saturated).
- **Grid (`grid_full` 64 + `grid_norm` 90 settings = 136 unique + production; all ranked together in `scores/ranking.csv`, sorted by tune PQ):**

| Tune rank | Setting | Test PQ | Tune PQ | Test F1@0.5 | Test mIoU | Test vol ratio | Crops anchored (tune/test) | Unanchored PQ (tune/test) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `d11_ri1_cp1.5_s0_np1-99.95` (selected) | 0.697 | 0.515 | 0.762 | 0.915 | 1.000 | 3 / 5 | 0.208 / — |
| 2 | `d11_ri1_cp1.5_s0_np1-99.9` | 0.680 | 0.514 | 0.762 | 0.892 | 1.003 | 1 / 2 | 0.335 / 0.619 |
| 3 | `d11_ri1_cp1_s0_np1-99.9` | 0.619 | 0.492 | 0.717 | 0.864 | 1.083 | 0 / 0 | 0.492 / 0.619 |
| 9 | `d11_ri1_cp1.5_s0` (`p1-99`) | 0.582 | 0.450 | 0.710 | 0.819 | 1.024 | 0 / 0 | 0.450 / 0.582 |
| 52 | `production` (`p1-99/d13.3/cp0`) | 0.452 | 0.383 | 0.614 | 0.736 | 1.216 | 1 / 0 | 0.351 / 0.452 |

- **What this shows:** the selected setting's test PQ `0.697`, mIoU `0.915` and volume ratio `1.000` come from crops whose GT it seeded, so they are not evidence of accuracy. On the only crops not seeded from it (`E_dense_E-1`, `ER_sparse_ER-2`) its PQ is `0.208`; on the production-seeded `E_dense_E-1` alone, production scores `0.509` vs `0.258`. Settings close to the seed that are not voxel-identical to it (`d=11`, `cp 1–1.5`, any norm) score test PQ `0.55–0.62` vs `0.45` for production, but they share the seed's boundaries closely, so this is an upper bound. `pq_unanchored` uses a different crop set for each setting (only the crops *that* setting did not seed). The only crop anchored to no setting is `ER_sparse_ER-2` (tune, 8 GT nuclei): there (`pq_neutral_tune`) the selected setting scores `0.135` (2nd of 137), `d11 cp1` `0.067`, `d11 cp1.5 p1-99` `0.062`, and production `0.000` (one of 78 settings at 0). Eight nuclei cannot rank settings. **The nuclear setting was used for the final run, but whether it beats production needs a neutral-seed re-annotation of at least the test crops.** Accuracy is modest either way: tune F1@0.5 `0.63` (selected) with 22 false positives and 22 misses on 60 GT nuclei.
- **17-stack nuclear rerun:** [`scripts/nemo/segment_full_17.sbatch`](../../scripts/nemo/segment_full_17.sbatch) wrote `full_3d_p9995_d11_cp15` (`1,301` raw nuclei, `916` whole, `779` PASS).

---

### Step 4 — 2D Orthoslice Fine-Tuning Benchmark (Frozen Weights Retained)

- **Scripts:** [`scripts/cpsam_finetune.py`](../../scripts/cpsam_finetune.py), [`scripts/nemo/finetune_cpsam.sbatch`](../../scripts/nemo/finetune_cpsam.sbatch), [`scripts/nemo/finetune_ep30.sbatch`](../../scripts/nemo/finetune_ep30.sbatch), [`scripts/nemo/finetune_eval_v1.sbatch`](../../scripts/nemo/finetune_eval_v1.sbatch)
- **Hardware:** NVIDIA A100-SXM4-80GB (`ga100` partition).
- **Frame extraction & normalization parity:**
  1. Each binned crop (`ch0`) was normalized with the **full-stack** `p1-99.95` `(lo, hi)` bounds so training matched inference scaling.
  2. Crops were rescaled to Cellpose's `30 px` scale (`30/11` in XY, `anisotropy × 30/11` in z; `order=1` image, `order=0` labels).
  3. 2D orthoslices: **XY** (`z` step 2), **XZ** (`y` step 8), **YZ** (`x` step 8); 8-connected components ≥ `15 px`.
  4. Empty-gel slices subsampled to `min(len(bg), max(4, round(0.25 · len(fg))))`.
  5. **1,323 frames** (`1,073` foreground + `250` empty-gel).
- **Training (`cellpose.train.train_seg`):** `batch_size=8`, `bsize=256`, `weight_decay=0.1`, `scale_range=0.25`, `normalize={"normalize": False}`, `rescale=False`, `min_train_masks=0`, `seed=42`; `lr ∈ {1e-5, 3e-5}`, `nimg_per_epoch ∈ {256, 320}`, checkpoints `ep10–ep100`, evaluated over `cellprob ∈ {0, 0.5, 1, 1.5, 2}` × `smooth ∈ {0, 1}`.
- **Results as run (Dec 2026).** The run picked each experiment's checkpoint and setting on held-out PQ, used crop-context evaluation, and compared with the grid's full-context test PQ on different crops. The table therefore also shows the held-out PQ when the choice is made on the training crops (the honest number):

| Experiment | Train / held-out crops | Held-out PQ, chosen on held-out (as reported) | Held-out PQ, chosen on training crops |
| :--- | :---: | :---: | :---: |
| `finetune_ep30 / foldA_lr1e5` | 5 tune / 5 test | 0.560 | 0.560 |
| `finetune_ep30 / foldB_lr1e5` | 5 test / 5 tune | 0.367 | 0.345 |
| `finetune_ep30 / split82_lr1e5` | 8 / 2 dense | 0.595 | 0.497 |
| `finetune_v1 / foldA_lr1e5` | 5 tune / 5 test | 0.529 | 0.480 |
| `finetune_v1 / foldA_lr3e5` | 5 tune / 5 test | 0.474 | 0.474 |
| `finetune_v1 / foldB_lr1e5` | 5 test / 5 tune | 0.385 | 0.375 |
| `finetune_v1 / split82_lr1e5` | 8 / 2 dense | 0.518 | 0.486 |

- **What this shows:** no fair frozen-vs-fine-tuned comparison was run. The earlier rationale ("fine-tuning softened boundary mIoU, 0.68–0.75 vs 0.909") compared against the anchored frozen score, so it does not hold. The fine-tuned models also fit their own training crops poorly (training-crop PQ `0.43–0.66`). Keeping the frozen weights is a reasonable default, but not one this benchmark establishes.
- **Code changes:** `cpsam_finetune.py` now selects on training crops (`--select-on train`; held-out oracle reported separately), defaults to `--eval-context full`, and `--include-frozen` scores frozen `cpsam_v2` through the identical path (same crops, context and settings). The sbatch templates use both. Re-run after re-annotating the GT from a neutral seed.

---

### Step 5 — Whole-Cell Fixes, 6-Config Screen & Final 17-Stack Run (`full_3d_final`)

- **Whole-cell changes in [`scripts/segment_lif_3d.py`](../../scripts/segment_lif_3d.py):**
  1. `n_nuclei` counts only whole nuclei (`≥ 250 µm³`, not `too_small|single_plane|low_signal`); fragments go to `n_nuc_fragments`.
  2. Cell minimum volume `150` → `250 µm³`.
  3. `act_snr >= 5` enforced for `PASS` cells.
  4. `--cell-diameter`, `--cell-norm`, `--cell-cellprob`, `--cell-channels`, `--reuse-nuclei-from`.
  5. [`scripts/qc_masks.py`](../../scripts/qc_masks.py) definitions aligned with `summary_by_stack.csv`.
- **6-config × 4-stack whole-cell screen** ([`scripts/nemo/cell_screen.sbatch`](../../scripts/nemo/cell_screen.sbatch) on `E-1`, `E-5`, `ER-1`, `VH-2`). There is **no whole-cell ground truth**; configs were compared on proxy metrics only:

| Config | Cell Params | PASS Cells | PASS w/ Nuc | Mean Multinuc | Mean No-Nuc | Nuc-in-Cell |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `d13_p99_cp0` | `d=13.3, p1-99, cp=0, act_nuc` | 235 | 163 | 6.5% | 27.1% | 99.8% |
| `d16_p99_cp0` | `d=16, p1-99, cp=0, act_nuc` | 215 | 153 | 8.3% | 24.4% | 99.4% |
| `d16_p999_cp0` | `d=16, p1-99.9, cp=0, act_nuc` | 229 | 166 | 9.3% | 24.2% | 99.4% |
| `d16_p999_cp05` | `d=16, p1-99.9, cp=0.5, act_nuc` | 232 | 169 | 9.1% | 23.8% | 99.4% |
| **`d20_p999_cp0`** (selected) | `d=20, p1-99.9, cp=0, act_nuc` | 228 | 165 | 9.2% | 24.3% | 100.0% |
| `d16_p999_cp0_actonly` | `d=16, p1-99.9, cp=0, act_only` | 163 | 138 | 21.4% | 13.4% | 99.6% |

- **Fragment audit:** [`scripts/view_filter_examples.py`](../../scripts/view_filter_examples.py) was used to inspect excluded nuclear fragments and `150–250 µm³` objects in `VH-2`, `ER-1`, `E-1` and `E-5` (qualitative).
- **Final 17-stack run (`full_3d_final` via [`scripts/nemo/segment_final_17.sbatch`](../../scripts/nemo/segment_final_17.sbatch)):**

| Metric (17 stacks) | Baseline (`full_3d`) | Final (`full_3d_final`) | Interpretation |
| :--- | :---: | :---: | :--- |
| Total / Whole / PASS Nuclei | `1,388` / `983` / `797` | `1,301` / `916` / `779` | different nuclear setting (Step 3) |
| Total / PASS / PASS Nucleated Cells | `1,678` / `997` / `787` | `1,375` / `843` / `613` | stricter gates + new cell setting |
| Multinucleated PASS cells, old definition (fragments counted) | `18.7%` | — | |
| Multinucleated PASS cells, whole-nucleus definition | `9.3%` | `9.0%` | the 18.7% → 9.0% drop is the definition change; the new cell setting changed it by −0.3 points |
| `cell/nuc vol < 1.2` (cell voxels / voxels of the whole nuclei whose majority lies in it; PASS nucleated cells holding ≥ 1 whole nucleus) | `6.6%` (`636` cells) | `1.3%` (`613`) | larger cell diameter makes cell masks larger; not validated against GT. (An earlier `7.6% → 1.4%` could not be reproduced.) |
| Median cell volume (PASS nucleated) | `2,824.8 µm³` | `3,885.2 µm³` | same caveat; no evidence this is the "true" extent |
| `frac_nuclei_in_cell` | `99.0%` | `99.8%` | |

- **Measurement fixes applied afterwards (`full_3d_final_v2`):** `segment_lif_3d.py --remeasure-from full_3d_final/masks` recomputed features from the unchanged masks on a CPU (all old feature values identical to `1e-15`) and added `z_from_bottom_um`, per-face border flags, `frac_saturated_raw` (per nucleus, counted on raw planes) / `nuc_frac_voxels_saturated_raw`, `nuclei_per_mm3_counting_frame` (unbiased counting brick; 0.82–1.02× the old all-objects density) and `frac_nucleated_cells_z_end_cut` (eligible = whole, xy-interior, not oversized, nucleated cells; this equals the report's "would be PASS but for `z_end_cut`" and `z_end_exclusion_by_stack.csv` gives the same value in every stack). The z-end cut drops a different share of eligible nucleated cells per stack (median E `0.31`, ER `0.10`, VL `0.28`, VM `0.16`, VH `0.27`; up to `0.65` in the 26 µm E-4 stack), so tall cells are under-represented most in thin stacks.

---

### Step 6 — 3D Morphology Reference & Descriptive Statistics (Figures 1–6)

- **Scripts:** [`scripts/plot_morphology_reference.py`](../../scripts/plot_morphology_reference.py) (Figs 1–3) and [`scripts/analyze_morphology_advanced.py`](../../scripts/analyze_morphology_advanced.py) (Figs 4–6, `morphology_advanced_report.md`), run on `full_3d_final_v2`.
- **Cohort:** `779` PASS nuclei and `613` PASS nucleated cells in `17` stacks; `509` cells have exactly one PASS nucleus for the cell/nucleus pairing.
- **Unit of inference.** Each condition had 2 gels, but which field came from which gel is not recorded. Results 1–7 below are field-level: OLS on stack means (df = 12; Holm across the four contrasts vs E). Fields of one gel are not independent, so these p-values are anti-conservative, and the gel-level bounds below take precedence for any claim about the conditions. Cell-level MixedLM, GEE and bootstrap CIs are secondary. The report opens with this warning. Once the split is known, `--gel-map` makes the gel-mean OLS the primary model.
- **Gel-level bounds** (`--gels-per-condition 2`, the default; report §5b, `gel_assignment_bounds.csv`):
  - Each condition's fields are split into 2 gels in every possible way: 15 splits for E and 3 for each other condition, 1,215 assignments in all.
  - Each assignment fits OLS on the 10 gel means (df = 5; Holm across the four contrasts).
  - Fields hold 6–71 cells, so each gel mean is computed two ways: pooling the gel's cells (what a recorded `--gel-map` would give) and averaging its field means.
  - The candidate split is E-1..3 | E-4,5; ER-1,2 | ER-3; VL-2,3 | VL-1; VM-1,2 | VM-3; VH-1,2 | VH-3. It comes from stage y position, the E-3→E-4 break in 405 nm power and the session order. It is unconfirmed.

  | VH vs E | Median estimate | p over assignments | Holm < 0.05, cells pooled | Holm < 0.05, fields equal | Candidate split, Holm p |
  | :--- | :---: | :---: | :---: | :---: | :---: |
  | Cell Z/XY | +0.42 | <1e-4 – 0.002 | 100% | 100% | 0.005 |
  | Nuclear Z/XY | +0.41 | <1e-4 – 0.001 | 100% | 100% | 0.003 |
  | Cell / own-nucleus Z/XY | −0.08 | 0.004–0.32 | 2% | 6% | 0.28 |
  | Protrusive weight | +0.30 | 0.0008–0.22 | 42% | 3% | 0.38 |
  | Circularity | −0.10 | 0.001–0.26 | 37% | 4% | 0.35 |
  | Shape PC1 | +1.04 | 0.001–0.30 | 16% | 0% | 0.48 |
  | Solidity | −0.06 | 0.002–0.33 | 11% | 0% | 0.53 |
  | Aspect ratio (XY) | +0.17 | 0.016–0.57 | 0% | 0% | 0.78 |
  | Eq. diameter | −0.18 | 0.26–0.97 | 0% | 0% | 1.0 |

  (Estimates and p ranges are for cells pooled.)
  - VM vs E Z/XY also holds under every assignment, in cells and nuclei. VL vs E Z/XY depends on the split (28–73%). No ER, VL or VM shape contrast passes in more than 12% of assignments.
  - The Z/XY rise is the only result that holds whatever the split, and its cause is unresolved (caveat 3).
  - The VH shape differences depend on the unrecorded split and on the weighting, and fail under the candidate split. They are not established.
- **Results (field-level, descriptive):**
  1. **Z/XY rises from E to VH in cells and in their nuclei alike.**

     | Median | E | ER | VL | VM | VH |
     | :--- | :---: | :---: | :---: | :---: | :---: |
     | Cell Z/XY | 0.854 | 0.919 | 1.020 | 1.193 | 1.243 |
     | Nuclear Z/XY | 0.737 | 0.745 | 0.829 | 0.988 | 1.119 |
     | Cell / own-nucleus Z/XY | 1.219 | 1.265 | 1.238 | 1.242 | 1.186 |

     Stack-mean OLS, VH vs E: cell `+0.412` [0.326, 0.497], nucleus `+0.423` [0.343, 0.503] (both Holm < 1e-4); cell/nucleus ratio `−0.110` (Holm 0.132; F p = 0.176). Containment weighting for z-end truncation leaves the cell estimate unchanged (`+0.420`). So the cell does not stretch in z more than its own nucleus; if anything the cell/nucleus ratio is lower in VH (`−0.110` [−0.210, −0.010], Holm 0.13). A z scale shared by cell and nucleus (dry objective into hydrogel, nominal dz), cell position in the gel (nuclear Z/XY rises with height in 15 of 17 stacks) or a whole-cell change could each explain it. Interpreting it as a material effect needs a per-gel axial reference.
  2. **Shape (solidity, circularity, protrusive fraction): VH differs from E at field level only marginally, and not robustly at gel level (bounds above).** Stack-mean OLS VH vs E: circularity `−0.104` (Holm 0.049), solidity `−0.060` (Holm 0.145), `solidity_rel` `−0.064` (Holm 0.141), protrusive fraction `+0.314` (Holm 0.043). ER, VL and VM are not distinguishable from E. Raw solidity and sphericity are capped by voxelization (a digitized sphere reaches solidity `0.880–0.950`, sphericity `0.913–0.938`), so `*_rel` (value / ceiling) is reported; circularity is no longer clipped at 1 (6 cells exceed it). The fixed 0.70 tail rules on raw solidity/sphericity are labelled digitization-capped; the size-adjusted rules (`solidity_rel` / `sphericity_rel` below `μ_E − 1.5 SD` = `0.715`) give VH `20.2%` / `15.3%` vs E `8.0%` / `5.7%` (Holm `0.14` / `0.29`), the same picture as raw solidity.
  3. **The mixture does not show two states.** BIC over K = 1–5 on standardized (solidity, circularity, log AR_xy) is `4427.5 / 4165.9 / 4150.0 / 4142.0 / 4175.2` (BIC selects K = 4, AIC K = 5); with `solidity_rel` in place of raw solidity BIC also selects K = 4 (`4422.9 / 4158.6 / 4153.1 / 4140.9 / 4173.5`). The K = 2 split (`w` 0.479 rounded / 0.521 protrusive) is kept only as a summary. Its protrusive weight is E `0.340`, ER `0.550`, VL `0.498`, VM `0.517`, VH `0.637` (not ordered by viscoelasticity; KW on stack weights p = 0.068).
  4. **Contact is a mediator, not a confounder.** `42.1%` of mask contacts were with objects without a nucleus; contact now counts nucleated-cell neighbours only (`n_touching_masks`; the old count is `n_touching_any`). The fraction of cells touching a nucleated cell differs by condition (E `0.32` … VH `0.75`) and correlates with solidity (r = −0.41). In GEE with bias-reduced SEs (17 clusters), VH vs E is OR `2.08` [1.00–4.30], p = 0.049 (Holm 0.196) with density + height, and OR `1.79`, p = 0.125 when contact is added (sensitivity analysis). This p moved between 0.026 and 0.058 across small input changes (for example, using array-order z for the top-down E-1 stack instead of height gives OR `2.30`, p = 0.058), so it is not a finding.
  5. **Isolated cells** (no nucleated neighbour; `n = 247`, 41–59 per condition): protrusive weight E `0.222`, ER `0.240`, VL `0.323`, VM `0.381`, VH `0.408`; stack-mean OLS VH vs E p = 0.013 (Holm 0.051). Only VH reaches Holm ≈ 0.05 (VM 0.12, VL 0.34, ER 0.68), and it is one of several subgroup analyses, and selecting on contact conditions on a post-treatment variable, so it can be biased in either direction.
  6. **Distribution distances (Wasserstein-1 vs E), permuting whole stacks.** With 5 vs 3 stacks the smallest attainable p is `1/56 = 0.018`. VH: Z/XY p = 0.018, protrusive fraction 0.054, circularity / solidity / AR_xy 0.071 each, cell/nucleus Z/XY 0.089. After Holm across the 80 tests every p is 1.0; within a metric, Z/XY VH vs E is 0.071. The earlier p = 0.0005 values came from shuffling cells.
  7. **Density.** Neighbour counts are divided by the exact inside-FOV volume of each 30/75/150 µm ball or shell (analytic, replacing a 25-point grid). Edge-corrected 75 µm density still tracks stack depth across stacks (Spearman ρ = +0.74), so density and depth are not separable here.
- **Secondary models flagged.** 19 of 60 MixedLM fits have a boundary random effect (stack variance < 1e-3 × residual or ICC < 0.01), and 52 of 60 raised fit warnings. Both are now recorded per fit (`mixed_effects_summary.csv`) instead of suppressed. The variational binomial GLMM gives anti-conservative p-values; do not cite them.
- **Removed claims:** "proving axial spreading is not a density or contact artifact", "intrinsic viscoelasticity effect", "2-state morphology (ΔBIC = 264.4)", VH OR 2.37 (p = 0.001) / VM OR 2.06 (p = 0.016), and Wasserstein p = 0.0005. `write_report` refuses to write "proving", "proves", "intrinsic" or "confirms".

---

## 4. End-to-End Reproduction Commands

> Paths are relative to the repository root. Cluster scripts need `SAT3D_WORK_DIR` set to a work directory containing `data/SAT3D_D6.lif`, `models/cpsam_v2`, `code/` and `logs/`.

```bash
# 1. Inspect the .lif: dimensions, voxel size, z direction, stage position, laser power and master HyD gain
python scripts/lif_reader.py path/to/SAT3D_D6.lif --channels

# 2. Ground-truth crops. Seed annotation from the neutral classical watershed (default), never from a candidate
#    setting; annotate the test crops first and before looking at any grid scores.
python scripts/cpsam_tune.py crops path/to/SAT3D_D6.lif \
  --results output/if3d_SAT_3D_D6/full_3d --out output/if3d_SAT_3D_D6/tuning
python scripts/cpsam_tune.py annotate output/if3d_SAT_3D_D6/tuning --init-source classical   # requires napari
#    Re-annotation of the existing crops (kept beside the original GT; see the 2026-12-03 audit finding):
python scripts/cpsam_tune.py annotate output/if3d_SAT_3D_D6/tuning --gt-tag neutral
python scripts/cpsam_tune.py score output/if3d_SAT_3D_D6/tuning --gt-tag neutral   # -> tuning/scores_neutral/

# 3. Full-context parameter grid on GPU, then score every grid together (anchoring is flagged automatically)
SAT3D_WORK_DIR=/path/to/cluster_work bash scripts/nemo/submit.sh
python scripts/cpsam_tune.py score output/if3d_SAT_3D_D6/tuning \
  --grid output/if3d_SAT_3D_D6/tuning/grid_full output/if3d_SAT_3D_D6/tuning/grid_norm

# 4. Fine-tuning benchmark: selects on training crops, evaluates in full-stack context and scores frozen cpsam_v2
#    through the same path (--include-frozen). Dry-run locally, train on an A100.
python scripts/cpsam_finetune.py path/to/SAT3D_D6.lif \
  --tuning output/if3d_SAT_3D_D6/tuning --out output/if3d_SAT_3D_D6/tuning/finetune_test \
  --exp foldA_lr1e5 --dry-run
SAT3D_WORK_DIR=/path/to/cluster_work sbatch --array=0-2 scripts/nemo/finetune_ep30.sbatch

# 5. Final 3D nuclei + whole-cell segmentation of all 17 stacks
#    (single command shown; on Slurm use scripts/nemo/submit_full_17.sh + segment_final_17.sbatch)
python scripts/segment_lif_3d.py path/to/SAT3D_D6.lif \
  -o output/if3d_SAT_3D_D6/full_3d_final \
  --targets nuclei cells \
  --norm p1-99.95 --diameter 11 --cellprob 1.5 \
  --cell-diameter 20 --cell-norm p1-99.9 --cell-cellprob 0.0 --cell-channels act_nuc \
  --model-path models/cpsam_v2 --batch-size 32

# 5b. Recompute features from existing masks without a GPU (adds z_from_bottom_um, per-face border flags,
#     raw saturation fraction, counting-frame density, z-end-cut fraction and acquisition fields). This produced full_3d_final_v2.
python scripts/segment_lif_3d.py path/to/SAT3D_D6.lif \
  -o output/if3d_SAT_3D_D6/full_3d_final_v2 --overwrite \
  --remeasure-from output/if3d_SAT_3D_D6/full_3d_final/masks \
  --targets nuclei cells --norm p1-99.95 --diameter 11 --cellprob 1.5 \
  --cell-diameter 20 --cell-norm p1-99.9 --cell-cellprob 0.0 --cell-channels act_nuc

# 6. Plausibility QC and fragment inspection
python scripts/qc_masks.py output/if3d_SAT_3D_D6/full_3d_final_v2 output/if3d_SAT_3D_D6/full_3d --lif path/to/SAT3D_D6.lif
python scripts/view_filter_examples.py VH-2 --run-dir output/if3d_SAT_3D_D6/full_3d_final_v2 --lif path/to/SAT3D_D6.lif

# 7. Morphology figures and statistics (field-level; 2 gels per condition with unknown field membership, so
#    analyze_morphology_advanced.py adds gel-level bounds over every field-to-gel assignment)
python scripts/plot_morphology_reference.py --run-dir output/if3d_SAT_3D_D6/full_3d_final_v2
python scripts/analyze_morphology_advanced.py --run-dir output/if3d_SAT_3D_D6/full_3d_final_v2 \
  --candidate-gel-map docs/findings/sat3d_d6_candidate_gel_map.csv
#    once the split is recorded, pass a CSV of stack,gel to both scripts instead: --gel-map gels.csv

# 8. Check that every number quoted in this document still matches the outputs (needs output/ and the .lif)
pytest -m realdata tests/unit/test_sat3d_scripts.py
```

