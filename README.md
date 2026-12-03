# matrix-mat

[![CI](https://github.com/standard-model-lagrangian/matrix-mat/actions/workflows/ci.yml/badge.svg)](https://github.com/standard-model-lagrangian/matrix-mat/actions/workflows/ci.yml)
[![Python 3.10–3.13](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Image analysis for cancer spheroids grown in engineered hydrogels. Two 2D pipelines share the `matrix-mat` CLI, alongside a 3D confocal `.lif` pipeline under `scripts/`:

| Pipeline | Input | Measures | Key output |
| :--- | :--- | :--- | :--- |
| **Brightfield** (`matrix-mat bf`) | Day 0 and Day 7 transmitted-light TIFFs (EVOS) | Spheroid size and shape; Day 0 → Day 7 volume fold change of tracked spheroids | `condition_summary.csv`, figures 1–6, `report.html` |
| **Immunofluorescence** (`matrix-mat if`) | Paired nuclear (`_ch00`) and F-actin (`_ch02`) confocal TIFFs | Nuclei per mm² of spheroid cross-section, nuclear morphology | `summary/summary_by_material.csv`, biological figures |
| **3D Confocal IF** (`scripts/segment_lif_3d.py`) | Leica `.lif` 3D confocal z-stacks (405 nm nuclei + 561 nm F-actin) | 3D nuclear & whole-cell shape (sphericity, solidity, `Z/XY`) with descriptive mixture and stack-level summaries, plus gel-level bounds (2 gels per condition, field-to-gel membership unrecorded) | `summary_by_stack.csv`, `morphology/fig1–6`, `morphology_advanced_report.md` |

Segmentation uses [Cellpose-SAM](https://www.cellpose.org/) (`cpsam_v2`, checksum-pinned), with a classical CPU backend for tests. Statistical inference is done at the level of the **gel** (biological replicate). In the SAT 3D D6 confocal set each condition had 2 gels, but which z-stack (field) came from which gel was not recorded. Its condition contrasts are therefore field-level, and gel-level results are reported as bounds over every possible field-to-gel assignment. Every run records its inputs, configuration, code version, dependency lock and model hash.

> **What's new on `main` (unreleased 0.2.2 + 3D Confocal IF):**
> - **0.2.2 review fixes:** Hungarian pairing now excludes FAIL objects and enforces the distance gate before assignment; lossless `.npz` mask caching hashes array shape + dtype + full config; ImageJ/OME-XML scale calibration and strict filename parsing reject invalid scales and ambiguous copies; IF density uses the raw actin spheroid extent with border-margin exclusion; model checksums fail closed (`tools/fetch_models.py --verify-only`); CI runs `ruff` (`E,F,B`) repo-wide and `mypy` over `core/`, `reporting/`, and `cli.py`.
> - **3D Confocal IF (`SAT 3D D6`):** Added `scripts/` for Leica `.lif` 3D segmentation, 10-crop `napari` GT tuning, a 1,323-frame orthoslice fine-tuning benchmark (frozen `cpsam_v2` weights retained), whole-cell screening (`779` PASS nuclei / `613` PASS nucleated cells), and descriptive 3D morphology. The tuning ground truth was seeded from the selected setting on 8 of 10 crops, so its scores do not validate that choice; see the workflow doc.
> - Details: [CHANGELOG](CHANGELOG.md) · 2D real-data delta: [RESULTS_DELTA](docs/findings/RESULTS_DELTA.md) · 3D workflow: [SAT_3D_D6_WORKFLOW](docs/findings/SAT_3D_D6_WORKFLOW.md) · 3D audit & re-annotation plan: [SAT_3D_D6_AUDIT_2026-12-03](docs/findings/SAT_3D_D6_AUDIT_2026-12-03.md).

---

## Contents

- [Installation](#installation)
- [Data layout](#data-layout)
- [Quick start](#quick-start)
- [CLI reference](#cli-reference)
- [Configuration](#configuration)
- [Statistics and limitations](#statistics-and-limitations)
- [Development](#development)
- [Repository layout](#repository-layout)
- [Documentation](#documentation)

---

## Installation

**Requirements:** Python 3.10–3.13 on macOS or Linux, about 1.3 GB of disk for the model weights, and optionally an Apple-silicon (MPS) or NVIDIA (CUDA) GPU. The steps below use [`uv`](https://docs.astral.sh/uv/); plain `pip` works the same way (see the note further down).

```bash
git clone https://github.com/standard-model-lagrangian/matrix-mat.git
cd matrix-mat

# 1. Environment
uv venv --python 3.12
source .venv/bin/activate

# 2. Exact, hash-verified dependencies (includes torch + cellpose), then the package itself
uv pip install --require-hashes -r requirements-lock.txt
uv pip install -e ".[dl,dev]" --no-deps

# 3. Model weights (~1.2 GB) into ./models, verified against models.lock.json
python tools/fetch_models.py
```

Check the install:

```bash
matrix-mat --help
pytest -m "not slow and not dl and not realdata"   # ~1–2 min (598 tests), no GPU or data needed
```

> **Using `pip` instead of `uv`:** run `python -m venv .venv && source .venv/bin/activate`, then `pip install -r requirements-lock.txt` (pip switches to hash-checking automatically) and `pip install -e ".[dl,dev]" --no-deps`.
>
> **No GPU:** everything runs on CPU, just more slowly. The device is detected automatically, or set it with `--device` (`auto`, `cpu`, `mps`, `cuda`, `cuda:N`).
>
> **Optional `cpdino` backend:** this needs `pip install git+https://github.com/facebookresearch/dinov3`. The default `cpsam` backend does not.
>
> **3D Confocal IF scripts (`scripts/`):** `scripts/analyze_morphology_advanced.py` also requires `scikit-learn` (alongside `statsmodels` in `[dev]`), interactive 3D curation (`cpsam_tune.py annotate`, `view_filter_examples.py`) requires `napari`, and GPU cluster dependency pins are recorded in [`scripts/nemo/requirements-cx3.txt`](scripts/nemo/requirements-cx3.txt).

---

## Data layout

Paths are resolved from four roots, set by environment variables. Each has a sensible default:

| Variable | Default | Holds |
| :--- | :--- | :--- |
| `MATRIX_MAT_DATA_ROOT` | `./data` | input images |
| `MATRIX_MAT_OUTPUT_ROOT` | `./output` | results (`./output/runs` for IF) |
| `MATRIX_MAT_MODELS_ROOT` | `./models` | `cpsam_v2` weights |
| `MATRIX_MAT_CACHE_DIR` | `$OUTPUT_ROOT/cache/masks` | content-addressed mask cache |

The expected input layout:

```
data/
├── brightfield/
│   ├── Day0/   Day0 Mat gel1_0001_TRANS.tif, Day0 S34D30 gel2_0003_TRANS.tif, …
│   └── Day7/   Day7 Mat gel1_0001_TRANS.tif, …
└── if/         SKOV3 Spheroid D7 Mor_Mat-Gel1-2_ch00.tif  (+ matching _ch02.tif), …
```

Filenames encode condition, gel (the replicate) and field of view. A name that doesn't match the pattern, a file-manager copy such as `… (1).tif`, or an ambiguous condition raises a `ValueError` rather than being guessed. Folders named differently can be symlinked into this layout or passed with `--t0-dir/--t7-dir` (brightfield) or `--data-dir` (IF). For 3D confocal data, Leica `.lif` containers are passed directly to `scripts/segment_lif_3d.py` (parsed via pure-Python `scripts/lif_reader.py`; `.lifext` sidecars are not required). See [docs/DATA.md](docs/DATA.md) for the full conventions and calibration rules.

---

## Quick start

### Brightfield: Day 0 → Day 7 growth

```bash
export MATRIX_MAT_DATA_ROOT=/path/to/data

matrix-mat bf preflight                      # checks pairing, calibration, control group
matrix-mat bf run --sample 12                # quick look at 12 stratified images
matrix-mat bf run --dry-run                  # list the images a run would process, then stop
matrix-mat bf run                            # full dataset → ./output
matrix-mat bf plots                          # re-draw figures from existing CSVs
```

The brightfield run writes to `./output/`:

- `objects.csv`: every spheroid, with morphology, QC flag and segmentation backend
- `pairs.csv`: tracked Day 0 → Day 7 pairs and their fold changes
- `condition_summary.csv`: gel-level statistics per condition
- `figures/`, `overlays/`, `contact_sheets/`, and `report.md` / `report.html`
- `run_metadata.json` and `manifest.csv`: full provenance

### Immunofluorescence: nuclear packing density

```bash
matrix-mat if preflight                                        # channel pairing, weights
matrix-mat if sweep --config configs/prepost_ablation.yaml     # 2×2 pre/post ablation → ./output/runs
matrix-mat if compare-prepost --biological                     # ablation report + PP11 figures
```

Each run is written to `./output/runs/<run>/`, containing `features/per_image.csv`, `qc/qc_flags.csv`, `summary/summary_by_material.csv` (gel-level tests) and `run_metadata.json`.

### 3D Confocal IF: Leica `.lif` nuclei, whole cells & morphology (SAT 3D D6)

![SAT 3D D6 3D Workflow](docs/assets/sat3d_d6_workflow.svg)

The `scripts/` suite extends the checksum-pinned `cpsam_v2` model to 3D z-stacks (`do_3D=True`, z-binned to ~`1.0 µm`) with full-stack percentile normalization (`p1-99.95` for nuclei, `p1-99.9` for whole cells), 10-crop 3D ground-truth tuning (with seed-anchoring detection), a `1,323`-frame (`1,073` foreground + `250` background) orthoslice fine-tuning benchmark (frozen `cpsam_v2` weights retained), and descriptive 3D morphology (`N = 779` PASS nuclei, `N = 613` PASS nucleated cells across `17` fields from 10 gels, 2 per condition). z distances are nominal (dry objective, no refractive-index correction), so `Z/XY` is not axially calibrated.

```bash
python scripts/lif_reader.py path/to/SAT3D_D6.lif --channels
python scripts/segment_lif_3d.py path/to/SAT3D_D6.lif -o output/if3d_SAT_3D_D6/full_3d_final \
  --targets nuclei cells --norm p1-99.95 --diameter 11 --cellprob 1.5 \
  --cell-diameter 20 --cell-norm p1-99.9 --cell-cellprob 0.0 --cell-channels act_nuc \
  --model-path models/cpsam_v2 --batch-size 32
python scripts/qc_masks.py output/if3d_SAT_3D_D6/full_3d_final --lif path/to/SAT3D_D6.lif
python scripts/plot_morphology_reference.py --run-dir output/if3d_SAT_3D_D6/full_3d_final
python scripts/analyze_morphology_advanced.py --run-dir output/if3d_SAT_3D_D6/full_3d_final
```

- Full chronological log, exact package pins (`cellpose 4.2.1.1`, `torch 2.6.0+cu124`, `scikit-learn 1.9.0`, `statsmodels 0.15.0`), frame counts, and Slurm/PBS cluster instructions: [SAT 3D D6 3D Workflow & Findings](docs/findings/SAT_3D_D6_WORKFLOW.md).

---

## CLI reference

| Command | Purpose | Useful options |
| :--- | :--- | :--- |
| `matrix-mat bf preflight` | Validate inputs before a run | `-c CONFIG`, `--t0-dir`, `--t7-dir`, `--input-dir`, `--pixel-size` |
| `matrix-mat bf run` | Segment, measure, pair, test, report | `--sample N`, `--full-dataset`, `--condition NAME`, `--backend {cpsam,cpdino,classical}`, `--device {auto,cpu,cuda,cuda:N,mps}`, `--no-cache`, `--overwrite`, `--dry-run`, `--input-dir`, `-o DIR` |
| `matrix-mat bf plots` | Figures from existing CSVs | `-o DIR` (default: `output_dir` from the config) |
| `matrix-mat if preflight` | Validate IF channel pairs and weights | `--data-dir`, `--model-path`, `--allow-unpaired`, `-o DIR` |
| `matrix-mat if sweep` | Run every combo in a sweep config | `-c CONFIG`, `-o/--runs-dir`, `--data-dir`, `--scope {subset,full}`, `--sample N`, `--allow-unpaired`, `--overwrite`, `--strict-pairing`, `--dry-run` |
| `matrix-mat if compare` | Cross-run comparison | `--runs DIR`, `--run-names RUN [RUN ...]`, `--scope {subset,full}`, `-o DIR` |
| `matrix-mat if compare-prepost` | Ablation report (+ `--biological` figures) | `--runs DIR`, `--scope {subset,full}`, `--biological`, `--run-pattern GLOB` |
| `matrix-mat if compare-biological` | Figures for one run | `--run-dir DIR` or `--runs DIR --run-pattern GLOB` |

Conventions shared by every command:

- `-o/--output-dir` sets the output directory (older spellings such as `--out`, `--output`, `--runs-dir` still work).
- `-v/--verbose` and `-q/--quiet` work before or after the subcommand; `matrix-mat --version` prints the version.
- Options must be spelled in full (no abbreviations). `--pixel-size` must be greater than 0.
- Without `-c`, the shipped `configs/*.yaml` next to the package is used (a WARNING is logged and built-in defaults apply if it is missing). A `-c` path that does not exist is an error.
- `--input-dir` finds the Day 0 / Day 7 sub-folders by name (`Day0`, `Spheroid Day0 <date>`, …); choose them explicitly with `--t0-subdir` / `--t7-subdir`.
- `if compare-prepost --biological` and `if compare-biological` use the single run matching `--run-pattern` (default `*PP11*`) and stop with an error if several runs match.

Exit codes: `0` success, `1` the run or validation failed (missing weights, invalid configs, unknown backends, failed figures, missing runs directory), `2` usage error (bad option, missing `-c` file). The legacy entry points (`spheroid-brightfield`, `spheroid-if`, `python -m spheroid_if_sweep`, `python run_pipeline.py`) pass exit codes through as well. Run `matrix-mat <bf|if> <command> --help` for the full option list.

---

## Configuration

All analysis parameters live in `configs/`. Each file is validated against a schema, so a typo or unknown key is an error.

| File | Use |
| :--- | :--- |
| `spheroid_brightfield.yaml` | Brightfield pipeline: QC gates, pairing, statistics, artefacts (commented line by line) |
| `prepost_ablation.yaml` | IF 2×2 pre/post-processing ablation (PP00 / PP10 / PP01 / PP11) |
| `sweep.yaml` | IF Cellpose hyper-parameter sweep (no pre/post-processing) |
| `robustness_check.yaml` | IF hyper-parameter sweep with pre/post-processing |

Two IF thresholds are **provisional**. Both were derived from this dataset and are marked in the YAML:

- the reference nuclear volume, `reference_vol_um3: 841.04`
- the blur cut-off, `blur_abs_threshold: 150`

Replace them with independent values before publication.

---

## Statistics and limitations

- **Unit of inference: the gel.**
  - Brightfield: medians of log₂ fold change with a two-stage (gel → spheroid) bootstrap CI.
  - Both 2D pipelines: conditions are compared with Mat by an exact gel-label permutation test, Holm-corrected across conditions.
  - 3D Confocal IF (`scripts/analyze_morphology_advanced.py`): stack-level summaries, stack-label permutation tests (Holm-adjusted), stack-mean models and small-sample-corrected GEE. SAT 3D D6 had 2 gels per condition with unrecorded field membership, so these are field-level and anti-conservative. The script also refits the gel-mean model under every possible field-to-gel assignment (`--gels-per-condition 2`: 1,215 assignments, df = 5; `gel_assignment_bounds.csv`). `--gel-map` records the gel of each stack once it is known.
  - Spheroid-, field-, and unclustered cell-level numbers are descriptive only.
- **Paired growth:** Day 0 vs Day 7 volumes of tracked spheroids use a Wilcoxon signed-rank test.
- **QC never drops data silently.** Objects are flagged PASS, REVIEW or FAIL, or SEG_FAIL when segmentation failed. Statistics use PASS pairs, and the analysed population is named in the output.
- **Limitations**
  - **Power.** The 2D datasets have 2–4 gels per condition (so the smallest attainable permutation p-value is about 0.03–0.33, and after Holm correction nothing can reach 0.05). SAT 3D D6 has 3–5 fields from 2 gels per condition with unrecorded membership: only the VM/VH vs E Z/XY rise holds under every field-to-gel assignment; the shape differences do not. Read the results as effect sizes with CIs. See [RESULTS_DELTA](docs/findings/RESULTS_DELTA.md).
  - **Volume assumes a sphere (brightfield).** Brightfield volume is estimated from 2D area, V = π/6 · d³.
  - **2D IF density is planar.** `matrix-mat if` measures single optical sections, so density is per mm² of cross-section; true 3D volumetric segmentation and morphometry of confocal z-stacks are handled by `scripts/segment_lif_3d.py`.
  - **3D axial scale is uncalibrated.** A 20x/0.75 dry objective imaging into hydrogel with nominal z steps: z extents, volumes and `Z/XY` can differ between gels for optical reasons. Compare them across gels only with a per-gel axial reference (beads).
  - **3D acquisition differs by condition.** In SAT 3D D6 the nuclear channel used 2.01% 405 nm on E-1..3 (1.01% elsewhere) and HyD gain 75–90 on all E fields (100 elsewhere); intensity features are not comparable across stacks.
  - **Manual-count validation is pending (2D IF).** The reference file has no recorded provenance; see [tests/data/README.md](tests/data/README.md).

What has and hasn't been validated is listed in [docs/VALIDATION.md](docs/VALIDATION.md).

---

## Development

```bash
pytest -m "not slow and not dl and not realdata"   # fast suite (what CI runs on 3.10–3.13)
pytest -m dl                                       # needs torch, cellpose and the weights
pytest --update-golden tests/regression            # regenerate golden outputs after an intended change
ruff check --select E,F,B --ignore E501 src tests tools scripts run_pipeline.py spheroid_pipeline_v2 spheroid_if_sweep
mypy src/matrix_mat/core src/matrix_mat/reporting src/matrix_mat/cli.py --ignore-missing-imports --follow-imports=silent
```

CI runs `ruff` (`E,F,B`), `mypy` on `core/`, `reporting/`, and `cli.py`, the fast test suite across Ubuntu (`3.10–3.13`) and macOS (`3.12`) with coverage gates of at least 60% overall and 80% on `core/`, locked-dependency integration/regression tests, and deep learning model-weight verification. Tests never write into the repository; a session-wide guard fails the run if one does.

Golden regression files compare integer columns exactly and float columns to within 0.5%, because OpenCV's 8-bit image operations round slightly differently on x86 and ARM.

---

## Repository layout

```
src/matrix_mat/
├── core/          # units, scale extraction, naming, statistics, cache, paths, provenance
├── brightfield/   # segmentation, QC, measurement, pairing, statistics, pipeline
├── if_density/    # preprocessing, post-processing, features, QC, sweep, comparators
├── reporting/     # figures and reports (display only, no statistics)
└── cli.py         # `matrix-mat` entry point
configs/           # validated YAML configs
scripts/           # 3D .lif segmentation, tuning, fine-tuning benchmark, QC, morphology & cluster templates (nemo/)
tests/             # unit / integration / regression / slow, plus synthetic fixtures
tools/             # fetch_models.py
docs/              # guides, validation, findings, assets (SVG workflow diagram)
models.lock.json   # checksum-pinned cpsam_v2 weight manifest
requirements-lock.txt  # hash-verified dependency lockfile
```

`spheroid_pipeline_v2` and `spheroid_if_sweep` are deprecated aliases kept for old imports. They emit a `DeprecationWarning`.

---

## Documentation

| Guide | For |
| :--- | :--- |
| [Beginner's guide](docs/BEGINNER_GUIDE.md) | First run, step by step, and how to read the outputs |
| [Data](docs/DATA.md) | Folder layout, filename conventions, calibration |
| [Validation](docs/VALIDATION.md) | What is verified, and how |
| [Visualization guide](docs/VISUALIZATION_GUIDE.md) | What each figure shows |
| [Reproducibility & troubleshooting](docs/REPRODUCIBILITY_AND_TROUBLESHOOTING.md) | Provenance files, common errors |
| [Architecture](docs/ARCHITECTURE.md) | Architecture and data contracts |
| [IF pre/post findings](docs/findings/IF_PREPOST_FINDINGS.md) | Author observations for the 2D SKOV3 IF dataset |
| [Results delta](docs/findings/RESULTS_DELTA.md) | How the real-data results changed in 0.2 |
| [SAT 3D D6 audit (2026-12-03)](docs/findings/SAT_3D_D6_AUDIT_2026-12-03.md) | Management summary of the SAT 3D D6 audit: what changed in the conclusions, why the tuning GT must be re-annotated from a neutral seed, and the plan |
| [SAT 3D D6 3D workflow & findings](docs/findings/SAT_3D_D6_WORKFLOW.md) | End-to-end 3D `.lif` segmentation, tuning, fine-tuning benchmark, and morphology discoveries ([SVG diagram](docs/assets/sat3d_d6_workflow.svg)) |

## Citation & licence

If you use this software, please cite it via [CITATION.cff](CITATION.cff). Released under the [MIT License](LICENSE).
