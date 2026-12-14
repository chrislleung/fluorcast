# FluorCast

FluorCast is a solvent-aware machine learning workflow for predicting fluorescent molecule properties from:

```text
chromophore SMILES + solvent SMILES/name -> absorption wavelength, emission wavelength, calculated Stokes shift, quantum yield, and brightness class
```

This README covers the current combined workflow with datasets:

```text
ChemFluor + Deep4Chem + FluoDB-Lite
```

---

## Current Results

### Overall Model Performance by MAE

| Model | Family | Emission MAE ↓ | Quantum Yield MAE ↓ | Main Use |
|---|---|---:|---:|---|
| **RF** | Tree | **23.85 nm** | 0.1505 | Best global emission model |
| **ExtraTrees** | Tree | 28.20 nm | **0.1464** | Best global QY MAE |
| **HistGB** | Tree boosting | 29.31 nm | 0.1749 | Strong non-graph baseline |
| **graph_gin, 3-seed mean** | Graph NN | 29.49 ± 0.90 nm | 0.1681 | Best stable graph emission model |
| **graph_gcn, 3-seed mean** | Graph NN | 29.73 ± 2.57 nm | 0.1610 | Best single graph seed, less stable |
| **Best MLP** | Fingerprint NN | 30.78 nm | 0.1519 | Competitive QY model |
| **GBDT** | Tree boosting | 40.10 nm | 0.2087 | Weaker tree baseline |
| **graph_mpnn** | Graph NN | 62.09 nm | — | Current implementation underperformed |

Main conclusion:

```text
RF remains the best global emission model.
ExtraTrees is best for global quantum-yield MAE.
Graph GIN is the strongest and most stable graph emission model.
```

---

## External Known-Fluorophore Benchmark Diagnostics

Use this diagnostic pipeline after generating known-fluorophore prediction CSVs with
`scripts/predict_all_models.py`. It consolidates per-molecule prediction files,
compares predictions with literature benchmark values, checks training-set overlap,
classifies likely failure modes, scores confidence, and writes manuscript-ready
CSV/Markdown summaries.

```bash
python scripts/diagnose_external_benchmark.py \
  --prediction-dir outputs/predictions-6-18 \
  --training-csv models/experiments_fluodb/rf/combined_standardized_training_rows.csv \
  --out-dir outputs/predictions-6-18/diagnostics
```

Main outputs:

```text
external_benchmark_all_predictions.csv
external_benchmark_model_summary.csv
external_benchmark_family_summary.csv
external_benchmark_molecule_summary.csv
external_benchmark_training_overlap.csv
external_benchmark_failure_modes.csv
external_benchmark_report.md
```

Key interpretation points:

- `external_benchmark_training_overlap.csv` separates molecule overlap, solvent
  overlap, and exact molecule-solvent-pair overlap. This explains why
  `nearest_training_similarity = 1.0` can still fail.
- `external_benchmark_failure_modes.csv` flags likely issues such as
  benchmark/training label mismatch, solvent or condition mismatch, high model
  disagreement, QY condition sensitivity, and structural extrapolation.
- Confidence scores combine molecule/solvent/pair overlap, nearest-training
  similarity, training-label consistency, and model agreement.
- Optional PNG plots are written when matplotlib is installed; plotting is skipped
  gracefully otherwise.

---

## Required Data

The current workflow expects these files. They are included in the GitHub repository:

```text
data/chemfluor_data.csv
data/solvent_descriptors.csv
data/solvent_descriptors_expanded_deep4chem.csv
data/raw/deep4chem/DB for chromophore_Sci_Data_rev03.csv
data/raw/fluodb/FluoDB-Lite.csv
data/processed/fluodb_lite/combined_deduplicated.csv
```

Most important training file:

```text
data/processed/fluodb_lite/combined_deduplicated.csv
```

Most important solvent descriptor file:

```text
data/solvent_descriptors_expanded_deep4chem.csv
```

---

## Pull Project to Compute Canada / Nibi

Log in:

```bash
ssh [username]@nibi.alliancecan.ca
```

Clone the repo if it is not already on Nibi:

```bash
cd ~/scratch
git clone https://github.com/chrislleung/fluorcast.git FluorCast
cd FluorCast
```

If it already exists:

```bash
cd ~/scratch/FluorCast
git pull origin main
```

Load the environment:

```bash
module purge
module load python/3.11
module load gcc
module load rdkit

source ~/scratch/chemfluor_env/bin/activate
```

If the environment does not exist yet:

```bash
cd ~/scratch/FluorCast

module purge
module load python/3.11
module load gcc
module load rdkit

python -m venv --system-site-packages ~/scratch/chemfluor_env
source ~/scratch/chemfluor_env/bin/activate

python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python -m pip install pytest typing_extensions matplotlib scipy
```

Check RDKit:

```bash
python -c "from rdkit import Chem; print('RDKit OK:', Chem.MolFromSmiles('CCO'))"
```

---

## Data Files

The required CSV files are included in the GitHub repository, so no separate `scp` transfer is needed after cloning or pulling the repo.

Verify the files on Nibi:

```bash
cd ~/scratch/FluorCast

ls -lh data/chemfluor_data.csv
ls -lh data/solvent_descriptors.csv
ls -lh data/solvent_descriptors_expanded_deep4chem.csv
ls -lh "data/raw/deep4chem/DB for chromophore_Sci_Data_rev03.csv"
ls -lh data/raw/fluodb/FluoDB-Lite.csv
ls -lh data/processed/fluodb_lite/combined_deduplicated.csv
```

If any file is missing, pull the latest repository version:

```bash
git pull origin main
```

## Slurm Script Organization

For custom predictions, use [Predicting New Molecules](#predicting-new-molecules),
which submits the base/hybrid and ConforFormer jobs with the required SMILES,
trained model paths and environment setup. The hybrid-only wrapper
`slurm/run_predict_full_fluorcast.sbatch` requires explicit SMILES and output
environment variables; do not submit it without those inputs.

Most experiment users should use the hybrid and paired spectral workflows under
`slurm/`.

The Slurm folders are organized by purpose:

```text
slurm/              Current recommended workflows and app-facing jobs
slurm/base_models/  Supported original RF, ExtraTrees, MLP, and graph workflows
slurm/manuscript/   Manuscript/history workflows
slurm/util/         Utility/test jobs
slurm/legacy/       Archived old workflows not recommended for routine use
```

`models/production_hybrid/` is reserved for explicit production artifacts and
should not be committed. Generic experiment wrappers default to split- and
seed-specific paths outside that directory.

## Run Full Experiments on Nibi

Training and full experiments should be run with Slurm, not directly on the
login node. The current recommended path is the hybrid workflow in `slurm/`.
The original base-model workflows remain supported in `slurm/base_models/` for
reproducibility, comparison, and retraining.

The Slurm scripts are already included in the GitHub repository, so you do not
need to create or paste them manually.

### 1. Base Tree Model Experiments

This trains RF, ExtraTrees, HistGB, and GBDT on absorption, emission, and
quantum yield. A production full report requires absorption-capable base
artifacts; `models/experiments_fluodb/` should therefore contain artifacts for
`absorption_nm`, `emission_nm`, and `quantum_yield`.

```bash
cd ~/scratch/FluorCast
mkdir -p outputs/slurm
sbatch slurm/base_models/run_model_experiments_fluodb.sbatch
```

Monitor:

```bash
squeue -u $USER
ls -lh outputs/slurm | tail -20
```

Outputs:

```text
models/experiments_fluodb/
outputs/model_experiments_fluodb/
```

---

### 2. Neural MLP Experiments

This trains MLP baselines and compares them with the tree-model results.

```bash
cd ~/scratch/FluorCast
mkdir -p outputs/slurm
sbatch slurm/base_models/run_neural_experiments.sbatch
```

Monitor:

```bash
squeue -u $USER
ls -lh outputs/slurm | tail -20
```

Outputs:

```text
models/neural_experiments_fluodb/
outputs/neural_model_experiments_fluodb/
```

---

### 3. GPU Graph-Only Experiments

Graph models should be run on GPU. These remain emission/QY comparison
workflows unless absorption graph training is implemented and tested later.

Main graph experiment scripts already included in the repo:

```text
slurm/base_models/run_graph_gin_emission_3seeds_gpu.sbatch
slurm/base_models/run_graph_gcn_emission_3seeds_gpu.sbatch
slurm/base_models/run_graph_gin_qy_gpu.sbatch
slurm/base_models/run_graph_gcn_qy_gpu.sbatch
slurm/base_models/run_graph_gin_mpnn_emission_gpu.sbatch
```

Recommended emission stability runs:

```bash
cd ~/scratch/FluorCast
mkdir -p outputs/slurm
sbatch slurm/base_models/run_graph_gin_emission_3seeds_gpu.sbatch
sbatch slurm/base_models/run_graph_gcn_emission_3seeds_gpu.sbatch
```

Optional graph QY runs:

```bash
sbatch slurm/base_models/run_graph_gin_qy_gpu.sbatch
sbatch slurm/base_models/run_graph_gcn_qy_gpu.sbatch
```

Monitor:

```bash
squeue -u $USER
ls -lh outputs/slurm | tail -20
```

Outputs:

```text
models/graph_gin_emission_3seeds_gpu/
models/graph_gcn_emission_3seeds_gpu/
models/graph_gin_qy_gpu/
models/graph_gcn_qy_gpu/
outputs/graph_gin_emission_3seeds_gpu/
outputs/graph_gcn_emission_3seeds_gpu/
outputs/graph_gin_qy_gpu/
outputs/graph_gcn_qy_gpu/
```

---

### 4. Hybrid Three-Way Experiments

Hybrid experiments train base models on one split, train the hybrid ensemble on a second split, and evaluate only on the final held-out split. Run one target and split at a time.

For production molecule-split hybrid artifacts:

```bash
cd ~/scratch/FluorCast
mkdir -p outputs/slurm

export FLUORCAST_TARGET_NAME="absorption_nm"
export FLUORCAST_SPLIT_TYPE="molecule"
export FLUORCAST_SEED="0"
export FLUORCAST_OUT_DIR="outputs/hybrid_three_way/molecule/absorption_nm"
export FLUORCAST_MODEL_OUT_DIR="models/production_hybrid/absorption_nm"
sbatch slurm/run_hybrid_three_way_experiment.sbatch
```

Repeat for emission:

```bash
export FLUORCAST_TARGET_NAME="emission_nm"
export FLUORCAST_SPLIT_TYPE="molecule"
export FLUORCAST_SEED="0"
export FLUORCAST_OUT_DIR="outputs/hybrid_three_way/molecule/emission_nm"
export FLUORCAST_MODEL_OUT_DIR="models/production_hybrid/emission_nm"
sbatch slurm/run_hybrid_three_way_experiment.sbatch
```

Repeat for quantum yield:

```bash
export FLUORCAST_TARGET_NAME="quantum_yield"
export FLUORCAST_SPLIT_TYPE="molecule"
export FLUORCAST_SEED="0"
export FLUORCAST_OUT_DIR="outputs/hybrid_three_way/molecule/quantum_yield"
export FLUORCAST_MODEL_OUT_DIR="models/production_hybrid/quantum_yield"
sbatch slurm/run_hybrid_three_way_experiment.sbatch
```

For scaffold or comparison experiments, write to split-specific folders so production models are not overwritten:

```bash
export FLUORCAST_TARGET_NAME="absorption_nm"
export FLUORCAST_SPLIT_TYPE="scaffold"
export FLUORCAST_SEED="0"
export FLUORCAST_OUT_DIR="outputs/hybrid_three_way/scaffold/absorption_nm"
export FLUORCAST_MODEL_OUT_DIR="models/hybrid_three_way/scaffold/absorption_nm"
sbatch slurm/run_hybrid_three_way_experiment.sbatch
```

For scaffold emission:

```bash
export FLUORCAST_TARGET_NAME="emission_nm"
export FLUORCAST_SPLIT_TYPE="scaffold"
export FLUORCAST_SEED="0"
export FLUORCAST_OUT_DIR="outputs/hybrid_three_way/scaffold/emission_nm"
export FLUORCAST_MODEL_OUT_DIR="models/hybrid_three_way/scaffold/emission_nm"
sbatch slurm/run_hybrid_three_way_experiment.sbatch
```

For scaffold quantum yield:

```bash
export FLUORCAST_TARGET_NAME="quantum_yield"
export FLUORCAST_SPLIT_TYPE="scaffold"
export FLUORCAST_SEED="0"
export FLUORCAST_OUT_DIR="outputs/hybrid_three_way/scaffold/quantum_yield"
export FLUORCAST_MODEL_OUT_DIR="models/hybrid_three_way/scaffold/quantum_yield"
sbatch slurm/run_hybrid_three_way_experiment.sbatch
```

Production hybrid artifacts should be staged on Nibi as:

```text
models/production_hybrid/absorption_nm/
models/production_hybrid/emission_nm/
models/production_hybrid/quantum_yield/
```

Comparison hybrid artifacts should be kept separate, for example:

```text
models/hybrid_three_way/scaffold/absorption_nm/
models/hybrid_three_way/scaffold/emission_nm/
models/hybrid_three_way/scaffold/quantum_yield/
```

Do not commit trained model artifacts.


---

### 5. Paired Absorption/Emission Stokes Experiments

Paired spectral experiments use the same molecule-solvent rows for absorption
and emission, then calculate Stokes shift from those paired predictions. Stokes
shift is not directly modeled in this workflow.

```bash
cd ~/scratch/FluorCast

export FLUORCAST_SPLIT_TYPE="molecule"
export FLUORCAST_SEED="0"
export FLUORCAST_OUT_DIR="outputs/paired_stokes_three_way/molecule"
export FLUORCAST_MODEL_OUT_DIR="models/paired_stokes_three_way/molecule"
sbatch slurm/run_paired_spectral_three_way_experiment.sbatch
```

For scaffold splits:

```bash
export FLUORCAST_SPLIT_TYPE="scaffold"
export FLUORCAST_OUT_DIR="outputs/paired_stokes_three_way/scaffold"
export FLUORCAST_MODEL_OUT_DIR="models/paired_stokes_three_way/scaffold"
sbatch slurm/run_paired_spectral_three_way_experiment.sbatch
```

Convenience wrappers run paired absorption/emission/Stokes plus QY for the
molecule and scaffold splits:

```bash
sbatch slurm/run_full_paired_molecule.sbatch
sbatch slurm/run_full_paired_scaffold.sbatch
```

## What the Models Are Doing

### Tree and Fingerprint Models

RF, ExtraTrees, HistGB, GBDT, and MLP models use fixed molecular features:

```text
chromophore SMILES → Morgan fingerprint + molecular descriptors
solvent SMILES/name → solvent descriptor vector
combined vector → prediction
```

These models are strong baselines. RF is currently the best global emission model.

### Graph Neural Networks

Graph models use the molecule as a graph:

```text
atoms = nodes
bonds = edges
atom/bond features = graph features
```

Workflow:

```text
SMILES → RDKit molecule → molecular graph → GCN/GIN/MPNN → learned molecular embedding
learned molecular embedding + solvent descriptors → emission/QY prediction
```

Current graph results:

```text
graph_gin = best stable graph emission model
graph_gcn = can perform well but is seed-sensitive
graph_mpnn = weak in current implementation
```

### Applicability Domain

The predictor reports nearest training-set similarity using Morgan fingerprint Tanimoto similarity.

Important columns:

```text
nearest_training_similarity
nearest_training_smiles
confidence_label
outside_applicability_domain
```

Low-similarity predictions should be treated as rough estimates, not confirmed experimental values.

### Model Disagreement

The all-model predictor compares outputs from tree, MLP, and graph models.

High disagreement means:

```text
prediction uncertainty is high
```

This is especially important for outside-domain molecules.

---

 
## ConforFormer: 3D Molecular Representations

FluorCast integrates **ConforFormer**, a pretrained molecular representation model that uses 3D molecular conformations to generate learned molecular embeddings.

Unlike conventional Morgan fingerprints, which encode local molecular connectivity, ConforFormer incorporates conformer-dependent geometric information into its learned representations.

The ConforFormer workflow supports prediction of:

- Absorption wavelength (`absorption_nm`)
- Emission wavelength (`emission_nm`)
- Quantum yield (`quantum_yield`)
- Stokes shift (`stokes_shift_nm`)

### Original Implementation and Attribution

The ConforFormer molecular encoder was originally developed by the authors of the [ConforFormer project](https://github.com/EPiCs-group/ConforFormer).

FluorCast builds upon the pretrained ConforFormer architecture by integrating its 3D molecular embeddings into a solvent-aware machine learning pipeline for predicting absorption wavelengths, emission wavelengths, quantum yields, and Stokes shifts.

The original ConforFormer implementation is included as a Git submodule under `third_party/ConforFormer`. Pretrained model weights are available through the [official Hugging Face repository](https://huggingface.co/ConforFormer/ConforFormer).

FluorCast's downstream training, molecular feature fusion, and fluorescence prediction workflows are implemented separately from the original ConforFormer project.

### 1. Model Architecture

The ConforFormer pipeline follows these steps:

```text
Chromophore SMILES
    |
    v
RDKit canonicalization
    |
    v
3D conformer generation
    |
    v
Pretrained ConforFormer encoder
    |
    v
512-dimensional conformer embeddings
    |
    v
Conformer pooling
    |
    +---- Mean pooling
    +---- Lowest-energy pooling
    +---- Boltzmann-weighted pooling (298 K)
    |
    v
Molecular embedding + solvent descriptors
    |
    v
Downstream supervised regression
    |
    v
Absorption / Emission / Quantum Yield / Stokes Shift
```

Three molecular feature configurations are supported:

| Feature set | Description |
|---|---|
| `conforformer_solvent` | ConforFormer embedding + solvent descriptors |
| `morgan_solvent` | Morgan fingerprint + solvent descriptors |
| `conforformer_morgan_solvent` | ConforFormer embedding + Morgan fingerprint + solvent descriptors |

The Morgan-only configuration provides a baseline for evaluating the contribution of 3D molecular representations.

### 2. Environment Setup

The ConforFormer encoder requires a separate compatible Python environment with PyTorch, RDKit, and the upstream Uni-Core/Uni-Mol dependencies.

The Nibi workflow uses the following environment path:

```bash
cd ~/scratch/FluorCast

module purge
module load python/3.11
module load gcc
module load rdkit

export FLUORCAST_PYTHON="$HOME/scratch/venvs/fluorcast-conforformer/bin/python"
```

The environment must be provisioned with compatible encoder dependencies before running the pipeline. Installing the standard FluorCast requirements alone is not sufficient.

Initialize the upstream ConforFormer submodule:

```bash
git submodule update --init --recursive
```

Verify the environment:

```bash
"$FLUORCAST_PYTHON" -c "import torch, rdkit; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"

"$FLUORCAST_PYTHON" scripts/smoke_conforformer_encoder.py --env-report
```

Detailed dependency setup and compatibility instructions are available in:

- `docs/conforformer/WSL2_ENCODER_SETUP.md`
- `docs/conforformer/LOCAL_ENCODER_COMPATIBILITY.md`
- `docs/conforformer/CHECKPOINT_ASSET_MAP.md`

### 3. Required Model Assets

The pretrained ConforFormer checkpoint must be available locally:

```text
models/conforformer/ConforFormer.pt
```

The repository includes the dictionary configuration:

```text
configs/conforformer/OMOL_full_dict.txt
```

**Note:** Pretrained checkpoint weights and trained downstream model artifacts are not tracked in Git. Download or transfer the checkpoint separately and verify its compatibility with the dictionary and encoder.

The upstream checkpoint is available from:

https://huggingface.co/ConforFormer/ConforFormer

### 4. Training ConforFormer Models

The full training workflow uses the standardized FluorCast dataset:

```text
data/processed/fluodb_lite/combined_deduplicated.csv
```

The training process consists of four main stages:

1. Generate an inventory of unique chromophores.
2. Generate and cache 3D molecular conformers.
3. Extract ConforFormer embeddings using GPU inference.
4. Train solvent-aware downstream regression models.

The included Slurm scripts automate the full workflow.

#### Run a Small Validation Experiment

Before submitting the full dataset, run a small canary experiment:

```bash
cd ~/scratch/FluorCast

export FLUORCAST_PYTHON="$HOME/scratch/venvs/fluorcast-conforformer/bin/python"

export FLUORCAST_DATASET="data/processed/fluodb_lite/combined_deduplicated.csv"

export FLUORCAST_CHECKPOINT="models/conforformer/ConforFormer.pt"

export FLUORCAST_DICTIONARY="configs/conforformer/OMOL_full_dict.txt"

export FLUORCAST_MAX_MOLECULES=256
export FLUORCAST_SHARD_SIZE=128

export FLUORCAST_RUN_ID="canary_$(date -u +%Y%m%dT%H%M%SZ)"

mkdir -p outputs/slurm

bash slurm/conforformer/submit_full_pipeline.sh
```

#### Train on the Full Dataset

Once the validation run is successful:

```bash
cd ~/scratch/FluorCast

export FLUORCAST_PYTHON="$HOME/scratch/venvs/fluorcast-conforformer/bin/python"

export FLUORCAST_DATASET="data/processed/fluodb_lite/combined_deduplicated.csv"

export FLUORCAST_CHECKPOINT="models/conforformer/ConforFormer.pt"

export FLUORCAST_DICTIONARY="configs/conforformer/OMOL_full_dict.txt"

unset FLUORCAST_MAX_MOLECULES

export FLUORCAST_SHARD_SIZE=128

export FLUORCAST_RUN_ID="full_$(date -u +%Y%m%dT%H%M%SZ)"

mkdir -p outputs/slurm

bash slurm/conforformer/submit_full_pipeline.sh
```

The submission script automatically schedules CPU conformer generation, GPU embedding extraction, embedding finalization, and downstream model training using Slurm dependencies.

Monitor jobs:

```bash
squeue -u "$USER"
```

Inspect logs:

```bash
ls -lh outputs/slurm/
```

#### Downstream Training Configuration

The default downstream workflow uses a molecule-grouped split to reduce leakage between training and evaluation.

The training, validation, and test proportions are:

```text
Training:   60%
Validation: 20%
Test:       20%
```

A scaffold-grouped split is also supported.

The downstream trainer evaluates ConforFormer representations, Morgan fingerprints, and feature fusion, using available target labels and fixed split assignments.

It supports three ConforFormer pooling methods:

- `mean`
- `lowest_energy`
- `boltzmann_298k`

To train downstream models manually using existing embeddings:

```bash
"$FLUORCAST_PYTHON" scripts/train_conforformer_downstream.py \
  --dataset data/processed/fluodb_lite/combined_deduplicated.csv \
  --embedding-run-root outputs/conforformer/full_dataset/YOUR_RUN_ID \
  --solvent-descriptors data/solvent_descriptors_expanded_deep4chem.csv \
  --out-dir outputs/conforformer/downstream/YOUR_RUN_ID \
  --model-out-dir models/conforformer_downstream/YOUR_RUN_ID \
  --split-type molecule \
  --seed 0 \
  --n-jobs 16
```

Replace `YOUR_RUN_ID` with the actual training run identifier.

### 5. Training Outputs

The embedding pipeline writes its results under:

```text
outputs/conforformer/full_dataset/<run_id>/
```

This directory contains:

```text
inventory/
conformer_status/
embeddings/
embedding_index.csv
embedding_manifest.json
embedding_summary.json
failed_molecules.csv
```

Downstream training results are written to:

```text
outputs/conforformer/downstream/<run_id>/
```

Important files include:

```text
metrics.csv
metrics.json
selection_results.csv
split_assignments.csv
leakage_check.json
training_manifest.json
predictions/
reports/
```

Trained model artifacts are stored under:

```text
models/conforformer_downstream/<run_id>/<split_type>/<pooling>/<feature_set>/<target>/
```

Each trained target directory contains a saved estimator (`model.joblib`) and its feature metadata (`feature_metadata.json`).

### 6. Predicting New Molecules

For single-molecule and batch inference, see the consolidated
[Predicting New Molecules](#predicting-new-molecules) section below. It includes
the GPU submission, explicit model-root selection, feature configurations,
environment/module checks and output interpretation.

### 7. Model Validation

Run the ConforFormer tests:

```bash
python -m pytest \
  tests/test_conforformer_adapter.py \
  tests/test_conforformer_cache.py \
  tests/test_conforformer_config.py \
  tests/test_conforformer_dictionary.py \
  tests/test_conformer_generation.py \
  tests/test_conforformer_preprocess.py \
  tests/test_conforformer_full_pipeline.py \
  tests/test_predict_conforformer_case.py
```

The full dataset workflow validates embedding integrity, checks molecule-level leakage, and records reproducibility metadata.

Model comparisons should use the same target, data split, and comparison cohort. Metrics from different cohorts or training protocols should not be treated as directly equivalent.

### 8. Additional Documentation

Detailed implementation and experiment documentation:

- [Full Dataset Workflow](docs/conforformer/FULL_DATASET_WORKFLOW.md)
- [Implementation Plan](docs/conforformer/IMPLEMENTATION_PLAN.md)
- [Checkpoint Asset Map](docs/conforformer/CHECKPOINT_ASSET_MAP.md)
- [Local Encoder Compatibility](docs/conforformer/LOCAL_ENCODER_COMPATIBILITY.md)
- [Upstream Audit](docs/conforformer/UPSTREAM_AUDIT.md)

**Note:** ConforFormer model checkpoints, intermediate embedding caches, trained downstream estimators, and generated predictions should remain outside Git version control. The repository tracks the implementation, configurations, scripts, and documentation needed to reproduce experiments.


## Predicting New Molecules

### Run all model families on Nibi (recommended)

After installation and training, use the following single copy-and-paste block
from a Nibi login shell. It submits two independent Slurm jobs for the same
chromophore and solvent: a CPU job for the tree, MLP, graph and production
hybrid models, and an H100 GPU job for ConforFormer + Morgan + solvent
descriptors. Neither job retrains models. Edit the input SMILES and paths at
the top; do not use the example SMILES as a fluorescence benchmark.

**Prerequisites:** trained base and hybrid artifacts (see the experiment
sections above), the standard FluorCast environment, and the separate
ConforFormer environment, checkpoint, dictionary and trained downstream
estimators. The examples assume the base checkout is at
`~/scratch/FluorCast` and the ConforFormer checkout is at
`~/scratch/FluorCast-conforformer`. If all assets are in one checkout, point
both paths at that checkout. Ensure both checkouts contain their respective
prediction scripts; update an existing checkout with `git pull --ff-only`
from its intended branch if necessary.

The downstream model root below is an example of the nested layout used on
Nibi. Replace it with your actual trained run root. It must contain
`molecule/mean/conforformer_morgan_solvent/<target>/model.joblib` and
`feature_metadata.json` for absorption, emission and quantum yield. Do not
point at the parent containing multiple runs or assume the newest run is the
correct one. To locate candidates:

```bash
find ~/scratch/FluorCast-conforformer/models/conforformer_downstream \
  -type f -name model.joblib \
  -path '*/molecule/mean/conforformer_morgan_solvent/absorption_nm/model.joblib'
```

**Submit both jobs:**

```bash
(
set -euo pipefail

# Edit these inputs for each prediction.
export FLUORCAST_SMILES="c1ccccc1"
export FLUORCAST_SOLVENT_SMILES="CCO"
export BASE_REPO="$HOME/scratch/FluorCast"
export CF_REPO="$HOME/scratch/FluorCast-conforformer"
export BASE_PY="$HOME/scratch/chemfluor_env/bin/python"
export CF_PY="$HOME/scratch/venvs/fluorcast-conforformer/bin/python"
export CF_MODEL_ROOT="$CF_REPO/models/conforformer_downstream/full_20260806T004836Z/molecule_seed0_hybrid_mean"

# Override these only if your trained artifacts are elsewhere.
export TREE_DIR="$BASE_REPO/models/experiments_fluodb"
export NEURAL_DIR="$BASE_REPO/models/neural_experiments_fluodb"
export ABS_HYBRID_DIR="$BASE_REPO/models/production_hybrid/absorption_nm"
export EM_HYBRID_DIR="$BASE_REPO/models/production_hybrid/emission_nm"
export QY_HYBRID_DIR="$BASE_REPO/models/production_hybrid/quantum_yield"
export SKIP_HYBRID=0  # Set to 1 for a base-model-only summary.

test -f "$BASE_REPO/scripts/predict_full_fluorcast.py"
test -f "$CF_REPO/scripts/predict_conforformer_case.py"
test -x "$BASE_PY"
test -x "$CF_PY"

# Allocate a unique, shared output directory before submitting either job.
mkdir -p "$BASE_REPO/outputs/predictions"
export RESULT_DIR="$(mktemp -d "$BASE_REPO/outputs/predictions/prediction_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"

cd "$BASE_REPO"
BASE_JOB=$(sbatch --parsable --export=ALL \
  --job-name=fluorcast_base --time=01:00:00 --mem=16G --cpus-per-task=4 \
  --output="$RESULT_DIR/base-%j.out" --error="$RESULT_DIR/base-%j.err" <<'SBATCH'
#!/bin/bash
set -euo pipefail
cd "$BASE_REPO"

# A virtual environment alone does not restore module-provided RDKit.
module purge || true
module load python/3.11
module load gcc
module load rdkit
"$BASE_PY" -c 'import rdkit, pandas, sklearn, torch; print("Base imports OK")'

args=(
  --smiles "$FLUORCAST_SMILES"
  --solvent-smiles "$FLUORCAST_SOLVENT_SMILES"
  --tree-model-dir "$TREE_DIR"
  --neural-model-dir "$NEURAL_DIR"
  --graph-model-dirs
    models/graph_gin_emission_3seeds_gpu/seed_0/graph_gin
    models/graph_gin_emission_3seeds_gpu/seed_1/graph_gin
    models/graph_gin_emission_3seeds_gpu/seed_2/graph_gin
    models/graph_gcn_emission_3seeds_gpu/seed_0/graph_gcn
    models/graph_gcn_emission_3seeds_gpu/seed_1/graph_gcn
    models/graph_gcn_emission_3seeds_gpu/seed_2/graph_gcn
    models/graph_gin_qy_gpu/graph_gin
    models/graph_gcn_qy_gpu/graph_gcn
)

# Preserve the per-model CSV even if a later hybrid report fails.
status=0
if [[ "$SKIP_HYBRID" == 1 ]]; then
  hybrid_args=(--skip-hybrid)
else
  hybrid_args=()
fi

"$BASE_PY" -u scripts/predict_full_fluorcast.py "${args[@]}" \
  --out-dir "$RESULT_DIR" \
  --absorption-hybrid-model-dir "$ABS_HYBRID_DIR" \
  --emission-hybrid-model-dir "$EM_HYBRID_DIR" \
  --quantum-yield-hybrid-model-dir "$QY_HYBRID_DIR" \
  "${hybrid_args[@]}" || status=$?

if [[ -s "$RESULT_DIR/base_predictions.csv" ]]; then
  cp "$RESULT_DIR/base_predictions.csv" "$RESULT_DIR/all_models.csv"
fi
exit "$status"
SBATCH
)

cd "$CF_REPO"
CF_JOB=$(sbatch --parsable --export=ALL \
  --job-name=fluorcast_cf --time=00:30:00 --mem=16G --cpus-per-task=4 \
  --gpus-per-node=h100:1 \
  --output="$RESULT_DIR/conforformer-%j.out" --error="$RESULT_DIR/conforformer-%j.err" <<'SBATCH'
#!/bin/bash
set -euo pipefail
cd "$CF_REPO"

module purge || true
module load python/3.11
module load gcc
module load rdkit
"$CF_PY" -c 'import rdkit, torch; assert torch.cuda.is_available(), "CUDA unavailable"; print("RDKit OK; GPU:", torch.cuda.get_device_name(0))'

test -f models/conforformer/ConforFormer.pt
test -f configs/conforformer/OMOL_full_dict.txt
for target in absorption_nm emission_nm quantum_yield; do
  target_dir="$CF_MODEL_ROOT/molecule/mean/conforformer_morgan_solvent/$target"
  test -f "$target_dir/model.joblib" || { echo "Missing model: $target_dir" >&2; exit 2; }
  test -f "$target_dir/feature_metadata.json"
done

# Publish the JSON only after successful inference and JSON validation.
"$CF_PY" -u scripts/predict_conforformer_case.py \
  --smiles "$FLUORCAST_SMILES" \
  --solvent-smiles "$FLUORCAST_SOLVENT_SMILES" \
  --model-root "$CF_MODEL_ROOT" \
  --checkpoint models/conforformer/ConforFormer.pt \
  --dictionary configs/conforformer/OMOL_full_dict.txt \
  --split-type molecule \
  --pooling mean \
  --feature-set conforformer_morgan_solvent \
  --device cuda \
  --json > "$RESULT_DIR/conforformer_morgan.json.tmp"

"$CF_PY" -m json.tool "$RESULT_DIR/conforformer_morgan.json.tmp" >/dev/null
mv "$RESULT_DIR/conforformer_morgan.json.tmp" "$RESULT_DIR/conforformer_morgan.json"
SBATCH
)

printf 'Base job: %s\nConforFormer job: %s\nResults: %s\n' \
  "$BASE_JOB" "$CF_JOB" "$RESULT_DIR"
printf 'Inspect with: cd %q\n' "$RESULT_DIR"
)
```

The jobs are independent, so a ConforFormer failure does not erase a successful
base prediction, or vice versa. Graph inference in the base job uses CPU;
ConforFormer encoding uses the allocated GPU. Adjust the GPU type and wall time
for your cluster if needed. No literature values are supplied for an unknown
molecule, so experimental-error columns are not populated with fabricated values.

### Monitor jobs and read the results

Copy the exact results path and job IDs printed by the submission block:

```bash
squeue -u "$USER"
sacct -j BASE_JOB_ID,CF_JOB_ID --format=JobID,JobName,State,ExitCode,Elapsed

cd /path/to/printed/results/directory
ls -lh
cat base-*.err conforformer-*.err
```

After the jobs complete, inspect whichever outputs were generated:

```bash
cat all_models.csv
cat full_fluorcast_report.md
cat conforformer_morgan.json
```

| Output | Contents |
|---|---|
| `all_models.csv` (copy of `base_predictions.csv`) | Individual available tree, MLP and graph model predictions, applicability-domain diagnostics and optional experimental errors |
| `absorption_predictions.csv`, `emission_predictions.csv`, `quantum_yield_predictions.csv` | Per-target base predictions |
| `full_fluorcast_report.json` / `.md` | Final base/hybrid report, calculated Stokes shift and confidence diagnostics |
| `conforformer_morgan.json` | Separate ConforFormer + Morgan + solvent downstream predictions, model provenance, direct/derived Stokes shift and cache metadata |
| `base-*.out/.err`, `conforformer-*.out/.err` | Slurm logs for troubleshooting |

The hybrid report does not incorporate ConforFormer predictions. Compare the
two outputs; they are not one newly trained ensemble. Missing model artifacts
may reduce the number of base predictions. The full report requires finite
absorption and emission predictions. If a hybrid directory is absent, the
predictor falls back to the mean of available base predictions for that target;
inspect each target report's `prediction_method` and warnings. If an existing
hybrid artifact is incompatible, the report can fail rather than silently
substitute it. Quantum-yield output depends on available trained models.

ConforFormer reports the direct Stokes-shift prediction if a trained target is
available; otherwise it uses predicted emission minus predicted absorption.
`derived_stokes_shift_nm` always gives the difference. New pooled embeddings
are cached by default under `.cache/conforformer_inference/`.

### Run only selected models

For base + hybrid only, submit just the CPU job from the consolidated block
(remove the ConforFormer preflight checks and GPU submission). For ConforFormer
+ Morgan only, submit just the GPU job (remove the base preflight checks and
CPU submission). Keep the shared result-directory setup and print only the
job ID you actually submit. Set `SKIP_HYBRID=1` to skip hybrid inference while
still producing a full base summary if absorption and emission are available.

For a raw base-model comparison when no absorption artifacts exist, replace
the full-prediction invocation and subsequent copy/exit in the CPU job with:

```bash
"$BASE_PY" -u scripts/predict_all_models.py "${args[@]}" \
  --out "$RESULT_DIR/all_models.csv"
```

The existing `slurm/base_models/run_predict_all_models.sbatch` wrapper is
for a prepared benchmark case: its default known emission and QY are not
appropriate for arbitrary new molecules. The commands above bypass those
benchmark defaults. For a known benchmark, optional arguments supported by
both Python entry points are `--known-absorption-nm`,
`--known-emission-nm` and `--known-quantum-yield`; add them only when the
corresponding measured values are actually known.

### ConforFormer batch prediction

Create an input CSV in the ConforFormer checkout, for example
`inputs/my_molecules.csv`:

```csv
name,smiles,solvent_smiles
Molecule_1,c1ccccc1,CCO
Molecule_2,c1ccncc1,O
```

The required columns are `smiles` and `solvent_smiles`; `name` is optional.
Use the GPU job from the consolidated workflow, retaining its module reloads,
environment and artifact checks. Replace the single-case inference command
(including the JSON validation and move) with:

```bash
"$CF_PY" -u scripts/predict_conforformer_case.py \
  --input-csv inputs/my_molecules.csv \
  --output-csv "$RESULT_DIR/conforformer_batch.csv" \
  --model-root "$CF_MODEL_ROOT" \
  --checkpoint models/conforformer/ConforFormer.pt \
  --dictionary configs/conforformer/OMOL_full_dict.txt \
  --split-type molecule \
  --pooling mean \
  --feature-set conforformer_morgan_solvent \
  --device cuda
```

Increase wall time for large batches. Inspect the CSV's `status` and `error`
columns for per-molecule failures even when Slurm reports success. For other
trained feature configurations, use `--feature-set conforformer_solvent --pooling mean`
or `--feature-set morgan_solvent --pooling not_applicable` and select the
corresponding model root. The Morgan-only configuration does not need a GPU;
for encoder inference `--device cpu` or `--device auto` are also supported.
Match the Python environment to the selected model and run computational work
on allocated nodes, not the login node.

### Nibi troubleshooting

- After every `module purge`, reload `python/3.11`, `gcc`, and `rdkit`
  before invoking the virtual environment's Python. RDKit installed through
  modules is not guaranteed to survive a purge, even when the venv is active.
  `module purge || true` tolerates a nonzero purge status; the individual
  module loads and import checks must still succeed. Use the module stack
  compatible with your installed venv.
- A missing `predict_conforformer_case.py` means the selected checkout is
  outdated or incorrect. Check the repository path and branch before pulling.
- If ConforFormer cannot discover a run, explicitly set `CF_MODEL_ROOT` to the
  directory immediately above the split/pooling/feature-set hierarchy; some
  trained runs have an extra nested directory.
- A `.json.tmp` without the final JSON indicates an incomplete or invalid
  prediction. Inspect the job's stderr and temporary file before retrying.
  A nonzero Slurm exit status can coexist with usable partial base outputs.
- If CUDA is unavailable, verify the GPU allocation and compatible PyTorch
  environment. Do not run CUDA inference directly on the login node.

### Desktop app JSON prediction

The desktop-app runner accepts `model_choice: "hybrid"` and returns one full
FluorCast prediction record. From the base checkout, save the following JSON
as `jobs/job-example-001/input.json` (create the parent directory first):

```json
{
  "job_id": "job-example-001",
  "user_id": "user-example-001",
  "molecule_smiles": "c1ccccc1",
  "solvent_smiles": "CCO",
  "model_choice": "hybrid",
  "requested_at": "2026-07-03T14:30:00Z"
}
```

Submit with:

```bash
cd ~/scratch/FluorCast
mkdir -p outputs/slurm jobs/job-example-001
export FLUORCAST_INPUT_JSON="jobs/job-example-001/input.json"
export FLUORCAST_OUTPUT_JSON="jobs/job-example-001/output.json"
sbatch slurm/run_prediction_job.sbatch
```

This is the app-facing hybrid workflow, not the combined base/ConforFormer
comparison above.

## Check Results

Main output folders:

```text
outputs/model_experiments_fluodb/
outputs/neural_model_experiments_fluodb/
outputs/graph_gin_emission_3seeds_gpu/
outputs/graph_gcn_emission_3seeds_gpu/
outputs/hybrid_three_way/
outputs/paired_stokes_three_way/
outputs/paired_spectral_three_way/
outputs/predictions/
models/production_hybrid/
models/paired_stokes_three_way/
models/hybrid_three_way/
models/experiments_fluodb/
models/neural_experiments_fluodb/
models/graph_gin_emission_3seeds_gpu/
models/graph_gcn_emission_3seeds_gpu/
```

Useful commands:

```bash
cat outputs/model_experiments_fluodb/model_comparison.md
cat outputs/neural_model_experiments_fluodb/all_model_comparison.md
cat outputs/graph_seed_summary_grouped.csv
cat outputs/hybrid_three_way/*/*/metrics_summary.md
cat outputs/paired_stokes_three_way/*/paired_spectral_metrics_summary.md
cat outputs/paired_spectral_three_way/*/*/paired_spectral_metrics_summary.md
```

View Queue
```bash
squeue -u $USER
```

Cancel Job
```bash
scancel JOBID
```

Find recent Slurm logs:

```bash
ls -lh outputs/slurm | tail -20
```

View a Slurm log:

```bash
cat outputs/slurm/<LOG_FILE>.out
cat outputs/slurm/<LOG_FILE>.err
```

---

## Git Notes

Do not commit generated artifacts:

```text
models/
outputs/
*.joblib
*.pt
*.out
*.err
```

Before committing, inspect the working tree and stage only the files you intend
to include. Avoid broad `git add` commands when generated outputs or local
artifacts are present.

```bash
git status --short
git diff -- README.md
git add README.md
# Repeat git diff and git add only for other files you intentionally changed.
git commit -m "Update README for FluorCast workflow"
git push origin main
```

## Check for an existing molecule-solvent pair

Canonicalize a proposed molecule with RDKit and check it against one or more CSV
datasets. Solvent names are compared case-insensitively with normalized whitespace.

```bash
python scripts/check_molecule_in_dataset.py \
  --smiles "CC1=CC=C(C=C1)N" \
  --solvent "ethanol" \
  --dataset data/chemfluor_data.csv \
  --dataset "data/raw/deep4chem/DB for chromophore_Sci_Data_rev03.csv" \
  --out outputs/molecule_matches.csv
```

Use `--smiles-column` and `--solvent-column` for datasets with nonstandard column
names. Invalid dataset SMILES are skipped and counted in the terminal summary.
