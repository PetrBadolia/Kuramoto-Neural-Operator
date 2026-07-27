# Kuramoto Neural Operator experiment package

This archive contains the model implementations and the complete experiment pipeline used for the benchmark, ablation, final-evaluation, and translation-task interpretability stages.

## 1. Environment

Use Python 3.10 or newer. Install PyTorch for the required CUDA version first, then install the remaining dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

The project expects the Representative PDE Benchmark HDF5 files under one data root. Paths are deliberately not hard-coded. Set:

```bash
export RPB_DATA_ROOT=/path/to/representative-pde-benchmark/data
```

`${RPB_DATA_ROOT}` is expanded at runtime in generated YAML files and analysis configs. The data loader checks the following layouts:

```text
$RPB_DATA_ROOT/<file>.h5
$RPB_DATA_ROOT/data/<file>.h5
$RPB_DATA_ROOT/datasets/data/<file>.h5
$RPB_DATA_ROOT/data/datasets/data/<file>.h5
```

Run all commands from the project root. `PYTHON_BIN` may be used by the shell launchers to select a Python interpreter. Training resumes by default; set `RPB_RESUME=0` to disable resume.

## 2. KNO architecture search

Every task screens the same three predeclared KNO variants (`KNO-1`, `KNO-2`, and `KNO-3`). Test and OOD splits are excluded during architecture selection.

Generate and run the seed-0 screen:

```bash
python scripts/generate_kno_stage1.py
bash scripts/run_kno_stage1.sh all
```

A single task can be launched instead:

```bash
bash scripts/run_kno_stage1.sh cont_translation
```

After all three seed-0 candidates for a task have completed 500 epochs, select the two lowest-validation candidates and generate their seed-1/2 confirmation configs:

```bash
python scripts/generate_kno_stage2.py
bash scripts/run_kno_stage2.sh all
```

For incremental execution:

```bash
python scripts/generate_kno_stage2.py --allow-partial
bash scripts/run_kno_stage2.sh cont_translation
```

Outputs are written under `runs/kno`. The stage-1 ranking audit is written to `configs/kno/stage1_top2.yaml`.

## 3. Baseline architecture search

Generate and run the five-candidate seed-0 screen for all baseline families and tasks:

```bash
python scripts/generate_baseline_stage1.py
bash scripts/run_baselines_stage1.sh all all
```

The launchers accept a task and a model family, for example:

```bash
bash scripts/run_baselines_stage1.sh darcy fno_wt
```

Generate validation-selected top-two confirmation configs and train seeds 1 and 2:

```bash
python scripts/generate_baseline_stage2.py
bash scripts/run_baselines_stage2.sh all all
```

Incremental generation is available through:

```bash
python scripts/generate_baseline_stage2.py --allow-partial
```

Baseline outputs are written under `runs/baselines`; the stage-1 selection audit is `configs/baselines/stage1_top2.yaml`.

## 4. AKOrN operator control

Generate the fixed AKOrN-Op configs and train three seeds:

```bash
python scripts/generate_akorn_operator_configs.py
bash scripts/run_akorn_operator.sh all
```

Outputs are written under `runs/architectural_controls`.

## 5. Final IN/OUT evaluation

The final evaluator performs two operations without using test data for model selection:

1. For each task/family, it finds architectures with complete seeds 0, 1, and 2 and selects the architecture with the lowest mean validation relative L2.
2. It loads the three validation-selected checkpoints and evaluates `test` and `test_ood` sample-wise relative L2. For Airfoil, the norm is restricted to the fluid region; the solid is inferred as the minority class of the binary geometry channel.

Evaluate KNO, all standard baselines, and AKOrN-Op:

```bash
python scripts/evaluate_final.py \
  --data-root '${RPB_DATA_ROOT}' \
  --families kno baselines akorn \
  --device cuda:0
```

Restricting the run is useful while experiments are incomplete:

```bash
python scripts/evaluate_final.py \
  --families kno \
  --tasks disc_translation cont_translation \
  --device cuda:0
```

The evaluator writes:

```text
runs/final_evaluation/selected_runs.json
runs/final_evaluation/selected_runs.yaml
runs/final_evaluation/per_seed_results.csv
runs/final_evaluation/summary_results.csv
```

`selected_runs.json` is also the checkpoint manifest consumed by the interpretability pipeline.

## 6. Main ablations on Allen–Cahn and Darcy

The corrected configs use `kno_ablation` and the current ablation API. They include:

- full KNO;
- no local coupling;
- no stimulus;
- no-oscillator iterative-CNN control;
- normalization without tangent projection;
- Euclidean update;
- tangent projection without normalization;
- learned natural-frequency term.

Run Allen–Cahn:

```bash
python examples/train_from_yaml.py --resume configs/rpb_allen_cahn_kno_ablations.yaml
```

Run Darcy:

```bash
python examples/train_from_yaml.py --resume configs/rpb_darcy_kno_ablations.yaml
```

Both configs train seeds 0, 1, and 2, evaluate the IN test split at validation-selected checkpoints, and write outputs under `runs/kno_ablations`.

## 7. Discontinuous/continuous translation interpretability

First complete final KNO evaluation so that this file exists:

```text
runs/final_evaluation/selected_runs.json
```

Then run IN and OOD inference, averaging over four random oscillator initializations, compute all main-text metrics, and build the figures:

```bash
python scripts/analysis/run_kno_inference_diagnostics.py \
  configs/analysis/disc_cont_inference_diagnostics.yaml \
  --devices cuda:0
```

Multiple devices can be used:

```bash
python scripts/analysis/run_kno_inference_diagnostics.py \
  configs/analysis/disc_cont_inference_diagnostics.yaml \
  --devices cuda:0 cuda:1
```

The pipeline exports the complete `D_loc` trajectory for every sample and computes:

```text
rho_gradient
rho_error
rho_error_given_gradient
AUROC for top-10% error pixels
average precision for top-10% error pixels
```

The outputs are under:

```text
runs/analysis/kno_disc_cont_inference_diagnostics/
```

Important files are:

```text
analysis/per_sample_depth_metrics.csv
analysis/per_seed_depth_metrics.csv
analysis/task_depth_metrics.csv
analysis/task_final_metrics.csv
analysis/figures/kno_depthwise_correlations.pdf
analysis/figures/sample_maps/*_dloc_evolution.pdf
analysis/figures/sample_maps/*_dloc_blockwise_changes.pdf
```

Recompute only CSVs and figures from existing NPZ exports:

```bash
python scripts/analysis/run_kno_inference_diagnostics.py \
  configs/analysis/disc_cont_inference_diagnostics.yaml \
  --analysis-only
```

Use `--force` to overwrite existing inference exports and `--no-plots` to stop after metric computation.

## 8. Trace loading

Training uses the compact `models.kno.KNO` implementation. Interpretability loading reconstructs the state-dict-compatible trace-enabled `models.kno_ablation.KNO` with projected/retracted dynamics, local coupling, stimulus feedback, and no natural-frequency term. This provides oscillator trajectories without modifying the training implementation or checkpoint state.

## 9. Result aggregation

Training histories can be summarized with:

```bash
python examples/summarize_all_runs.py runs
```

For the benchmark table, use `runs/final_evaluation/summary_results.csv`; do not use test metrics recorded during architecture screening.
