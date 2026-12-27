# Training and evaluation

## Environment

Run from the repository root in a Linux shell. The original core pins are in [requirements.txt](../requirements.txt). Additional readers and utilities are listed without inferred version pins. The [generation environment](../requirements-generation.txt) is separate because vLLM has hardware-specific PyTorch requirements. These lists are dependency inventories, not tested lockfiles.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Inputs for an authorized run

| Path relative to the repository root | Required content |
|---|---|
| `dataset/hydrogendatasets/hydrogen_ts.h5` | Source windows keyed by identifier |
| `dataset/hydrogendatasets/llm_dataset/merged_qa_dataset_{train,val,test}_purged.jsonl` | One file per fixed partition, with source window ID and alternating human and assistant turns |
| `artifacts/safehrs_v2/preprocessing/channel_scaler.npz` | Training-derived normalization statistics |
| `LLM/Qwen2.5-0.5B-Instruct/` | Local downstream tokenizer and weights |
| `save/pretrain_ts_purged_best/model.safetensors` | Selected temporal encoder, produced during pretraining or supplied separately |

Use the authorized, version-matched artifacts together. The [preprocessing utility](../scripts/build_safehrs_v2_artifacts.py) additionally requires training metadata, compact HDF5 files and the private slope floor. The [preflight utility](../scripts/preflight_safehrs_v2.py) expects provenance, split and model artifacts. It cannot pass with a source-only checkout.

## Entry points

The following commands illustrate the launcher interfaces for an equipped environment. The pretraining script rebuilds the compact training and validation files with overwrite enabled. Use a separate working copy of the authorized inputs.

```bash
bash scripts/run_pretrain.sh
bash scripts/run_sft_spa.sh
MODEL_CHECKPOINT=/path/to/validation-selected-checkpoint bash scripts/run_inference.sh
```

The encoder uses masked reconstruction. The supervised path runs [train_sft_spa.py](../train_sft_spa.py) with [EXP/exp_instruct_spa.py](../EXP/exp_instruct_spa.py). The full inference configuration uses 25 prefix tokens, two query blocks, 16 heads and 64 global prototypes. Set the checkpoint explicitly to preserve validation-based selection.

The [matrix driver](../scripts/run_safehrs_v2_matrix.py) contains DSAA and ITFormer training commands for multiple seeds. Its epoch-based evaluation schedule differs from the step-based standalone launcher. Preserve the chosen command and configuration with each run. These entry points do not certify which checkpoint produced any specific published score.

For ablations, pass training switches through `ABLATION_ARGS`, for example `--no_spa`, `--no_qgte`, `--no_question_guidance` or `--no_variable_gate`. Use a distinct output directory and matching inference configuration for each run.

## Scoring

Inspect [inference.py](../inference.py) and [utils/metrics.py](../utils/metrics.py) for the main scoring path. Compare predictions on common test identifiers. SP keyword recall measures coverage. PR BLEU and ROUGE-L quantify lexical overlap. RD option and state accuracy depend on extractable reference fields.

For complementary structured analysis, the following interface consumes a compatible prediction export.

```bash
python scripts/evaluate_safehrs_v2.py --predictions inference_results/qgte_spa_main_test/predictions.jsonl --output-dir outputs/structured
```

Text parsers can assign different labels to ambiguous answers. Keep the scoring path and eligibility rules fixed when comparing results.
