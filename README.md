# SafeHRS-QA and DSAA

Research code for process-structure-aware question answering over hydrogen refueling station time series. This review snapshot covers the SafeHRS-QA construction pipeline, the Dual Semantic Alignment Adapter (DSAA), selected comparison paths and scoring.

**Start here** · [Evidence and prompts](docs/construction.md) · [Training and evaluation](docs/reproduction.md) · [Data access and release changes](docs/access.md)

## Inspect the implementation

| Paper component | Implementation | What to inspect |
|---|---|---|
| Window encoding | [TimeSeriesEncoder](models/TimeSeriesEncoder.py) | 128 steps × 23 channels, with 16-step patches |
| Process-Structure Embedding | [ITFormer](models/ITFormer.py) and [QGTE](models/QGTE.py) | `PhysicsIdentityEmbedding` and `TopologyVarBlock` |
| Semantic Prototype Alignment | [SPA_Module](models/SPA_Module.py) | Global and domain prototypes, cross-modal attention, variational alignment and gating |
| Question-Guided Sequence Adapter | [QGTE](models/QGTE.py) | Question-conditioned variable selection and sequence extraction |
| DSAA integration | [TLM_QGTE_SPA](models/TimeLanguageModel_QGTE_SPA.py) | Follow `forward_from_encoded` to the temporal prefix and frozen decoder |
| Model inputs | [TsQaDataset](dataset/dataset_fixed.py) | Window lookup, channel normalization and question collation |
| Reference scoring | [Metrics](utils/metrics.py) | Lexical scores, keyword coverage and RD label extraction |

The implementation retains the historical names `QGTE` for QSA and `qgte_spa` for the full architecture. The [inference configuration](yaml/hyinfer.yaml) selects the full model. Qwen2.5-7B-Instruct generates reference text. Qwen2.5-0.5B-Instruct serves as the downstream decoder.

## Check the source package

From the repository root, with Python 3.10 or later, run

```bash
python -B scripts/check_source.py
```

This standard-library check compiles Python in memory, checks local imports and loads the redacted rule catalog. It requires no measurements, model weights or GPU. It does not run a model or validate reported scores.

## Scope

The industrial data, site configuration, generated QA corpus, expert records, fitted artifacts and checkpoints are withheld. Exact replication requires authorized inputs. No synthetic dataset is included. This snapshot focuses on SafeHRS-QA and excludes the separate EngineMT experiments. Generated diagnoses are research targets and must not be used as operating instructions.

## Attribution

This implementation builds on ITFormer (ICML 2025). The [upstream MIT license](LICENSE) retains its original copyright notice. Access to industrial records and third-party model weights is governed separately.
