# From sensor windows to questions

All paths below are relative to [dataset/hydrogendatasets](../dataset/hydrogendatasets). The construction scripts use repository-root working paths.

## Evidence

1. [windowCut.py](../dataset/hydrogendatasets/windowCut.py) reads channels through a private column map. It computes extrema, means, fitted slopes, half-window changes, spike indices and zero crossings over 128 measurements at a stride of 64. Running and filling proxies use vibration and storage pressure. Formal processing requires frozen preprocessing parameters.
2. [correlation_matrix.py](../dataset/hydrogendatasets/correlation_matrix.py) derives pairwise statistics. The [rule catalog](../dataset/hydrogendatasets/align/physics_rules_config.json) describes nine rules and seven contradiction patterns. The [registry loader](../dataset/hydrogendatasets/align/physics_rule_engine.py) provides lookup methods. Inspect `select_physics_strategy` for the actual conditional logic used by the generator. Catalog entries alone do not prove that a condition ran for a given pair.
3. [llm_qa.py](../dataset/hydrogendatasets/align/llm_qa.py) constructs requests in `build_dataset_skeleton`. Search for `prompt_s1`, `prompt_s2` and the three assignments to `prompt_s3` for the original prompt structures. The literal `<ts>` marks the time-series position.

| Stage | Target or premise | Constraints and limitations |
|---|---|---|
| 1 / SP | Signal attributes or alarm category | Keep labels and numerical answers out of the question. Explain alarms with extrema and limits. |
| 2 / PR | A pair of sensors and a relation judgment | Use both names and the assigned angle. Neutral pairs provide insufficient support for a causal claim. |
| 3 / RD component | Prepared sensor comparison | Request a numerical diagnosis and action. The initial prompt omits the helper's answer hint. |
| 3 / RD MCQ | Computed state with four choices | Request justification. The initial hint contains the state without the computed detailed alarm summary. |
| 3 / RD counterfactual | Baseline state, hypothetical condition and hint | Explain consequences of the hypothetical change separately from observations. |

## Filtering and refinement

Initial batch generation uses vLLM with temperature 0.7, top-p 0.9 and a 512-token output cap. The parser expects `[QUESTION]` and `[ANSWER]`, normalizes the marker, rejects short or malformed fields and substitutes selected generic sensor names in PR. A retained record contains one pair per task. Up to ten sensor-pair selection attempts occur before language generation.

[evolve_safehrs.py](../dataset/hydrogendatasets/align/evolve_safehrs.py) implements a separate JSON refinement request to local chat endpoints at temperature 0.2. It tries up to three times per pair and retains the original on failure. These checks cannot establish that every number or state in the prose agrees with the source. The [provenance utility](../scripts/build_safehrs_qa_provenance.py) extracts fields from text. Those fields are unsuitable as independent proof of target preservation.

## Partitions

[merge_all.py](../dataset/hydrogendatasets/merge_all.py) groups monthly records. [create_purged_splits.py](../dataset/hydrogendatasets/llm_dataset/create_purged_splits.py) preserves the supplied test membership and removes overlapping boundary windows. The fixed corpus has 2,808 / 397 / 760 windows and 4,978 / 721 / 1,427 complete records across training, validation and test, respectively. Three QA items per record yield 21,378 items.
