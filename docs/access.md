# Data access and review-copy changes

The station measurements, operational and alarm logs, raw column names, actual collection periods, alarm table and selected physical margins are restricted. The distribution excludes these inputs, all QA records, reviewer forms, trained weights, model downloads, generated predictions and historical Git metadata. The upstream license notice is preserved.

## Local construction inputs

The paths below are intentionally ignored by Git. They are needed only for the relevant construction and preprocessing steps. Missing private parameters have no invented numerical defaults.

- `private/station.json` contains `column_map` (channel keys to source headers), `safety_limits` (per-channel ranges and alarm levels) and `margins` (numeric parameters). The latter keys are `tank_delta`, `slope_floor`, `source_sink_min`, `cooling_min`, `cooling_floor`, `inlet_min`, `pressure_ratio`, `cooling_delta`, `pressure_gap`, `pressure_slope`, `temperature_slope` and `intake_slope_gap`.
- `private/hrs_metric_set.json` is an array whose first object maps channel keys to metadata for the QA generator. See `build_sensor_metadata_and_ranges` and `get_alarm_status`.
- Construction uses local Qwen2.5-7B-Instruct weights under `LLM/`. The refinement client expects local chat endpoints. Keep the source records and endpoints within an authorized environment.

## Differences from the development tree

Paths are repository-relative. Month strings 200001–200004 are aliases. The shared rule catalog retains rules and contradiction patterns with symbolic criteria. It omits auxiliary registry metadata and serves as a reference for inspection. Statistical descriptors, channel roles, model hyperparameters and task logic remain visible.

In the review copy of `llm_qa.py`, a redundant module-level `global` statement that prevented compilation was removed. Calls supplying a fourth argument to the three-argument `get_phys_val` helper now apply the intended zero fallback to the returned value. The generator requires private metadata instead of silently proceeding with empty metadata. These packaging changes have not been evaluated against the private corpus.

This release enables source inspection. A clean installation, training run, corpus regeneration and end-to-end replication have not been verified with this package.
