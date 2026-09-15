# Five-Layer Pipeline — Sample Data

One representative sample of each layer's inputs/outputs, to illustrate the
data formats produced and consumed by the pipeline. These are small,
hand-picked examples, not full experiment logs — the complete runtime data
(hundreds of runs, images, and logs) is large, easily regenerated, and is
kept in a local backup outside this repository.

- `Layer2STD_prompts/` — the actual decision-prompt templates used by the
  Semantic Task Diagnosis layer (Layer 2, STD).
- `Layer2STD_task_specs/` — example task specification spreadsheets.
- `Layer2STD_diagnosis_results/` — two sample diagnosis outputs (PASS/FAIL
  decisions with per-dimension scores).
- `Layer3SVA_localization_result/` — one sample VLM grid-localization
  result (Layer 3, SVA).
- `Layer5OAO_suggestion_report/` — one sample LLM-generated
  parameter-tuning suggestion report (Layer 5, OAO).
- `optimization_parameters.json` — the current online-adaptation parameter
  set.
