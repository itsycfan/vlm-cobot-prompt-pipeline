# VLM-Cobot Prompt Pipeline

A five-layer, VLM-and-LLM-driven perception-diagnosis-guidance pipeline for
collaborative-robot (cobot) assembly assistance. Multi-view cameras capture
an operator's work; a vision-language model (VLM) compares the current
operation against a reference operation, localizes the relevant workspace
region, and drives a UR10 cobot through a safe, ergonomics-aware guidance
motion — with an online optimization loop that adapts prompts and
parameters from operator feedback over time.

This repository is the code companion to ongoing PhD research on
prompt-engineered VLM guidance for human-robot collaborative manufacturing,
including the experiments behind the ICIE 2026 conference paper
"Prompt Engineering and Temperature" (see `examples/icie2026_prompt_temperature/`).

## Architecture

The system is organized into five layers, each with an "online" (real-time)
implementation under `src/online/` and, where relevant, offline
calibration/setup tooling under `src/offline/`:

| Layer | Name | Role |
|---|---|---|
| **Layer 1 — MMP** | Multimodal Perception | Multi-view video capture and frame extraction from cameras or recorded video. |
| **Layer 2 — STD** | Semantic Task Diagnosis | Uses a VLM to compare current vs. reference operation frames, scores differences (safety / spatial / operation), and issues a PASS/FAIL decision. |
| **Layer 3 — SVA** | Spatial Vision Analysis | Grid-based VLM localization and stereo geometry to resolve 2D VLM output into 3D camera/robot coordinates. |
| **Layer 4 — CGC** | Collaborative Guidance Control | Joint-space (MoveJ) path planning and UR10 control, constrained by ergonomic and ISO/TS 15066 safety limits. |
| **Layer 5 — OAO** | Online Adaptation Optimization | Monitors operator feedback and periodically triggers LLM-based prompt/parameter tuning. |

Shared infrastructure (config loading, logging, LLM/VLM client, GUI) lives
under `src/online/infra_*.py` and `src/online/main_system/`.

`src/online/main_system/` is the integrated, production version of the
pipeline; the top-level scripts under `src/online/` are the corresponding
per-layer modules developed and tested independently before integration.

## Repository layout

```
.
├── src/
│   ├── online/           # real-time pipeline (per-layer modules + main_system/ + sub_system/)
│   └── offline/          # calibration, keypoint recording, log management tooling
├── configs/               # example configuration templates (no secrets)
├── examples/
│   ├── icie2026_prompt_temperature/   # prompt-engineering / temperature experiment code + sample data
│   └── five_layer_pipeline_sample/    # sample inputs/outputs for each pipeline layer
├── docs/                  # supporting documents (prompt appendix)
├── requirements.txt
├── LICENSE
└── README.md
```

## Getting started

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

The Layer 4 (CGC) robot-control code additionally depends on
[`ur_rtde`](https://gitlab.com/sdurobotics/ur_rtde), the Universal Robots
RTDE C++/Python interface:

```bash
pip install ur_rtde
```

(`ur_rtde` is a third-party library, not vendored in this repository.)

### 2. Configure

Copy the example configs and fill in your own values — **do not commit the
copies**, they are already excluded via `.gitignore`:

```bash
cp configs/system.example.json configs/system.json
cp configs/hardware.example.json configs/hardware.json
cp configs/parameters.example.json configs/parameters.json
```

Set your VLM/LLM API keys as environment variables, or fill them directly
into your local (git-ignored) `configs/system.json`:

```bash
export OPENAI_API_KEY="..."
export ANTHROPIC_API_KEY="..."
```

`configs/hardware.json` also needs your robot's real IP address and any
camera calibration paths specific to your setup.

### 3. Run

Each layer can be run and tested independently (see the module docstrings
under `src/online/`), or as the integrated system via
`src/online/main_system/infra_main.py`.

## Examples

- `examples/icie2026_prompt_temperature/` — the prompt-design and
  temperature-sweep experiment scripts used for the ICIE 2026 paper, with a
  small sample of reference frames and one experiment result set. The full
  experiment logs, paper drafts, and submission materials are archived
  separately outside this repository.
- `examples/five_layer_pipeline_sample/` — one representative sample output
  from each pipeline layer (diagnosis results, VLM localization results,
  prompt templates, task specs, optimization parameters), to illustrate the
  data formats each layer produces and consumes. Full run logs are not
  included here as they are large, regenerable runtime artifacts.

## Safety note

Layer 4 (CGC) drives a physical UR10 robot. Joint limits, velocity/
acceleration limits, and wrist-guidance constraints in
`configs/hardware.example.json` are illustrative — review and adapt them to
your own robot, workspace, and safety case (see ISO/TS 15066) before running
against real hardware.

## License

Released under the [MIT License](LICENSE).
