# LaFo Code Repository

This repository contains the code, lightweight configs, ontology sources, and reproduction docs for the LaFo pipeline:

- ontology-aware LoRA-BGE tuning
- IPC/PDDL trace generation
- RRSG/NSP pretraining
- zero-shot planning evaluation
- plotting and export utilities

Heavy artifacts and writing workspace content are intentionally kept out of Git. In particular, manuscript sources, local outlines, generated figures, checkpoints, caches, logs, and experiment outputs are treated as local-only assets.

## Tracked Scope

The repository is organized as a code-first layout:

- `configs/`
  Static configs such as unified vocabulary and domain-complexity settings.
- `data/ontology/`
  Curated ontology TTL sources that are required by the semantic pipeline.
- `data_gen/`
  PDDL-domain adapters, generator calibration logic, trace-data generation, and legacy compatibility utilities.
- `semantic_encoder_finetune/`
  LoRA-BGE training and visualization code for schema/ontology alignment.
- `pretrain/`
  RRSG graph building, NSP datasets, semantic modules, model code, and planner-side heuristic logic.
- `scripts/`
  Experiment runners, evaluators, plotting scripts, cache builders, and cleanup helpers.
- `docs/repro/`
  Step-by-step reproduction notes for each pipeline stage.

## Local-Only Scope

The following content is intentionally invisible to Git and should remain local:

- `manuscript/`, `outlines/`, `plot/`, `png/`
- downloaded third-party repos: `classical-domains/`, `pddl-generators/`, `UniGraph/`
- generated traces, planning tasks, results, logs, checkpoints, model weights, and caches
- ad-hoc scan outputs such as `data_gen/step*.txt` and `data_gen/*_log.txt`

If you add a new script that writes artifacts, prefer placing outputs under an already ignored path instead of mixing generated files into source directories.

## Environment

Install Python dependencies:

```bash
python -m pip install -r requirements.txt
```

The current codebase was developed against:

- `torch==2.3.0`
- `peft==0.6.2`
- CUDA-enabled evaluation/training environment

Some experiments also require external planner/generator repos and locally prepared checkpoints/results that are not committed here.

## External Repositories

Clone the required third-party repos next to this repository:

```bash
git clone https://github.com/AI-Planning/classical-domains.git
git clone https://github.com/AI-Planning/pddl-generators.git
git clone https://github.com/yf-he/UniGraph.git
```

See [docs/repro/07_external_repos.md](docs/repro/07_external_repos.md) for why each repo is needed.

## Reproduction Entry Points

List available single-run experiments:

```bash
python scripts/run_experiment.py --list
```

Typical entry points:

```bash
# 1) Build IPC generator binaries/configs when needed
python -m data_gen.build_pddl_generators

# 2) Generate trace data
python -m data_gen.generate_trace_dataset

# 3) Build semantic / graph caches
python pretrain/cache/build_all_caches.py

# 4) Pretrain LaFo
python pretrain/train_curriculum.py

# 5) Run unified NSP evaluation
python scripts/unified_eval.py

# 6) Run planning evaluation
python scripts/eval_planning.py
```

Additional stage-by-stage instructions live in [docs/repro/README.md](docs/repro/README.md).

## Top-Level Architecture

The current architecture is intentionally split by responsibility:

1. `semantic_encoder_finetune/`
   Text/ontology alignment before graph-model pretraining.
2. `data_gen/`
   Problem generation, calibration, and trace collection.
3. `pretrain/graph_build/` + `pretrain/datasets/`
   RRSG construction and NSP sample preparation.
4. `pretrain/model/` + `pretrain/semantics/`
   Core model, semantic encoders, and schema embedding logic.
5. `pretrain/planning/`
   Planner-facing heuristic extraction and search integration.
6. `scripts/`
   Experiment orchestration, evaluation, plotting, and maintenance commands.

This separation is the main repository-management rule: source code goes into one of the modules above; generated artifacts stay in ignored locations.

## Cleanup and Repo Hygiene

Preview removable local artifacts:

```bash
python scripts/cleanup_repo.py
```

Apply cleanup:

```bash
python scripts/cleanup_repo.py --apply
```

The cleanup script is designed to protect source code and only target generated artifacts such as intermediate checkpoints.

## Notes

- This is a lightweight code repository, not a full artifact dump.
- Manuscript editing happens locally and is intentionally excluded from version control.
- If a result is needed for public release, export it into a documented artifact package instead of committing raw experiment directories here.
