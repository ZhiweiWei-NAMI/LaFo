# 07. External Repositories

This repo intentionally ignores downloaded third-party repos to avoid duplicate upload.

## Required Repos

```bash
git clone https://github.com/AI-Planning/classical-domains.git
git clone https://github.com/AI-Planning/pddl-generators.git
git clone https://github.com/yf-he/UniGraph.git
```

## Why They Are Needed

- `classical-domains`: classical PDDL domains used by part of planning/data generation flow.
- `pddl-generators`: IPC generator binaries/scripts used by `data_gen/build_pddl_generators.py`.
- `UniGraph`: external baseline reference code (kept locally, not uploaded in this repo).

## Build Generators

```bash
python -m data_gen.build_pddl_generators
```

## Note

Unigraph-related logic in this repo (`pretrain/baselines/unigraph_style_nsp.py` and related scripts) is retained and should not be removed even if current `main.tex` scope is still evolving.
