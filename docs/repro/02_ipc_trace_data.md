# 02. IPC Trace Data Collection

## Purpose

Generate multi-domain IPC trace corpus for goal-conditioned NSP pretraining.

## Commands

```bash
# Optional: scan/analyze domains and generate config
python -m data_gen.step1_scan_domains
python -m data_gen.step2_complexity_analysis
python -m data_gen.step3_generate_config

# Build external PDDL generators
python -m data_gen.build_pddl_generators

# Optional calibration
python -m data_gen.calibrate_generators --out data_gen/calibration_registry.json

# Generate full pretrain traces
python -m data_gen.generate_trace_dataset \
  --all \
  --count 5000 \
  --out data/trace_pretrain \
  --min-steps 5 \
  --max-steps 50 \
  --workers 8 \
  --seed 2024
```

## Outputs

- `data/trace_pretrain/all_samples.jsonl`
- `data/trace_pretrain/<domain>/samples.jsonl`
- `data/trace_pretrain/metadata.json`

## IPC Data Collection Code

- Entry: `data_gen/generate_trace_dataset.py`
- Problem generator adapter: `data_gen/problem_gen/generators.py`
- Trace simulation core: `data_gen/problem_gen/trace_generator.py`
- Unified walker: `data_gen/walker.py`
