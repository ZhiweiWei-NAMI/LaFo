# Repro Docs Index

This folder documents the command lines needed to reproduce the LaFo simulations.
The paper manuscript is maintained locally and intentionally excluded from Git, so these notes serve as the tracked reproduction entry for the code repository.

## Modules

1. [Ontology LoRA-BGE](./01_lora_bge.md)
2. [IPC Trace Data Collection](./02_ipc_trace_data.md)
3. [Pretraining](./03_pretrain.md)
4. [NSP Evaluation](./04_nsp_eval.md)
5. [Planning Evaluation](./05_planning_eval.md)
6. [Plotting & Exports](./06_plotting.md)
7. [External Repositories](./07_external_repos.md)

## Unified Single-Run Entry

```bash
python scripts/run_experiment.py --list
```

Each invocation runs exactly one experiment id.

## Safe Cleanup (Optional)

```bash
python scripts/cleanup_repo.py          # dry-run
python scripts/cleanup_repo.py --apply  # execute deletion
```

## Key Result/Export Locations

- NSP results: `results/eval/*.json`
- Planning results: `results/planning/*.json`
- Main paper figures: `manuscript/pdf/figures/`
- Revision figures: `manuscript/pdf/figures/revision/`
