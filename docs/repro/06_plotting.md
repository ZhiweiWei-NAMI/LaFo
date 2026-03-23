# 06. Plotting & Export

## Main Paper Figures

```bash
python scripts/regen_figures.py
python scripts/plot_pr_scatter.py
python scripts/visualize_poincare_disk.py
python scripts/plot_planning_analysis.py \
  --eval-results results/planning/eval_results_canonical.json \
  --output manuscript/pdf/figures/planning \
  --format pdf \
  --dpi 300
```

## Revision Figures

```bash
python scripts/plot_revision_figures.py \
  --output-dir manuscript/pdf/figures/revision \
  --summary-output results/eval/revision_summary.json
```

## Typical Exports

- `manuscript/pdf/figures/domain/*.pdf`
- `manuscript/pdf/figures/comparison/*.pdf`
- `manuscript/pdf/figures/planning/*.pdf`
- `manuscript/pdf/figures/revision/*.pdf`
- `results/eval/revision_summary.json`
