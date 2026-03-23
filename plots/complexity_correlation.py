#!/usr/bin/env python3
"""
Plot correlation between domain complexity and NSP loss.
"""
import json
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
from scipy.optimize import curve_fit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.domain_complexity import DOMAIN_COMPLEXITY, get_complexity, normalize_domain_name

# Load PlanGFM results
results_path = "results/per_domain_eval_disentangle.json"
with open(results_path) as f:
    plangfm_data = json.load(f)

# Load baseline results
baseline_path = "results/fair_baselines/fair_baseline_results.json"
with open(baseline_path) as f:
    baseline_data = json.load(f)

# Collect data
domains = []
complexities = []
plangfm_losses = []

for domain, stats in plangfm_data.items():
    norm = normalize_domain_name(domain)
    c = get_complexity(norm)
    domains.append(norm)
    complexities.append(c)
    plangfm_losses.append(stats['mean_loss'])

complexities = np.array(complexities)
plangfm_losses = np.array(plangfm_losses)

# Compute correlations
r_pearson, p_pearson = pearsonr(complexities, plangfm_losses)
r_spearman, p_spearman = spearmanr(complexities, plangfm_losses)

# Linear fit
slope, intercept = np.polyfit(complexities, plangfm_losses, 1)
fit_line = slope * complexities + intercept

# Create figure
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# === Plot 1: Scatter with regression ===
ax1 = axes[0]
ax1.scatter(complexities, plangfm_losses, s=100, c='#2196F3', edgecolors='white', linewidth=1.5, zorder=5)

# Add domain labels
for i, d in enumerate(domains):
    ax1.annotate(d, (complexities[i], plangfm_losses[i]), 
                textcoords="offset points", xytext=(5, 5), fontsize=9, alpha=0.8)

# Regression line
x_fit = np.linspace(complexities.min() - 0.5, complexities.max() + 0.5, 100)
y_fit = slope * x_fit + intercept
ax1.plot(x_fit, y_fit, 'r--', linewidth=2, label=f'Linear fit: y={slope:.4f}x+{intercept:.4f}')

# Confidence interval (bootstrap)
n_bootstrap = 1000
bootstrap_slopes = []
bootstrap_intercepts = []
np.random.seed(42)
for _ in range(n_bootstrap):
    idx = np.random.choice(len(complexities), len(complexities), replace=True)
    s, i = np.polyfit(complexities[idx], plangfm_losses[idx], 1)
    bootstrap_slopes.append(s)
    bootstrap_intercepts.append(i)

# 95% CI
y_fits = np.array([s * x_fit + i for s, i in zip(bootstrap_slopes, bootstrap_intercepts)])
y_lower = np.percentile(y_fits, 2.5, axis=0)
y_upper = np.percentile(y_fits, 97.5, axis=0)
ax1.fill_between(x_fit, y_lower, y_upper, color='red', alpha=0.1, label='95% CI')

ax1.set_xlabel('Domain Complexity', fontsize=12)
ax1.set_ylabel('PlanGFM NSP Loss', fontsize=12)
ax1.set_title(f'Complexity vs Loss Correlation\nPearson r={r_pearson:.3f} (p={p_pearson:.4f})', fontsize=13)
ax1.legend(loc='upper left')
ax1.grid(True, alpha=0.3)

# Add significance annotation
sig_text = "Significant (p<0.05)" if p_pearson < 0.05 else "Not significant"
ax1.text(0.95, 0.05, sig_text, transform=ax1.transAxes, fontsize=10,
        verticalalignment='bottom', horizontalalignment='right',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# === Plot 2: Method comparison ===
ax2 = axes[1]

methods = {
    'PlanGFM': plangfm_losses,
}

# Collect baseline losses
for method in ['Random', 'GNN Baseline']:
    per_domain = baseline_data.get(method, {}).get('per_domain', {})
    method_losses = []
    method_complexities = []
    for domain in domains:
        norm = normalize_domain_name(domain)
        # Try different name variations
        for name_try in [domain, norm, domain.replace('-', '_')]:
            if name_try in per_domain:
                loss = per_domain[name_try]['loss']
                if loss < 10:  # Filter bad values
                    method_losses.append(loss)
                    method_complexities.append(get_complexity(norm))
                break
    
    if len(method_losses) >= 5:
        methods[method] = (np.array(method_complexities), np.array(method_losses))

# Plot each method
colors = {'PlanGFM': '#2196F3', 'Random': '#9E9E9E', 'GNN Baseline': '#FF9800'}
markers = {'PlanGFM': 'o', 'Random': 's', 'GNN Baseline': '^'}

for method, data in methods.items():
    if isinstance(data, tuple):
        mc, ml = data
    else:
        mc, ml = complexities, data
    
    r, p = pearsonr(mc, ml)
    ax2.scatter(mc, ml, s=80, c=colors.get(method, 'gray'), 
               marker=markers.get(method, 'o'), label=f'{method} (r={r:.2f})', alpha=0.7)

ax2.set_xlabel('Domain Complexity', fontsize=12)
ax2.set_ylabel('NSP Loss', fontsize=12)
ax2.set_title('Complexity-Loss Correlation by Method', fontsize=13)
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()

# Save
output_dir = "plots/complexity"
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "complexity_loss_correlation.png")
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"Saved to: {output_path}")

# Also save PDF for paper
pdf_path = os.path.join(output_dir, "complexity_loss_correlation.pdf")
plt.savefig(pdf_path, bbox_inches='tight')
print(f"Saved to: {pdf_path}")

plt.show()

# Print statistics
print("\n" + "="*60)
print("Correlation Statistics")
print("="*60)
print(f"Pearson r  = {r_pearson:+.4f} (p = {p_pearson:.4f})")
print(f"Spearman ρ = {r_spearman:+.4f} (p = {p_spearman:.4f})")
print(f"Linear fit: Loss = {slope:.4f} × Complexity + {intercept:.4f}")
print(f"R² = {r_pearson**2:.4f}")
