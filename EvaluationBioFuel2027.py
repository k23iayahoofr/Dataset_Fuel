import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import f_oneway, kruskal, ttest_ind, mannwhitneyu
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. DATA LOADING AND PREPROCESSING
# ============================================================================

df = pd.read_csv('dataset_BioFuelFinal2027.csv')

# Map method IDs to display names
method_map = {
    1: 'Traditional Biomass',
    2: 'Smart Forestry',
    3: 'AI Smart Forest',
    4: 'Proposed LEF'
}
df['Method_Display'] = df['Method_ID'].map(method_map)

# Order for consistent plotting
method_order = ['Traditional Biomass', 'Smart Forestry', 'AI Smart Forest', 'Proposed LEF']
colors = ['#1f77b4', '#ff7f0e', '#f5c518', '#7b2d8e']  # blue, orange, yellow, purple

# Aggregate statistics per method (mean across all SIM runs and years)
agg = df.groupby('Method_Display').agg({
    'Carbon_Footprint_kgCO2_MWh': 'mean',
    'Biodiversity_Index': 'mean',
    'Conversion_Efficiency_Pct': 'mean',
    'Water_Consumption_m3': 'mean',
    'Energy_MWh_ha': 'mean',
    'CO2_Captured_ton_ha': 'mean',
    'Biomass_ton_ha': 'mean',
    'Sustainability_Index': 'mean',
    'AI_Objective': 'mean'
}).reindex(method_order)

print("="*80)
print("AGGREGATED PERFORMANCE METRICS (Mean across all simulations & years)")
print("="*80)
print(agg.round(3).to_string())

# ============================================================================
# 2. FIGURE 8: CARBON FOOTPRINT COMPARISON (Bar Chart)
# ============================================================================

fig, ax = plt.subplots(figsize=(8, 6))
values = agg['Carbon_Footprint_kgCO2_MWh'].values
bars = ax.bar(method_order, values, color='#0072BD', edgecolor='black', linewidth=0.8)
ax.set_ylabel('Carbon Footprint (kg CO$_2$ eq/MWh)', fontsize=12)
ax.set_ylim(0, 250)
ax.grid(True, alpha=0.3, axis='y')
ax.tick_params(axis='x', labelsize=11)

# Annotate values
for bar, v in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2, v + 3, f'{v:.1f}',
            ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('Fig08.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✓ Fig08.png saved (Carbon Footprint)")

# ============================================================================
# 3. FIGURE 9: BIODIVERSITY CONSERVATION INDEX (Bar Chart)
# ============================================================================

fig, ax = plt.subplots(figsize=(8, 6))
values = agg['Biodiversity_Index'].values
bars = ax.bar(method_order, values, color='#0072BD', edgecolor='black', linewidth=0.8)
ax.set_ylabel('Biodiversity Index (0-1)', fontsize=12)
ax.set_ylim(0, 1.0)
ax.grid(True, alpha=0.3, axis='y')
ax.tick_params(axis='x', labelsize=11)

for bar, v in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.02, f'{v:.2f}',
            ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('Fig09.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Fig09.png saved (Biodiversity Index)")

# ============================================================================
# 4. FIGURE 10: ENERGY CONVERSION EFFICIENCY (Bar Chart)
# ============================================================================

fig, ax = plt.subplots(figsize=(8, 6))
values = agg['Conversion_Efficiency_Pct'].values
bars = ax.bar(method_order, values, color='#0072BD', edgecolor='black', linewidth=0.8)
ax.set_ylabel('Efficiency (%)', fontsize=12)
ax.set_ylim(0, 100)
ax.grid(True, alpha=0.3, axis='y')
ax.tick_params(axis='x', labelsize=11)

for bar, v in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2, v + 1.5, f'{v:.1f}',
            ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('Fig10.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Fig10.png saved (Conversion Efficiency)")

# ============================================================================
# 5. FIGURE 11: WATER CONSUMPTION (Bar Chart)
# ============================================================================

fig, ax = plt.subplots(figsize=(8, 6))
values = agg['Water_Consumption_m3'].values
bars = ax.bar(method_order, values, color='#0072BD', edgecolor='black', linewidth=0.8)
ax.set_ylabel('Water Consumption (m$^3$/ha/year)', fontsize=12)
ax.set_ylim(0, 1250)
ax.grid(True, alpha=0.3, axis='y')
ax.tick_params(axis='x', labelsize=11)

for bar, v in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2, v + 15, f'{v:.0f}',
            ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('Fig11.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Fig11.png saved (Water Consumption)")

# ============================================================================
# 6. FIGURE 13: AVERAGE ENERGY PRODUCTION (Bar Chart)
# ============================================================================

fig, ax = plt.subplots(figsize=(8, 6))
values = agg['Energy_MWh_ha'].values
bars = ax.bar(method_order, values, color='#0072BD', edgecolor='black', linewidth=0.8)
ax.set_ylabel('Average Energy Production (MWh/ha)', fontsize=12)
ax.set_ylim(0, 400)
ax.grid(True, alpha=0.3, axis='y')
ax.tick_params(axis='x', labelsize=11)

for bar, v in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2, v + 5, f'{v:.1f}',
            ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('Fig13.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Fig13.png saved (Energy Production)")

# ============================================================================
# 7. FIGURE 12: CARBON SEQUESTRATION OVER TIME (Line Chart)
# ============================================================================

fig, ax = plt.subplots(figsize=(10, 6))

for i, method in enumerate(method_order):
    subset = df[df['Method_Display'] == method]
    # Mean across simulations for each year
    yearly = subset.groupby('Year')['CO2_Captured_ton_ha'].mean()
    ax.plot(yearly.index, yearly.values, marker='s', markersize=5,
            linewidth=2, label=method, color=colors[i])

ax.set_xlabel('Years', fontsize=12)
ax.set_ylabel('Captured CO$_2$ (ton/ha)', fontsize=12)
ax.set_xlim(0, 21)
ax.set_ylim(0, 180)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=10, loc='upper left')
ax.tick_params(labelsize=11)

plt.tight_layout()
plt.savefig('Fig12.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Fig12.png saved (Carbon Sequestration)")

# ============================================================================
# 8. FIGURE 14: CARBON SEQUESTRATION OVER TIME — 20-YEAR EVALUATION
# ============================================================================

fig, ax = plt.subplots(figsize=(10, 6))

for i, method in enumerate(method_order):
    subset = df[df['Method_Display'] == method]
    yearly = subset.groupby('Year')['CO2_Captured_ton_ha'].mean()
    ax.plot(yearly.index, yearly.values, marker='s', markersize=6,
            linewidth=2.2, label=method, color=colors[i])

ax.set_xlabel('Years', fontsize=12)
ax.set_ylabel('Captured CO$_2$ (ton/ha)', fontsize=12)
ax.set_xlim(0, 21)
ax.set_ylim(0, 180)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=10, loc='upper left')
ax.tick_params(labelsize=11)

plt.tight_layout()
plt.savefig('Fig14.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Fig14.png saved (Carbon Sequestration — 20-Year)")

# ============================================================================
# 9. FIGURE 15: BIOMASS PRODUCTION OVER TIME (Line Chart)
# ============================================================================

fig, ax = plt.subplots(figsize=(10, 6))

for i, method in enumerate(method_order):
    subset = df[df['Method_Display'] == method]
    yearly = subset.groupby('Year')['Biomass_ton_ha'].mean()
    ax.plot(yearly.index, yearly.values, marker='o', markersize=5,
            linewidth=2, label=method, color=colors[i])

ax.set_xlabel('Years', fontsize=12)
ax.set_ylabel('Biomass (ton/ha)', fontsize=12)
ax.set_xlim(0, 21)
ax.set_ylim(0, 100)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=10, loc='upper left')
ax.tick_params(labelsize=11)

plt.tight_layout()
plt.savefig('Fig15.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Fig15.png saved (Biomass Production)")

# ============================================================================
# 10. ADDITIONAL: ENERGY PRODUCTION OVER TIME (Line Chart, matches image 5)
# ============================================================================

fig, ax = plt.subplots(figsize=(10, 6))

for i, method in enumerate(method_order):
    subset = df[df['Method_Display'] == method]
    yearly = subset.groupby('Year')['Energy_MWh_ha'].mean()
    ax.plot(yearly.index, yearly.values, marker='d', markersize=5,
            linewidth=2, label=method, color=colors[i])

ax.set_xlabel('Years', fontsize=12)
ax.set_ylabel('Energy Production (MWh/ha)', fontsize=12)
ax.set_xlim(0, 21)
ax.set_ylim(0, 500)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=10, loc='upper left')
ax.tick_params(labelsize=11)

plt.tight_layout()
plt.savefig('Fig_Energy_TimeSeries.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Fig_Energy_TimeSeries.png saved")

# ============================================================================
# 11. STATISTICAL STUDY AND COMPARISON
# ============================================================================

print("\n" + "="*80)
print("STATISTICAL ANALYSIS")
print("="*80)

metrics = {
    'Carbon_Footprint_kgCO2_MWh': 'Carbon Footprint (kg CO2/MWh)',
    'Biodiversity_Index': 'Biodiversity Index',
    'Conversion_Efficiency_Pct': 'Conversion Efficiency (%)',
    'Water_Consumption_m3': 'Water Consumption (m3/ha/yr)',
    'Energy_MWh_ha': 'Energy Production (MWh/ha)',
    'CO2_Captured_ton_ha': 'CO2 Captured (ton/ha)',
    'Biomass_ton_ha': 'Biomass (ton/ha)',
    'Sustainability_Index': 'Sustainability Index',
    'AI_Objective': 'AI Objective'
}

# --- 11.1 One-Way ANOVA and Kruskal-Wallis tests ---
print("\n--- 11.1 Global Hypothesis Tests (ANOVA & Kruskal-Wallis) ---")
print(f"{'Metric':<35} {'F-stat':>10} {'p-value':>12} {'KW-stat':>10} {'KW p-value':>12}")
print("-"*82)

stat_results = {}
for col, label in metrics.items():
    groups = [df[df['Method_ID'] == mid][col].values for mid in [1, 2, 3, 4]]
    f_stat, p_anova = f_oneway(*groups)
    kw_stat, p_kw = kruskal(*groups)
    stat_results[col] = {'F': f_stat, 'p_anova': p_anova, 'KW': kw_stat, 'p_kw': p_kw}
    sig = '***' if p_kw < 0.001 else ('**' if p_kw < 0.01 else ('*' if p_kw < 0.05 else 'ns'))
    print(f"{label:<35} {f_stat:>10.3f} {p_anova:>12.3e} {kw_stat:>10.3f} {p_kw:>12.3e}  {sig}")

# --- 11.2 Pairwise comparison: Proposed vs. each baseline ---
print("\n--- 11.2 Pairwise Comparison: Proposed LEF vs. Baselines (Mann-Whitney U) ---")
print(f"{'Metric':<35} {'vs Baseline':<22} {'U-stat':>12} {'p-value':>12} {'Effect (r)':>12}")
print("-"*95)

pairwise_results = []
for col, label in metrics.items():
    proposed = df[df['Method_ID'] == 4][col].values
    for mid, base_name in [(1, 'Traditional'), (2, 'Smart Forestry'), (3, 'AI Smart Forest')]:
        baseline = df[df['Method_ID'] == mid][col].values
        u_stat, p_val = mannwhitneyu(proposed, baseline, alternative='two-sided')
        # Effect size r = Z / sqrt(N)
        n1, n2 = len(proposed), len(baseline)
        z = stats.norm.ppf(p_val / 2) if p_val > 0 else 0
        r = abs(z) / np.sqrt(n1 + n2)
        pairwise_results.append({
            'Metric': label, 'Baseline': base_name,
            'U': u_stat, 'p': p_val, 'r': r
        })
        sig = '***' if p_val < 0.001 else ('**' if p_val < 0.01 else ('*' if p_val < 0.05 else 'ns'))
        print(f"{label:<35} {base_name:<22} {u_stat:>12.1f} {p_val:>12.3e} {r:>12.3f}  {sig}")

# --- 11.3 Percentage improvement of Proposed vs. each baseline ---
print("\n--- 11.3 Percentage Improvement of Proposed LEF vs. Baselines (Mean) ---")
print(f"{'Metric':<35} {'vs Traditional':>16} {'vs Smart Forestry':>18} {'vs AI Smart Forest':>20}")
print("-"*95)

for col, label in metrics.items():
    means = df.groupby('Method_ID')[col].mean()
    base_trad = means[1]
    base_sf = means[2]
    base_ai = means[3]
    prop = means[4]

    # For metrics where lower is better (carbon footprint, water consumption)
    lower_better = col in ['Carbon_Footprint_kgCO2_MWh', 'Water_Consumption_m3']
    if lower_better:
        imp_trad = (base_trad - prop) / base_trad * 100
        imp_sf = (base_sf - prop) / base_sf * 100
        imp_ai = (base_ai - prop) / base_ai * 100
    else:
        imp_trad = (prop - base_trad) / base_trad * 100
        imp_sf = (prop - base_sf) / base_sf * 100
        imp_ai = (prop - base_ai) / base_ai * 100

    print(f"{label:<35} {imp_trad:>15.1f}% {imp_sf:>17.1f}% {imp_ai:>19.1f}%")

# --- 11.4 Normality tests (Shapiro-Wilk) on Proposed method ---
print("\n--- 11.4 Normality Test (Shapiro-Wilk) — Proposed LEF ---")
print(f"{'Metric':<35} {'W-stat':>10} {'p-value':>12} {'Normal?':>10}")
print("-"*72)
for col, label in metrics.items():
    data = df[df['Method_ID'] == 4][col].values
    w, p = stats.shapiro(data)
    normal = 'Yes' if p > 0.05 else 'No'
    print(f"{label:<35} {w:>10.3f} {p:>12.3e} {normal:>10}")

# --- 11.5 Confidence intervals (95%) for each method ---
print("\n--- 11.5 95% Confidence Intervals (Mean ± 1.96·SE) ---")
print(f"{'Metric':<35} {'Method':<22} {'Mean':>10} {'95% CI':>22}")
print("-"*95)
for col, label in metrics.items():
    for mid, name in [(1, 'Traditional'), (2, 'Smart Forestry'), (3, 'AI Smart Forest'), (4, 'Proposed LEF')]:
        data = df[df['Method_ID'] == mid][col].values
        mean = np.mean(data)
        se = stats.sem(data)
        ci_low, ci_high = mean - 1.96*se, mean + 1.96*se
        print(f"{label:<35} {name:<22} {mean:>10.2f} [{ci_low:>9.2f}, {ci_high:>9.2f}]")
    print()

# ============================================================================
# 12. SAVE STATISTICAL SUMMARY TO CSV
# ============================================================================

# Summary table
summary = pd.DataFrame(stat_results).T
summary.columns = ['F-stat', 'p-value (ANOVA)', 'KW-stat', 'p-value (KW)']
summary.to_csv('statistical_summary.csv')
print("\n✓ statistical_summary.csv saved")

# Pairwise results
pd.DataFrame(pairwise_results).to_csv('pairwise_comparison.csv', index=False)
print("✓ pairwise_comparison.csv saved")

# Aggregated metrics
agg.to_csv('aggregated_metrics.csv')
print("✓ aggregated_metrics.csv saved")

print("\n" + "="*80)
print("ALL FIGURES AND STATISTICAL OUTPUTS GENERATED SUCCESSFULLY")
print("="*80)