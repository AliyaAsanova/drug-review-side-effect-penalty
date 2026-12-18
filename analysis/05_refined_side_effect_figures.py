"""Third draft, part 3: redraw the side-effect figures with the refined
(negation-aware, target-symptom-aware) lexicon."""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, 'third_draft/analysis')
from common import NEG, NEU, OUT_FIG, OUT_RES, POS, SE_KEYS, add_side_effects, load_clean  # noqa

plt.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 200, 'savefig.bbox': 'tight',
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.25, 'font.size': 10})

_, _, train, test = load_clean()
df = pd.concat([train, test], ignore_index=True)
df = df[df.condition.notna() & df.date.notna()].reset_index(drop=True)
df, _ = add_side_effects(df)
se = ['se_' + k for k in SE_KEYS]
raw = ['se_raw_' + k for k in SE_KEYS]

# 09: raw vs refined prevalence
freq = pd.DataFrame({'raw': df[raw].mean().values * 100, 'refined': df[se].mean().values * 100},
                    index=SE_KEYS).sort_values('refined')
freq.to_csv(f'{OUT_RES}/prevalence_raw_vs_refined.csv')
fig, ax = plt.subplots(figsize=(7.5, 6))
yy = np.arange(len(freq))
ax.barh(yy, freq.raw, color=NEU, alpha=0.45, label='keyword match (second draft)')
ax.barh(yy, freq.refined, color=POS, height=0.5, label='negation- and symptom-aware (this study)')
ax.set_yticks(yy)
ax.set_yticklabels(freq.index)
ax.set_xlabel('% of reviews mentioning')
ax.set_title('Side-effect mentions before and after refinement')
ax.legend(loc='lower right', fontsize=8)
plt.savefig(f'{OUT_FIG}/09_side_effects_overall.png')
plt.close()

# 10: lift with CIs (refined)
lift = pd.read_csv(f'{OUT_RES}/lift_with_ci.csv')
lr = lift[lift.version == 'refined'].sort_values('lift').reset_index(drop=True)
fig, ax = plt.subplots(figsize=(7.5, 6))
yy = np.arange(len(lr))
ax.axvline(1, color='k', lw=0.8)
ax.hlines(yy, lr.lift_lo, lr.lift_hi, color=NEG, lw=2)
ax.scatter(lr.lift, yy, color=NEG, s=34, zorder=3)
ax.set_yticks(yy)
ax.set_yticklabels([f'{s}  ({n:.1f}% vs {p:.1f}%)' for s, n, p in zip(lr.side_effect, lr.pct_neg, lr.pct_pos)])
ax.set_xscale('log')
ax.set_xticks([0.5, 1, 2, 3])
ax.set_xticklabels(['0.5', '1', '2', '3'])
ax.set_xlabel('Lift = P(mention | negative) / P(mention | positive), 95% CI, log scale')
ax.set_title('Side effects associated with dissatisfaction\n(% of negative vs positive reviews in brackets)')
plt.savefig(f'{OUT_FIG}/10_side_effects_neg_vs_pos.png')
plt.close()

# 11: by condition, negative reviews, refined
top8 = df.condition.value_counts().head(8).index
neg = df[(df.rating <= 4) & df.condition.isin(top8)]
heat = (neg.groupby('condition')[se].mean() * 100).rename(columns=lambda s: s[3:])
heat = heat.loc[top8, heat.mean().sort_values(ascending=False).index[:14]]
heat.round(1).to_csv(f'{OUT_RES}/side_effects_by_condition_refined.csv')
fig, ax = plt.subplots(figsize=(12, 4.6))
sns.heatmap(heat, annot=True, fmt='.0f', cmap='Blues', linewidths=0.5, ax=ax,
            cbar_kws={'label': '% of negative reviews'})
ax.set_title('Adverse side effects mentioned in NEGATIVE reviews, by condition (%)\n'
             '(target symptoms of the treated condition and negated mentions excluded)')
ax.set_xlabel('')
ax.set_ylabel('')
plt.xticks(rotation=35, ha='right')
plt.savefig(f'{OUT_FIG}/11_side_effects_by_condition.png')
plt.close()
print(heat.round(1).to_string())
print(freq.round(2).to_string())
