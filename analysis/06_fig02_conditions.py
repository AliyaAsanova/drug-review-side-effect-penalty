"""Redraw figure 2 with repaired condition names."""
import sys
import matplotlib.pyplot as plt
import pandas as pd
sys.path.insert(0, 'third_draft/analysis')
from common import NEG, OUT_FIG, POS, load_clean
plt.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 200, 'savefig.bbox': 'tight',
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.25, 'font.size': 10})
_, _, train, test = load_clean()
df = pd.concat([train, test], ignore_index=True)
top = df.condition.value_counts().head(15)
m = df.groupby('condition').rating.mean()[top.index]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
ax[0].barh(top.index[::-1], top.values[::-1], color=POS)
ax[0].set_title('Top-15 conditions by number of reviews'); ax[0].set_xlabel('Reviews')
ax[1].barh(m.index[::-1], m.values[::-1], color=[NEG if v < 6.5 else POS for v in m.values[::-1]])
ax[1].axvline(df.rating.mean(), color='k', ls='--', lw=1, label=f'overall mean {df.rating.mean():.2f}')
ax[1].set_xlim(1, 10); ax[1].set_xlabel('Mean rating'); ax[1].set_title('Mean rating for the same conditions')
ax[1].legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), frameon=False)
plt.tight_layout(); plt.savefig(f'{OUT_FIG}/02_top_conditions.png')
print(df.condition.nunique(), df.drugName.nunique())
