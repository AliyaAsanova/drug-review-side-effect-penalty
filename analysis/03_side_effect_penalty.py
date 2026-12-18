"""Third draft, part 1: refined side-effect detection and the
"rating penalty" of side effects estimated with drug fixed effects.

Outputs go to third_draft/results and third_draft/figures.
"""
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, 'third_draft/analysis')
from common import (NEG, NEU, OUT_FIG, OUT_RES, POS, RNG, SE_KEYS,  # noqa: E402
                    add_side_effects, load_clean)

warnings.filterwarnings('ignore')
plt.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 200, 'savefig.bbox': 'tight',
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.25, 'font.size': 10})

LABEL = {k: k.replace('/', ' / ') for k in SE_KEYS}


def save(name):
    plt.savefig(f'{OUT_FIG}/{name}.png')
    plt.close()


# ---------------------------------------------------------------- data
_, _, train, test = load_clean()
df = pd.concat([train, test], ignore_index=True)
df = df[df.condition.notna() & df.date.notna()].reset_index(drop=True)
df['year'] = df.date.dt.year
print('reviews used:', len(df))

df, se_stats = add_side_effects(df)
se_stats.to_csv(f'{OUT_RES}/lexicon_refinement.csv', index=False)
print(se_stats.to_string())
se_cols = ['se_' + k for k in SE_KEYS]
raw_cols = ['se_raw_' + k for k in SE_KEYS]
print('any raw mention: %.3f, any adverse mention: %.3f'
      % (df[raw_cols].any(axis=1).mean(), df[se_cols].any(axis=1).mean()))

# examples of negated mentions for a manual sanity check
rng = np.random.default_rng(RNG)
ex = []
for k in ['nausea', 'weight gain', 'headache', 'acne']:
    idx = np.flatnonzero(df['se_neg_' + k].values)
    for i in rng.choice(idx, size=min(3, len(idx)), replace=False):
        ex.append({'se': k, 'review': df.review[i][:300]})
pd.DataFrame(ex).to_csv(f'{OUT_RES}/negation_examples.csv', index=False)

# annotation sample for a manual validation of the lexicon (optional)
samp = df.sample(300, random_state=RNG)
ann = samp[['uniqueID', 'drugName', 'condition', 'rating', 'review']].copy()
ann['lexicon_side_effects'] = samp[se_cols].apply(
    lambda r: '; '.join(c[3:] for c, v in r.items() if v), axis=1)
ann['manual_side_effects'] = ''
ann.to_csv(f'{OUT_RES}/lexicon_validation_sample.csv', index=False)

# ---------------------------------------------------------------- lift with CIs
b = df[(df.rating <= 4) | (df.rating >= 7)]
neg, pos = b[b.rating <= 4], b[b.rating >= 7]
rows = []
for k in SE_KEYS:
    for kind, col in [('raw', 'se_raw_' + k), ('refined', 'se_' + k)]:
        a, n1 = neg[col].sum(), len(neg)
        c, n0 = pos[col].sum(), len(pos)
        p1, p0 = a / n1, c / n0
        lift = p1 / p0
        se_log = np.sqrt(1 / a - 1 / n1 + 1 / c - 1 / n0)
        chi2, p, _, _ = stats.chi2_contingency([[a, n1 - a], [c, n0 - c]])
        rows.append({'side_effect': k, 'version': kind, 'pct_neg': 100 * p1,
                     'pct_pos': 100 * p0, 'lift': lift,
                     'lift_lo': np.exp(np.log(lift) - 1.96 * se_log),
                     'lift_hi': np.exp(np.log(lift) + 1.96 * se_log), 'p': p})
lift = pd.DataFrame(rows)
for v in ['raw', 'refined']:
    m = lift.version == v
    lift.loc[m, 'p_bh'] = multipletests(lift.loc[m, 'p'], method='fdr_bh')[1]
lift.to_csv(f'{OUT_RES}/lift_with_ci.csv', index=False)
print(lift[lift.version == 'refined'].sort_values('lift').round(3).to_string())

# ---------------------------------------------------------------- fixed-effects model
def within_ols(d, cols, group, cluster, extra_fe=('year',)):
    """OLS of rating on cols + log length with absorbed group FE (+ year FE),
    clustered SEs. Year FE are added as dummies before demeaning."""
    d = d.copy()
    d['log_len'] = np.log1p(d.n_words)
    X = d[cols].astype(float)
    X['log_len'] = d['log_len']
    for fe in extra_fe:
        X = pd.concat([X, pd.get_dummies(d[fe], prefix=fe, drop_first=True, dtype=float)], axis=1)
    y = d['rating'].astype(float)
    g = d[group]
    sizes = g.map(g.value_counts())
    keep = (sizes > 1).values
    X, y, g, cl = X[keep], y[keep], g[keep], d[cluster][keep]
    Xd = X - X.groupby(g.values).transform('mean')
    yd = y - y.groupby(g.values).transform('mean')
    Xd = Xd.loc[:, Xd.std() > 0]
    res = sm.OLS(yd, Xd).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(cl)[0]})
    # small correction for absorbed FE degrees of freedom
    n, k, G = len(yd), Xd.shape[1], g.nunique()
    adj = np.sqrt((n - k) / (n - k - G))
    out = pd.DataFrame({'coef': res.params, 'se': res.bse * adj})
    out['lo'] = out.coef - 1.96 * out.se
    out['hi'] = out.coef + 1.96 * out.se
    out['p'] = 2 * stats.norm.sf(np.abs(out.coef / out.se))
    return out, n, G


def pooled_ols(d, cols, cluster):
    X = d[cols].astype(float).copy()
    X['log_len'] = np.log1p(d.n_words)
    X = sm.add_constant(X)
    res = sm.OLS(d['rating'].astype(float), X).fit(
        cov_type='cluster', cov_kwds={'groups': pd.factorize(d[cluster])[0]})
    return pd.DataFrame({'coef': res.params, 'se': res.bse})


df['drug_cond'] = df.drugName + ' | ' + df.condition

fe, n_fe, G = within_ols(df, se_cols, 'drug_cond', 'drugName')
pooled = pooled_ols(df, se_cols, 'drugName')
pen = fe.loc[se_cols].copy()
pen.index = [c[3:] for c in pen.index]
pen['pooled_coef'] = pooled.loc[se_cols, 'coef'].values
pen['p_bh'] = multipletests(pen.p, method='fdr_bh')[1]
pen['prevalence'] = df[se_cols].mean().values * 100
pen = pen.join(lift[lift.version == 'refined'].set_index('side_effect')[['lift']])
pen = pen.sort_values('coef')
pen.to_csv(f'{OUT_RES}/rating_penalty_fe.csv')
print(f'FE model: n={n_fe}, drug-condition groups={G}')
print(pen.round(3).to_string())
rho, p_rho = stats.spearmanr(pen.coef, pen.lift)
print(f'Spearman(penalty, lift) = {rho:.2f} (p={p_rho:.3g})')
with open(f'{OUT_RES}/fe_summary.txt', 'w') as f:
    f.write(f'n={n_fe}\ngroups={G}\nspearman_penalty_lift={rho:.3f}\np={p_rho:.3g}\n')
    f.write(f'raw_any={df[raw_cols].any(axis=1).mean():.4f}\n'
            f'refined_any={df[se_cols].any(axis=1).mean():.4f}\n')

# robustness: negative-rating linear probability model and raw lexicon
d2 = df.assign(rating=(df.rating <= 4).astype(float) * 100)
fe_neg, _, _ = within_ols(d2, se_cols, 'drug_cond', 'drugName')
fe_raw, _, _ = within_ols(df, raw_cols, 'drug_cond', 'drugName')
rob = pd.DataFrame({
    'penalty_points': fe.loc[se_cols, 'coef'].values,
    'delta_pp_negative': fe_neg.loc[se_cols, 'coef'].values,
    'penalty_raw_lexicon': fe_raw.loc[raw_cols, 'coef'].values,
}, index=SE_KEYS)
rob.to_csv(f'{OUT_RES}/penalty_robustness.csv')
print(rob.round(3).to_string())
print('Spearman points vs negative-LPM: %.2f; refined vs raw: %.2f' % (
    stats.spearmanr(rob.penalty_points, rob.delta_pp_negative)[0],
    stats.spearmanr(rob.penalty_points, rob.penalty_raw_lexicon)[0]))

# figure: penalty with CIs, pooled for comparison
fig, ax = plt.subplots(figsize=(7.5, 6.2))
yy = np.arange(len(pen))
ax.axvline(0, color='k', lw=0.8)
ax.hlines(yy, pen.lo, pen.hi, color=NEG, lw=2)
ax.scatter(pen.coef, yy, color=NEG, s=36, zorder=3, label='within-drug estimate (fixed effects)')
ax.scatter(pen.pooled_coef, yy, facecolor='none', edgecolor=NEU, s=36, zorder=3,
           label='naive pooled estimate')
ax.set_yticks(yy)
ax.set_yticklabels([f'{LABEL[i]}  ({p:.1f}%)' for i, p in zip(pen.index, pen.prevalence)])
ax.set_xlabel('Change in rating (points on 1–10 scale) when the side effect is mentioned')
ax.set_title('Rating penalty of side effects, 95% CI\n(prevalence in brackets)')
ax.legend(loc='lower right', fontsize=8)
save('12_rating_penalty')

# figure: frequency vs penalty (impact map)
fig, ax = plt.subplots(figsize=(7.5, 5))
ax.scatter(pen.prevalence, -pen.coef, s=40, color=NEG)
for i, r in pen.iterrows():
    ax.annotate(LABEL[i], (r.prevalence, -r.coef), fontsize=8, xytext=(4, 2),
                textcoords='offset points')
ax.set_xscale('log')
ax.set_xlabel('Prevalence, % of reviews (log scale)')
ax.set_ylabel('Rating penalty (points)')
ax.set_title('How often a side effect is mentioned vs how much it costs')
save('13_prevalence_vs_penalty')

# ---------------------------------------------------------------- heterogeneity by condition
top = ['Birth Control', 'Depression', 'Pain', 'Anxiety', 'Acne', 'Bipolar Disorder',
       'Insomnia', 'Weight Loss', 'Obesity', 'ADHD']
het, burden = {}, {}
for c in top:
    d = df[df.condition == c]
    cols = [s for s in se_cols if d[s].mean() >= 0.01]
    est, n, Gc = within_ols(d, cols, 'drugName', 'drugName')
    est = est.loc[cols]
    het[c] = est.coef.rename(lambda s: s[3:])
    het[c + '_p'] = est.p.rename(lambda s: s[3:])
    prev = d[cols].mean()
    burden[c] = {'n': len(d), 'drugs': Gc,
                 'burden_points': float((np.minimum(est.coef, 0) * prev.values).sum() * -1),
                 'top_contributors': ', '.join(
                     (np.minimum(est.coef, 0) * prev.values).sort_values().head(3)
                     .rename(lambda s: s[3:]).index)}
het = pd.DataFrame(het)
het.to_csv(f'{OUT_RES}/penalty_by_condition.csv')
burden = pd.DataFrame(burden).T.sort_values('burden_points', ascending=False)
burden.to_csv(f'{OUT_RES}/burden_by_condition.csv')
print(burden.to_string())

coef_tab = het[[c for c in top]]
pv = het[[c + '_p' for c in top]]
order = pen.index[pen.index.isin(coef_tab.index)]
coef_tab = coef_tab.loc[order]
pv = pv.loc[order]
fig, ax = plt.subplots(figsize=(11, 6.2))
mat = coef_tab.values.astype(float)
im = ax.imshow(mat, cmap='RdBu', vmin=-2.5, vmax=2.5, aspect='auto')
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        if not np.isnan(mat[i, j]):
            sig = pv.values[i, j] < 0.05
            ax.text(j, i, f'{mat[i, j]:.1f}' + ('' if sig else '·'), ha='center', va='center',
                    fontsize=8, color='k', fontweight='bold' if sig else 'normal')
ax.set_xticks(range(len(top)))
ax.set_xticklabels(top, rotation=35, ha='right')
ax.set_yticks(range(len(order)))
ax.set_yticklabels([LABEL[i] for i in order])
ax.grid(False)
plt.colorbar(im, ax=ax, label='Rating penalty (points)')
ax.set_title('Rating penalty by condition (bold: p < 0.05; blank: mentioned in < 1% of reviews)')
save('14_penalty_by_condition')

# ---------------------------------------------------------------- time trend: composition?
yr = df.groupby('year').rating.mean()
w = df.condition.value_counts(normalize=True)
std = {}
for y, d in df.groupby('year'):
    m = d.groupby('condition').rating.mean()
    common = m.index.intersection(w.index)
    std[y] = (m[common] * w[common]).sum() / w[common].sum()
year_fe, _, _ = within_ols(df, se_cols, 'drug_cond', 'drugName', extra_fe=('year',))
yfe = year_fe.loc[[i for i in year_fe.index if i.startswith('year_')], 'coef']
yfe.index = [int(float(i.split('_')[1])) for i in yfe.index]
first = int(df.year.min())
yfe.loc[first] = 0.0
yfe = yfe.sort_index() + yr.loc[first]
trend = pd.DataFrame({'raw_mean': yr, 'condition_standardised': pd.Series(std),
                      'within_drug_adjusted': yfe, 'n': df.groupby('year').size(),
                      'share_birth_control': df.groupby('year').condition.apply(
                          lambda s: (s == 'Birth Control').mean())})
trend.to_csv(f'{OUT_RES}/time_trend_decomposition.csv')
print(trend.round(3).to_string())
fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.plot(trend.index, trend.raw_mean, marker='o', color=POS, label='raw mean')
ax.plot(trend.index, trend.condition_standardised, marker='s', color=NEU,
        label='standardised to overall condition mix')
ax.plot(trend.index, trend.within_drug_adjusted, marker='^', color=NEG,
        label='within drug–condition, adjusted for side effects')
ax.set_ylabel('Mean rating')
ax.set_title('Is the 2015–2017 decline a change in who reviews or in ratings?')
ax.legend(fontsize=8)
save('15_time_trend')
print('done')
