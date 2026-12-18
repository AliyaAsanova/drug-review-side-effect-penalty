"""Revision analyses requested by the supervisor (C6, C8-C13, C16, C20)."""
import re, sys, warnings, json
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests
sys.path.insert(0, 'analysis')
from common import SE_KEYS, add_side_effects, clean, load_clean, binarize, RNG
warnings.filterwarnings('ignore')
OUT = 'results'
import os; os.makedirs(OUT, exist_ok=True)
R = {}

# ---------------- C13: deduplication counts
train_c, test_c, train, test = load_clean()
R['train_raw'] = len(train_c); R['test_raw'] = len(test_c)
R['train_dup_within'] = len(train_c) - len(train)
in_train = test_c.review.isin(set(train.review))
R['test_in_train'] = int(in_train.sum())
R['test_dup_within'] = int((~in_train).sum() - len(test))
R['train_clean'] = len(train); R['test_clean'] = len(test)
R['train_bin'] = len(binarize(train)); R['test_bin'] = len(binarize(test))

# ---------------- product groups (brand/generic linked through shared reviews)
pool = pd.concat([train_c, test_c], ignore_index=True)
sys.path.insert(0,'revision')
from groups import product_groups
grp = product_groups(pool, 15, 2)

# ---------------- data as in 03
df = pd.concat([train, test], ignore_index=True)
df = df[df.condition.notna() & df.date.notna()].reset_index(drop=True)
df['year'] = df.date.dt.year
df, se_stats = add_side_effects(df)
df['product'] = df.drugName.map(grp)
R['n_reviews'] = len(df); R['n_drugnames'] = df.drugName.nunique(); R['n_products'] = df['product'].nunique()

# C20: polarity rule for libido / sex drive
low = df.review.str.lower()
POSW = r"(?:increas\w*|boost\w*|back|return\w*|improv\w*|higher|better|great|enhanc\w*|heighten\w*|restor\w*|came back|went up|up)"
LIB = r"(?:libido|sex drive)"
pol = low.str.contains(r"\b" + LIB + r"\W+(?:\w+\W+){0,3}" + POSW + r"\b") | \
      low.str.contains(r"\b" + POSW + r"\W+(?:\w+\W+){0,2}" + LIB)
DECW = r"(?:low\w*|lost|loss|los\w*|no|decreas\w*|reduc\w*|diminish\w*|gone|zero|nonexistent|non-existent|kill\w*|dead|drop\w*|lack)"
dec = low.str.contains(r"\b" + DECW + r"\W+(?:\w+\W+){0,3}" + LIB) | \
      low.str.contains(r"\b" + LIB + r"\W+(?:\w+\W+){0,3}" + DECW + r"\b")
old = df['se_low libido'].copy()
# 'no/zero sex drive' describes low libido, so negation cues are not applied to this item;
# instead, mentions with positive polarity (increased, back, ...) are excluded.
tgt = df['se_target_low libido']
df['se_low libido'] = df['se_raw_low libido'] & ~(pol & ~dec) & ~tgt
R['libido_before'] = int(old.sum()); R['libido_after'] = int(df['se_low libido'].sum())

se_cols = ['se_' + k for k in SE_KEYS]

# C8: lack-of-effect phrases
LOE = (r"\b(?:did ?n[o']?t|does ?n[o']?t|do ?n[o']?t|did not|does not|do not|never|not|wasn'?t|isn'?t) "
       r"(?:\w+ )?(?:work\w*|help\w*|do anything|do a thing|make (?:a|any) difference)\b"
       r"|\bno (?:relief|effect|improvement|difference|change|help)\b|\bdid nothing\b|\bdoes nothing\b"
       r"|\bstopped working\b|\buseless\b|\bwaste of (?:money|time)\b|\bineffective\b")
df['lack_effect'] = low.str.contains(LOE)
R['lack_effect_share'] = float(df.lack_effect.mean())
R['lack_effect_share_neg'] = float(df.lack_effect[df.rating <= 4].mean())
R['lack_effect_share_pos'] = float(df.lack_effect[df.rating >= 7].mean())

def within_ols(d, cols, group, cluster, extra_fe=('year',)):
    d = d.copy()
    X = d[cols].astype(float); X['log_len'] = np.log1p(d.n_words)
    for fe in extra_fe:
        X = pd.concat([X, pd.get_dummies(d[fe], prefix=fe, drop_first=True, dtype=float)], axis=1)
    y = d['rating'].astype(float); g = d[group]
    keep = (g.map(g.value_counts()) > 1).values
    X, y, g, cl = X[keep], y[keep], g[keep], d[cluster][keep]
    Xd = X - X.groupby(g.values).transform('mean'); yd = y - y.groupby(g.values).transform('mean')
    Xd = Xd.loc[:, Xd.std() > 0]
    res = sm.OLS(yd, Xd).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(cl)[0]})
    n, k, G = len(yd), Xd.shape[1], g.nunique()
    adj = np.sqrt((n - k) / (n - k - G))
    out = pd.DataFrame({'coef': res.params, 'se': res.bse * adj})
    out['lo'] = out.coef - 1.96 * out.se; out['hi'] = out.coef + 1.96 * out.se
    out['p'] = 2 * stats.norm.sf(np.abs(out.coef / out.se))
    return out, n, G, cl.nunique()

def pooled_ols(d, cols, cluster):
    X = d[cols].astype(float).copy(); X['log_len'] = np.log1p(d.n_words)
    X = pd.concat([sm.add_constant(X), pd.get_dummies(d.year, prefix='year', drop_first=True, dtype=float)], axis=1)
    res = sm.OLS(d['rating'].astype(float), X).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(d[cluster])[0]})
    o = pd.DataFrame({'coef': res.params, 'se': res.bse}); o['lo'] = o.coef - 1.96*o.se; o['hi'] = o.coef + 1.96*o.se
    return o

df['drug_cond'] = df.drugName + ' | ' + df.condition
df['prod_cond'] = df['product'] + ' | ' + df.condition

old_fe, n_old, G_old, C_old = within_ols(df, se_cols, 'drug_cond', 'drugName')
fe, n_fe, G, C = within_ols(df, se_cols, 'prod_cond', 'product')
fe_loe, _, _, _ = within_ols(df, se_cols + ['lack_effect'], 'prod_cond', 'product')
pooled = pooled_ols(df, se_cols, 'product')
R.update(n_fe=n_fe, groups=G, clusters=C, n_old=n_old, groups_old=G_old, clusters_old=C_old)
pen = pd.DataFrame(index=SE_KEYS)
pen['coef'] = fe.loc[se_cols, 'coef'].values; pen['lo'] = fe.loc[se_cols, 'lo'].values; pen['hi'] = fe.loc[se_cols, 'hi'].values
pen['p'] = fe.loc[se_cols, 'p'].values
pen['p_bh'] = multipletests(pen.p, method='fdr_bh')[1]
pen['pooled'] = pooled.loc[se_cols, 'coef'].values; pen['pooled_lo'] = pooled.loc[se_cols, 'lo'].values; pen['pooled_hi'] = pooled.loc[se_cols, 'hi'].values
pen['coef_drugname_fe'] = old_fe.loc[se_cols, 'coef'].values
pen['coef_lack_effect'] = fe_loe.loc[se_cols, 'coef'].values
pen['n_mention'] = df[se_cols].sum().values
pen['prevalence'] = df[se_cols].mean().values * 100
R['lack_effect_coef'] = float(fe_loe.loc['lack_effect', 'coef']); R['lack_effect_lo'] = float(fe_loe.loc['lack_effect','lo']); R['lack_effect_hi'] = float(fe_loe.loc['lack_effect','hi'])
d2 = df.assign(rating=(df.rating <= 4).astype(float) * 100)
fe_neg, *_ = within_ols(d2, se_cols, 'prod_cond', 'product')
pen['dp_neg'] = fe_neg.loc[se_cols, 'coef'].values
raw_cols = ['se_raw_' + k for k in SE_KEYS]
fe_raw, *_ = within_ols(df, raw_cols, 'prod_cond', 'product')
pen['coef_raw'] = fe_raw.loc[raw_cols, 'coef'].values
pen = pen.sort_values('coef')
pen.to_csv(f'{OUT}/penalty_main.csv')
R['spearman_old_new'] = float(stats.spearmanr(pen.coef, pen.coef_drugname_fe)[0])
R['spearman_loe'] = float(stats.spearmanr(pen.coef, pen.coef_lack_effect)[0])
R['max_abs_change_loe'] = float((pen.coef_lack_effect - pen.coef).abs().max())
R['median_rel_change_loe'] = float(((pen.coef_lack_effect - pen.coef).abs() / pen.coef.abs()).median())
R['spearman_lpm'] = float(stats.spearmanr(pen.coef, pen.dp_neg)[0])
R['spearman_raw'] = float(stats.spearmanr(pen.coef, pen.coef_raw)[0])
R['n_sig_bh'] = int((pen.p_bh < 0.05).sum())

# lift (refined, with libido fix) for Spearman with penalty
b = df[(df.rating <= 4) | (df.rating >= 7)]
lift = (b[b.rating <= 4][se_cols].mean() / b[b.rating >= 7][se_cols].mean()); lift.index = SE_KEYS
R['spearman_penalty_lift'] = float(stats.spearmanr(pen.coef, lift.loc[pen.index])[0])
R['lift_libido'] = float(lift['low libido'])

# ---------------- by condition (C10, C11)
top = ['Birth Control', 'Depression', 'Pain', 'Anxiety', 'Acne', 'Bipolar Disorder',
       'Insomnia', 'Weight Loss', 'Obesity', 'ADHD']
cells, burden = [], []
rng = np.random.default_rng(RNG)
for c in top:
    d = df[df.condition == c].reset_index(drop=True)
    cols = [s for s in se_cols if d[s].mean() >= 0.01]
    est, n, Gc, Cc = within_ols(d, cols, 'product', 'product')
    est = est.loc[cols]
    prev = d[cols].mean().values
    for s, r in est.iterrows():
        cells.append({'condition': c, 'se': s[3:], 'coef': r.coef, 'p': r.p, 'prev': d[s].mean()})
    def b_stats(e):
        trunc = float(-(np.minimum(e.coef.values, 0) * prev).sum())
        unt = float(-(e.coef.values * prev).sum())
        return trunc, unt
    tr_, un_ = b_stats(est)
    sig = (est.p.values < 0.05)
    # bootstrap by product (cluster) within condition
    prods = d['product'].unique(); idx = {p: np.flatnonzero(d['product'].values == p) for p in prods}
    bt, bu = [], []
    for _ in range(200):
        pick = rng.choice(prods, len(prods), replace=True)
        rows = np.concatenate([idx[p] for p in pick])
        dd = d.iloc[rows].copy()
        dd['bgrp'] = np.repeat(np.arange(len(pick)), [len(idx[p]) for p in pick]).astype(str)
        try:
            e, *_ = within_ols(dd, cols, 'bgrp', 'bgrp')
            e = e.reindex(cols).fillna(0)
            t, u = b_stats(e); bt.append(t); bu.append(u)
        except Exception:
            pass
    contrib = pd.Series(-(est.coef.values * prev), index=[s[3:] for s in cols])
    burden.append({'condition': c, 'n': len(d), 'products': Gc, 'trunc': tr_, 'trunc_lo': np.percentile(bt, 2.5), 'trunc_hi': np.percentile(bt, 97.5),
                   'untrunc': un_, 'untrunc_lo': np.percentile(bu, 2.5), 'untrunc_hi': np.percentile(bu, 97.5),
                   'top': ', '.join(contrib.sort_values(ascending=False).head(3).index)})
cells = pd.DataFrame(cells)
cells['p_bh'] = multipletests(cells.p, method='fdr_bh')[1]
cells.to_csv(f'{OUT}/penalty_by_condition_long.csv', index=False)
R['cells'] = len(cells); R['cells_sig_raw'] = int((cells.p < .05).sum()); R['cells_sig_bh'] = int((cells.p_bh < .05).sum())
burden = pd.DataFrame(burden).sort_values('untrunc', ascending=False)
burden.to_csv(f'{OUT}/burden.csv', index=False)

json.dump(R, open(f'{OUT}/summary.json', 'w'), indent=1, default=float)
print(json.dumps(R, indent=1, default=float))
print(pen.round(3).to_string())
print(burden.round(3).to_string())
yfe = fe.loc[[i for i in fe.index if i.startswith('year_')], 'coef']
yfe.index = [int(float(i.split('_')[1])) for i in yfe.index]
print('year FE 2014, 2017:', yfe.get(2014), yfe.get(2017), 'diff', yfe.get(2017) - yfe.get(2014))
