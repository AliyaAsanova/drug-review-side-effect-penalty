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


fe_all, n_all, G_all, C_all = within_ols(df, se_cols, 'prod_cond', 'product')
five = ['nausea','headache','bleeding/spotting','cramps','diarrhea']
print(SE_KEYS)
import json
R={}
main=fe_all.loc[['se_'+k for k in five],'coef']
f5,n5,G5,C5=within_ols(df,['se_'+k for k in five],'prod_cond','product')
r5=f5.loc[['se_'+k for k in five]]
out=pd.DataFrame({'main':main.values,'five_only':r5.coef.values,'lo':r5.lo.values,'hi':r5.hi.values},index=five)
print(out.round(3)); print('rank main',list(out.main.rank()),'rank five',list(out.five_only.rank()))
R['five']=out.round(4).to_dict()
R['spearman_five']=float(stats.spearmanr(out.main,out.five_only)[0])
# full-model ranking of all 21 vs. their order: positions of the five in full ranking
# vomiting: conditions where vomiting/nausea is the indication
conds=df.condition.str.lower()
ind=conds.str.contains('nausea|vomit|motion sickness|gastroparesis|hyperemesis|chemotherapy')
print(df.loc[ind,'condition'].value_counts().head(15))
R['vom_indication_reviews']=int(ind.sum()); R['vom_mentions_in_indication']=int(df.loc[ind,'se_vomiting'].sum())
fx,nx,Gx,Cx=within_ols(df[~ind],se_cols,'prod_cond','product')
R['vomiting_excl_indication']=fx.loc['se_vomiting',['coef','lo','hi']].round(3).tolist()
R['nausea_excl_indication']=fx.loc['se_nausea',['coef','lo','hi']].round(3).tolist()
R['spearman_excl_ind']=float(stats.spearmanr(fe_all.loc[se_cols,'coef'],fx.loc[se_cols,'coef'])[0])
R['n_excl']=nx
print(json.dumps(R,indent=1))
json.dump(R,open('results/sensitivity_validated.json','w'),indent=1)
