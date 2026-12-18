"""Third draft, part 2: how robust is the classification result?

* bootstrap CIs for every model, McNemar LR vs SVM
* near-duplicate leakage (cosine similarity >= 0.8 to a training review)
* temporal split (train <= 2015, test 2016-2017)
* drug-disjoint split (brand/generic names linked through shared reviews)
* is per-condition performance explained by class balance?
"""
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import chi2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.svm import LinearSVC
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

sys.path.insert(0, 'third_draft/analysis')
from common import NEG, NEU, OUT_FIG, OUT_RES, POS, RNG, binarize, load_clean  # noqa: E402

warnings.filterwarnings('ignore')
plt.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 200, 'savefig.bbox': 'tight',
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.25, 'font.size': 10})
rng = np.random.default_rng(RNG)


def vec():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True,
                           max_features=200_000, strip_accents='unicode')


def fit_lr(train_text, y):
    v = vec()
    X = v.fit_transform(train_text)
    m = LogisticRegression(C=4, max_iter=2000, class_weight='balanced', solver='liblinear').fit(X, y)
    return v, m


def metrics(y, pred, score=None):
    return {'n': len(y), 'pos_share': float(np.mean(y)),
            'accuracy': accuracy_score(y, pred),
            'macro_F1': f1_score(y, pred, average='macro'),
            'F1_negative': f1_score(y, pred, pos_label=0),
            'ROC_AUC': roc_auc_score(y, score) if score is not None else np.nan}


def boot_ci(y, pred, B=1000):
    vals = []
    n = len(y)
    for _ in range(B):
        i = rng.integers(0, n, n)
        vals.append(f1_score(y[i], pred[i], average='macro'))
    return np.percentile(vals, [2.5, 97.5])


def mcnemar(y, a, b):
    ca, cb = a == y, b == y
    n01, n10 = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    return n01, n10, stat, chi2.sf(stat, 1)


train_c, test_c, train, test = load_clean()
tr, te = binarize(train), binarize(test)
y = te.label.values

# ---------------------------------------------------------------- main models + CIs
v, lr = fit_lr(tr.review, tr.label)
X_tr, X_te = v.transform(tr.review), v.transform(te.review)
lr_score = lr.predict_proba(X_te)[:, 1]
lr_pred = (lr_score >= 0.5).astype(int)
svm = LinearSVC(C=0.5, class_weight='balanced').fit(X_tr, tr.label)
svm_score = svm.decision_function(X_te)
svm_pred = (svm_score > 0).astype(int)
sia = SentimentIntensityAnalyzer()
vader_score = np.array([sia.polarity_scores(t)['compound'] for t in te.review])
vader_pred = (vader_score >= 0.05).astype(int)
maj = np.ones(len(y), int)

rows = []
for name, p, s in [('Majority class', maj, None), ('VADER', vader_pred, vader_score),
                   ('TF-IDF + LR', lr_pred, lr_score), ('TF-IDF + SVM', svm_pred, svm_score)]:
    r = metrics(y, p, s)
    lo, hi = boot_ci(y, p)
    r.update({'model': name, 'F1_lo': lo, 'F1_hi': hi})
    rows.append(r)
main = pd.DataFrame(rows).set_index('model')
main.to_csv(f'{OUT_RES}/model_comparison_ci.csv')
print(main.round(4).to_string())
mc = {'LR_vs_SVM': mcnemar(y, lr_pred, svm_pred), 'LR_vs_VADER': mcnemar(y, lr_pred, vader_pred)}
pd.DataFrame(mc, index=['n_first_only', 'n_second_only', 'chi2', 'p']).T.to_csv(f'{OUT_RES}/mcnemar.csv')
print(mc)
np.save(f'{OUT_RES}/_test_lr_score.npy', lr_score)

# ---------------------------------------------------------------- near duplicates
cv = TfidfVectorizer(min_df=2, sublinear_tf=True)
A = cv.fit_transform(tr.review)
Bm = cv.transform(te.review)
maxsim = np.zeros(Bm.shape[0])
for s in range(0, Bm.shape[0], 1500):
    sim = Bm[s:s + 1500] @ A.T
    maxsim[s:s + 1500] = sim.max(axis=1).toarray().ravel()
np.save(f'{OUT_RES}/_test_maxsim.npy', maxsim)
near = []
for thr in [0.95, 0.9, 0.8, 0.7]:
    keep = maxsim < thr
    r = metrics(y[keep], lr_pred[keep], lr_score[keep])
    r.update({'threshold': thr, 'removed': int((~keep).sum())})
    near.append(r)
near = pd.DataFrame(near).set_index('threshold')
near.to_csv(f'{OUT_RES}/near_duplicates.csv')
print(near.round(4).to_string())
# examples of near-duplicate pairs between 0.8 and 0.95
ex_idx = np.flatnonzero((maxsim >= 0.8) & (maxsim < 0.95))[:5]
exs = []
for i in ex_idx:
    j = (Bm[i] @ A.T).toarray().ravel().argmax()
    exs.append({'sim': maxsim[i], 'test_drug': te.drugName[i], 'train_drug': tr.drugName[j],
                'test': te.review[i][:250], 'train': tr.review[j][:250]})
pd.DataFrame(exs).to_csv(f'{OUT_RES}/near_duplicate_examples.csv', index=False)

# ---------------------------------------------------------------- pooled, deduplicated data
pool = pd.concat([train_c, test_c], ignore_index=True)
# link drug names that share an identical review (brand <-> generic)
parent = {}


def find(a):
    parent.setdefault(a, a)
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


for _, g in pool.groupby('review').drugName:
    names = g.unique()
    for n in names[1:]:
        ra, rb = find(names[0]), find(n)
        if ra != rb:
            parent[rb] = ra
pool['drug_group'] = pool.drugName.map(find)
uniq = binarize(pool.drop_duplicates('review').dropna(subset=['date']))
print('unique labelled reviews:', len(uniq), ' drug names:', uniq.drugName.nunique(),
      ' linked drug groups:', uniq.drug_group.nunique())

splits = {}
# official split (dedup) for reference
splits['Official split (deduplicated)'] = metrics(y, lr_pred, lr_score)
# temporal
tr_t, te_t = uniq[uniq.date.dt.year <= 2015], uniq[uniq.date.dt.year >= 2016]
v_t, m_t = fit_lr(tr_t.review, tr_t.label)
s_t = m_t.predict_proba(v_t.transform(te_t.review))[:, 1]
splits['Temporal (train ≤2015, test 2016–17)'] = metrics(te_t.label.values, (s_t >= .5).astype(int), s_t)
# same sizes, random split, for a fair comparison with the temporal split
tr_r = uniq.sample(len(tr_t), random_state=RNG)
te_r = uniq.drop(tr_r.index)
v_r, m_r = fit_lr(tr_r.review, tr_r.label)
s_r = m_r.predict_proba(v_r.transform(te_r.review))[:, 1]
splits['Random split, same size'] = metrics(te_r.label.values, (s_r >= .5).astype(int), s_r)
# drug-disjoint
gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=RNG)
i_tr, i_te = next(gss.split(uniq, groups=uniq.drug_group))
tr_g, te_g = uniq.iloc[i_tr], uniq.iloc[i_te]
v_g, m_g = fit_lr(tr_g.review, tr_g.label)
s_g = m_g.predict_proba(v_g.transform(te_g.review))[:, 1]
splits['Drug-disjoint (unseen drugs)'] = metrics(te_g.label.values, (s_g >= .5).astype(int), s_g)
# condition-disjoint: hold out 25% of conditions
conds = uniq.condition.fillna('unknown')
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=RNG + 1)
i_tr, i_te = next(gss2.split(uniq, groups=conds))
tr_k, te_k = uniq.iloc[i_tr], uniq.iloc[i_te]
v_k, m_k = fit_lr(tr_k.review, tr_k.label)
s_k = m_k.predict_proba(v_k.transform(te_k.review))[:, 1]
splits['Condition-disjoint (unseen conditions)'] = metrics(te_k.label.values, (s_k >= .5).astype(int), s_k)
sp = pd.DataFrame(splits).T
sp.to_csv(f'{OUT_RES}/split_comparison.csv')
print(sp.round(4).to_string())

# leakage figure: macro-F1 under different evaluation protocols
leak = pd.read_csv('results/leakage_effect.csv', index_col=0)
labels = ['Original split\n(with duplicates)', 'Exact duplicates\nremoved',
          'Near-duplicates\nremoved (cos ≥ 0.8)', 'Temporal\nsplit', 'Unseen\ndrugs',
          'Unseen\nconditions']
vals = [leak.loc['macro_F1', 'with duplicates (leakage)'], sp.iloc[0].macro_F1,
        near.loc[0.8, 'macro_F1'], sp.iloc[1].macro_F1, sp.iloc[3].macro_F1, sp.iloc[4].macro_F1]
fig, ax = plt.subplots(figsize=(8.5, 3.6))
ax.bar(range(len(vals)), vals, color=[NEU] + [POS] * 5)
for i, val in enumerate(vals):
    ax.text(i, val + 0.003, f'{val:.3f}', ha='center', fontsize=9)
ax.set_xticks(range(len(vals)))
ax.set_xticklabels(labels, fontsize=8)
ax.set_ylim(0.75, 0.95)
ax.set_ylabel('Macro-F1 (TF-IDF + LR)')
ax.set_title('The same model under different evaluation protocols')
plt.savefig(f'{OUT_FIG}/16_evaluation_protocols.png')
plt.close()

# ---------------------------------------------------------------- per-condition vs class balance
rows = []
for c, g in te.groupby('condition'):
    if len(g) >= 100 and 0 < g.label.mean() < 1:
        m = g.index.values
        rows.append({'condition': c, 'n': len(g), 'pos_share': g.label.mean(),
                     'macro_F1': f1_score(y[m], lr_pred[m], average='macro'),
                     'AUC': roc_auc_score(y[m], lr_score[m])})
pc = pd.DataFrame(rows)
pc['minority_share'] = np.minimum(pc.pos_share, 1 - pc.pos_share)
pc.to_csv(f'{OUT_RES}/per_condition_balance.csv', index=False)
r1 = stats.spearmanr(pc.minority_share, pc.macro_F1)
r2 = stats.spearmanr(pc.minority_share, pc.AUC)
print(f'{len(pc)} conditions; Spearman(minority share, macro-F1)={r1[0]:.2f} p={r1[1]:.3g}; '
      f'(minority share, AUC)={r2[0]:.2f} p={r2[1]:.3g}')
with open(f'{OUT_RES}/per_condition_balance_summary.txt', 'w') as f:
    f.write(f'n_conditions={len(pc)}\nrho_F1={r1[0]:.3f}\np_F1={r1[1]:.3g}\n'
            f'rho_AUC={r2[0]:.3f}\np_AUC={r2[1]:.3g}\n'
            f'AUC_min={pc.AUC.min():.3f}\nAUC_max={pc.AUC.max():.3f}\n')
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].scatter(pc.minority_share, pc.macro_F1, s=np.sqrt(pc.n) * 2, color=POS, alpha=.7)
ax[0].set_xlabel('Share of minority class in condition')
ax[0].set_ylabel('Macro-F1')
ax[0].set_title(f'Macro-F1 vs class balance (ρ = {r1[0]:.2f})')
ax[1].scatter(pc.minority_share, pc.AUC, s=np.sqrt(pc.n) * 2, color=NEG, alpha=.7)
ax[1].set_xlabel('Share of minority class in condition')
ax[1].set_ylabel('ROC-AUC')
ax[1].set_title(f'ROC-AUC vs class balance (ρ = {r2[0]:.2f})')
plt.tight_layout()
plt.savefig(f'{OUT_FIG}/17_condition_balance.png')
plt.close()
print('done')
