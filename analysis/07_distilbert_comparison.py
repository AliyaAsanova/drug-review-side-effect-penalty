"""Third draft, part 4: add the DistilBERT run (Colab) to the model comparison:
bootstrap CI, McNemar vs TF-IDF + LR, figures 05 and 06."""
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

sys.path.insert(0, 'third_draft/analysis')
from common import NEU, OUT_FIG, OUT_RES, POS, RNG, binarize, load_clean  # noqa: E402

warnings.filterwarnings('ignore')
plt.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 200, 'savefig.bbox': 'tight',
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.25, 'font.size': 10})

_, _, train, test = load_clean()
tr, te = binarize(train), binarize(test)
db = pd.read_csv('results/distilbert_test_predictions.csv')
assert len(db) == len(te) and (db.uniqueID.values == te.uniqueID.values).all()
assert (db.label.values == te.label.values).all()
y = te.label.values
db_pred = (db.proba_positive.values >= 0.5).astype(int)

v = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True,
                    max_features=200_000, strip_accents='unicode')
lr = LogisticRegression(C=4, max_iter=2000, class_weight='balanced', solver='liblinear')
lr.fit(v.fit_transform(tr.review), tr.label)
lr_pred = lr.predict(v.transform(te.review))
# same model trained on the same 30k subsample as DistilBERT
from sklearn.model_selection import train_test_split  # noqa: E402
sub, _ = train_test_split(tr, train_size=30_000, stratify=tr.label, random_state=RNG)
v2 = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True,
                     max_features=200_000, strip_accents='unicode')
lr2 = LogisticRegression(C=4, max_iter=2000, class_weight='balanced', solver='liblinear')
lr2.fit(v2.fit_transform(sub.review), sub.label)
lr2_pred = lr2.predict(v2.transform(te.review))

rng = np.random.default_rng(RNG)
boots = [f1_score(y[i], db_pred[i], average='macro')
         for i in (rng.integers(0, len(y), len(y)) for _ in range(1000))]
lo, hi = np.percentile(boots, [2.5, 97.5])


def mcnemar(a, b):
    ca, cb = a == y, b == y
    n01, n10 = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    return n01, n10, stat, chi2.sf(stat, 1)


m_full = mcnemar(db_pred, lr_pred)
m_sub = mcnemar(db_pred, lr2_pred)
cm = confusion_matrix(y, db_pred, normalize='true')
out = {'F1_lo': lo, 'F1_hi': hi,
       'mcnemar_vs_LR_full': m_full, 'mcnemar_vs_LR_30k': m_sub,
       'LR_30k_macroF1': f1_score(y, lr2_pred, average='macro'),
       'recall_neg': cm[0, 0], 'recall_pos': cm[1, 1]}
print(out)
pd.Series({k: str(v_) for k, v_ in out.items()}).to_csv(f'{OUT_RES}/distilbert_comparison.csv')

# error overlap: share of LR errors fixed by DistilBERT
lr_err = lr_pred != y
print('LR errors fixed by DistilBERT: %.3f' % np.mean(db_pred[lr_err] == y[lr_err]))

# figure 05
res = pd.read_csv(f'{OUT_RES}/model_comparison_ci.csv', index_col=0)
names = {'Majority class': 'Majority class', 'VADER': 'VADER (lexicon)',
         'TF-IDF + LR': 'TF-IDF + Logistic Regression', 'TF-IDF + SVM': 'TF-IDF + Linear SVM'}
r = pd.DataFrame({'f1': res.macro_F1, 'lo': res.F1_lo, 'hi': res.F1_hi}).rename(index=names)
r.loc['DistilBERT (30k training reviews)'] = [f1_score(y, db_pred, average='macro'), lo, hi]
r = r.sort_values('f1')
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.barh(r.index, r.f1, color=[NEU if 'Majority' in i else POS for i in r.index],
        xerr=[r.f1 - r.lo, r.hi - r.f1], capsize=3)
for i, val in enumerate(r.f1):
    ax.text(val + 0.012, i, f'{val:.3f}', va='center', fontsize=9)
ax.set_xlim(0, 1)
ax.set_xlabel('Macro-F1 on deduplicated test set (95% bootstrap CI)')
ax.set_title('RQ1: model comparison')
plt.savefig(f'{OUT_FIG}/05_model_comparison.png')
plt.close()

# figure 06: three confusion matrices
sia = SentimentIntensityAnalyzer()
vader_pred = np.array([sia.polarity_scores(t)['compound'] >= 0.05 for t in te.review]).astype(int)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, (name, pred) in zip(axes, [('VADER', vader_pred), ('TF-IDF + LR', lr_pred),
                                   ('DistilBERT', db_pred)]):
    ConfusionMatrixDisplay(confusion_matrix(y, pred, normalize='true'),
                           display_labels=['negative', 'positive']).plot(
        ax=ax, cmap='Blues', colorbar=False, values_format='.2f')
    ax.set_title(name)
    ax.grid(False)
plt.tight_layout()
plt.savefig(f'{OUT_FIG}/06_confusion_matrices.png')
plt.close()
print('done')
