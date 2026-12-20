"""Cohen's kappa between the first annotation (annotations/lexicon_validation_gold.csv)
and the second annotator's labels for 100 of the 300 validation reviews.

Usage (from the repository root):
    python annotation/kappa.py path/to/second_annotator_100_reviews.xlsx
The Excel file has one row per review (column sample_idx) and one 0/1 column per side-effect code.
"""
import sys
import numpy as np, pandas as pd

CODES = ['wg', 'nau', 'hea', 'fat', 'ins', 'diz', 'anx', 'moo', 'dep', 'acn', 'ble', 'cra',
         'lib', 'hai', 'dry', 'ras', 'dia', 'con', 'vom', 'swe', 'pal']


def kappa(a, b):
    a, b = np.asarray(a, int), np.asarray(b, int)
    po = np.mean(a == b)
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe) if pe < 1 else np.nan, po


def main(path):
    sec = pd.read_excel(path) if path.endswith('xlsx') else pd.read_csv(path)
    gold = pd.read_csv('annotations/lexicon_validation_gold.csv').set_index('sample_idx')
    first = pd.DataFrame(0, index=gold.index, columns=CODES)
    for i, v in gold.gold_side_effects.fillna('').items():
        for c in str(v).split(','):
            if c:
                first.loc[i, c] = 1
    sec = sec.set_index('sample_idx')
    A = first.loc[sec.index, CODES].values.ravel()
    B = sec[CODES].fillna(0).astype(int).clip(0, 1).values.ravel()
    k, po = kappa(A, B)
    print(f'Reviews: {len(sec)}, pairs: {len(A)}')
    print(f'Observed agreement {po:.3f}; Cohen kappa {k:.2f}')
    print(f'Positive labels: first {A.sum()}, second {B.sum()}, both {(A & B).sum()}')
    # bootstrap CI over reviews
    rng = np.random.default_rng(42)
    Fa, Fb = first.loc[sec.index, CODES].values, sec[CODES].fillna(0).astype(int).clip(0, 1).values
    ks = [kappa(Fa[i].ravel(), Fb[i].ravel())[0] for i in (rng.integers(0, len(sec), len(sec)) for _ in range(2000))]
    print('95%% CI (bootstrap over reviews): %.2f-%.2f' % tuple(np.nanpercentile(ks, [2.5, 97.5])))
    print('\nPer side effect (only those marked by either annotator):')
    for j, c in enumerate(CODES):
        a, b = Fa[:, j], Fb[:, j]
        if a.sum() + b.sum():
            print(f'  {c:4s} first={a.sum():2d} second={b.sum():2d} kappa={kappa(a, b)[0]:.2f}')


if __name__ == '__main__':
    main(sys.argv[1])
