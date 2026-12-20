# Rating penalties of side effects in online drug reviews

Code, results and annotations for the article
*"The price of a side effect: within-product rating penalties in 127,266 online drug reviews"*
(A. Asanova, R. R. Mekuria).

## Data
The Drug Review Dataset (Drugs.com) is **not** included. Download it from the
UCI Machine Learning Repository (https://doi.org/10.24432/C5SK5S, CC BY 4.0) and place
`drugsComTrain_raw.csv` and `drugsComTest_raw.csv` in a folder `data/` at the repository root.

## Contents
| Folder | What it contains |
|---|---|
| `analysis/` | Cleaning, deduplication, side-effect lexicon with negation and target-symptom rules (`common.py`), penalty model, evaluation and figures of the original analysis |
| `revision/` | Revision analyses: product groups (`groups.py`), main fixed-effects model, robustness checks, per-condition models with Benjamini-Hochberg, burden bootstrap (`08_revision.py`); product-disjoint GroupKFold (`09_groupkfold.py`); lexicon validation (`10_validate.py`); LaTeX tables (`11_latex.py`); sensitivity analysis restricted to well-validated side effects and without antiemetic reviews (`12_sensitivity_validated.py`) |
| `results/` | Output tables (CSV/JSON) used in the article, and `deduplicated_split_ids.csv`, the review IDs of the deduplicated training and test sets (reference benchmark split) |
| `annotation/` | Annotation guideline (Supplementary File S1), the 100-review subset for the second annotator (`kappa_subset_idx.csv`) and the Cohen's kappa script (`kappa.py`) |
| `annotations/` | First-annotator side-effect labels for the 300-review validation sample (random seed 42), by Drugs.com review ID; review texts are taken from the dataset |
| `notebooks/` | Exploratory notebook and DistilBERT fine-tuning notebook (Google Colab) |

## Running
Python 3.10+ with pandas, numpy, scipy, statsmodels, scikit-learn and vaderSentiment.
Run all scripts from the repository root, for example:

```
python revision/08_revision.py
python revision/09_groupkfold.py
python revision/10_validate.py
python revision/11_latex.py
```

A fixed random seed (42) is used throughout.

## Annotation
The first annotation of the 300 validation reviews was produced by an AI language model (Claude, Anthropic) following `annotation/annotation_guideline.md`; it did not see the lexicon output but had access to the lexicon rules. Inter-annotator agreement has not been measured. For future double annotation, `annotation/kappa_subset_idx.csv` lists a random subset of 100 reviews and `python annotation/kappa.py <file>` computes Cohen's kappa.

## Annotation codes
`gold_side_effects` lists the side effects reported as adverse effects of the reviewed drug:
wg weight gain, nau nausea, hea headache, fat fatigue/drowsiness, ins insomnia, diz dizziness,
anx anxiety/panic, moo mood swings/irritability, dep depression, acn acne, ble bleeding/spotting,
cra cramps, lib low libido, hai hair loss, dry dry mouth, ras rash/itching, dia diarrhoea,
con constipation, vom vomiting, swe sweating, pal palpitations.
