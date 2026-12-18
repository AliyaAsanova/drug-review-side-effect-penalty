"""Shared data loading and side-effect lexicon for the third-draft analysis.

Run the scripts from the drug_reviews/ folder, e.g.
    python third_draft/analysis/03_side_effect_penalty.py
"""
import html
import os
import re

import numpy as np
import pandas as pd

RNG = 42
DATA = 'data'
OUT_FIG = 'third_draft/figures'
OUT_RES = 'third_draft/results'
os.makedirs(OUT_FIG, exist_ok=True)
os.makedirs(OUT_RES, exist_ok=True)

POS, NEG, NEU = '#2a78d6', '#eb6834', '#9a9893'

# Condition names in the raw data are truncated by the crawler
# ("Bipolar Disorde", "ibromyalgia"); repair the systematic cases.
COND_FIX = {
    r'Disorde$': 'Disorder',
    r'^ibromyalgia$': 'Fibromyalgia',
    r'^m Pain Disorde$': 'Pain Disorder',
}


def fix_condition(s):
    if pd.isna(s):
        return s
    s = str(s)
    if '</span>' in s:
        return np.nan
    s = re.sub(r'Disorde$', 'Disorder', s)
    s = re.sub(r'Disorde\b', 'Disorder', s)
    if s == 'ibromyalgia':
        s = 'Fibromyalgia'
    return s


def clean(df):
    df = df.rename(columns={'Unnamed: 0': 'uniqueID'}).copy()
    df['review'] = (df['review'].astype(str).map(html.unescape)
                    .str.strip().str.strip('"').str.strip())
    df['condition'] = df['condition'].map(fix_condition)
    df['date'] = pd.to_datetime(df['date'], format='mixed', errors='coerce')
    df['n_words'] = df['review'].str.split().str.len()
    return df


def load_clean():
    """Exact-match deduplicated train/test, as in the second draft."""
    train_c = clean(pd.read_csv(f'{DATA}/drugsComTrain_raw.csv'))
    test_c = clean(pd.read_csv(f'{DATA}/drugsComTest_raw.csv'))
    train = train_c.drop_duplicates('review').reset_index(drop=True)
    in_train = test_c['review'].isin(set(train['review']))
    test = test_c[~in_train].drop_duplicates('review').reset_index(drop=True)
    return train_c, test_c, train, test


def binarize(d):
    d = d[(d.rating <= 4) | (d.rating >= 7)].copy()
    d['label'] = (d.rating >= 7).astype(int)
    return d.reset_index(drop=True)


SIDE_EFFECTS = {
    'weight gain':      r"weight gain|gain(?:ed|ing)? (?:\d+ ?(?:lbs?|pounds|kg)|weight)|put on (?:\d+ ?(?:lbs?|pounds) |)weight",
    'nausea':           r"nause\w*|sick to my stomach|queas\w*",
    'headache':         r"headache\w*|migraine\w*",
    'fatigue/drowsiness': r"tired\w*|fatigue\w*|exhaust\w*|drows\w*|sleepy|lethargic",
    'insomnia':         r"insomnia|(?:can'?t|couldn'?t|could not|cannot|unable to) sleep|trouble sleeping",
    'dizziness':        r"dizz\w*|light ?headed\w*|vertigo",
    'anxiety/panic':    r"anxi\w*|panic\w*",
    'mood swings/irritability': r"mood swing\w*|moody|irritab\w*|emotional|crying|cried",
    'depression':       r"depress\w*|suicid\w*",
    'acne':             r"acne|breakouts?|broke out|break(?:ing)? out|pimples?|cystic",
    'bleeding/spotting': r"spotting|bleed\w*",
    'cramps':           r"cramp\w*",
    'low libido':       r"libido|sex drive",
    'hair loss':        r"hair loss|los(?:ing|t) (?:my )?hair|hair (?:is |was )?falling",
    'dry mouth':        r"dry mouth|cotton mouth",
    'rash/itching':     r"rash\w*|itch\w*|hives",
    'diarrhea':         r"diarrh\w*",
    'constipation':     r"constipat\w*",
    'vomiting':         r"vomit\w*|throw(?:ing)? up|threw up",
    'sweating':         r"sweat\w*|hot flash\w*",
    'palpitations':     r"palpitation\w*|heart rac\w*|racing heart|heart pound\w*",
}

# Conditions for which a "side effect" term most likely names the treated
# symptom itself (target symptom), not an adverse reaction.
CONDITION_SYMPTOM = {
    'anxiety/panic': ['Anxiety', 'Panic Disorder', 'Anxiety and Stress',
                      'Generalized Anxiety Disorder', 'Social Anxiety Disorder',
                      'Post Traumatic Stress Disorder', 'Obsessive Compulsive Disorder'],
    'depression': ['Depression', 'Major Depressive Disorder', 'Bipolar Disorder',
                   'Postpartum Depression', 'Dysthymia', 'Persistent Depressive Disorder'],
    'acne': ['Acne', 'Rosacea'],
    'insomnia': ['Insomnia'],
    'headache': ['Migraine', 'Migraine Prevention', 'Headache', 'Cluster Headaches'],
    'bleeding/spotting': ['Abnormal Uterine Bleeding', 'Menorrhagia'],
    'cramps': ['Muscle Spasm', 'Period Pain', 'Endometriosis'],
    'constipation': ['Constipation', 'Constipation, Chronic', 'Irritable Bowel Syndrome',
                     'Bowel Preparation', 'Opioid-Induced Constipation',
                     'Constipation, Drug Induced'],
    'diarrhea': ['Diarrhea', 'Irritable Bowel Syndrome', 'Clostridial Infection'],
    'nausea': ['Nausea/Vomiting', 'Nausea/Vomiting of Pregnancy',
               'Nausea/Vomiting, Chemotherapy Induced', 'Motion Sickness'],
    'vomiting': ['Nausea/Vomiting', 'Nausea/Vomiting of Pregnancy',
                 'Nausea/Vomiting, Chemotherapy Induced', 'Motion Sickness'],
    'rash/itching': ['Vaginal Yeast Infection', 'Psoriasis', 'Eczema', 'Atopic Dermatitis',
                     'Urticaria', 'Pruritus', 'Allergic Reactions', 'Head Lice', 'Scabies'],
    'fatigue/drowsiness': ['Narcolepsy', 'ADHD', 'Chronic Fatigue Syndrome'],
    'weight gain': [],
    'low libido': ['Hypoactive Sexual Desire Disorder', 'Erectile Dysfunction'],
    'hair loss': ['Alopeci', 'Alopecia', 'Androgenetic Alopecia'],
    'sweating': ['Hyperhidrosis', 'Hot Flashes', 'Postmenopausal Symptoms', 'Menopausal Disorders'],
    'palpitations': ['Atrial Fibrillation', 'Supraventricular Tachycardia'],
    'dizziness': ['Vertigo', 'Meniere\'s Disease', 'Motion Sickness'],
    'dry mouth': ['Xerostomia', 'Sjogren\'s Syndrome'],
    'mood swings/irritability': ['Bipolar Disorder', 'Premenstrual Dysphoric Disorder'],
}

# Negation cues searched in the same clause, at most ~6 tokens before a mention.
NEG_CUE = re.compile(
    r"\b(?:no|not|without|never|zero|none|nor|neither|"
    r"didn'?t|don'?t|doesn'?t|haven'?t|hasn'?t|wasn'?t|weren'?t|isn'?t|aren'?t|"
    r"didnt|dont|doesnt|havent|hasnt|wasnt|"
    r"free of|absence of|lack of|instead of)\b")
CLAUSE_BREAK = re.compile(r"[.!?;:,]|\bbut\b|\bhowever\b|\bexcept\b|\bthough\b")
# "no longer" + symptom often means the condition disappeared, which is also
# not an adverse event, so it is treated as negation as well.


def mention_status(text, pattern):
    """Return (affirmed, negated) for one side effect in one lower-cased text."""
    affirmed = negated = False
    for m in re.finditer(r'\b(?:' + pattern + r')', text):
        start = m.start()
        window = text[max(0, start - 60):start]
        parts = CLAUSE_BREAK.split(window)
        clause = parts[-1] if parts else window
        clause_tokens = clause.split()[-6:]
        if NEG_CUE.search(' '.join(clause_tokens)):
            negated = True
        else:
            affirmed = True
        if affirmed:
            break
    return affirmed, negated


def add_side_effects(df):
    """Adds se_raw_<k> (any match), se_<k> (negation-aware, not target symptom)."""
    lower = df['review'].str.lower().values
    cond = df['condition'].fillna('').values
    stats = []
    for k, pat in SIDE_EFFECTS.items():
        raw = np.zeros(len(df), bool)
        aff = np.zeros(len(df), bool)
        rx = re.compile(r'\b(?:' + pat + r')')
        for i, t in enumerate(lower):
            if rx.search(t):
                raw[i] = True
                aff[i] = mention_status(t, pat)[0]
        target = np.isin(cond, CONDITION_SYMPTOM.get(k, []))
        df['se_raw_' + k] = raw
        df['se_neg_' + k] = raw & ~aff
        df['se_target_' + k] = aff & target
        df['se_' + k] = aff & ~target
        stats.append({'side_effect': k, 'raw_mentions': raw.sum(),
                      'negated_only': (raw & ~aff).sum(),
                      'target_symptom': (aff & target).sum(),
                      'adverse_mentions': (aff & ~target).sum()})
    return df, pd.DataFrame(stats)


SE_KEYS = list(SIDE_EFFECTS)
