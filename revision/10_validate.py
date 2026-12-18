import sys, os, re, json
sys.path.insert(0,'analysis')
import numpy as np, pandas as pd
from common import SE_KEYS, add_side_effects
AB={'wg':'weight gain','nau':'nausea','hea':'headache','fat':'fatigue/drowsiness','ins':'insomnia','diz':'dizziness','anx':'anxiety/panic','moo':'mood swings/irritability','dep':'depression','acn':'acne','ble':'bleeding/spotting','cra':'cramps','lib':'low libido','hai':'hair loss','dry':'dry mouth','ras':'rash/itching','dia':'diarrhea','con':'constipation','vom':'vomiting','swe':'sweating','pal':'palpitations'}
from common import clean, DATA
AB_INV={v:k for k,v in AB.items()}
g=pd.read_csv('annotations/lexicon_validation_gold.csv').sort_values('sample_idx').reset_index(drop=True)
gold={i:set(AB[x] for x in str(v).split(',') if x and x!='nan') for i,v in zip(g.sample_idx,g.gold_side_effects)}
raw=pd.concat([clean(pd.read_csv(f'{DATA}/drugsComTrain_raw.csv')),clean(pd.read_csv(f'{DATA}/drugsComTest_raw.csv'))])
d=g[['uniqueID']].merge(raw.drop_duplicates('uniqueID')[['uniqueID','drugName','condition','rating','review']],on='uniqueID',how='left')
d['n_words']=d.review.str.split().str.len()
d,_=add_side_effects(d)
# libido polarity rule as in 08
low=d.review.str.lower()
POSW=r"(?:increas\w*|boost\w*|back|return\w*|improv\w*|higher|better|great|enhanc\w*|heighten\w*|restor\w*|came back|went up|up)"
LIB=r"(?:libido|sex drive)"
DECW=r"(?:low\w*|lost|loss|los\w*|no|decreas\w*|reduc\w*|diminish\w*|gone|zero|nonexistent|non-existent|kill\w*|dead|drop\w*|lack)"
pol=low.str.contains(r"\b"+LIB+r"\W+(?:\w+\W+){0,3}"+POSW+r"\b")|low.str.contains(r"\b"+POSW+r"\W+(?:\w+\W+){0,2}"+LIB)
dec=low.str.contains(r"\b"+DECW+r"\W+(?:\w+\W+){0,3}"+LIB)|low.str.contains(r"\b"+LIB+r"\W+(?:\w+\W+){0,3}"+DECW+r"\b")
d['se_low libido']=d['se_raw_low libido']&~(pol&~dec)&~d['se_target_low libido']
G=np.array([[k in gold.get(i,set()) for k in SE_KEYS] for i in range(len(d))])
Pref=d[['se_'+k for k in SE_KEYS]].values; Praw=d[['se_raw_'+k for k in SE_KEYS]].values
def prf(P,G):
    tp=(P&G).sum(); fp=(P&~G).sum(); fn=(~P&G).sum()
    return tp,fp,fn, tp/(tp+fp) if tp+fp else np.nan, tp/(tp+fn) if tp+fn else np.nan
rows=[]
for j,k in enumerate(SE_KEYS):
    a=prf(Praw[:,j],G[:,j]); b=prf(Pref[:,j],G[:,j])
    rows.append({'side_effect':k,'gold':int(G[:,j].sum()),'raw_matches':int(Praw[:,j].sum()),'raw_P':a[3],'raw_R':a[4],'ref_matches':int(Pref[:,j].sum()),'ref_P':b[3],'ref_R':b[4]})
t=pd.DataFrame(rows)
A=prf(Praw,G); B=prf(Pref,G)
def f1(p,r): return 2*p*r/(p+r)
S={'reviews':len(d),'gold_mentions':int(G.sum()),'reviews_with_any_gold':int(G.any(1).sum()),
 'raw':dict(tp=int(A[0]),fp=int(A[1]),fn=int(A[2]),P=A[3],R=A[4],F1=f1(A[3],A[4])),
 'refined':dict(tp=int(B[0]),fp=int(B[1]),fn=int(B[2]),P=B[3],R=B[4],F1=f1(B[3],B[4])),
 'removed_by_rules':int((Praw&~Pref).sum()),'removed_correctly':int((Praw&~Pref&~G).sum()),
 'review_any_raw_P':None}
# review-level any
anyG=G.any(1); 
for nm,P in [('raw',Praw),('refined',Pref)]:
    p=P.any(1); S[nm+'_review_any_acc']=float((p==anyG).mean())
print(json.dumps(S,indent=1,default=float)); print(t.round(2).to_string())
t.to_csv('results/lexicon_validation.csv',index=False); json.dump(S,open('results/lexicon_validation.json','w'),indent=1,default=float)
# disagreements for inspection
for i in range(len(d)):
    for j,k in enumerate(SE_KEYS):
        if Pref[i,j]!=G[i,j]: print(i,k,'lex' if Pref[i,j] else 'gold', '| raw' if Praw[i,j] else '')
