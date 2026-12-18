import sys, os, json, warnings
sys.path.insert(0,'analysis'); sys.path.insert(0,'revision')
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold
from common import load_clean, binarize
from groups import product_groups
warnings.filterwarnings('ignore')
train_c,test_c,train,test=load_clean()
pool=pd.concat([train_c,test_c],ignore_index=True)
grp=product_groups(pool,15,2)
uniq=binarize(pool.drop_duplicates('review').dropna(subset=['date']))
uniq['g']=uniq.drugName.map(grp)
def run(splitter, groups=None):
    out=[]
    for tr,te in splitter.split(uniq, groups=groups):
        v=TfidfVectorizer(ngram_range=(1,2),min_df=3,max_df=0.9,sublinear_tf=True,max_features=200_000,strip_accents='unicode')
        X=v.fit_transform(uniq.review.iloc[tr]); m=LogisticRegression(C=4,max_iter=2000,class_weight='balanced',solver='liblinear').fit(X,uniq.label.iloc[tr])
        s=m.predict_proba(v.transform(uniq.review.iloc[te]))[:,1]; y=uniq.label.values[te]
        out.append({'n_test':len(te),'macro_F1':f1_score(y,(s>=.5).astype(int),average='macro'),'AUC':roc_auc_score(y,s)})
    return pd.DataFrame(out)
g=run(GroupKFold(n_splits=5),uniq.g)
r=run(KFold(n_splits=5,shuffle=True,random_state=42))
R={'n':len(uniq),'groups':int(uniq.g.nunique()),'names':int(uniq.drugName.nunique()),
   'gkf_mean':g.macro_F1.mean(),'gkf_min':g.macro_F1.min(),'gkf_max':g.macro_F1.max(),'gkf_auc':g.AUC.mean(),
   'gkf_ntest_min':int(g.n_test.min()),'gkf_ntest_max':int(g.n_test.max()),
   'kf_mean':r.macro_F1.mean(),'kf_min':r.macro_F1.min(),'kf_max':r.macro_F1.max(),'kf_auc':r.AUC.mean()}
print(g); print(r); print(json.dumps(R,indent=1))
json.dump(R,open('results/groupkfold.json','w'),indent=1)
