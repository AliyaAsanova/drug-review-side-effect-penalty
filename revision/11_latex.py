import pandas as pd, numpy as np, json
L=lambda k:{'diarrhea':'Diarrhoea','fatigue/drowsiness':'Fatigue / drowsiness','mood swings/irritability':'Mood swings / irritability','rash/itching':'Rash / itching','bleeding/spotting':'Bleeding / spotting','anxiety/panic':'Anxiety / panic'}.get(k,k[0].upper()+k[1:])
f=lambda x:('$%+.2f$'%x).replace('+','+') if x>=0 else '$-%.2f$'%(-x)
p=pd.read_csv('results/penalty_main.csv',index_col=0)
out=[]
for k,r in p.iterrows():
    star='' if r.p_bh<0.05 else '$^{\\dagger}$'
    out.append(f"{L(k)}{star} & {f(r.coef)} & $[{r.lo:.2f}, {r.hi:.2f}]$ & {f(r.pooled)} & $[{r.pooled_lo:.2f}, {r.pooled_hi:.2f}]$ & ${r.dp_neg:+.1f}$ & {int(r.n_mention):,} \\\\".replace('[-','[$-$').replace(', -',', $-$'))
open('results/tab_penalty.tex','w').write('\n'.join(out).replace('$[$-$','$[-').replace(', $-$',', -'))
v=pd.read_csv('results/lexicon_validation.csv'); S=json.load(open('results/lexicon_validation.json'))
o=[]
fm=lambda x:'--' if pd.isna(x) else f'{x:.2f}'
for _,r in v.sort_values('gold',ascending=False).iterrows():
    o.append(f"{L(r.side_effect)} & {r.gold} & {fm(r.raw_P)} & {fm(r.raw_R)} & {fm(r.ref_P)} & {fm(r.ref_R)} \\\\")
o.append('\\midrule')
o.append(f"All 21 side effects & {S['gold_mentions']} & {S['raw']['P']:.2f} & {S['raw']['R']:.2f} & {S['refined']['P']:.2f} & {S['refined']['R']:.2f} \\\\")
open('results/tab_val.tex','w').write('\n'.join(o))
b=pd.read_csv('results/burden.csv')
o=[]
for _,r in b.iterrows():
    o.append(f"{r.condition[0]+r.condition[1:].lower() if r.condition!='ADHD' else 'ADHD'} & {r.n:,} & {r.products} & {r.untrunc:.2f} [{r.untrunc_lo:.2f}, {r.untrunc_hi:.2f}] & {r.trunc:.2f} & {r.top.replace('/',' / ').replace('mood swings / irritability','mood swings').replace('fatigue / drowsiness','fatigue').replace('bleeding / spotting','bleeding').replace('rash / itching','rash')} \\\\")
open('results/tab_burden.tex','w').write('\n'.join(o))
# heatmap table
c=pd.read_csv('results/penalty_by_condition_long.csv')
top=['Birth Control','Depression','Pain','Anxiety','Acne','Bipolar Disorder','Insomnia','Weight Loss','Obesity','ADHD']
short={'Birth Control':'Birth ctrl','Depression':'Depr.','Pain':'Pain','Anxiety':'Anxiety','Acne':'Acne','Bipolar Disorder':'Bipolar','Insomnia':'Insomnia','Weight Loss':'Wt loss','Obesity':'Obesity','ADHD':'ADHD'}
order=[k for k in p.index if k in set(c.se)]
def col(x):
    a=min(abs(x)/2.0,1.0); pct=int(round(15+55*a))
    return ('\\cellcolor{red!%d}'%pct) if x<0 else ('\\cellcolor{blue!%d}'%pct)
o=[]
for k in order:
    cells=[]
    for cnd in top:
        r=c[(c.condition==cnd)&(c.se==k)]
        if len(r)==0: cells.append(''); continue
        r=r.iloc[0]; s=f'{r.coef:.1f}'.replace('-0.0','0.0'); s=('$-$'+s[1:]) if s.startswith('-') else s
        txt=('\\textbf{%s}'%s) if r.p_bh<0.05 else s
        cells.append(col(r.coef)+txt if r.p_bh<0.05 else txt)
    o.append(L(k)+' & '+' & '.join(cells)+' \\\\')
open('results/tab_heat.tex','w').write('\n'.join(o)); open('results/tab_heat_head.tex','w').write(' & '.join(short[t] for t in top))
# pgfplots coords for penalty figure
n=len(p)
co=[];ci=[];po=[];lab=[]
for i,(k,r) in enumerate(p.iloc[::-1].iterrows()):
    co.append(f'({r.coef:.3f},{i}) +- ({(r.hi-r.lo)/2:.3f},0)'); po.append(f'({r.pooled:.3f},{i})'); lab.append(f'{L(k)} ({r.prevalence:.1f}\\%)')
open('results/fig_pen.tex','w').write('%'+json.dumps({'n':n})+'\n'+'COORD='+' '.join(co)+'\nPOOL='+' '.join(po)+'\nLABELS='+','.join('{'+x+'}' for x in lab))
sc=' '.join(f'({r.prevalence:.3f},{r.coef:.3f}) [{L(k).split(" / ")[0]}]' for k,r in p.iterrows())
open('results/fig_scatter.tex','w').write(sc)
print(open('results/tab_penalty.tex').read()[:600]); print(open('results/tab_burden.tex').read()); print(open('results/tab_heat.tex').read()[:800])
