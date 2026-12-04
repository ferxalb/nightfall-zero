import json,glob,statistics as st
R={}
for f in sorted(glob.glob('/Users/fer/Projects/nightfall-zero/research/h1/results/local/seed-*.log')):
    for l in open(f):
        if l.startswith('{"') and 'runs' in l: R[f.split('-')[-1][:8]]=json.loads(l)
def dom(r,k,d): return r['eval'][k]['by_domain'][d]['ce']
rows={}
for s,d in R.items():
    for r in d['runs']:
        for k in (['300'] if r['mode']=='full' else ['300','450']):
            e0=r['eval']['0']['by_domain']; e1=r['eval'][k]['by_domain']
            L=e0['programming']['ce']-e1['programming']['ce']
            F=st.mean(e1[x]['ce']-e0[x]['ce'] for x in e0 if x!='programming')
            rows[(s,r['mode'],r['lr'],k)]=(L,F)
            if r['mode']=='plastic':
                lo=r['loss']; rows[(s,'slope',r['lr'])]=(st.mean(lo[-50:])-st.mean(lo[-150:-100]),st.mean(lo[:20]),st.mean(lo[-50:]))
print('mode lr step: learning mean(sd) forgetting mean(sd) F/L mean')
for key in [('full',1e-4,'300'),('full',3e-4,'300'),('full',1e-3,'300'),('plastic',1e-4,'450'),('plastic',3e-4,'450'),('plastic',1e-3,'450')]:
    v=[rows[(s,)+key] for s in R]; L=[x[0] for x in v];F=[x[1] for x in v]
    print(key,'L %.4f(%.4f) F %.4f(%.4f) F/L %.3f'%(st.mean(L),st.stdev(L),st.mean(F),st.stdev(F),st.mean(f/l for l,f in v)))
print('plastic loss last50 minus [-150:-100] (neg=still falling), first20, last50')
for s in R:
    for lr in (1e-4,3e-4,1e-3): print(s,lr,['%.4f'%x for x in rows[(s,'slope',lr)]])
for s,d in R.items():
    print(s,'probation@0 load',d['expert_growth']['probation']['0.0']['new_expert_load_mean'])
