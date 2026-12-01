import json, math, platform, time
from pathlib import Path
import torch
from torch.nn import functional as F
from f1_reference import seq, block

torch.set_num_threads(1)

def parity():
    results=[]
    for seed in range(3):
      for T,c,mode in [(512,32,'multiscale'),(512,64,'multiscale'),(1024,64,'multiscale'),(512,64,'saturated'),(513,64,'reset_heavy')]:
        torch.manual_seed(seed); B,H,D=1,4,64
        q,k=[F.normalize(torch.randn(B,H,T,D),dim=-1) for _ in range(2)]
        v=torch.randn_like(q); a=torch.tensor([2**(-1/h) for h in [8,32,128,512]]).view(1,H,1).expand(B,H,T).clone(); b=torch.rand(B,H,T)
        if mode=='saturated':
            a[:,0]=0; a[:,1]=1; b[:,2]=0; b[:,3]=1
        s=torch.randn(B,H,D,D)*.1; reset=torch.zeros(B,T,dtype=torch.bool);reset[:,T//2]=True
        if mode=='reset_heavy':reset[:,::7]=True
        inputs=[x.requires_grad_() for x in [q,k,v,a,b,s]]
        y0,s0=seq(*inputs,reset);y1,s1=block(*inputs,reset,c)
        gy=torch.randn_like(y0)/math.sqrt(y0.numel());gs=torch.randn_like(s0)/math.sqrt(s0.numel())
        g0=torch.autograd.grad((y0,s0),inputs,(gy,gs));g1=torch.autograd.grad((y1,s1),inputs,(gy,gs))
        pairs=[(y0,y1),(s0,s1),*zip(g0,g1)]
        errors=[float((x-y).detach().abs().max()) for x,y in pairs]
        rel=[float((x-y).detach().norm()/x.detach().norm().clamp_min(1e-12)) for x,y in pairs]
        passed=all(torch.allclose(x,y,atol=2e-4,rtol=2e-4) for x,y in pairs)
        results.append(dict(seed=seed,T=T,chunk=c,mode=mode,errors=errors,relative_l2=rel,passed=passed))
    return results

def recall():
    # No training: random unit keys/values, beta=1, write once, then query stored keys with no additional write or decay.
    # Each point averages 20 independent random key/value dictionaries.
    out=[]
    for d in [16,32,64,128]:
      for n in [8,16,32,64,128,256]:
        torch.manual_seed(2026); k=F.normalize(torch.randn(20,n,d),dim=-1); v=F.normalize(torch.randn(20,n,d),dim=-1); s=torch.zeros(20,d,d)
        for j in range(n):
            key=k[:,j]; err=v[:,j]-(s@key.unsqueeze(-1)).squeeze(-1); s=s+err.unsqueeze(-1)*key.unsqueeze(-2)
        y=k@s.transpose(-1,-2); sim=F.normalize(y,dim=-1)@v.transpose(-1,-2); correct=sim.argmax(-1)==torch.arange(n)
        out.append(dict(dim=d,items=n,accuracy=float(correct.float().mean()),first_quarter=float(correct[:,:max(1,n//4)].float().mean()),last_quarter=float(correct[:,-max(1,n//4):].float().mean()),mean_cos=float(F.cosine_similarity(y,v,dim=-1).mean())))
    return out

def retention():
    # orthogonal versus interfering writes; fixed query of first key, no model training
    out=[]
    for h in [1,8,32,128,512,None]:
      torch.manual_seed(17); d=64; B=128; k0=F.normalize(torch.randn(B,d),dim=-1); v0=F.normalize(torch.randn(B,d),dim=-1)
      S=v0.unsqueeze(-1)*k0.unsqueeze(-2); a=1. if h is None else 2**(-1/h)
      for j in range(1,513):
        key=F.normalize(torch.randn(B,d),dim=-1); val=F.normalize(torch.randn(B,d),dim=-1); old=a*S; S=old+(val-(old@key.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1)*key.unsqueeze(-2)
        if j in [8,32,128,512]:
          y=(S@k0.unsqueeze(-1)).squeeze(-1); out.append(dict(half_life=h,lag=j,alignment=float((y*v0).sum(-1).mean()),cosine=float(F.cosine_similarity(y,v0,dim=-1).mean()),decay_only=a**j))
    return out

def growth():
    # Top-1 uses unnormalized selected softmax probability. A finite new logit changes old mass even when never selected.
    torch.manual_seed(7); logits=torch.randn(1024,8); old=logits.softmax(-1); new=torch.cat([logits,torch.full((1024,1),-4.)],-1).softmax(-1); masked=torch.cat([logits,torch.full((1024,1),-torch.inf)],-1).softmax(-1)
    a=torch.randn(16,256); b=torch.randn(256,16); x=torch.randn(32,256); a2=torch.cat([a,torch.randn(8,256)],0); b2=torch.cat([b,torch.zeros(256,8)],1); y=x@a.T@b.T; y2=x@a2.T@b2.T
    return dict(new_expert_selected=int((new.argmax(-1)==8).sum()),finite_logit_probability_max_delta=float((old-new[:,:8]).abs().max()),masked_probability_max_delta=float((old-masked[:,:8]).abs().max()),rank_expansion_max_delta=float((y-y2).abs().max()),rank_expansion_rel_l2=float((y-y2).norm()/y.norm()))

if __name__=='__main__':
    start=time.perf_counter(); result={'environment':{'python':platform.python_version(),'torch':torch.__version__,'cuda':torch.cuda.is_available(),'threads':torch.get_num_threads()},'parity':parity(),'recall':recall(),'retention':retention(),'growth':growth()}; result['elapsed_s']=time.perf_counter()-start
    Path(__file__).with_name('results.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps({'parity_pass':sum(x['passed'] for x in result['parity']),'parity_n':len(result['parity']),'max_abs': [max(x['errors'][i] for x in result['parity']) for i in range(8)],'max_rel_l2':[max(x['relative_l2'][i] for x in result['parity']) for i in range(8)],'recall':[x for x in result['recall'] if x['dim']==64],'retention':[x for x in result['retention'] if x['lag'] in [128,512]],'growth':result['growth'],'elapsed_s':result['elapsed_s']},indent=2))
