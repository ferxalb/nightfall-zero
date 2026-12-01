"""Isolated F1 architecture probe. Not the production module or training data."""
import json, math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from f1_reference import seq, block

torch.set_num_threads(1)

class ProbeModel(nn.Module):
    def __init__(self, d=32, heads=4, vocab=64, experts=4):
        super().__init__(); self.d=d;self.heads=heads;self.experts=experts
        self.emb=nn.Embedding(vocab,d);nn.init.normal_(self.emb.weight,std=.02)
        self.qkv=nn.Linear(d,3*d,bias=False);self.out=nn.Linear(d,d,bias=False)
        self.gates=nn.Linear(d,heads*2);nn.init.zeros_(self.gates.weight)
        with torch.no_grad():self.gates.bias.copy_(torch.tensor([math.log((2**(-1/h))/(1-2**(-1/h))) for h in [8,32,128,512]]+[0.]*4))
        self.n=nn.RMSNorm(d);self.r=nn.Linear(d,experts,bias=False)
        self.e=nn.ModuleList(nn.Sequential(nn.Linear(d,d*2),nn.SiLU(),nn.Linear(d*2,d)) for _ in range(experts))
        self.depth=nn.Parameter(torch.zeros(2,d))
    def temporal(self,x,state,reset,chunk):
        b,t,d=x.shape; h=self.heads; z=self.n(x)
        q,k,v=self.qkv(z).reshape(b,t,3,h,d//h).permute(2,0,3,1,4).unbind(0)
        q,k=[F.normalize(u,dim=-1) for u in [q,k]]
        a,beta=self.gates(z).sigmoid().reshape(b,t,2,h).permute(2,0,3,1).unbind(0)
        s=x.new_zeros(b,h,d//h,d//h) if state is None else state
        y,s=seq(q,k,v,a,beta,s,reset) if chunk is None else block(q,k,v,a,beta,s,reset,chunk)
        return x+self.out(y.transpose(1,2).reshape_as(x)),s
    def forward(self,ids,states=None,reset=None,interleaved=False,chunk=None,probe=False):
        b,t=ids.shape; h=self.emb(ids); states=states if states is not None else [None]*(2 if interleaved else 1)
        reset=torch.zeros(b,t,dtype=torch.bool) if reset is None else reset; new=[]; intermediate=None
        for j in range(2):
            if j==0 or interleaved:
                h,s=self.temporal(h,states[j],reset,chunk);new.append(s)
            z=self.n(h+self.depth[j]); p=self.r(z).softmax(-1); weight,index=p.max(-1)
            # dense reference evaluates all experts, then selects. Not a speed implementation.
            f=torch.stack([expert(z) for expert in self.e],dim=-2)
            f=f.gather(-2,index[...,None,None].expand(b,t,1,self.d)).squeeze(-2)
            h=h+.5*weight[...,None]*f
            if j==0:intermediate=h
        return F.linear(self.n(h),self.emb.weight),new,intermediate

def integration():
    results=[]
    for seed in range(3):
      for inter in [False,True]:
        torch.manual_seed(seed); m=ProbeModel(); ids=torch.randint(0,64,(2,37));reset=torch.zeros_like(ids,dtype=torch.bool);reset[0,17]=True;reset[1,23]=True
        y0,s0,h0=m(ids,reset=reset,interleaved=inter); y1,s1,h1=m(ids,reset=reset,interleaved=inter,chunk=8)
        pairs=[(y0,y1),*zip(s0,s1)]; probe=torch.randn_like(y0)/math.sqrt(y0.numel()); g0=torch.autograd.grad(y0,m.parameters(),probe,retain_graph=True,allow_unused=True);g1=torch.autograd.grad(y1,m.parameters(),probe,allow_unused=True)
        assert all((x is None)==(y is None) for x,y in zip(g0,g1));pairs += [(x,y) for x,y in zip(g0,g1) if x is not None]
        err=max(float((x-y).detach().abs().max()) for x,y in pairs); assert all(torch.allclose(x,y,atol=1e-5,rtol=1e-4) for x,y in pairs)
        with torch.no_grad():
            alt=ids.clone();alt[:,21:]=(alt[:,21:]+1)%64; causal=float((m(alt,reset=reset,interleaved=inter,chunk=8)[0][:,:21]-y1[:,:21]).abs().max()); assert causal<1e-5
            first,carry,_=m(ids[:,:13],reset=reset[:,:13],interleaved=inter,chunk=8); last,carry,_=m(ids[:,13:],carry,reset[:,13:],interleaved=inter,chunk=8);stream=float((torch.cat([first,last],1)-y1).abs().max()); assert stream<1e-5
            iso=float((m(ids[:1],reset=reset[:1],interleaved=inter,chunk=8)[0]-y1[:1]).abs().max());assert iso<1e-5
            doc=float((m(ids[:1,17:],interleaved=inter,chunk=8)[0]-y1[:1,17:]).abs().max());assert doc<1e-5
        # late token gradient through first loop post-expert representation of earlier positions (same document)
        y,s,h=m(ids[:1,:12],interleaved=inter,chunk=8); gr=torch.autograd.grad(y[:,11].square().mean(),h)[0]; earlier=float(gr[:,:11].norm());
        if inter:assert earlier>0
        else:assert earlier==0
        results.append(dict(seed=seed,interleaved=inter,parity_max=err,causal_max=causal,stream_max=stream,isolation_max=iso,document_reset_max=doc,earlier_post_expert_gradient_l2=earlier))
    return results

def selective_write():
    out=[]
    for beta in [0.,.05,.1,.25,.5,1.]:
        torch.manual_seed(17); d=64; B=128; n=128
        k=F.normalize(torch.randn(B,n+1,d),dim=-1);v=F.normalize(torch.randn_like(k),dim=-1); s=v[:,0,:,None]*k[:,0,None,:]
        for j in range(1,n+1):
            key=k[:,j];err=v[:,j]-(s@key[...,None]).squeeze(-1);s=s+beta*err[...,None]*key[:,None,:]
        y=k@s.transpose(-1,-2); alignment=(y*v).sum(-1);sim=F.normalize(y,dim=-1)@v.transpose(-1,-2); hit=(sim.argmax(-1)==torch.arange(n+1))
        out.append(dict(beta=beta,first_alignment=float(alignment[:,0].mean()),last_alignment=float(alignment[:,-1].mean()),new_accuracy=float(hit[:,1:].float().mean()),first_accuracy=float(hit[:,0].float().mean())))
    return out

def structural():
    torch.manual_seed(42); x=torch.randn(8,16); target=torch.randn_like(x); out=[]
    for name,alpha,zero in [('zero_gate_random_branch',0.,False),('zero_gate_zero_branch',0.,True),('one_gate_zero_branch',1.,True)]:
        w=nn.Parameter(torch.zeros(16,16) if zero else torch.randn(16,16)*.1); a=nn.Parameter(torch.tensor(alpha)); y=x+a*(x@w.T);loss=(y-target).square().mean();loss.backward();out.append(dict(case=name,output_change=float((y-x).detach().abs().max()),gate_grad=float(a.grad.abs()),branch_grad=float(w.grad.norm())))
    # prefix-dependent routing: global top-k over time lets a future token displace an earlier one.
    a=torch.tensor([.8,.1,.2]);b=torch.tensor([.8,.1,.9]);
    return dict(growth=out,global_quota_prefix_selected_before=bool(a.argmax()==0),global_quota_prefix_selected_after=bool(b.argmax()==0))

if __name__=='__main__':
    r=dict(integration=integration(),selective_write=selective_write(),structural=structural());Path(__file__).with_name('integration_results.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
