"""Full-width F1 candidate with F0-style SwiGLU/plastic experts; isolated CPU probe."""
import json, math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from integration_probe import ProbeModel

torch.set_num_threads(1)
class Expert(nn.Module):
    def __init__(self,d=256,hidden=512,rank=16):
        super().__init__();self.gate=nn.Linear(d,hidden,bias=False);self.up=nn.Linear(d,hidden,bias=False);self.down=nn.Linear(hidden,d,bias=False);self.a=nn.Linear(d,rank,bias=False);self.b=nn.Linear(rank,d,bias=False);nn.init.zeros_(self.b.weight)
    def forward(self,x):return self.down(F.silu(self.gate(x))*self.up(x))+self.b(self.a(x))
class Full(ProbeModel):
    def __init__(self):
        # Avoid constructing then discarding generic experts.
        nn.Module.__init__(self); d=256;self.d=d;self.heads=4;self.experts=8
        self.emb=nn.Embedding(8192,d);nn.init.normal_(self.emb.weight,std=.02);self.qkv=nn.Linear(d,3*d,bias=False);self.out=nn.Linear(d,d,bias=False);self.gates=nn.Linear(d,8);nn.init.zeros_(self.gates.weight)
        with torch.no_grad():self.gates.bias.copy_(torch.tensor([math.log((2**(-1/h))/(1-2**(-1/h))) for h in [8,32,128,512]]+[0.]*4))
        self.n=nn.RMSNorm(d);self.temporal_norm=nn.RMSNorm(d);self.final_norm=nn.RMSNorm(d);self.r=nn.Linear(d,8,bias=False);self.e=nn.ModuleList(Expert() for _ in range(8));self.depth=nn.Parameter(torch.zeros(2,d))
    def forward(self,ids,states=None,reset=None,interleaved=False,chunk=None):
        b,t=ids.shape;h=self.emb(ids);states=states if states is not None else [None]*(2 if interleaved else 1);reset=torch.zeros(b,t,dtype=torch.bool) if reset is None else reset;new=[]
        for j in range(2):
            if j==0 or interleaved:
                h,s=self.temporal(h,states[j],reset,chunk);new.append(s)
            z=self.n(h+self.depth[j]).reshape(-1,self.d);p=self.r(z).float().softmax(-1);w,idx=p.max(-1);out=torch.zeros_like(z)
            for i,e in enumerate(self.e):
                rows=(idx==i).nonzero(as_tuple=True)[0]
                if rows.numel():out=out.index_copy(0,rows,w[rows,None]*e(z[rows]))
            h=h+out.reshape_as(h)*.5
            if j==0:inter=h
        return F.linear(self.final_norm(h),self.emb.weight),new,inter
    def temporal(self,x,state,reset,chunk):
        # Use the separate temporal norm like the real F0 code.
        from f1_reference import seq,block
        b,t,d=x.shape;h=self.heads;z=self.temporal_norm(x)
        q,k,v=self.qkv(z).reshape(b,t,3,h,d//h).permute(2,0,3,1,4).unbind(0);q,k=[F.normalize(u,dim=-1,eps=1e-6) for u in [q,k]]
        a,beta=self.gates(z).sigmoid().reshape(b,t,2,h).permute(2,0,3,1).unbind(0);s=x.new_zeros(b,h,d//h,d//h) if state is None else state
        y,s=seq(q,k,v,a,beta,s,reset) if chunk is None else block(q,k,v,a,beta,s,reset,chunk)
        return x+self.out(y.transpose(1,2).reshape_as(x)),s

def run():
    out=[]
    for seed in range(3):
        torch.manual_seed(seed);m=Full();ids=torch.randint(0,8192,(1,19));reset=torch.zeros_like(ids,dtype=torch.bool);reset[:,11]=True
        for inter in [False,True]:
            y,s,h=m(ids,reset=reset,interleaved=inter);y2,s2,h2=m(ids,reset=reset,interleaved=inter,chunk=8); probe=torch.randn_like(y)/math.sqrt(y.numel());g=torch.autograd.grad(y,m.parameters(),probe,allow_unused=True);g2=torch.autograd.grad(y2,m.parameters(),probe,allow_unused=True)
            assert all((a is None)==(b is None) for a,b in zip(g,g2));pairs=[(y,y2),*zip(s,s2),*((a,b) for a,b in zip(g,g2) if a is not None)];assert all(torch.allclose(a,b,atol=2e-5,rtol=2e-4) for a,b in pairs)
            with torch.no_grad():
                alt=ids.clone();alt[:,10:]=(alt[:,10:]+1)%8192;causal=float((m(alt,reset=reset,interleaved=inter,chunk=8)[0][:,:10]-y2[:,:10]).abs().max());first,carry,_=m(ids[:,:7],reset=reset[:,:7],interleaved=inter,chunk=8);last,carry,_=m(ids[:,7:],carry,reset[:,7:],interleaved=inter,chunk=8);stream=float((torch.cat([first,last],1)-y2).abs().max());doc=float((m(ids[:,11:],interleaved=inter,chunk=8)[0]-y2[:,11:]).abs().max());assert max(causal,stream,doc)<2e-5
            pred,_,h=m(ids[:,:10],interleaved=inter,chunk=8);grad=torch.autograd.grad(pred[:,-1].square().mean(),h)[0];earlier=float(grad[:,:-1].norm());assert (earlier>0) if inter else earlier==0
            out.append(dict(seed=seed,interleaved=inter,params=sum(p.numel() for p in m.parameters()),output_max=float((y-y2).detach().abs().max()),state_max=max(float((a-b).detach().abs().max()) for a,b in zip(s,s2)),grad_max=max(float((a-b).detach().abs().max()) for a,b in zip(g,g2) if a is not None),causal_max=causal,stream_max=stream,reset_max=doc,earlier_gradient_l2=earlier))
    return out
if __name__=='__main__':
    result=run();Path(__file__).with_name('faithful_results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
