import torch
from torch.nn import functional as F

torch.set_num_threads(1)
def seq(q,k,v,a,b,s,reset):
    ys=[]
    for j in range(q.shape[-2]):
        old=s * a[...,j,None,None].masked_fill(reset[:,None,j,None,None],0)
        key=k[...,j,:]
        e=b[...,j,None]*(v[...,j,:]-(old@key.unsqueeze(-1)).squeeze(-1))
        s=old+e.unsqueeze(-1)*key.unsqueeze(-2)
        ys.append((s@q[...,j,:,None]).squeeze(-1))
    return torch.stack(ys,-2),s

def block(q,k,v,a,b,s,reset,c):
    ys=[]
    for st in range(0,q.shape[-2],c):
        Q,K,V=q[...,st:st+c,:],k[...,st:st+c,:],v[...,st:st+c,:]
        A=a[...,st:st+c].masked_fill(reset[:,None,st:st+c],0)
        B=b[...,st:st+c]; n=Q.shape[-2]
        ix=torch.arange(n,device=q.device)
        lower=ix[:,None]>ix[None,:]
        causal=ix[:,None]>=ix[None,:]
        D=torch.where(lower,A.unsqueeze(-1),1.).cumprod(-2)
        prefix=A.cumprod(-1)
        gram=K@K.transpose(-1,-2)
        L=torch.eye(n,dtype=q.dtype,device=q.device)+(B.unsqueeze(-1)*D*gram).masked_fill(~lower,0)
        rhs=B.unsqueeze(-1)*(V-prefix.unsqueeze(-1)*(K@s.transpose(-1,-2)))
        E=torch.linalg.solve_triangular(L,rhs,upper=False,unitriangular=True)
        Y=prefix.unsqueeze(-1)*(Q@s.transpose(-1,-2))+((Q@K.transpose(-1,-2))*D).masked_fill(~causal,0)@E
        s=prefix[...,-1,None,None]*s+E.transpose(-1,-2)@(K*D[...,-1,:,None])
        ys.append(Y)
    return torch.cat(ys,-2),s

def main():
    for dtype in [torch.float64,torch.float32]:
        maxima=[0.,0.,0.]; cases=0
        for seed in range(3):
            for T,dk,dv,c in [(1,4,5,1),(19,8,7,4),(33,16,16,16),(70,16,12,32),(129,64,64,64)]:
                torch.manual_seed(seed)
                q=F.normalize(torch.randn(2,2,T,dk,dtype=dtype),dim=-1);k=F.normalize(torch.randn_like(q),dim=-1)
                v=torch.randn(2,2,T,dv,dtype=dtype);a=torch.rand(2,2,T,dtype=dtype)*.09+.9;b=torch.rand_like(a);s=torch.randn(2,2,dv,dk,dtype=dtype)
                reset=torch.zeros(2,T,dtype=torch.bool);reset[0,T//2]=True;reset[1,0]=True
                inputs=[x.requires_grad_() for x in [q,k,v,a,b,s]]
                y1,s1=seq(*inputs,reset);y2,s2=block(*inputs,reset,c)
                gy=torch.randn_like(y1);gs=torch.randn_like(s1)
                g1=torch.autograd.grad((y1,s1),inputs,(gy,gs));g2=torch.autograd.grad((y2,s2),inputs,(gy,gs))
                vals=[(y1-y2).abs().max().item(),(s1-s2).abs().max().item(),max((u-w).abs().max().item() for u,w in zip(g1,g2))]
                maxima=[max(x,y) for x,y in zip(maxima,vals)];cases+=1
                tol=1e-9 if dtype==torch.float64 else 2e-4
                for u,w in [(y1,y2),(s1,s2),*zip(g1,g2)]:torch.testing.assert_close(u,w,atol=tol,rtol=tol)
        print(dtype, cases, 'max_abs [output,state,gradient]',maxima)
    # isolated tied embedding initialization diagnostic
    for sd in [1.,.02]:
        torch.manual_seed(0);w=torch.randn(8192,256)*sd;ids=torch.arange(256);h=F.rms_norm(w[ids],(256,));logits=h@w.T;loss=F.cross_entropy(logits,ids+1);print('embedding-only',sd,'loss',loss.item(),'self logit mean',logits.diagonal().mean().item(),'log vocab',torch.tensor(8192.).log().item())
if __name__=='__main__':main()
