"""E20. Uniform remainder over a finite 64-D input ball. Real-arithmetic
inequalities evaluated in FP64, with no floating point certification."""
import argparse
import math
from collections import defaultdict
import torch.nn.functional as F
from common import HERE, torch, np, read, write, load, data, path, digest, run_pool
from vision import bundles, folder, load_rgb
from control import sample, calibration, Tail, norm, unit, mv, linear_ball, refine
from limit import todo

DEST = HERE/"results/E20"
RADII = (.001,.01,.1,2.)


def op(a):
    return torch.linalg.matrix_norm(a,ord=2)


def ln(layer, x, A, e, b):
    """Return center, differential and scalar error per token."""
    w = x.shape[-1]
    z = x-x.mean(-1,keepdim=True)
    r = (z.square().sum(-1)+w*layer.eps).sqrt()
    u = z/r[...,None]
    gain = w**.5 * layer.weight
    C = A-A.mean(-2,keepdim=True)
    proj = C-u[...,None]*(u[...,None,:]@C)
    J = proj * gain[:,None] / r[...,None,None]
    tau = op(A)*b+e
    low = r-tau
    error = gain.abs().max()*(e/r+tau.square()/3**.5/low.square())
    error = torch.where(low>0.,error,torch.inf)
    return layer(x),J,error


def qkv(layer,x,A,e,b):
    n,t,w = x.shape
    h = layer.num_heads
    d = w//h
    out=[]
    for W,bias in zip(layer.in_proj_weight.chunk(3),layer.in_proj_bias.chunk(3)):
        value=F.linear(x,W,bias).reshape(n,t,h,d).transpose(1,2)
        J=(W@A).reshape(n,t,h,d,w).transpose(1,2)
        err=op(W.reshape(h,d,w))[None,:,None]*e[:,None,:]
        out.append((value,J,err,b*op(J)+err))
    return out


def exp_rest(t):
    return .5*t.square()*t.exp()


def attention(layer,x,A,e,b):
    (q,Q,eq,tq),(k,K,ek,tk),(v,V,ev,tv)=qkv(layer,x,A,e,b)
    d=q.shape[-1]
    scale=d**-.5
    score=(q@k.mT)*scale
    J=(torch.einsum("bhidu,bhjd->bhiju",Q,k)+
       torch.einsum("bhid,bhjdu->bhiju",q,K))*scale
    err=(eq[...,None]*norm(k)[:,:,None,:]+norm(q)[...,None]*ek[:,:,None,:]
         +tq[...,None]*tk[:,:,None,:])*scale
    p=score.softmax(-1)
    J=J-(p[...,None]*J).sum(-2,keepdim=True)
    # Absolute coefficients of I - 1 p^T applied to the coordinate error bounds.
    other=1.-torch.eye(p.shape[-1],dtype=p.dtype)
    err=(1.-p)*err+(p*err)@other
    tau=b*norm(J)+err
    R=exp_rest(tau)
    dp=p[...,None]*J
    ep=p*(err+R+(1.+tau)*(p*R).sum(-1,keepdim=True))
    tp=b*norm(dp)+ep
    y=p@v
    Y=torch.einsum("bhij,bhjdu->bhidu",p,V)+torch.einsum("bhiju,bhjd->bhidu",dp,v)
    gap=norm(v[:,:,None]-y[:,:,:,None])
    ey=(p*ev[:,:,None]+ep*gap+tp*tv[:,:,None]).sum(-1)
    n,h,t,d=y.shape
    out=layer.out_proj
    return (out(y.transpose(1,2).reshape(n,t,h*d)),
            out.weight@Y.transpose(1,2).reshape(n,t,h*d,-1),
            op(out.weight)*norm(ey.transpose(1,2)))


def mlp(layer,x,A,e,b):
    W,T=layer[0].weight,layer[2].weight
    z=layer[0](x)
    J=W@A
    derivative=torch.special.ndtr(z)+z*torch.exp(-.5*z.square())/math.sqrt(2*math.pi)
    P=(T*derivative[...,None,:])@W
    tau=b*norm(J)+norm(W)*e[...,None]
    # Half of sup |GELU''| is 1/sqrt(2*pi). Take the tighter of two bounds.
    r1=norm(tau.square())
    r2=tau.amax(-1)*(b*op(J)+op(W)*e)
    rest=op(P)*e+op(T)*torch.minimum(r1,r2)/math.sqrt(2*math.pi)
    return layer(x),P@A,rest


def output(m,x,A,e,b):
    logits=m.readout(x)["logits"]
    p=logits.softmax(-1)
    mean=p@m.centers
    weight=m.factor_codes()@torch.stack((m.P_x.T,m.P_y.T))
    W=weight[None]-torch.einsum("nai,aid->nad",p,weight)[:,:,None,:]
    J=W@A[:,None]
    t=b*norm(J)+norm(W)*e[:,None,None]
    R=exp_rest(t)
    v=p*(m.centers-mean[...,None])
    M=torch.einsum("nai,naid->nad",v,W)
    K=M@A
    error=norm(M)*e[:,None]+(v.abs()*R).sum(-1)+b*norm(K)*(p*R).sum(-1)
    # Unbounded / overflowed enclosures carry no evidence.
    error=torch.where(torch.isfinite(error),error,torch.inf)
    return mean,K,error


def propagate(model,h,b):
    m=getattr(model,"policy",model)
    x=h
    n,t,w=h.shape
    A=torch.zeros(n,t,w,w,dtype=h.dtype)
    A[:,3]=torch.eye(w,dtype=h.dtype)
    e=torch.zeros(n,t,dtype=h.dtype)
    for layer in m.blocks[2:]:
        y,J,r=attention(layer.attn,*ln(layer.norm1,x,A,e,b),b)
        x,A,e=x+y,A+J,e+r
        y,J,r=mlp(layer.mlp,*ln(layer.norm2,x,A,e,b),b)
        x,A,e=x+y,A+J,e+r
    return output(m,x[:,3],A[:,3],e[:,3],b)


def support(K,g,b,error):
    # For any unit u, inf ||g-D|| >= u'g - b ||K'u|| - sum |u_i| error_i.
    z=linear_ball(K,g,torch.full_like(g[:,0],b))
    rem=g-mv(K,z)
    u=unit(rem)
    raw=(u*g).sum(-1)-b*norm(mv(K.mT,u))
    assert (raw<=norm(rem)+1.e-12).all()
    cost=(u.abs()*error).sum(-1)
    low=torch.where(torch.isfinite(cost),(raw-cost).clamp_min(0),0.)
    return low,z


def one(task):
    suite,split,seed=task
    v=suite=="rgb"
    sets=(bundles if v else data)(split)
    tails=[]
    for head in ("C2","Q0.25"):
        job=split,seed,head
        m=(load_rgb if v else load)(job)
        s=sample(m,sets["test"],n=64)
        t=Tail(m,s,calibration(m,sets["calibration"]))
        tails.append((t,t.grad(t.zero)[1]))
    (c,Kc),(q,Kq)=tails
    root=(folder if v else path)(job).parent
    rng=torch.Generator().manual_seed(63000+seed)
    out,arrays=[],{}
    for b in RADII:
        a,K,E=propagate(q.m,q.s["h"],b)
        assert (a-q.a).abs().max()<1e-10 and (K-Kq).abs().max()<1e-10
        got=[]
        for t in (c,q):
            y=t(b*t.swap)
            p=t.predicted(b*t.swap)[0]
            ae=norm(p-y)
            got.append((ae,ae/norm(y).clamp_min(1e-14)))
        win=(got[1][0]<got[0][0])&(got[1][1]<got[0][1])
        rad=torch.full_like(q.length,b)
        probes=[b*q.swap,-b*q.swap]
        probes.extend(b*unit(torch.randn(K.shape[0],K.shape[-1],dtype=K.dtype,generator=rng)) for _ in range(4))
        scales=(.005,.01,.02) if b!=2 else ("tenth",)
        for scale in scales:
            g=.1*q.s["truth"] if b==2 else b*scale*unit(q.s["truth"])
            low,z=support(K,g,b,E)
            probes.append(z)
            if b==2:
                h=torch.tensor(np.load(root/"C2/E14.npz")["tenth_absolute_search_x"])
                probes.append(torch.tensor(np.load(root/"Q0.25/E14.npz")["tenth_absolute_search_x"]))
            else:
                start=linear_ball(Kc,g,rad)
                h,_=refine(c,g,rad,(start,c(start)),rounds=3)
            # Keep numerical evaluations within the prescribed closed ball.
            h=h*((1-1e-12)*b/norm(h).clamp_min(1e-30)).clamp(max=1.)[:,None]
            assert (norm(h)<=b).all()
            high=norm(c(h)-g)
            diff=(low-high)/norm(g)
            good=diff>.01
            fields=dict(lower=low/norm(g),upper=high/norm(g),gap=diff,better=win,
                        errors=E,x_c=h)
            for name,value in fields.items():
                arrays[f"{b}_{scale}_{name}"]=value.numpy()
            for x in probes:
                assert (norm(x)<=b+1e-10).all()
                y=q(x)
                assert ((y-mv(K,x)).abs()<=E+1e-11).all()
                assert (norm(y-g)>=low-1.e-11).all()
            out.append(dict(suite=suite,split=split,seed=seed,b=b,scale=scale,n=len(g),
                            finite=int(torch.isfinite(E).all(1).sum()),nonzero=int((low>0).sum()),
                            separated=int(good.sum()),better=int(win.sum()),joint=int((good&win).sum()),
                            lower_rms=float(low.norm()/g.norm()),upper_rms=float(high.norm()/g.norm()),
                            gap_median=float(torch.quantile(diff,.5)),dK=float((K-Kq).abs().max()),
                            center=float((a-q.a).abs().max())))
    np.savez_compressed(root/"E20.npz",**arrays)
    write(root/"E20.csv",out)
    return task


def collect():
    rows=[]
    groups=defaultdict(list)
    for suite in ("point","rgb"):
        for _,split,seed in todo(suite):
            root=(folder if suite=="rgb" else path)((split,seed,"C2")).parent
            block=read(root/"E20.csv")
            assert len(block)==10
            rows.extend(block)
            for r in block:
                groups[suite,r["b"],r["scale"]].append(r)
    write(DEST/"splits.csv",rows)
    summary=[]
    for (suite,b,k),bs in groups.items():
        assert len(bs)==12
        rec=dict(suite=suite,b=b,scale=k)
        for col in ("finite","nonzero","separated","better","joint"):
            arr=np.array([int(r[col]) for r in bs])
            rec[col]=np.median(arr)/64
            rec[col+"_count"]=arr.sum()
        for col in ("lower_rms","upper_rms","gap_median"):
            rec[col]=np.median([float(r[col]) for r in bs])
        rec["aggregate_wins"]=sum(float(r["lower_rms"])>float(r["upper_rms"])+.01 for r in bs)
        summary.append(rec)
    write(DEST/"summary.csv",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--first",action="store_true")
    args=p.parse_args()
    assert digest(HERE/"protocol_remainder.md")== (HERE/"protocol_remainder.sha256").read_text().split()[0]
    if args.first:
        print(one(todo("point")[0]))
    else:
        run_pool(one,todo("point")+todo("rgb"),args.workers)
        collect()
