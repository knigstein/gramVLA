"""E17. Independent search challenger and small-budget conditions on frozen networks."""
import argparse
from collections import defaultdict
from common import HERE, jobs, data, load, path, np, torch, write, read, run_pool, digest
from vision import visual_jobs, folder, load_rgb, bundles
from control import Tail, sample, norm, mv, rel, unit, refine, linear_ball


def project(x,b):
    return x * (b/norm(x).clamp_min(1e-20)).clamp(max=1)[:,None]


def gradient(t, x, g):
    y, K = t.grad(x)
    # Largest eigenvalue of K K' in closed form for the two action axes.
    a,d = K.square().sum(-1).unbind(-1)
    c = (K[:,0]*K[:,1]).sum(-1)
    lipschitz = .5*(a+d + ((a-d).square()+4*c.square()).sqrt())
    return y, mv(K.mT,g-y) / lipschitz.clamp_min(1e-18)[:,None]


def search(t, starts, g, b):
    x = starts
    for _ in range(25):
        y, v = gradient(t, x, g)
        best = norm(y-g)
        left = torch.arange(len(y))
        updated = x.clone()
        for trial in range(5):
            if len(left)==0:
                break
            z = project(x[left]+v[left]*(.5**trial),b[left])
            h = t.s["h"][left]
            state = torch.cat((h[:,:3], h[:,3:]+z[:,None]), dim=1)
            u = t.m.forward_from(state)["action"]-t.a[left]
            ok = norm(u-g[left]) < best[left]
            updated[left[ok]]=z[ok]
            left = left[~ok]
        x = updated
    assert (norm(x)<=b+1.e-10).all()
    y, v = gradient(t, x, g)
    return x, y, norm(project(x+v,b)-x)/b


def challenger(t, key, archive, generator):
    rows=[]
    expanded={k:v.repeat((5,)+(1,)*(v.ndim-1)) if isinstance(v,torch.Tensor) else v
              for k,v in t.s.items()}
    big=Tail(t.m,expanded,t.j)
    g=.1*t.s["truth"]
    out = {}
    for name,b in (("absolute",torch.full_like(t.length,2.)), ("relative",.05*t.length)):
        prev = torch.tensor(archive[f"tenth_{name}_search_x"])
        old, grad = gradient(t, prev, g)
        torch.testing.assert_close(old,torch.tensor(archive[f"tenth_{name}_search_y"]))
        old_pg = norm(project(prev+grad,b)-prev)/b
        random = [b[:,None]*unit(torch.randn(prev.shape, dtype=torch.double, generator=generator))
                  for _ in range(2)]
        starts = torch.cat((prev,t.zero,*random,-.5*b[:,None]*t.swap),0)
        x,y,pg = search(big,starts,g.repeat(5,1),b.repeat(5))
        gap = norm(y-g.repeat(5,1)).view(5,-1)
        idx = gap.argmin(0)*len(g)+torch.arange(len(g))
        best=y[idx]
        torch.testing.assert_close(t(x[idx]),best,rtol=1e-10,atol=1.e-12)
        assert (norm(best-g)<=norm(old-g)+1.e-10).all()
        r=rel(g,best)/rel(g,old)
        rows.append(dict(**key, budget=name, prev_gap=rel(g,old), new_gap=rel(g,best),
                         ratio=r, gain_over_1=int(r<.99), old_pg_max=float(old_pg.max()),
                         new_pg_max=float(pg[idx].max()), old_pg_p90=float(old_pg.quantile(.9)),
                         new_pg_p90=float(pg[idx].quantile(.9)),
                         success=float((norm(best-g)<=.1*norm(g)).double().mean())))
        out[name+"_x"]=x[idx].numpy()
        out[name+"_y"]=best.numpy()
    return rows,out


def differential(t, K, key):
    u=unit(t.s["truth"])
    pinv=torch.linalg.pinv(K)
    assert (torch.linalg.svdvals(K)[:,-1]>1.e-8).all()
    cost=norm(mv(pinv,u))
    slope=mv(K,t.swap)
    forecast=mv(t.mean,t.swap)
    finite=(t(.0001*t.swap)-t(-.0001*t.swap))/.0002
    error=rel(slope,finite)
    assert error<1.e-6
    rows=[]
    # Two separate denominators. Relative setup rescales both the measured
    # derivative and its forecast by ||h|| per scene.
    for budget,scales,amount in (("absolute",(.005,.01,.02),torch.ones_like(t.length)),
                                 ("relative",(.125,.25,.5),t.length)):
        diff=norm(slope-forecast)*amount
        relative=diff/(norm(slope)*amount).clamp_min(1e-14)
        for scale in scales:
            effort=cost*scale/amount
            x=linear_ball(K,scale*u,amount)
            response=mv(K,x)
            gap=norm(response-scale*u)/scale
            # Finite check at b=.01 for the absolute cases only.
            extras={}
            if budget=="absolute":
                h=.01*x
                g=.01*scale*u
                _,y=refine(t,g,.01*amount,(h,t(h)),rounds=3)
                extras["finite"]=norm(y-g)/(.01*scale)
            rows.append((dict(**key,budget=budget,scale=scale,fd_error=error),
                         dict(cost=effort,gap=gap,ae=diff,relative=relative,**extras)))
    return rows


def one(pair):
    suite,split,seed = pair
    v=suite=="rgb"
    sim=(bundles if v else data)(split)
    collect, checks, fields=[],[],{}
    generator=torch.Generator().manual_seed(93800+seed)
    for head in (("C2","Q0.25") if v else ("C2","Q0.25","Qbase")):
        job=split,seed,head
        key=dict(suite=suite,split=split,seed=seed,head=head)
        root=(folder if v else path)(job)
        model=(load_rgb if v else load)(job)
        s=sample(model,sim["test"],n=64)
        t=Tail(model,s,torch.zeros((2,33,64),dtype=torch.double))
        _,K=t.grad(t.zero)
        with np.load(root/"E14.npz") as arc:
            torch.testing.assert_close(K,torch.tensor(arc["s_K"]))
            t.mean=torch.tensor(arc["s_mean"])
            # Replay the same random directions for all heads within a pair.
            generator.manual_seed(93800+seed)
            res, probes=challenger(t,key,arc,generator)
        checks.extend(res)
        fields[head]=differential(t,K,key)
        for attrs, block in fields[head]:
            for k,val in block.items():
                probes[f"{attrs['budget']}_{attrs['scale']}_{k}"]=val.numpy()
        np.savez_compressed(root/"E17.npz",**probes)
    for h in list(fields)[1:]:
        for (attr,c),(key,q) in zip(fields["C2"],fields[h]):
            assert key["budget"]==attr["budget"] and key["scale"]==attr["scale"]
            forward=(c["cost"]<.99)&(q["cost"]>1.01)
            reverse=(q["cost"]<.99)&(c["cost"]>1.01)
            pred=(q["ae"]<c["ae"])&(q["relative"]<c["relative"])
            out=dict(**key,n=len(pred), fd_C=attr["fd_error"], forward=int(forward.sum()),
                     reverse=int(reverse.sum()),both_pred=int(pred.sum()),joint=int((pred&forward).sum()),
                     C_reach=int((c["cost"]<.99).sum()), Q_reach=int((q["cost"]<.99).sum()),
                     C_error=float(c["gap"].square().mean().sqrt()),Q_error=float(q["gap"].square().mean().sqrt()))
            out.update(finite_support="",C_finite="",Q_finite="")
            if "finite" in c:
                small=(c["finite"]<1.e-5)&(q["finite"]>.001)
                out.update(finite_support=int((forward&small).sum()),
                           C_finite=float(c["finite"].square().mean().sqrt()),
                           Q_finite=float(q["finite"].square().mean().sqrt()))
            collect.append(out)
    write(root.parent/"E17.csv",collect)
    write(root.parent/"check_search.csv",checks)
    return pair


def todo(suite):
    return [(suite,1301+i,241+3*i) if suite=="point" else (suite,1601+i,341+2*i)
            for i in range(12)]


def collect(suite):
    allrows, sr = [], []
    for _,split,seed in todo(suite):
        root=(folder if suite=="rgb" else path)((split,seed,"C2")).parent
        allrows.extend(read(root/"E17.csv"))
        sr.extend(read(root/"check_search.csv"))
    dest=HERE/"results/E17"/suite
    write(dest/"splits.csv",allrows)
    write(dest/"search.csv",sr)
    grouped=defaultdict(list)
    for r in allrows:
        grouped[r["head"],r["budget"],r["scale"]].append(r)
    summary=[]
    for (h,b,s),rows in grouped.items():
        assert len(rows)==12
        out=dict(head=h,budget=b,scale=s)
        for f in ("forward","reverse","both_pred","joint","C_reach","Q_reach"):
            a=np.array([int(r[f]) for r in rows])
            out[f]=np.median(a)/64
            out[f+"_total"]=a.sum()
        for f in ("C_error","Q_error"):
            out[f]=np.median([float(r[f]) for r in rows])
        out["finite_support_total"]=sum(int(r["finite_support"]) for r in rows) if b=="absolute" else ""
        summary.append(out)
    write(dest/"summary.csv",summary)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("suite",choices=("point","rgb"))
    p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    assert digest(HERE/"protocol_local_limit.md")== (HERE/"protocol_local_limit.sha256").read_text().split()[0]
    run_pool(one,todo(args.suite),args.workers)
    collect(args.suite)
