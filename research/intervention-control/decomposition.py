"""E21. Exact multiplicative decomposition of the radius of an equal-area disk."""
import argparse
from collections import defaultdict
import rotation
from common import jobs, load, path, data, torch, np, read, write, HERE, digest, run_pool
from vision import visual_jobs, load_rgb, folder, bundles
from control import norm, sample
from rotation_summary import COMPARE

DEST = HERE/"results/E21"
FACTORS = ("gain","transport","angle","radius","token","relative_radius","transfer_error","norm_J","alignment")
COUNTS = ("raw_inner","raw_outer","matched_inner","matched_outer")


def decompose(m, s, K, mean):
    """Separate the two final rank-2 features per axis from the head codes."""
    delta = torch.zeros_like(s["donor"],requires_grad=True)
    h = s["h"]
    states = torch.cat((h[:,:3],h[:,3:]+delta[:,None]),1)
    features = m.forward_tail(states)[:,3] @ torch.cat((m.P_x,m.P_y),1)
    J = torch.stack([torch.autograd.grad(features[:,i].sum(),delta,retain_graph=i<3)[0]
                     for i in range(4)],1).reshape(len(h),2,2,64)
    p = s["logits"].softmax(-1)
    derivative = torch.einsum("nab,abr->nar",p*(m.centers-s["a"][...,None]),m.factor_codes())
    gain = norm(derivative)
    V = torch.einsum("nar,nard->nad",derivative/gain[...,None],J)
    torch.testing.assert_close(V*gain[...,None],K,rtol=1e-9,atol=1e-12)
    T = norm(V)
    cosine = (V[:,0]*V[:,1]).sum(1)/T.prod(1)
    angle = (1.-cosine.square())**.25
    radius = torch.linalg.det(K@K.mT)**.25
    token = norm(h[:,3])
    err = norm(mean/gain[...,None]-V)/T
    factors = dict(gain=gain.prod(1).sqrt(),transport=T.prod(1).sqrt(),angle=angle,
                   radius=radius,token=token,relative_radius=radius*token,
                   transfer_error=err.prod(1).sqrt())
    factors["norm_J"] = torch.linalg.matrix_norm(J,ord="fro").prod(1).sqrt()
    factors["alignment"] = factors["transport"]/factors["norm_J"]
    assert (factors["alignment"]<=1.+1.e-12).all()
    check = radius-factors["gain"]*factors["transport"]*angle
    assert float(check.abs().max())<1e-12
    assert all((v>0).all() and torch.isfinite(v).all() for v in factors.values())
    return factors,gain


def inclusion(ref, test):
    """Support ratio over all 2-D output directions via generalized eigenvalues."""
    L = torch.linalg.cholesky(ref@ref.mT)
    s = torch.linalg.svdvals(torch.linalg.solve_triangular(L,test,upper=False))
    # m_test/m_ref > 1.01/.99 for every direction if test is smaller.
    return int((s[:,0]<.99/1.01).sum()), int((s[:,1]>1.01/.99).sum())


def experiments():
    return [("point",jobs(),load,path,data,(("Q0.25","C2"),("Qbase","C2"))),
            ("rgb",visual_jobs(),load_rgb,folder,bundles,(("Q0.25","C2"),)),
            ("rotation",rotation.jobs(),rotation.load,rotation.where,data,COMPARE)]


def tasks():
    return [(kind,split,seed) for kind,js,*_ in experiments()
            for split,seed in sorted({j[:2] for j in js})]


def one(task):
    kind,split,seed = task
    (_,js,loader,loc,get,comparisons), = [t for t in experiments() if t[0]==kind]
    sets = get(split)
    key = dict(suite=kind,split=split,seed=seed)
    heads, group, rows = [],{},[]
    for job in js:
        if job[:2]!=(split,seed):
            continue
        root = loc(job)
        m = loader(job)
        s = sample(m,sets["test"],n=64)
        with np.load(root/"E14.npz") as z:
            K,mean = (torch.tensor(z[k]) for k in ("s_K","s_mean"))
            torch.testing.assert_close(torch.tensor(z["s_truth"]),s["truth"])
        factors,g = decompose(m,s,K,mean)
        geom = {k:float(x.log().mean().exp()) for k,x in factors.items()}
        group[job[2]] = K,g,geom
        heads.append(dict(**key,head=job[2],**geom))
    for h,ref in comparisons:
        Q,g,q = group[h]
        C,d,c = group[ref]
        i,j = inclusion(C,Q)
        u,v = inclusion(C,Q*(d/g)[...,None])
        rows.append(dict(**key,head=h,reference=ref,**{k:q[k]/c[k] for k in FACTORS},
                         raw_inner=i,raw_outer=j,matched_inner=u,matched_outer=v,n=64))
    write(root.parent/"E21_models.csv",heads)
    write(root.parent/"E21_pairs.csv",rows)
    return task


def collect():
    models,pairs,splits,summary = [],[],[],[]
    groups,all_groups = defaultdict(list),defaultdict(list)
    for kind,js,_,loc,*_ in experiments():
        for root in sorted({loc(j).parent for j in js}):
            models.extend(read(root/"E21_models.csv"))
            for row in read(root/"E21_pairs.csv"):
                pairs.append(row)
                groups[kind,row["head"],row["reference"],row["split"]].append(row)
    assert len(models)==252
    write(DEST/"models.csv",models)
    write(DEST/"pairs.csv",pairs)
    for (kind,h,c,d),rs in sorted(groups.items()):
        assert len(rs)==(3 if kind=="point" else 2)
        out = dict(suite=kind,head=h,reference=c,split=d)
        for k in FACTORS:
            out[k]=np.exp(np.log([float(r[k]) for r in rs]).mean())
        for k in (*COUNTS,"n"):
            out[k]=sum(int(r[k]) for r in rs)
        splits.append(out)
        all_groups[kind,h,c].append(out)
    write(DEST/"splits.csv",splits)
    idx = np.random.default_rng(20270102).integers(12,size=(20000,12))
    for (kind,h,c),rs in sorted(all_groups.items()):
        assert len(rs)==12
        out=dict(suite=kind,head=h,reference=c)
        for k in FACTORS:
            log = np.log([r[k] for r in rs])
            out[k]=np.exp(log.mean())
            out[k+"_lo"],out[k+"_hi"]=np.exp(np.quantile(log[idx].mean(1),[.025,.975]))
            out[k+"_smaller"]=int((log<0).sum())
        for k in (*COUNTS,"n"):
            out[k]=sum(r[k] for r in rs)
        assert abs(out["gain"]*out["transport"]*out["angle"]-out["radius"])<1e-10
        assert abs(out["norm_J"]*out["alignment"]-out["transport"])<1e-10
        summary.append(out)
        print(kind,h,c, *(round(out[k],4) for k in FACTORS), *(out[k] for k in (*COUNTS,"n")))
    write(DEST/"summary.csv",summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--collect-only",action="store_true")
    args=parser.parse_args()
    assert digest(HERE/"protocol_decomposition.md")== (HERE/"protocol_decomposition.sha256").read_text().split()[0]
    assert digest(HERE/"protocol_alignment.md")== (HERE/"protocol_alignment.sha256").read_text().split()[0]
    if not args.collect_only:
        run_pool(one,tasks(),args.workers)
    collect()
