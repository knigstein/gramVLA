"""E22. Keep clean residual updates on inactive branches, enumerate all subsets."""
import argparse
from collections import defaultdict
from itertools import permutations
from common import torch, np, read, write, load, data, path, run_pool, HERE, digest
from vision import load_rgb, bundles, folder
from control import sample, norm, unit, rel, rms, mv
from choice import tasks

DEST=HERE/"results/E22"
BRANCHES=("attn3","mlp3","attn4","mlp4")
FIELDS=("log_radius","pred","goal","rms","rmse")


class Frozen:
    def __init__(self,model,h):
        self.m=getattr(model,"policy",model)
        self.h=h
        self.clean=[]
        for i in range(4):
            z=self.branch(h,i)
            self.clean.append(z)
            h=h+z
        self.expected=h[:,3]
        self.basis=torch.cat((self.m.P_x,self.m.P_y),1)

    def branch(self,h,i):
        layer=self.m.blocks[2+i//2]
        if i%2:
            return layer.mlp(layer.norm2(h))
        x=layer.norm1(h)
        return layer.attn(x,x,x,need_weights=False)[0]

    def __call__(self,d,mask):
        h=torch.cat((self.h[:,:3],self.h[:,3:]+d[:,None]),1)
        for i,base in enumerate(self.clean):
            h=h+(self.branch(h,i) if mask&(1<<i) else base)
        return h[:,3]

    def jacobian(self,mask,mean=False):
        n=len(self.h)
        x=torch.zeros((1 if mean else n,64),dtype=torch.double,requires_grad=True)
        y=self(x,mask)
        assert float((y.detach()-self.expected).abs().max())<1e-12
        feat=y@self.basis
        proj=feat.mean(0) if mean else feat.sum(0)
        return torch.stack([torch.autograd.grad(proj[i],x,retain_graph=i<3)[0]
                            for i in range(4)],1).reshape(-1,2,2,64)


def shapley(scores):
    vals=np.zeros((4,len(FIELDS)))
    for order in permutations(range(4)):
        mask=0
        for bit in order:
            nxt=mask|(1<<bit)
            vals[bit]+=scores[nxt]-scores[mask]
            mask=nxt
    vals/=24.
    np.testing.assert_allclose(vals.sum(0),scores[-1]-scores[0],rtol=1.e-11,atol=1.e-12)
    return vals


def one(task):
    suite,job=task
    split,seed,head=job
    rgb=suite=="rgb"
    sets=(bundles if rgb else data)(split)
    root=(folder if rgb else path)(job)
    net=(load_rgb if rgb else load)(job)
    s=sample(net,sets["test"],n=64)
    test=Frozen(net,s["h"])
    cal=sets["calibration"]
    training=Frozen(net,net.forward_to(cal.xy.double(),cal.instr))
    p=s["logits"].softmax(-1)
    grad=torch.einsum("nab,abr->nar",p*(net.centers-s["a"][...,None]),net.factor_codes())
    d=2*unit(s["donor"])
    g=.1*s["truth"]
    scores=[]
    for mask in range(16):
        J=test.jacobian(mask)
        Jbar=training.jacobian(mask,True)
        K=(grad[...,None,:]@J).squeeze(-2)
        avg=(grad[...,None,:]@Jbar).squeeze(-2)
        D=test.m.readout(test(d,mask))["action"]-s["a"]
        F=mv(avg,d)
        r=torch.linalg.svdvals(K).log().mean()
        scores.append([float(r),rel(D,F),rel(g,D),rms(D),rms(D-F)])
        if mask==15:
            with np.load(root/"E14.npz") as arc:
                for name,observed in (("s_K",K),("s_mean",avg),("tenth_absolute_swap_y",D)):
                    torch.testing.assert_close(observed,torch.tensor(arc[name]),atol=1.e-11,rtol=1.e-9)
    scores=np.array(scores)
    assert np.isfinite(scores).all()
    key=dict(suite=suite,split=split,seed=seed,head=head)
    write(root/"E22.csv",[dict(**key,mask=i,**dict(zip(FIELDS,v))) for i,v in enumerate(scores)])
    return task


def collect():
    models,by,rows=[],defaultdict(dict),[]
    for suite,j in tasks():
        root=(folder if suite=="rgb" else path)(j)
        block=read(root/"E22.csv")
        assert [int(r["mask"]) for r in block]==list(range(16))
        models.extend(block)
        by[suite,*j[:2]][j[2]]=np.array([[float(r[f]) for f in FIELDS] for r in block])
    write(DEST/"models.csv",models)
    for (suite,split,seed),d in sorted(by.items()):
        a=d["Q0.25"]-d["C2"]
        vals=shapley(a)
        for name,measures in (("base",a[0]),("full",a[15]),*zip(BRANCHES,vals),
                              *(("remove_"+k,a[15]-a[15^(1<<i)]) for i,k in enumerate(BRANCHES))):
            rows.append(dict(suite=suite,split=split,seed=seed,term=name,**dict(zip(FIELDS,measures))))
    write(DEST/"pairs.csv",rows)
    for group,filename in ((("suite","split","term"),"splits"),(("suite","term"),"summary")):
        groups=defaultdict(list)
        for r in rows:
            groups[tuple(r[k] for k in group)].append(r)
        values=[]
        for key,rs in groups.items():
            block=dict(zip(group,key))
            for f in FIELDS:
                arr=np.array([r[f] for r in rs])
                block[f]=arr.mean()
                block[f+"_negative"]=int((arr<0).sum())
            block["n"]=len(rs)
            values.append(block)
        write(DEST/(filename+".csv"),values)
        rows=values


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--collect-only",action="store_true")
    opt=parser.parse_args()
    assert digest(HERE/"protocol_paths.md")== (HERE/"protocol_paths.sha256").read_text().split()[0]
    if not opt.collect_only:
        run_pool(one,tasks(),opt.workers)
    collect()
