"""E19 independent check of trained readouts, E13 interventions, E14 search and gates."""
import argparse
import csv
from hashlib import sha256
from math import cos, sin, pi, sqrt
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from local import TOY, Net, generate_bundles, norm, np, torch
from verify_new import Network, Probe, read, rms, frac

if not __debug__:
    raise RuntimeError("Use Python without -O.")

ROOT = TOY / "runs/intervention_control/E19"
HEADS = ("R0","R45","R90","U0")
ANGLES = dict(R0=0.,R45=pi/4,R90=pi/2,U0=0.)
PAIRS = (("R90","R45"),("R0","R90"),("U0","R90"),("U0","R0"))
FIELDS = ("pred","rmse","goal","search","mae","rms")
BUDGETS = (("abs2","absolute"),("rel05","relative"))


def save(file,rows):
    with (HERE/file).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def checked(x,y,tol=1.e-9):
    if isinstance(x,torch.Tensor):
        y=torch.as_tensor(y,dtype=x.dtype)
        assert x.shape==y.shape
        error=float((x-y).abs().max())
    else:
        error=abs(float(x)-float(y))
    assert error<tol,(error,tol)
    return error


class Rotation(Network):
    def __init__(self,folder,split,seed,head):
        Net.__init__(self,folder,(split,seed,head+"_open"))
        digest=sha256((HERE.parents[1]/"protocol_rotation.md").read_bytes()).hexdigest()
        assert self.meta["protocol"]==digest
        self.folder=folder
        self.ids=dict(split=split,seed=seed,head=head)


def center(x):
    return x-x.mean(0)


def geometry(nets):
    a=torch.arange(-16,17,dtype=torch.double)/16
    e=(a.square()-17/48)*sqrt(768/217)
    c2=torch.stack((-(a*pi/2).sin(),(a*pi/2).cos()),1)/sqrt(1.+.5**2+.25**2)
    scale=center(c2).norm()/(sqrt(5)*a.norm())
    basis=torch.stack((a,e),1)/a.norm()
    codes={h:center(net.codes) for h,net in nets.items()}
    gram=codes["R0"]@codes["R0"].T
    assert torch.equal(codes["U0"][:,0],-codes["R0"][:,1])
    assert torch.equal(codes["U0"][:,1],codes["R0"][:,0])
    assert torch.equal(codes["R90"][:,0],2*codes["U0"][:,0])
    assert torch.equal(2*codes["R90"][:,1],codes["U0"][:,1])
    rows=[]
    for head,H in codes.items():
        theta=ANGLES[head]
        reference=(2*(cos(theta)*a-sin(theta)*e),sin(theta)*a+cos(theta)*e)
        if head=="U0":
            reference=(-e,2*a)
        expected=torch.stack(reference,1)*scale
        err=checked(nets[head].codes,expected,5.e-7)
        q,_=torch.linalg.qr(H)
        projector=float((q@q.T-basis@basis.T).norm())
        assert projector<5.e-7
        spectrum=torch.linalg.eigvalsh(H.T@H).sqrt().flip(0)
        checked(spectrum,torch.tensor(nets[head].meta["spectrum"],dtype=torch.double))
        target=torch.tensor([2.,1.],dtype=torch.double)*a.norm()*scale
        spec_error=checked(spectrum,target,5.e-7)
        gram_change=float((gram-H@H.T).norm()/gram.norm())
        gram_error=checked(gram_change,3*sqrt(2/17)*abs(sin(theta)),5.e-7)
        rows.append(dict(**nets[head].ids,code_error=err,projector_error=projector,
                         spectrum_error=spec_error,gram_change=gram_change,gram_error=gram_error))
    return rows


def assess(net,sets):
    cal=net.prefix(sets["calibration"])
    transfer=net.transfer(cal)
    test=sets["test"]
    h=net.prefix(test)
    selected=h[::2]
    probe=Probe(net,selected,transfer)
    small=Probe(net,selected[:64],transfer)
    patch=h[1::2,3]-h[::2,3]
    unit=patch/norm(patch)[:,None]
    truth=test.action.double()
    g=.1*(truth[1::2]-truth[::2])
    mae=float((net.action(h,0.)-truth).abs().mean())
    d13={r["budget"]:r for r in read(net.folder/"E13.csv") if r["direction"]=="AB"}
    d14={r["budget"]:r for r in read(net.folder/"E14.csv")
         if r["target"]=="tenth" and r["method"]=="search"}
    rows=[]
    with np.load(net.folder/"E13.npz") as a,np.load(net.folder/"E14.npz") as b:
        kerr=checked(small.jac(),b["s_K"])
        meanerr=checked(small.Khat,b["s_mean"])
        checked(test.scene_id[:128:2],b["s_ids"])
        for code,name in BUDGETS:
            radius=.05*probe.scale if code=="rel05" else torch.full_like(probe.scale,2.)
            x=unit*radius[:,None]
            forecast,_=probe.approx(x)
            y=probe.act(x)
            for key,data in (("goal",g),("size",radius)):
                checked(data,a[f"AB_{code}_{key}"])
            f_error=checked(forecast,a[f"AB_{code}_pred"])
            y_error=checked(y,a[f"AB_{code}_actual"])
            values=dict(pred=frac(y-forecast,y),rmse=rms(y-forecast),goal=frac(y-g,g),mae=mae,rms=rms(y))
            csv_error=max(checked(v,d13[code][k]) for k,v in values.items())
            prefix="tenth_"+name
            checked(g[:64],b[prefix+"_target"])
            checked(radius[:64],b[prefix+"_budget"])
            edit=torch.from_numpy(b[prefix+"_search_x"])
            excess=float((norm(edit)-radius[:64]).clamp_min(0.).max())
            assert excess<1.e-9
            after=small.act(edit)
            replay_error=checked(after,b[prefix+"_search_y"])
            first=small.act(torch.from_numpy(b[prefix+"_best_start_x"]))
            gain=float((norm(after-g[:64])-norm(first-g[:64])).clamp_min(0.).max())
            assert gain<1.e-9
            search=frac(after-g[:64],g[:64])
            csv_error=max(csv_error,checked(search,d14[name]["goal"]))
            rows.append(dict(**net.ids,budget=code,**values,search=search,
                             h_median=float(probe.scale.quantile(.5)),K_delta=kerr,mean_delta=meanerr,
                             pred_delta=f_error,actual_delta=y_error,replay_delta=replay_error,
                             excess=excess,worse=gain,csv_delta=csv_error))
    return rows


def aggregate(rows):
    values={(int(r["split"]),int(r["seed"]),r["head"],r["budget"]): r for r in rows}
    assert len(values)==len(rows)==192
    splits=[]
    for i in range(12):
        split=1901+i
        seeds=(441+2*i,442+2*i)
        mae=max(float(values[split,s,h,"abs2"]["mae"]) for s in seeds for h in HEADS)
        for budget,_ in BUDGETS:
            for h,ref in PAIRS:
                ratio={f:median(float(values[split,s,h,budget][f])/float(values[split,s,ref,budget][f])
                                for s in seeds) for f in FIELDS}
                h13=ratio["pred"]<=.90 and ratio["rmse"]<1. and ratio["goal"]>=1.10
                joint=h13 and ratio["search"]>=1.10
                splits.append(dict(split=split,budget=budget,contrast=h+"/"+ref,**ratio,h13=int(h13),
                                   joint=int(joint),max_mae=mae,flag_mae=int(mae>.03)))
    labels={(r["split"],r["budget"],r["contrast"]):r["joint"] for r in splits}
    for r in splits:
        k=(r["split"],r["budget"])
        r["theory"]=labels[*k,"R90/R45"]
        r["training"]=labels[*k,"R0/R90"]*labels[*k,"U0/R90"]
    gates=HERE.parents[1]/"results/E19/gates.csv"
    if gates.exists():
        lookup={(int(r["split"]),r["budget"],r["head"]+"/"+r["reference"]):r for r in read(gates)}
        assert len(lookup)==len(splits)==96
        maximum=0.
        for r in splits:
            ref=lookup.pop((r["split"],r["budget"],r["contrast"]))
            for k in (*FIELDS,"max_mae","h13","joint","theory","training"):
                error=checked(r[k],ref["after_search" if k=="search" else k])
                maximum=max(maximum,error)
        assert not lookup
        print("Compared all E19 split-level ratios and flags. Maximum deviation",maximum)
    save("splits.csv",splits)
    summary=[]
    for code,_ in BUDGETS:
        same=set(range(1901,1913))
        for h,ref in PAIRS:
            select=[r for r in splits if r["budget"]==code and r["contrast"]==h+"/"+ref]
            assert len(select)==12
            if ref=="R90":
                same&={r["split"] for r in select if r["joint"]}
            summary.append(dict(budget=code,contrast=h+"/"+ref,
                                **{k:median(r[k] for r in select) for k in FIELDS},
                                **{k:sum(r[k] for r in select) for k in ("h13","joint","flag_mae")}))
        print(code,"R0/R90 and U0/R90 both",len(same),sorted(same))
    save("summary.csv",summary)
    ranges=[]
    for value in summary:
        budget,contrast=value["budget"],value["contrast"]
        for field in FIELDS:
            observations=[r[field] for r in splits if r["budget"]==budget and r["contrast"]==contrast]
            ranges.append(dict(budget=budget,contrast=contrast,field=field,
                               low=min(observations),median=median(observations),high=max(observations),
                               inside=sum(.9<=v<=1.1 for v in observations)))
    save("ranges.csv",ranges)
    for r in summary:
        print(" ".join(f"{k}={v:.6g}" if isinstance(v,float) else f"{k}={v}" for k,v in r.items()))
    for k in ("K_delta","mean_delta","pred_delta","actual_delta","replay_delta","excess","worse","csv_delta","mae"):
        print(k,max(float(r[k]) for r in rows))


def run(geometry_only=False,one=False):
    geo,rows=[],[]
    seen=set()
    for i in range(1 if one else 12):
        split=1901+i
        if not geometry_only:
            sets=generate_bundles(4096,512,128,512,split)
        for seed in (441+2*i,442+2*i):
            root=ROOT/f"d{split}_s{seed}"
            nets={h:Rotation(root/h,split,seed,h) for h in HEADS}
            geo.extend(geometry(nets))
            reference=nets["R0"]
            for net in nets.values():
                for k in ("trunk","batches"):
                    assert reference.meta[k]==net.meta[k]
                assert torch.equal(net.basis,reference.basis)
                assert net.meta["weights"] not in seen
                seen.add(net.meta["weights"])
                if not geometry_only:
                    rows.extend(assess(net,sets))
        print("checked",split,flush=True)
    for k in ("code_error","spectrum_error","projector_error","gram_error"):
        print(k,max(r[k] for r in geo))
    if one:
        return
    assert len(geo)==len(seen)==96
    save("geometry.csv",geo)
    if not geometry_only:
        save("models.csv",rows)
        aggregate(rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--geometry",action="store_true",help="Only geometry, no inference.")
    parser.add_argument("--one",action="store_true",help="One split without writing.")
    parser.add_argument("--tables",action="store_true",help="Recompute ratios from models.csv.")
    args=parser.parse_args()
    if args.tables:
        aggregate(read(HERE/"models.csv"))
    else:
        run(args.geometry,args.one)
