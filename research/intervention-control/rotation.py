"""E19. Rotate two singular vectors in a single family of binned motor heads."""
import argparse
import json
from common import (data, config, build, centered, torch, np, HERE, ROOT, write, read,
                    digest, run_pool)
from train_new import fit
from evaluate_new import e13, e14
from control import calibration

ARMS = ("R0", "R45", "R90", "U0")
DIRECTORY = HERE/"results/E19"


def jobs():
    return [(1901+i, 441+2*i+j, h) for j in range(2) for i in range(12) for h in ARMS]


def where(job):
    split, seed, h = job
    return ROOT/"E19"/f"d{split}_s{seed}"/h


def version():
    sha = digest(HERE/"protocol_rotation.md")
    assert sha == (HERE/"protocol_rotation.sha256").read_text().split()[0]
    return sha


def tables(m):
    a = m.centers.double()
    sq = centered(a.square())
    e = sq * (a.norm() / sq.norm())
    scale = centered(m.psi[:, :2].double()).norm() / (5**.5 * a.norm())
    raw = {"R0": (2*a,e), "R45": (2**.5*(a-e),(a+e)/2**.5),
           "R90": (-2*e,a), "U0": (-e,2*a)}
    return {k: (torch.stack(pair,1) * scale).float() for k,pair in raw.items()}


def model(job):
    m = build((*job[:2],"C2"))
    m.psi[:, :2].copy_(tables(m)[job[2]])
    return m


def load(job):
    m = model(job)
    d = torch.load(where(job)/"5000.pt", map_location="cpu", weights_only=True)
    for field in ("centers", "psi", "P_x", "P_y"):
        assert torch.equal(d[field], getattr(m,field))
    m.load_state_dict(d)
    return m.double().eval().requires_grad_(False)


def geometry():
    base = build((1901,441,"C2"))
    code = {k:centered(t.double()) for k,t in tables(base).items()}
    A = code["R0"]
    proj = A @ torch.linalg.pinv(A)
    rows = []
    for name,H in code.items():
        a,b = torch.linalg.svdvals(H)
        gram = float((A@A.T-H@H.T).norm()/(A@A.T).norm())
        err = float((H@torch.linalg.pinv(H)-proj).norm())
        assert abs(float(a/b)-2)<1e-6 and err<1e-6
        assert abs(float(H.norm()-centered(base.psi[:,:2].double()).norm()))<1e-6
        assert gram < 1e-8 if name in ("R0","U0") else gram > .2
        rows.append(dict(head=name,s1=float(a),s2=float(b),projector_error=err,
                         gram_rel_change=gram,scale=float(H.norm())))
    assert torch.equal(code["R90"][:,0],2*code["U0"][:,0])
    assert torch.equal(2*code["R90"][:,1],code["U0"][:,1])
    write(DIRECTORY/"geometry.csv",rows)


def train(job):
    return fit(job, root=where(job), builder=model, version=version())


def evaluate(job):
    m = load(job)
    split,seed,h = job
    sets = data(split)
    j = calibration(m,sets["calibration"])
    for exp,fn in (("E13",e13),("E14",e14)):
        rows, arrays = fn(m,sets["test"],j,dict(split=split,seed=seed,head=h))
        assert all(np.isfinite(v).all() for v in arrays.values())
        np.savez_compressed(where(job)/(exp+".npz"), **arrays)
        write(where(job)/(exp+".csv"),rows)
    return job


def audit():
    assigned, seen, rows, curves = {}, set(), [], []
    for job in jobs():
        p = where(job)
        rec = json.loads((p/"run.json").read_text())
        assert rec["config"]==config(job) and rec["protocol"]==version()
        assert rec["weights"]==digest(p/"5000.pt") and rec["weights"] not in seen
        seen.add(rec["weights"])
        ref=assigned.setdefault(job[:2],rec)
        for field in ("trunk","batches"):
            assert ref[field]==rec[field]
        np.testing.assert_allclose(ref["spectrum"],rec["spectrum"],rtol=1e-6)
        key=dict(split=job[0],seed=job[1],head=job[2])
        rows.append(dict(**key,**{k:rec[k] for k in ("trunk","batches","weights","torch","numpy")},
                         s1=rec["spectrum"][0],s2=rec["spectrum"][1]))
        curves.extend(dict(**key,**r) for r in rec["curve"])
    write(DIRECTORY/"training.csv",rows)
    write(DIRECTORY/"validation.csv",curves)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--phase",choices=("both","train","evaluate"),default="both")
    args=parser.parse_args()
    geometry()
    if args.phase!="evaluate":
        run_pool(train, jobs(), args.workers)
    audit()
    if args.phase!="train":
        run_pool(evaluate, jobs(), args.workers)
