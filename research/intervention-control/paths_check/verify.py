"""E22 verification using an independent policy implementation and interaction dividends."""
from pathlib import Path
from math import comb
import sys
import argparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "menu_check"))
from check import Policy, RUNS, inputs, err, np, t
from replay import norm, rms

def branch(net, x, i):
    """Only the branch output, without the skip."""
    layer = 2+i//2
    ln = 1+i%2

    def get(field):
        return net.w[f"blocks.{layer}."+field]

    def project(x, name):
        return x @ get(name+".weight").T + get(name+".bias")

    z = x - x.mean(2, keepdim=True)
    z = z * (z.square().mean(2, keepdim=True)+1.e-5).rsqrt()
    z = z*get(f"norm{ln}.weight") + get(f"norm{ln}.bias")
    if i%2:
        u = project(z, "mlp.0")
        return project(.5*u*(1+t.erf(u/2**.5)), "mlp.2")
    packed = z @ get("attn.in_proj_weight").T + get("attn.in_proj_bias")
    q,k,v = packed.reshape(-1,4,3,4,16).permute(2,0,3,1,4)
    scores = t.einsum("nhid,nhjd->nhij", q, k)/4
    heads = (scores.softmax(-1) @ v).transpose(1,2).reshape(-1,4,64)
    return project(heads, "attn.out_proj")


def values(net, h, donor, goal, root):
    """256 calibration tokens and 64 test tokens, all masks evaluated independently."""
    n = len(donor)
    assert len(h)==256+n and n==64
    y, fixed = h, []
    for j in range(4):
        fixed.append(branch(net,y,j))
        y = y + fixed[-1]
    base = net.output(h)
    direction = donor / norm(donor)[:, None]
    initial = h[-n:]
    with np.load(root / "E14.npz") as archive:
        full_K = archive["s_K"]
        full_F = archive["s_mean"]
        err(goal, .1*archive["s_truth"])
    with np.load(root / "E13.npz") as archive:
        actual = archive["AB_abs2_actual"][:n]
        forecast = archive["AB_abs2_pred"][:n]

    def features(state, mask):
        for j in range(4):
            addition = branch(net,state,j) if mask & (1<<j) else fixed[j][-len(state):]
            state = state + addition
        return (state[:,3] @ net.basis).reshape(-1,2,2)

    def readout(f):
        return (f @ net.codes.T).softmax(-1) @ net.c

    def forward(mask, amount):
        updated = initial.clone()
        updated[:,3] += amount*direction
        return readout(features(updated,mask))

    rows = []
    zero_error = fd_error = 0.
    for mask in range(16):
        x = h.detach().requires_grad_(True)
        f = features(x,mask)
        zero_error = max(zero_error, err(readout(f.detach()), base))
        deriv = t.stack([t.autograd.grad(u, x, retain_graph=True)[0][:,3]
                         for u in f.sum(0).flatten()], 1).reshape(-1,2,2,64)
        p = (f.detach()[-n:] @ net.codes.T).softmax(-1)
        cov = p @ (net.c[:,None]*net.codes) - (p @ net.c).unsqueeze(-1)*(p @ net.codes)
        K = t.einsum("niq,niqd->nid",cov,deriv[-n:])
        M = t.einsum("niq,iqd->nid",cov,deriv[:256].mean(0))
        fd = (forward(mask,1e-4)-forward(mask,-1e-4))/.0002
        slope = (K @ direction.unsqueeze(-1)).squeeze(-1)
        fd_error = max(fd_error, float((fd-slope).norm()/slope.norm()))
        assert fd_error < 1.e-5
        estimate = (M @ (2*direction.unsqueeze(2))).squeeze(-1)
        response = forward(mask,2.)-base[-n:]
        if mask==15:
            err(K,full_K)
            err(M,full_F)
            err(estimate,forecast)
            err(response,actual)
        elif mask==0:
            # When no branch transmits the increment, only the direct readout remains.
            identity = t.stack((cov[:,0]@net.basis[:,:2].T,
                                cov[:,1]@net.basis[:,2:].T),1)
            err(K,identity)
            err(K,M)
        axes = t.linalg.svdvals(K)
        assert (axes>0).all()
        r = float(axes.log().mean())
        rows.append((r,rms(response-estimate)/rms(response),rms(response-goal)/rms(goal),
                     rms(response),rms(response-estimate)))
    return np.array(rows),zero_error,fd_error


def dividends(scores):
    """Möbius inversion. Each interaction contributes equally to its members."""
    w = scores.copy()
    for bit in (1,2,4,8):
        for mask in range(16):
            if mask & bit:
                w[mask] -= w[mask^bit]
    err(w.sum(0),scores[-1])
    phi = []
    for bit in (1,2,4,8):
        phi.append(sum(w[mask]/mask.bit_count() for mask in range(16) if mask&bit))
        # Compare the dividend formula with the subset formula.
        direct = sum((scores[mask|bit]-scores[mask])/(4*comb(3,mask.bit_count()))
                     for mask in range(16) if not mask&bit)
        err(phi[-1],direct)
    err(sum(phi), scores[15]-scores[0])
    return np.array(phi),w


def measure(suite,split,seed,head):
    point = suite=="point"
    home = RUNS.parent/"E13" if point else RUNS
    root = home/f"d{split}_s{seed}"/head
    key = dict(split=split, seed=seed, head=head)
    net = Policy(root,key,point=point)
    cal = inputs(net,split,point,True)[0]
    test, shift = inputs(net,split,point,False)
    a,b = test.chunk(2)
    h = t.cat((cal,a[:64]))
    donor = b[:64,3] - a[:64,3]
    goal = .1*t.as_tensor(shift[:64])
    raw,zero,fd = values(net,h,donor,goal,root)
    phi,w = dividends(raw)
    return raw,phi,w,zero,fd


def all_models(quick):
    records = []
    for suite,first,initial,repeats in (("point",1301,241,3), ("rgb",1601,341,2)):
        for i in range(1 if quick else 12):
            split = first+i
            for seed in range(initial+repeats*i, initial+repeats*i+(1 if quick else repeats)):
                for head in ("C2","Q0.25"):
                    result = measure(suite,split,seed,head)
                    records.append(((suite,split,seed,head),result))
            print(suite,split,"recomputed",flush=True)
    return records


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick",action="store_true")
    opt = parser.parse_args()
    records = all_models(opt.quick)
    from compare import validate
    validate(records,opt.quick)
