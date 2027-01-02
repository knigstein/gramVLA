"""Direct finite-dose evaluation and analytic bounds between the E22b dose points."""
from verify import Policy, RUNS, inputs, t, np, branch, err, rms, norm
from compare import load, check, FIELDS
from describe import write
import argparse

DOSES = (0., .25, .5, .75, 1.)


def envelope(logits, slope, c, base, goal, f, n):
    """Per-cell derivative and relative-error enclosures in real arithmetic."""
    half = .5/n
    chunks = []
    for grid in ((t.arange(n,dtype=t.double)+.5)/n).split(32):
        gamma = grid[:,None,None,None]
        p = (logits+gamma*slope).softmax(-1)
        mu = p @ c
        b = slope - (p*slope).sum(-1,keepdim=True)
        centered = c-mu[...,None]
        deriv = (p*centered*b).sum(-1)
        mag = b.abs()*half
        weight = p*mag*mag.exp()
        U = .5*(weight*mag).sum(-1)
        A = (weight*centered.abs()).sum(-1)
        B = (weight*(centered*b).abs()).sum(-1)
        bound = B + deriv.abs()*U + A*(2*U/half)
        y = mu-base
        residual = y-goal
        pred = f[0]+gamma[...,0]*(f[-1]-f[0])

        def size(a):
            return t.linalg.vector_norm(a,dim=(-2,-1))

        r = size(residual)
        d = size(y)
        ae = size(y-pred)
        drift = size(A)
        assert (r>drift).all() and (d>drift).all()
        grad = (residual*deriv).sum((-2,-1))/r/goal.norm()
        variation = (size(bound)+2*drift*size(deriv)/r)/goal.norm()
        pred_move = drift + half*(f[-1]-f[0]).norm()
        p_lo = (ae-pred_move).clamp_min(0)/(d+drift)
        p_hi = (ae+pred_move)/(d-drift)
        chunks.append(t.stack((grad-variation,grad+variation,p_lo,p_hi),1))
    return t.cat(chunks).numpy()


def run_one(suite,split,seed,head,n):
    point = suite=="point"
    path = RUNS.parent/"E13" if point else RUNS
    net = Policy(path/f"d{split}_s{seed}"/head, dict(split=split, seed=seed, head=head),point=point)
    cal = inputs(net,split,point,True)[0]
    test,truth = inputs(net,split,point,False)
    a,b = test.chunk(2)
    goal = .1*t.as_tensor(truth[:64])
    v = b[:64,3]-a[:64,3]
    v = 2*v/norm(v)[:,None]
    h = t.cat((cal,a[:64]))
    patched = h[-64:].clone()
    patched[:,3] += v
    base = net.output(h)[-64:]
    # For every dose, rerun the branch and its derivative. The held reference
    # is detached. Calibration and test derivatives remain distinct.
    all_rows, f, z = [],[],[]
    for gamma in DOSES:
        x = t.cat((h,patched)).requires_grad_()
        y = x
        for i in range(3):
            y = y+branch(net,y,i)
        mlp = branch(net,y,3)
        clean = mlp[:-64].detach()
        reference = t.cat((clean,clean[-64:]))
        y = y+(1-gamma)*reference+gamma*mlp
        features = (y[:,3] @ net.basis).view(-1,2,2)
        mat = t.stack([t.autograd.grad(q,x,retain_graph=True)[0][:-64,3]
                      for q in features[:-64].sum(0).flatten()],1).view(-1,2,2,64)
        logits = features.detach() @ net.codes.T
        p = logits.softmax(-1)
        out = p @ net.c
        err(out[-128:-64],base)
        cov = (p[-128:-64]*(net.c-base[...,None])) @ net.codes
        K = t.einsum("niq,niqd->nid",cov,mat[-64:])
        F = t.einsum("niq,iqd,nd->ni",cov,mat[:256].mean(0),v)
        D = out[-64:]-base
        r = float(t.linalg.slogdet(K@K.mT).logabsdet.mean()*.25)
        all_rows.append([r,rms(D-F)/rms(D),rms(D-goal)/rms(goal),rms(D),rms(D-F)])
        f.append(F)
        z.append(logits[-64:])
    for alpha, a, b in zip(DOSES,f,z):
        err(a,f[0]+alpha*(f[-1]-f[0]))
        err(b,z[0]+alpha*(z[-1]-z[0]))
    return np.array(all_rows),envelope(z[0],z[-1]-z[0],net.c,base,goal,f,n)


def verify(n, quick=False):
    models = load("dose_models", ("suite","split","seed","head","dose"))
    splits = load("dose_splits",("suite","split","dose"))
    summary = load("dose_summary",("suite","dose"))
    audit = []
    for suite,first,start,reps in (("point",1301,241,3),("rgb",1601,341,2)):
        complete = []
        for i in range(1 if quick else 12):
            split = first+i
            errors, ranges, scores = [], {}, {}
            for head in ("C2","Q0.25"):
                batches = []
                for seed in range(start+i*reps,start+(i+1)*reps):
                    values,limits = run_one(suite,split,seed,head,n)
                    for dose,row in zip(DOSES,values):
                        errors.append(check(models,(suite,split,seed,head,dose),row))
                    batches.append((values,limits))
                scores[head],ranges[head] = [np.mean([x[j] for x in batches],axis=0) for j in (0,1)]
            q,c = ranges["Q0.25"],ranges["C2"]
            derivative = np.min(q[:,0]-c[:,1])
            advantage = np.min(c[:,2]-q[:,3])
            audit.append(dict(suite=suite,split=split,cells=n,max_diff=max(errors),
                              min_goal_slope=derivative,min_pred_advantage=advantage,
                              max_goal_slope_C=c[:,1].max(),max_goal_slope_Q=q[:,1].max(),
                              goal_gap_zero=scores["Q0.25"][0,2]-scores["C2"][0,2]))
            stats = np.stack((scores["C2"],scores["Q0.25"],scores["Q0.25"]-scores["C2"]))
            for j,dose in enumerate(DOSES):
                verify_row(splits[suite,str(split),str(dose)],stats[:,j])
            complete.append(stats)
            print(suite,split,derivative,advantage,flush=True)
        if not quick:
            for j,dose in enumerate(DOSES):
                verify_row(summary[suite,str(dose)],np.mean(complete,axis=0)[:,j])
    if not quick:
        write("sweep_"+str(n),audit)


def verify_row(row, arr):
    expected = [[float(row[prefix+"_"+k]) for k in FIELDS] for prefix in ("C","Q","diff")]
    err(arr,expected)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cells",type=int,choices=(128,512),default=128)
    p.add_argument("--quick",action="store_true")
    args = p.parse_args()
    verify(args.cells,args.quick)
