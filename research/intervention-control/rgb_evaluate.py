"""Frozen visual-policy evaluation on one-step commands and new feedback trajectories."""
import argparse
import json
from common import HERE, torch, np, run_pool, write, read
from vision import visual_jobs, folder, load_rgb, scene, render, bundles
from control import Tail, sample, calibration, norm, linear_ball, rms
from evaluate_new import e13, e14
from metric import evaluate_metric
from aggregate import summarize

TRIALS = ("A", "B", "full", "mean_abs", "mean_rel", "local_abs", "local_rel")


def dynamics(x, v, u):
    speed = .65*v + u
    tentative = x + speed
    wall = tentative.abs()>1.
    return tentative.clamp(-1.,1.), torch.where(wall,0.,speed), wall.any(-1)


def controller(m, obs, method, j):
    selectors = torch.zeros(len(obs), dtype=torch.long)
    if method in ("A","B"):
        return m(obs,selectors + int(method=="B"))["action"]
    h = m.forward_to(obs,selectors)
    donor = m.forward_to(obs,selectors+1)
    if method=="full":
        patch = h.clone()
        patch[:,3] = donor[:,3]
        return m.forward_from(patch)["action"]
    p = m.forward_from(h)
    s = dict(h=h, donor=donor[:,3]-h[:,3], a=p["action"], logits=p["logits"])
    tail = Tail(m,s,j)
    budget = torch.full_like(tail.length,8.) if method.endswith("abs") else .2*tail.length
    K = tail.mean if method.startswith("mean") else tail.grad(tail.zero)[1]
    target = m.forward_from(donor)["action"] - tail.a
    d = linear_ball(K, target, budget)
    assert (norm(d)<=budget+1e-10).all()
    return tail.a + tail(d)


def feedback(m, key, j, root):
    # Pixel grid remains the calibrated float32 grid after conversion to double.
    pos, v0, gain, grey = [x.double() for x in scene(20000+key["split"],128)]
    g = pos[:,2]
    x, v = pos[:,0],v0
    ideal = []
    for _ in range(10):
        x,v,_ = dynamics(x,v,.32*(g-x)-.45*v)
        ideal.append(x)
    ideal = torch.stack(ideal)
    arrays = dict(original=pos.numpy(), speed=v0.numpy(), gain=gain.numpy(), grey=grey.numpy(), ideal=ideal.numpy())
    rows = []
    for method in TRIALS:
        x,v = pos[:,0],v0
        trajectory, clips, cmd = [], [], []
        for _ in range(10):
            frame = render(torch.cat([x[:,None],pos[:,1:]],1),v,gain,grey)
            u = controller(m,frame,method,j)
            x,v,wall = dynamics(x,v,u)
            trajectory.append(x)
            clips.append(wall)
            cmd.append(u)
        trajectory = torch.stack(trajectory)
        arrays[method] = trajectory.numpy()
        arrays[method+"_u"] = torch.stack(cmd).numpy()
        dist = norm(trajectory[-1] - g)
        rows.append(dict(**key,method=method,n=len(g),track=float(norm(trajectory-ideal).square().mean().sqrt()),
                         end=float(dist.mean()),success=float((dist<=.05).double().mean()),
                         clip=float(torch.stack(clips).double().mean())))
    np.savez_compressed(root/"feedback.npz", **arrays)
    write(root/"feedback.csv",rows)


def evaluate(job):
    split,seed,head = job
    key=dict(split=split,seed=seed,head=head)
    root=folder(job)
    m=load_rgb(job)
    sets=bundles(split)
    test=sets["test"]
    j=calibration(m,sets["calibration"])
    # Compare vision and velocity against a per-batch counterfactual with the same selectors.
    coords=scene(split,5248)[0][-512:].double()
    pos=m.positions(test.xy[::2].double())
    original=m(test.xy.double(),test.instr)["action"]
    shuffled=test.xy.double().clone()
    shuffled[:,:-2]=shuffled[:,:-2].roll(2,0)
    shuffled_action=m(shuffled,test.instr)["action"]
    stationary=test.xy.double().clone()
    stationary[:,-2:]=0
    without_velocity=m(stationary,test.instr)["action"]
    write(root/"inputs.csv",[dict(**key,position_mae=float((pos-coords).abs().mean()),
                                  ordinary_mae=float((original-test.action).abs().mean()),
                                  shuffled_mae=float((shuffled_action-test.action).abs().mean()),
                                  zero_vel_mae=float((without_velocity-test.action).abs().mean()),
                                  instr_rms=rms(original[::2]-original[1::2]))])
    for lab,fn in (("E13",e13),("E14",e14)):
        rows, arrays=fn(m,test,j,key)
        np.savez_compressed(root/(lab+".npz"),**arrays)
        write(root/(lab+".csv"),rows)
    evaluate_metric(job,m,sets,root,(10,))
    feedback(m,key,j,root)
    return job


def collect():
    base=HERE/"results/E16"
    for phase,n in (("E13",8),("E14",30),("E15",10),("inputs",1),("metric_checks",2),("feedback",7)):
        rows=[]
        for job in sorted(visual_jobs()):
            r=read(folder(job)/(phase+".csv"))
            assert len(r)==n and all((int(x["split"]),int(x["seed"]),x["head"])==job for x in r)
            rows.extend(r)
        if phase.startswith("E"):
            write(base/phase/"models.csv",rows)
            summarize(base/phase,phase,12,2)
        else:
            write(base/(phase+".csv"),rows)
    results=[]
    fb=read(base/"feedback.csv")
    for method in TRIALS:
        index={(int(row["seed"]),row["head"]):row for row in fb if row["method"]==method}
        for i in range(12):
            x,y=[(index[k,"C2"], index[k,"Q0.25"]) for k in (341+2*i,342+2*i)]
            row={"split":1601+i,"method":method}
            for f in ("track","end","success","clip"):
                c,q=np.array([[float(t[f]) for t in pair] for pair in (x,y)]).T
                row[f+"_C2"]=np.median(c)
                row[f+"_Q"]=np.median(q)
                if f in ("track","end"):
                    row[f+"_ratio"]=np.median(q/c)
                else:
                    row[f+"_diff"]=np.median(q-c)
            results.append(row)
    write(base/"feedback_splits.csv",results)
    summary=[dict(method=method,**{k:np.median([r[k] for r in results if r["method"]==method])
                      for k in list(results[0])[2:]}) for method in TRIALS]
    write(base/"feedback_summary.csv",summary)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--available",action="store_true")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--workers",type=int,default=3)
    opt=p.parse_args()
    todo=[j for j in visual_jobs() if (not opt.available or (folder(j)/"run.json").exists())
          and (not opt.resume or not (folder(j)/"feedback.csv").exists())]
    run_pool(evaluate,todo,opt.workers)
    if not opt.available:
        collect()
