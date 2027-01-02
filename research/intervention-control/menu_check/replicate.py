"""Fresh-scene check of the E18 pointwise comparison, on the original trained networks."""
from collections import defaultdict
from hashlib import sha256
from check import HERE, RUNS, save, generate, inputs, draw, Policy, np, t
from pointwise import test


def coordinates(seed):
    r = np.random.default_rng(seed)
    p = r.uniform(-1, 1, size=(3,10496,2)).transpose(1,0,2)
    kept = p[((p[:,1]-p[:,2])**2).sum(1) >= (.2/.45)**2]
    assert len(kept)>=5248
    return kept[r.permutation(5248)]


def data(seed, point):
    if point:
        p = coordinates(seed)[-512:]
        g = t.tensor(.45*(p[:,1:]-p[:,:1]), dtype=t.float32)
        return t.tensor(p,dtype=t.float32), None, None, g
    p,v,gain,noise = [x[-512:] for x in generate(seed,5248)]
    return p,v,draw(p,gain,noise),.32*(p[:,1:]-p[:,:1])-.45*v[:,None]


def score(model, split, point, scene):
    p, v, frame, g = scene
    cal = inputs(model, split, point, True)[0]
    model.calibrate(cal)
    a, b = model.prefix(p.double() if point else model.locate(frame), v).chunk(2)
    base, k, logits = model.predictor(a)
    donor = b[:,3]-a[:,3]
    slope = t.einsum("bid,bd->bi", k, donor)
    latent = donor @ model.transfer.reshape(4,64).T
    dz = latent.view(-1,2,2) @ model.codes.T
    out = {"L":[], "S":[], "actual":[]}
    for i in range(17):
        step = i/16
        out["L"].append(slope*step)
        out["S"].append((logits+step*dz).softmax(-1) @ model.c - base)
        out["actual"].append(model.patch(a, donor*step)-base)
    arrays = {k:t.stack(y,dim=1).numpy() for k,y in out.items()}
    arrays["truth"] = (g[:,1].double()-g[:,0].double()).numpy()
    return arrays


def position_set(positions):
    arr = np.ascontiguousarray(positions, dtype=np.float32)
    out = {row.tobytes() for row in arr}
    assert len(out)==len(positions)
    return out


def old_positions():
    seen = set()
    for index in range(12):
        for offset in (0,40000):
            seen.update(position_set(coordinates(1301+index+offset)))
            seen.update(position_set(generate(1601+index+offset,5248)[0]))
        seen.update(position_set(generate(21601+index,128)[0]))
    return seen


def first_example(tags, values):
    goal, d, l, s = values
    def xy(p, name):
        return {name+a:int(round(float(b)*1e9)) for a,b in zip("xy",p)}
    return [dict(**tags,k=k,**xy(goal,"G"),**xy(d[k],"D"),**xy(l[k],"L"),**xy(s[k],"S"))
            for k in range(17)]


def main():
    plan = HERE/"replication_plan.md"
    assert sha256(plan.read_bytes()).hexdigest()==plan.with_suffix(".sha256").read_text().split()[0]
    seen = old_positions()
    example, records, split_rows = None, [], []
    for suite, first, initial, repeats in (("point",1301,241,3),("rgb",1601,341,2)):
        point = suite=="point"
        base = RUNS.parent/"E13" if point else RUNS
        for i in range(12):
            split = first+i
            scene = data(split+70000, point)
            here = position_set(scene[0])
            assert len(here)==512 and seen.isdisjoint(here)
            seen.update(here)
            cases = defaultdict(list)
            unique = defaultdict(set)
            for seed in range(initial+i*repeats, initial+(i+1)*repeats):
                for head in ("C2","Q0.25"):
                    key = dict(split=split,seed=seed,head=head)
                    net = Policy(base/f"d{split}_s{seed}"/head,key,point=point)
                    raw = score(net, split, point, scene)
                    counts, examples = test(raw,.5,dict(suite=suite,**key))
                    cases[head].append(counts)
                    for rank, tags, values in examples:
                        unique[head, "all"].add(tags["row"])
                        if rank[1]:
                            unique[head, "strong"].add(tags["row"])
                            if example is None:
                                example = first_example(tags, values)
            for head, rows in cases.items():
                agg = {k:sum(r[k] for r in rows) for k in rows[0]}
                split_rows.append(dict(suite=suite,head=head,split=split,**agg,
                                       hurt_scenes=len(unique[head,"all"]),
                                       strong_hurt_scenes=len(unique[head,"strong"])))
            def union(kind):
                return len(unique["C2",kind] | unique["Q0.25",kind])
            records.append(dict(suite=suite,split=split,unique_hurt=union("all"),
                                unique_strong_hurt=union("strong"),
                                sha256=sha256(scene[0].numpy().tobytes()).hexdigest()))
            print(suite, split, "ok", flush=True)
    save("replication_splits", split_rows)
    save("replication_scenes", records)
    total = []
    for suite in ("point","rgb"):
        for h in ("C2","Q0.25"):
            rows = [r for r in split_rows if r["suite"]==suite and r["head"]==h]
            agg = {k:sum(r[k] for r in rows) for k in list(rows[0])[3:]}
            total.append(dict(suite=suite,head=h,**agg,
                              splits_with_S_hurt=sum(r["S_hurt"]>0 for r in rows),
                              splits_with_S_strong_hurt=sum(r["S_strong_hurt"]>0 for r in rows)))
    save("replication",total)
    if example is not None:
        save("replication_example",example)


if __name__ == "__main__":
    main()
