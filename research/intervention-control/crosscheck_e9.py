"""Verify the archived E9 local study by a separate PyTorch/SVD calculation."""
from common import HERE, TOY, ROOT, torch, read, write, build, data
from control import Tail, calibration, norm, sample, mv, rel, linear_ball


def run():
    root = HERE/"local"
    tables = {}
    for name in ("budgets", "nonlinear"):
        tables[name] = {(int(r["data"]),int(r["seed"]),r["head"],r["metric"]): r
                        for r in read(root/(name+".csv")) if r["goal"]=="tenth" and
                        (r["metric"],float(r["budget"])) in (("abs",2.),("rel",.05))}
    checked = []
    for row in read(root/"models.csv"):
        split, seed, head = int(row["data"]), int(row["seed"]), row["head"]
        job = split,seed,head.split("_")[0]
        net = build(job)
        w = TOY/"runs/geometry/E9"/f"d{split}_s{seed}"/head/"5000.pt"
        if not w.exists():
            w = ROOT/"E9"/f"d{split}_s{seed}"/job[2]/"5000.pt"
        net.load_state_dict(torch.load(w, weights_only=True, map_location="cpu"))
        net.double().eval().requires_grad_(False)
        all_data = data(split)
        s = sample(net, all_data["test"])
        t = Tail(net, s, calibration(net, all_data["calibration"]))
        _, K = t.grad(t.zero)
        g = .1*s["truth"]
        error = {}
        for metric,b in (("abs",torch.full_like(t.length,2.)), ("rel",.05*t.length)):
            props = {"free": linear_ball(K, g, b), "pred":linear_ball(t.mean,g,b),
                     "step":t.swap*b[:,None]}
            for key,delta in props.items():
                for tab, response in (("budgets", mv(K,delta)), ("nonlinear", t(delta))):
                    reference = float(tables[tab][split,seed,head,metric][key+"_gap"])
                    error[f"{tab}_{metric}_{key}"] = abs(reference-rel(g,response))
        error["pred_operator"] = abs(rel(K,t.mean) - float(row["rel_pred_operator"]))
        assert max(error.values()) < 1.e-9
        checked.append(dict(split=split, seed=seed, head=head, maximum=max(error.values()), **error))
    assert len(checked) == 48
    print("E9",len(checked),"networks. Max absolute deviation",max(r["maximum"] for r in checked))
    write(HERE/"results/e9_crosscheck.csv",checked)


if __name__ == "__main__":
    run()
