"""Train 108 models without writing to any earlier experience directory."""
import argparse
import hashlib
import json
import time
from common import (jobs, data, path, config, build, centered, torch, np, HERE, ROOT,
                    write, digest, verify_protocol, run_pool)
from torch.utils.data import DataLoader
from gram_vla.data import soft_nll


def fit(job, archive=False, *, root=None, builder=build, version=None):
    version = verify_protocol() if version is None else version
    root = path(job) if root is None else root
    if archive:
        assert job in e9_jobs()
        root = ROOT / "E9" / root.parent.name / root.name
    root.mkdir(exist_ok=True, parents=True)
    completed = root / "run.json"
    cfg = config(job)
    if completed.exists():
        r = json.loads(completed.read_text())
        assert r["config"] == cfg and r["protocol"] == version
        assert digest(root / "5000.pt") == r["weights"]
        return f"cached {job}"
    t0 = time.monotonic()
    sets = data(job[0])
    train, val = sets["train"], sets["val"]
    m = builder(job)
    trunk = hashlib.sha256()
    for k, v in m.state_dict().items():
        if k != "psi":
            trunk.update(v.numpy().tobytes())
    opt = torch.optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loader = DataLoader(range(len(train)), batch_size=32, shuffle=True,
                        generator=torch.Generator().manual_seed(job[1]))
    it = iter(loader)
    order = hashlib.sha256()
    curve = []
    for step in range(1, 5001):
        try:
            index = next(it)
        except StopIteration:
            it = iter(loader)
            index = next(it)
        order.update(index.numpy().tobytes())
        opt.zero_grad(set_to_none=True)
        logits = m(train.xy[index], train.instr[index])["logits"]
        loss = soft_nll(logits, train.soft[index])
        loss.backward()
        opt.step()
        if step % 250 == 0:
            m.eval()
            with torch.no_grad():
                p = m(val.xy, val.instr)
                mae = float((p["action"] - val.action).abs().mean())
                nll = float(soft_nll(p["logits"], val.soft))
                assert np.isfinite([mae, nll]).all()
                curve.append(dict(step=step, val_mae=mae, val_nll=nll))
            (root / "progress.log").write_text(f"{step} {time.monotonic()-t0:.1f}s\n")
            m.train()
    w = root / "5000.pt"
    torch.save(m.state_dict(), w)
    codes = m.psi[:, :2].double()
    record = dict(config=cfg, protocol=version, trunk=trunk.hexdigest(),
                  batches=order.hexdigest(), weights=digest(w), curve=curve,
                  spectrum=torch.linalg.svdvals(centered(codes)).tolist(),
                  torch=str(torch.__version__), numpy=np.__version__,
                  seconds=round(time.monotonic()-t0, 2))
    tmp = completed.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1, allow_nan=False))
    tmp.replace(completed)
    return f"{job} {record['seconds']}s"


def audit():
    paired, rows, curves, seen = {}, [], [], set()
    for job in jobs():
        split, seed, head = job
        p = path(job)
        rec = json.loads((p / "run.json").read_text())
        assert rec["protocol"] == verify_protocol()
        assert rec["config"] == config(job)
        assert rec["weights"] == digest(p / "5000.pt")
        assert rec["weights"] not in seen
        seen.add(rec["weights"])
        ref = paired.setdefault(job[:2], rec)
        assert rec["trunk"] == ref["trunk"] and rec["batches"] == ref["batches"]
        a, b = map(np.array, (ref["spectrum"], rec["spectrum"]))
        assert abs(np.linalg.norm(a)-np.linalg.norm(b)) < 3e-6
        if head == "Qbase":
            np.testing.assert_allclose(a, b, rtol=2e-6)
        key = dict(split=split, seed=seed, head=head)
        rows.append(dict(**key, **{k:rec[k] for k in ("trunk","batches","weights","torch","numpy")},
                         s1=b[0], s2=b[1]))
        curves.extend(dict(**key, **row) for row in rec["curve"])
    write(HERE / "results/training.csv", rows)
    write(HERE / "results/validation.csv", curves)


def e9_jobs():
    return [(801+i, 141+3*i+j, h) for i in range(8) for j in range(3)
            for h in ("C2", "Q0.25")]


def restore(job):
    return fit(job, archive=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--restore-e9", action="store_true", help="Rebuild the 48 older open-attention weights separately")
    args = parser.parse_args()
    if args.restore_e9:
        run_pool(restore, e9_jobs(), args.workers)
        raise SystemExit
    if not args.audit_only:
        run_pool(fit, jobs(), args.workers)
    audit()
