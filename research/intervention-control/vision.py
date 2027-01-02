"""E16. Synthetic RGB + velocity + a binary goal selector. No ground-truth xy in the network."""
from types import SimpleNamespace
import argparse
import hashlib
import json
import time
from common import (HERE, ROOT, data, torch, np, build, config, digest, run_pool, write)
from gram_vla.data import soft_nll, soft_targets, bin_centers
from torch.utils.data import DataLoader

PIXELS = torch.cartesian_prod(*[torch.linspace(-1.25, 1.25, 16)] * 2)


def visual_jobs():
    return [(1601+i, 341+2*i+j, h)
            for j in range(2) for i in range(12) for h in ("C2", "Q0.25")]


def folder(job):
    split, seed, head = job
    return ROOT / "E16" / f"d{split}_s{seed}" / head


def scene(split, n):
    rng = np.random.default_rng(split)
    points = rng.uniform(-1., 1., (n*3, 3, 2))
    keep = np.linalg.norm(points[:,1]-points[:,2],axis=1) >= .5
    pos = points[keep][:n]
    assert len(pos) == n
    return tuple(torch.tensor(x, dtype=torch.float32) for x in (
        pos, rng.uniform(-.2,.2,(n,2)), rng.uniform(.72,.98,(n,3)),
        rng.uniform(-1,1,(n,2))))


def render(pos, vel, gain, grey):
    """No semantic masks returned. Pixel number runs in x-major order."""
    grid = PIXELS.to(pos)
    centers = pos[:, [1,2,0]]
    dist2 = (grid[None,:,None,:] - centers[:,None]).square().sum(-1)
    blob = torch.exp(-dist2/(2*.113**2)) * gain[:,None,:]
    grey2 = (grid[None,:,:]-grey[:,None,:]).square().sum(-1)
    bg = .02 + .13*torch.exp(-grey2/(2*.14**2))
    rgb = (blob + bg[...,None]).clamp(0., 1.)
    return torch.cat((rgb.flatten(1), vel), dim=1)


def bundles(split):
    pos, vel, gain, grey = scene(split, 5248)
    obs = torch.cat([render(*parts) for parts in zip(*[v.split(512) for v in (pos,vel,gain,grey)])])
    goal = .32*(pos[:,1:] - pos[:,:1]) - .45*vel[:,None]
    actions = goal.flatten(0,1)
    soft = soft_targets(actions.double(), bin_centers().double()).float()
    result = {}
    start = 0
    for key, n in [("train",4096),("val",512),("calibration",128),("test",512)]:
        end = start + n
        result[key] = SimpleNamespace(xy=obs[start:end].repeat_interleave(2,0), instr=torch.arange(2).repeat(n),
                                     action=actions[2*start:2*end], soft=soft[2*start:2*end],
                                     scene_id=torch.arange(start,end).repeat_interleave(2))
        start = end
    return result


class Visual(torch.nn.Module):
    """Three chromatic filters followed by a normalized squared-ReLU spatial moment."""
    def __init__(self, job):
        super().__init__()
        self.policy = build(job)
        self.register_buffer("pixels", PIXELS.clone())
        self.colour = torch.nn.Linear(3,3)
        with torch.no_grad():
            self.colour.weight.copy_(1.3*torch.eye(3)-.3)
            self.colour.bias.fill_(-.04)
        self.velocity = torch.nn.Linear(2, self.policy.width, bias=False)
        self.width, self.rank = self.policy.width, self.policy.rank

    @property
    def centers(self):
        return self.policy.centers

    def factor_codes(self):
        return self.policy.factor_codes()

    @property
    def P_x(self):
        return self.policy.P_x

    @property
    def P_y(self):
        return self.policy.P_y

    def positions(self, obs):
        q = self.colour(obs[:,:-2].reshape(-1,256,3)).relu().square().transpose(1,2)
        return (q @ self.pixels / q.sum(-1,keepdim=True).clamp_min(1e-8))[:,[2,0,1]]

    def forward_to(self, obs, instr):
        xy = self.positions(obs)
        slots = torch.cat((xy, torch.zeros_like(xy[:, :1])),1)
        h = self.policy.embed(slots, instr)
        h = torch.cat([h[:,:1]+self.velocity(obs[:,-2:])[:,None], h[:,1:]],1)
        for block in self.policy.blocks[:2]:
            h = block(h)
        return h

    def forward_tail(self, h):
        return self.policy.forward_tail(h)

    def forward_from(self, h):
        return self.policy.forward_from(h)

    def forward(self, obs, instr):
        return self.forward_from(self.forward_to(obs,instr))


def load_rgb(job):
    model = Visual(job)
    root = folder(job)
    assert digest(root/"5000.pt") == json.loads((root/"run.json").read_text())["weights"]
    state = torch.load(root/"5000.pt", weights_only=True, map_location="cpu")
    assert torch.equal(model.policy.psi, state["policy.psi"])
    model.load_state_dict(state)
    return model.eval().double().requires_grad_(False)


def fit(job):
    split, seed, head = job
    protocol = digest(HERE/"protocol_rgb.md")
    assert protocol == (HERE/"protocol_rgb.sha256").read_text().split()[0]
    root = folder(job)
    root.mkdir(exist_ok=True, parents=True)
    done = root/"run.json"
    if done.exists():
        record = json.loads(done.read_text())
        assert record["protocol"] == protocol and record["job"] == list(job)
        assert digest(root/"5000.pt") == record["weights"]
        return f"cached {job}"
    t0 = time.monotonic()
    sets = bundles(split)
    train, val = sets["train"], sets["val"]
    m = Visual(job)
    trunk = hashlib.sha256()
    for k, v in m.state_dict().items():
        if k != "policy.psi":
            trunk.update(v.numpy().tobytes())
    order = hashlib.sha256()
    opt = torch.optim.AdamW(m.parameters(), lr=.0003, weight_decay=.01)
    loader = DataLoader(range(len(train.xy)), batch_size=32, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    it = iter(loader)
    curve = []
    for step in range(1, 5001):
        try:
            idx = next(it)
        except StopIteration:
            it = iter(loader)
            idx = next(it)
        order.update(idx.numpy().tobytes())
        opt.zero_grad(set_to_none=True)
        loss = soft_nll(m(train.xy[idx], train.instr[idx])["logits"], train.soft[idx])
        loss.backward()
        opt.step()
        if step % 250 == 0:
            m.eval()
            with torch.no_grad():
                o = m(val.xy,val.instr)
                err = float((o["action"]-val.action).abs().mean())
                nll = float(soft_nll(o["logits"], val.soft))
                assert np.isfinite([err, nll]).all()
                curve.append(dict(step=step, val_mae=err, val_nll=nll))
            (root/"progress.log").write_text(f"{step} {time.monotonic()-t0:.1f}s\n")
            m.train()
    w = root/"5000.pt"
    torch.save(m.state_dict(), w)
    rec = dict(job=job, protocol=protocol, trunk=trunk.hexdigest(), batches=order.hexdigest(),
               weights=digest(w), curve=curve, torch=str(torch.__version__), numpy=np.__version__,
               seconds=round(time.monotonic()-t0,2))
    tmp = done.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1, allow_nan=False))
    tmp.replace(done)
    return f"{job} {rec['seconds']}s"


def audit():
    rows, curves, seen = [], [], {}
    for job in visual_jobs():
        rec = json.loads((folder(job)/"run.json").read_text())
        assert rec["job"] == list(job) and rec["protocol"] == digest(HERE/"protocol_rgb.md")
        assert rec["weights"] == digest(folder(job)/"5000.pt")
        key = dict(split=job[0], seed=job[1], head=job[2])
        paired = rec["batches"],rec["trunk"]
        assert seen.setdefault(job[:2],paired) == paired
        rows.append(dict(**key,**{k:rec[k] for k in ("trunk","batches","weights","torch","numpy")}))
        curves.extend(dict(**key,**r) for r in rec["curve"])
    write(HERE/"results/E16/training.csv",rows)
    write(HERE/"results/E16/validation.csv",curves)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--audit-only", action="store_true")
    opt = p.parse_args()
    if not opt.audit_only:
        run_pool(fit,visual_jobs(),opt.workers)
    audit()
