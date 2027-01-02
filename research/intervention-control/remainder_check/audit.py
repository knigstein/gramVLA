"""E20 local audit. Compare explicit tail intermediates with propagated bounds."""
import csv
from pathlib import Path
import sys

if not __debug__:
    raise RuntimeError("Run without -O.")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import data, load, torch, np, path
from vision import bundles, load_rgb, folder
from torch.nn import functional as F
import remainder as study

DTYPE = torch.float64
IDS = [0, 1, 17, 63]


def forward(policy, h):
    """Explicit four-head tail, collecting the vector before and after each map."""
    values = {"patch": h}
    for index, block in enumerate(policy.blocks[2:], 2):
        norm = block.norm1(h)
        layer = block.attn
        packed = F.linear(norm, layer.in_proj_weight, layer.in_proj_bias)
        q, k, v = packed.reshape(len(h), 4, 3, 4, 16).permute(2, 0, 3, 1, 4)
        logits = (q @ k.transpose(-2, -1))/4
        weights = logits.softmax(dim=-1)
        mixture = weights @ v
        flat = mixture.transpose(1, 2).reshape(len(h), 4, 64)
        attn = layer.out_proj(flat)
        x = h + attn
        norm2 = block.norm2(x)
        z = block.mlp[0](norm2)
        nonlinear = F.gelu(z)
        mlp = block.mlp[2](nonlinear)
        h = x + mlp
        states = dict(norm1=norm, q=q, k=k, v=v, logits=logits, weights=weights,
                      mixture=mixture, flat=flat, attn=attn, x=x, norm2=norm2,
                      z=z, nonlinear=nonlinear, mlp=mlp, h=h)
        values.update({f"{index}/{key}": value for key, value in states.items()})
    features = (h[:, 3] @ torch.cat((policy.P_x, policy.P_y), dim=1)).reshape(-1, 2, 2)
    logits = features @ policy.psi[:, :2].T
    probs = logits.softmax(dim=-1)
    action = probs @ policy.centers
    values.update(features=features, logits=logits, probs=probs, action=action)
    return values


def scenes(rgb, job, sets):
    model = (load_rgb if rgb else load)(job)
    sample = sets["test"]
    h = model.forward_to(sample.xy.double()[:128], sample.instr[:128])
    ids = torch.arange(0, 128, 2)
    start = h[ids]
    donor = h[ids+1, 3] - h[ids, 3]
    truth = sample.action.double()[ids+1]-sample.action.double()[ids]
    policy = model.policy if rgb else model
    return policy, start, donor, truth, transfer(model, policy, sets["calibration"])


def directions(start, donor):
    # Coordinate basis, signed donor and independent Gaussian directions.
    eye = torch.eye(64, dtype=DTYPE)[None].expand(len(start), -1, -1)
    random = torch.randn((len(start), 8, 64), dtype=DTYPE,
                         generator=torch.Generator().manual_seed(85491))
    dirs = torch.cat((eye, donor[:, None], -donor[:, None], random), dim=1)
    return F.normalize(dirs, dim=-1)


def ball(jac, target, radius):
    """Independent two-dimensional normal equations with scalar multiplier."""
    gram = jac @ jac.transpose(-2, -1)
    eig, axes = torch.linalg.eigh(gram)
    assert torch.all(eig > 0)
    coeff = (axes.transpose(-2, -1) @ target[..., None]).squeeze(-1)
    def candidate(multiplier):
        y = (axes @ (coeff/(eig+multiplier))[..., None])
        return (jac.transpose(-2, -1) @ y).squeeze(-1)
    left = torch.zeros_like(eig[..., :1])
    right = torch.ones_like(left)
    assert torch.all(candidate(right).norm(dim=-1) <= radius)
    for _ in range(90):
        mid = .5*(left+right)
        outside = candidate(mid).norm(dim=-1, keepdim=True) > radius
        left = torch.where(outside, mid, left)
        right = torch.where(outside, right, mid)
    step = candidate(right)
    assert torch.all(step.norm(dim=-1) <= radius+1e-13)
    residual = target - (jac @ step[..., None]).squeeze(-1)
    return step, residual.norm(dim=-1)


def reflect(policy, start, donor):
    """Reference directional derivatives via forward-mode autodiff."""
    dirs = directions(start, donor)
    count = dirs.shape[1]
    x = start.repeat_interleave(count, dim=0)
    step = torch.zeros_like(x)
    step[:, 3] = dirs.flatten(0, 1)
    def unpack(entries):
        return {name: value.unflatten(0, (len(start), count))
                for name, value in entries.items()}
    base, tangent = torch.func.jvp(lambda h: forward(policy, h), (x,), (step,))
    torch.testing.assert_close(base["action"], policy.forward_from(x)["action"],
                               rtol=0, atol=1e-12)
    def change(radius):
        after = forward(policy, x+radius*step)
        torch.testing.assert_close(after["action"], policy.forward_from(x+radius*step)["action"],
                                   rtol=0, atol=1e-12)
        return unpack({k: after[k]-base[k]-radius*tangent[k] for k in after})
    return unpack(base), unpack(tangent), change


def transfer(model, policy, sample):
    h = model.forward_to(sample.xy.double(), sample.instr)
    # Distinct offsets per sample. Differentiate each summed feature, then
    # average the resulting rows, rather than using the mean-logit routine.
    def features(offset):
        moved = torch.cat((h[:, :3], h[:, 3:4]+offset[:, None]), dim=1)
        return forward(policy, moved)["features"].sum(0)
    jac = torch.func.jacrev(features)(torch.zeros_like(h[:, 3])).mean(2)
    return policy.psi[:, :2] @ jac


def forecast(policy, h, direction, jac, radius):
    out = forward(policy, h)
    moved = h.clone()
    moved[:, 3] += radius*direction
    observed = forward(policy, moved)["action"] - out["action"]
    logits_shift = torch.einsum("abk,nk->nab", jac, radius*direction)
    def read(logits):
        return logits.softmax(-1) @ policy.centers
    _, tangent = torch.func.jvp(read, (out["logits"],), (logits_shift,))
    assert torch.all(observed.norm(dim=1) > 1e-14)
    absolute = (tangent-observed).norm(dim=1)
    return absolute, absolute/observed.norm(dim=1)


def audit_chain(policy, start, base, tangent, residues, radius):
    """Check every exposed intermediate value, linear map and error bound."""
    rows = []
    def check(name, state):
        value, jac, error = state[:3]
        reference = tangent[name][:, :64].movedim(1, -1)
        assert reference.shape == jac.shape
        delta = (jac-reference).abs().max().item()
        assert delta < 5e-12, (name, delta)
        torch.testing.assert_close(value, base[name][:, 0], rtol=0, atol=5e-12)
        measured = residues[name].abs() if name == "action" else residues[name].norm(dim=-1)
        assert measured[:, 0].shape == error.shape
        assert torch.all(error >= 0), name
        ex = error[:, None].expand_as(measured)
        assert torch.all(measured <= ex + 5e-12), (name, (measured-ex).max())
        valid = torch.isfinite(ex) & (ex > 0)
        ratio = (measured[valid]/ex[valid]).max().item() if valid.any() else float("nan")
        rows.append((name, delta, int(valid.sum()), measured.numel(), ratio))
    x = start
    jac = tangent["patch"][:, :64].movedim(1, -1)
    error = torch.zeros_like(start[..., 0])
    for i, block in enumerate(policy.blocks[2:], 2):
        ln = study.ln(block.norm1, x, jac, error, radius)
        check(f"{i}/norm1", ln)
        for key, bound in zip(("q", "k", "v"), study.qkv(block.attn, *ln, radius)):
            check(f"{i}/{key}", bound)
        att = study.attention(block.attn, *ln, radius)
        check(f"{i}/attn", att)
        x, jac, error = [u+v for u, v in zip((x, jac, error), att)]
        check(f"{i}/x", (x, jac, error))
        ln2 = study.ln(block.norm2, x, jac, error, radius)
        check(f"{i}/norm2", ln2)
        mlp = study.mlp(block.mlp, *ln2, radius)
        check(f"{i}/mlp", mlp)
        x, jac, error = [u+v for u, v in zip((x, jac, error), mlp)]
        check(f"{i}/h", (x, jac, error))
    output = study.output(policy, x[:, 3], jac[:, 3], error[:, 3], radius)
    check("action", output)
    return rows, output[2]


def dual(jac, goal, radius, errors):
    step, distance = ball(jac, goal, radius)
    residual = goal-(jac @ step[..., None]).squeeze(-1)
    direction = residual/distance[:, None].clamp_min(1e-14)
    support = radius*(jac.transpose(-2, -1) @ direction[..., None]).norm(dim=-2).squeeze(-1)
    raw = (goal*direction).sum(-1)-support
    assert torch.all(abs(raw.clamp_min(0.)-distance) < 1e-12)
    penalized = raw-(errors*direction.abs()).sum(-1)
    return torch.where(torch.isfinite(penalized), penalized.clamp_min(0.), 0.)


def audit(rgb, index):
    label = "rgb" if rgb else "point"
    split, seed = (1601+index, 341+2*index) if rgb else (1301+index, 241+3*index)
    job = (split, seed, "Q0.25")
    archive = (folder if rgb else path)(job).parent / "E20.npz"
    sets = (bundles if rgb else data)(split)
    q, hq, dq, truth, tq = scenes(rgb, job, sets)
    c, hc, dc, truth_c, tc = scenes(rgb, (split, seed, "C2"), sets)
    assert torch.equal(truth_c, truth)
    def output_sum(offset):
        moved = torch.cat((hq[:, :3], hq[:, 3:4]+offset[:, None]), dim=1)
        return forward(q, moved)["action"].sum(0)
    jac = torch.func.jacrev(output_sum)(torch.zeros_like(hq[:, 3])).transpose(0, 1)
    if not index:
        base, tangent, change = reflect(q, hq[IDS], dq[IDS])
        torch.testing.assert_close(tangent["action"][:, :64].transpose(1, 2), jac[IDS],
                                   rtol=0, atol=1e-12)
    baseline = forward(c, hc)["action"]
    counters = {}
    discrepancy = 0.
    with np.load(archive) as results:
        for radius in (.001, .01, .1, 2.):
            if not index:
                rows, sample_errors = audit_chain(q, hq[IDS], base, tangent, change(radius), radius)
                print(label, radius, "max derivative discrepancy", max(r[1] for r in rows),
                      "finite nonzero / all comparisons", sum(r[2] for r in rows), sum(r[3] for r in rows),
                      "max residual/bound", np.nanmax([r[4] for r in rows]),
                      "action max residual/bound", rows[-1][4], flush=True)
            pc = forecast(c, hc, F.normalize(dc, dim=-1), tc, radius)
            pq = forecast(q, hq, F.normalize(dq, dim=-1), tq, radius)
            win = (pq[0] < pc[0]) & (pq[1] < pc[1])
            for scale in (("tenth",) if radius == 2 else (.005, .01, .02)):
                def saved(name):
                    return torch.from_numpy(results[f"{radius}_{scale}_{name}"])
                errors = saved("errors")
                assert torch.all(errors >= 0)
                if not index:
                    torch.testing.assert_close(sample_errors, errors[IDS], rtol=1e-9, atol=1e-12)
                goal = .1*truth if radius == 2 else radius*scale*F.normalize(truth, dim=-1)
                low = dual(jac, goal, radius, errors)/goal.norm(dim=1)
                moved = hc.clone()
                step = saved("x_c")
                assert torch.all(step.norm(dim=1) <= radius)
                moved[:, 3] += step
                high = (forward(c, moved)["action"]-baseline-goal).norm(dim=1)/goal.norm(dim=1)
                for key, actual in (("lower", low), ("upper", high), ("gap", low-high)):
                    torch.testing.assert_close(actual, saved(key), rtol=0, atol=1e-8)
                    discrepancy = max(discrepancy, (actual-saved(key)).abs().max().item())
                assert torch.equal(win, saved("better"))
                good = (low-high) > .01
                assert torch.equal(good, saved("gap") > .01)
                sizes = goal.norm(dim=1)
                counters[label, str(radius), str(scale)] = dict(
                    finite=int(torch.isfinite(errors).all(1).sum()), nonzero=int((low > 0).sum()),
                    separated=int(good.sum()), better=int(win.sum()), joint=int((good & win).sum()),
                    upper_rms=float((high*sizes).norm()/sizes.norm()),
                    lower_rms=float((low*sizes).norm()/sizes.norm()),
                    gap_median=float(np.median((low-high).numpy())))
    return counters, discrepancy


def summarize():
    def table(name):
        with (study.DEST/name).open() as stream:
            return list(csv.DictReader(stream))
    observed = table("splits.csv")
    summary = table("summary.csv")
    assert len(observed) == 240 and len(summary) == 20
    key = lambda r: (r["suite"], r["b"], r["scale"])
    index = {(key(r), int(r["split"])): r for r in observed}
    cohorts = {}
    maximum = 0.
    for rgb in (False, True):
        for i in range(12):
            counters, error = audit(rgb, i)
            maximum = max(maximum, error)
            for group, metrics in counters.items():
                cohorts.setdefault(group, []).append(metrics)
                recorded = index[group, (1601 if rgb else 1301)+i]
                for field, value in metrics.items():
                    assert abs(value-float(recorded[field])) < 1e-8, (group, i, field)
    print("Largest normalized discrepancy", maximum)
    for row in summary:
        cohort = cohorts[key(row)]
        assert len(cohort) == 12
        for field in ("finite", "nonzero", "separated", "better", "joint"):
            values = [r[field] for r in cohort]
            assert sum(values) == int(row[field+"_count"])
            assert np.median(values)/64 == float(row[field])
        for field in ("lower_rms", "upper_rms", "gap_median"):
            assert abs(np.median([r[field] for r in cohort])-float(row[field])) < 1e-8
        wins = sum(r["lower_rms"]-r["upper_rms"] > .01 for r in cohort)
        assert wins == int(row["aggregate_wins"])
    print("All 240 split rows and 20 summary rows matched.")


if __name__ == "__main__":
    summarize()
