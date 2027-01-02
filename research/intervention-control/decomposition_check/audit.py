"""E21 audit using only trained weights, the shared data and the resulting CSVs.

Recompute calibration and test derivatives with no saved E14 Jacobians.
"""
import csv
from collections import defaultdict
from pathlib import Path
import sys

if not __debug__:
    raise RuntimeError("Run without -O.")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import torch, np, load, data
from vision import load_rgb, bundles
from rotation import load as load_rotated

REPORT = HERE.parent/"results"/"E21"
FAMILIES = {
    "point": (1301, 241, 3, load, data, (("Q0.25", "C2"), ("Qbase", "C2"))),
    "rgb": (1601, 341, 2, load_rgb, bundles, (("Q0.25", "C2"),)),
    "rotation": (1901, 441, 2, load_rotated, data,
                 (("R0", "R90"), ("R90", "R45"), ("U0", "R0"), ("U0", "R90"))),
}
COUNTS = ("raw_inner", "raw_outer", "matched_inner", "matched_outer", "n")


def csv_table(name, keys):
    with (REPORT/(name+".csv")).open() as stream:
        rows = list(csv.DictReader(stream))
    result = {tuple(row[k] for k in keys.split()): row for row in rows}
    assert len(result) == len(rows)
    return result


def factors(model, sets):
    test, cal = sets["test"], sets["calibration"]
    assert torch.all(test.instr[:128:2] == 0)
    obs = torch.cat((test.xy[:128:2], cal.xy)).double()
    instr = torch.cat((test.instr[:128:2], cal.instr))
    h = model.forward_to(obs, instr)
    assert h.shape == (320, 4, 64)
    policy = getattr(model, "policy", model)
    def joint(offset):
        changed = h.clone()
        changed[:, 3] += offset
        hidden = model.forward_tail(changed)[:, 3]
        v = torch.cat([hidden @ p for p in (model.P_x, model.P_y)], dim=1)
        action = policy.readout(hidden)["action"]
        return torch.cat((v, action), dim=1).sum(0), v
    deriv, features = torch.func.jacrev(joint, has_aux=True, chunk_size=1)(torch.zeros_like(h[:, 3]))
    deriv = deriv.movedim(0, 1)
    feature_jac = deriv[:, :4].reshape(len(h), 2, 2, 64)
    J = feature_jac[:64]
    Jbar = feature_jac[64:].mean(0)
    K = deriv[:64, 4:]
    # Derivative of the actual expected-bin readout, independently of the
    # covariance expression used in the main analysis.
    z = features[:64].reshape(64, 2, 2).detach().requires_grad_()
    logits = z @ policy.psi[:, :2].T
    y = logits.softmax(dim=-1) @ policy.centers
    g = torch.autograd.grad(y.sum(), z)[0]
    gain = g.norm(dim=-1)
    v = K/gain[..., None]
    unit = g/gain[..., None]
    directed = (unit[..., None, :] @ J).squeeze(-2)
    torch.testing.assert_close(v, directed, atol=1e-10, rtol=1e-10)
    predicted = (unit[..., None, :] @ Jbar).squeeze(-2)
    t = v.norm(dim=-1)
    err = (v-predicted).norm(dim=-1)/t
    # Compute sin via orthogonal projection and area via the singular values.
    basis = K/K.norm(dim=-1, keepdim=True)
    proj = (basis[:, 0]*basis[:, 1]).sum(-1, keepdim=True)
    sine = (basis[:, 0]-proj*basis[:, 1]).norm(dim=-1)
    radius = torch.linalg.svdvals(K).prod(dim=1).sqrt()
    length = h[:64, 3].norm(dim=-1)
    sizes = torch.linalg.svdvals(J).norm(dim=-1)
    align = t/sizes
    assert torch.all(align <= 1+1e-12)
    raw = dict(gain=gain, transport=t, angle=sine.sqrt(), radius=radius, token=length,
               relative_radius=length*radius, transfer_error=err,
               norm_J=sizes, alignment=align)
    logs = {}
    for name, values in raw.items():
        assert torch.isfinite(values).all() and torch.all(values > 0)
        logs[name] = float(values.log().mean())
    assert abs(logs["gain"]+logs["transport"]+logs["angle"]-logs["radius"]) < 1e-11
    assert abs(logs["alignment"]+logs["norm_J"]-logs["transport"]) < 1e-11
    return K, gain, logs, length


def compare(test, reference):
    B, gb, lb, tb = test
    A, ga, la, ta = reference
    # Symmetric 2x2 difference. Sylvester's criterion gives an independent
    # strict test without whitening or a generalized singular value problem.
    def positive(s):
        return ((s[:, 0, 0] > 0) &
                (s[:, 0, 0]*s[:, 1, 1] > s[:, 0, 1].square()))
    def masks(matrix):
        ref = A @ A.mT
        test = matrix @ matrix.mT
        return positive(99**2*ref-101**2*test), positive(99**2*test-101**2*ref)
    raw = masks(B)
    matched = masks((B/gb[..., None])*ga[..., None])
    both = [int(x.sum()) for x in (*raw, *matched)] + [len(A)]
    # Post-hoc comparison with the same fractional token radius on each side.
    inner, outer = masks(B*(tb/ta)[:, None, None])
    rel = tuple(int(x.sum()) for x in (inner, outer, raw[0] & outer, raw[1] & inner))
    return {key: lb[key]-la[key] for key in lb}, dict(zip(COUNTS, both)), rel


def audit():
    models = csv_table("models", "suite split seed head")
    pairs = csv_table("pairs", "suite split seed head reference")
    splits = csv_table("splits", "suite head reference split")
    summary = csv_table("summary", "suite head reference")
    assert (len(models), len(pairs), len(splits), len(summary)) == (252, 192, 84, 7)
    fields = tuple(k for k in next(iter(models.values())) if k not in ("suite", "split", "seed", "head"))
    discrepancy = defaultdict(float)
    def verify(table, key, predicted):
        for field, value in predicted.items():
            error = abs(float(table[key][field])-value)
            assert error < 1e-8, (key, field, value, table[key][field])
            discrepancy[field] = max(discrepancy[field], error)
    def from_log(logs):
        return {k: float(np.exp(logs[k])) for k in fields}
    cohorts = defaultdict(list)
    fractional = defaultdict(list)
    with (HERE.parent/"local"/"limit_check"/"ellipse_splits.csv").open() as handle:
        previous = {(r["suite"], int(r["split"]), r["head"], r["metric"]):
                    (int(r["all_forward"]), int(r["all_reverse"]))
                    for r in csv.DictReader(handle)}
    for family, (split0, seed0, initials, loader, get, comparisons) in FAMILIES.items():
        names = sorted({name for pair in comparisons for name in pair})
        for i in range(12):
            split = split0+i
            sets = get(split)
            partition = defaultdict(list)
            for seed in range(seed0+initials*i, seed0+initials*(i+1)):
                stats = {}
                key = family, str(split), str(seed)
                for head in names:
                    model = loader((split, seed, head))
                    stats[head] = factors(model, sets)
                    verify(models, key+(head,), from_log(stats[head][2]))
                for h, ref in comparisons:
                    log_pair, counts, relative = compare(stats[h], stats[ref])
                    verify(pairs, key+(h, ref), from_log(log_pair) | counts)
                    partition[family, h, ref].append((log_pair, counts))
                    fractional[family, h, ref].append(relative)
                    if family != "rotation" and seed == seed0+initials*i:
                        assert previous[family, split, h, "relative"] == relative[:2]
                        assert previous[family, split, h, "absolute"] == (
                            counts["raw_inner"], counts["raw_outer"])
            for group, records in partition.items():
                mean = {k: np.mean([r[k] for r, _ in records]) for k in fields}
                total = {k: sum(c[k] for _, c in records) for k in COUNTS}
                verify(splits, group+(str(split),), from_log(mean) | total)
                cohorts[group].append((mean, total))
            print(family, split, "verified", flush=True)
    rng = np.random.Generator(np.random.PCG64(20270102))
    # Represent each bootstrap resample by its 12 multiplicities.
    resamples = rng.choice(12, size=(20_000, 12), replace=True)
    weights = np.eye(12)[resamples].mean(axis=1)
    for group, records in cohorts.items():
        results = {k: sum(c[k] for _, c in records) for k in COUNTS}
        for k in fields:
            values = np.array([r[k] for r, _ in records])
            results[k] = np.exp(values.mean())
            results[k+"_smaller"] = int(np.sum(values < 0))
            q = np.percentile(weights @ values, [2.5, 97.5])
            results[k+"_lo"], results[k+"_hi"] = np.exp(q)
        verify(summary, group, results)
        print(*group, "fractional inner/outer and paired flips in->out/out->in",
              *np.sum(fractional[group], axis=0),
              "of", results["n"])
    print("Largest absolute discrepancy", max(discrepancy.values()))
    print("Verified fields", *fields)


if __name__ == "__main__":
    audit()
