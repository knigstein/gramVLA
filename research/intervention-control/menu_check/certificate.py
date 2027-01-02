"""Integer verification of a discrete counterexample. Requires Python and the two example tables."""
from pathlib import Path
import csv
from math import isqrt

HERE = Path(__file__).resolve().parent


def distance(a, b):
    # Bounds in 1e-9 units, even if every supplied coordinate varies by +/-1.
    # Each endpoint varies by <=sqrt(2), so the norm varies by <3.
    lo = isqrt(sum((p-q)**2 for p,q in zip(a,b)))
    return max(0, lo-3), lo+4


def difference(p, q):
    # Hull of |p-q| for values in two closed intervals.
    return max(0, p[0]-q[1], q[0]-p[1]), max(p[1]-q[0], q[1]-p[0])


def verify(filename, radius, minima, rms_pct, loss_pct, lift_permille):
    # radius is an extra Euclidean perturbation of the shared goal in 1e-9 units.
    def shifted(interval):
        lo, hi = interval
        return max(0, lo-radius), hi+radius

    with (HERE/filename).open(newline="") as f:
        records = list(csv.DictReader(f))
    assert [int(r["k"]) for r in records] == list(range(17))
    vectors = {m:[(int(r[m+"x"]), int(r[m+"y"])) for r in records] for m in "GDLS"}
    g = vectors["G"][0]
    assert set(vectors["G"])=={g}
    assert {vectors[m][0] for m in "DLS"}=={(0,0)}
    costs = {m:[shifted(distance(v,g)) for v in vectors[m]] for m in "DLS"}
    errors = {m:[distance(x,y) for x,y in zip(vectors[m],vectors["D"])] for m in "LS"}
    residuals = {m:[difference(x,y) for x,y in zip(costs[m],costs["D"])] for m in "LS"}
    for seq in (errors, residuals):
        margin = min(seq["L"][k][0]-seq["S"][k][1] for k in range(1,17))
        assert margin > (100000 if radius==0 else 0)
        print("Minimum guaranteed advantage, units 1e-9", margin)
    assert 100**2*sum(y*y for x,y in errors["S"]) < rms_pct**2*sum(x*x for x,y in errors["L"])
    for name, i in zip("DLS", minima):
        best = costs[name][i][1]
        assert all(low>best for j,(low,_) in enumerate(costs[name]) if i!=j)
    size = shifted(distance(g,(0,0)))[1]
    loss_l = costs["D"][minima[1]][1]
    loss_s = costs["D"][minima[2]][0]
    assert 1000*(loss_s-loss_l)>lift_permille*size
    assert 100*loss_s>loss_pct*loss_l
    print("All strict comparisons passed")


if __name__=="__main__":
    for radius in (0,30000):
        verify("example.csv", radius, (14,15,16), 45, 161, 78)
        verify("replication_example.csv", radius, (12,14,16), 67, 157, 187)
