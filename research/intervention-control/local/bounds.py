"""Finite counterexample for a 33-bin action readout. Integer interval proof.

Run with Python 3.11+ without -O. Only reported decimals use formatting.
All comparisons in the proof use directed integer interval arithmetic.
"""
from dataclasses import dataclass
from math import factorial, isqrt

if not __debug__:
    raise RuntimeError("Proof relies on assertions. Run without -O.")

S = 10**20
ORDER = 36


def ceil_div(n, d):
    return -(-n // d)


def interval(v):
    return v if isinstance(v, I) else I(v*S, v*S)


@dataclass(frozen=True)
class I:
    lo: int
    hi: int

    def __post_init__(self):
        assert type(self.lo) is int and type(self.hi) is int and self.lo <= self.hi

    def __add__(self, x):
        x = interval(x)
        return I(self.lo + x.lo, self.hi + x.hi)

    __radd__ = __add__

    def __neg__(self):
        return I(-self.hi, -self.lo)

    def __sub__(self, x):
        return self + (-x)

    def __rsub__(self, x):
        return -self + x

    def __mul__(self, x):
        x = interval(x)
        products = (self.lo*x.lo, self.lo*x.hi, self.hi*x.lo, self.hi*x.hi)
        return I(min(products)//S, ceil_div(max(products), S))

    __rmul__ = __mul__

    def __truediv__(self, x):
        x = interval(x)
        assert x.lo > 0
        if x.lo == x.hi:
            return I(self.lo*S//x.lo, ceil_div(self.hi*S, x.lo))
        return self * I(S*S//x.hi, ceil_div(S*S, x.lo))

    def square(self):
        a, b = self.lo**2, self.hi**2
        return I(0 if self.lo <= 0 <= self.hi else min(a, b)//S, ceil_div(max(a, b), S))

    def root(self):
        assert self.lo >= 0
        return I(isqrt(self.lo*S), isqrt(self.hi*S) + 1)

    def exp(self):
        assert self.lo >= -3*S and self.hi <= 3*S
        # |exp(z)-sum_{j<=36} z^j / j!| <= exp(3) 3^37 / 37!, exp(3) < 27.
        error = ceil_div(S * 27 * 3**(ORDER+1), factorial(ORDER+1))
        q = interval(1)
        for j in range(ORDER, 0, -1):
            q = 1 + (self*q)/j
        result = q + I(-error, error)
        assert result.lo > 0
        return result

    def bounds(self, digits=7):
        scale = 10**digits
        def fmt(x):
            return ("-" if x < 0 else "") + f"{abs(x)//scale}.{abs(x)%scale:0{digits}d}"
        return f"[{fmt(self.lo*scale//S)}, {fmt(ceil_div(self.hi*scale, S))}]"


def fraction(n, d=1):
    return interval(n)/d


def box(lower, upper, denom):
    return I(fraction(lower, denom).lo, fraction(upper, denom).hi)


A = [fraction(i, 16) for i in range(-16, 17)]
M = fraction(17, 48)
E = [(x.square()-M)*fraction(768, 217).root() for x in A]
ROOT2 = interval(2).root()
CODES = {
    "pi/4": [(ROOT2*(a-e), (a+e)/ROOT2) for a, e in zip(A, E)],
    "pi/2": [(-2*e, a) for a, e in zip(A, E)]
}
BUDGET = fraction(1, 10)
GOAL = fraction(1, 40)
SLOPES = (fraction(3, 4), fraction(5, 4))
QUARTER = fraction(1, 4)


def response(codes, x, y, slope=None):
    weights = [(x*c + y*d).exp() for c, d in codes]
    denominator = sum(weights)
    mean = sum(a*w for a, w in zip(A, weights))/denominator
    if slope is None:
        return mean
    derivative = sum((a-mean)*w*(slope*c + QUARTER*d)
                     for a, w, (c, d) in zip(A, weights, codes))/denominator
    return mean, derivative


def fitting():
    # For each fixed x the pi/2 head is strictly increasing in y.
    first, second = CODES["pi/4"], CODES["pi/2"]
    for value, low, high, side in [(25, 7522, 7523, -1), (27, 7538, 7539, 1)]:
        x = fraction(value, 1000)
        bottom = response(second, x, fraction(low, 10000))
        top = response(second, x, fraction(high, 10000))
        assert bottom.hi < QUARTER.lo and top.lo > QUARTER.hi
        other = response(first, x, box(low, high, 10000))
        assert ((other-QUARTER)*side).lo > 0
        print("B, x", x.bounds(3), "pi/2 at ends", bottom.bounds(), top.bounds(),
              "pi/4 enclosure", other.bounds())
    # Covers the entire x interval, hence also the common solution.
    x, y = box(25, 27, 1000), box(74, 77, 100)
    assert response(second, x, fraction(74, 100)).hi < QUARTER.lo
    assert response(second, x, fraction(77, 100)).lo > QUARTER.hi
    for name, c in CODES.items():
        for s in SLOPES:
            _, derivative = response(c, x, y, s)
            assert derivative.lo > 0 or derivative.hi < 0
            print("B, derivative", name, s.bounds(2), derivative.bounds())


def score(values, pred):
    return (sum((a-pred).square() for a in values)/sum(a.square() for a in values)).root()


def slope_enclosure(codes, slope):
    # mu(t)/t is the average derivative on [0,t]. For a partial last segment,
    # lower/upper averages have form (sum + r*value)/(count + r).
    # Both extrema over 0 <= r <= 1 occur at endpoints (constant if count=0).
    total = interval(0)
    averages = []
    for j in range(64):
        t = box(j, j+1, 1024)
        _, derivative = response(codes, slope*t, QUARTER*t, slope)
        total = total + derivative
        averages.append(total/(j+1))
    return I(min(x.lo for x in averages), max(x.hi for x in averages))


def covariance_design():
    # d_i = ell/8 times this integer row with columns 1,2 multiplied by sqrt(2).
    def sign(r, k):
        return 1 - 2*((r & k).bit_count() % 2)
    seen = set()
    for flip in range(5):  # 0 for calibration, 1..4 for the four test blocks.
        rows = []
        for j in (1, 2):
            counts = {1: 0, -1: 0}
            for r in range(64):
                v = [int(j == 1), int(j == 2)]
                v.extend(sign(r, k)*(-1 if flip == k else 1) for k in range(1, 63))
                assert 2*sum(x*x for x in v[:2]) + sum(x*x for x in v[2:]) == 64
                assert sum(v[:2]) == 1 and tuple(v) not in seen
                seen.add(tuple(v))
                counts[sign(r, 63)] += 1
                if r == 31:  # First 64 test scenes, in order (r, j).
                    assert counts == {1: 16, -1: 16}
                rows.append(v)
            assert counts == {1: 32, -1: 32}
        cols = list(zip(*rows))
        for i, col in enumerate(cols):
            for j in range(i+1):
                cross = sum(a*b for a,b in zip(col, cols[j]))
                assert cross == (0 if i != j else 64 if i < 2 else 128)
    assert len(seen) == 128+512
    ell = fraction(5, 8)
    beta = ell/16 + (1 - ell.square()/4 + (ell/16).square()).root()
    length_sq = beta.square() - beta*ell/8 + ell.square()/4
    assert S-100 < length_sq.lo <= S <= length_sq.hi < S+100
    print("Covariance design: 128 + 512 distinct rows, beta", beta.bounds())


def continuum():
    # h_B-h_A = (5/8) e1 and G = alpha/4 = 0.4 b.
    g = fraction(2, 5)
    errors, through, gaps, covariance_gaps = {}, {}, {}, {}
    for name, codes in CODES.items():
        ends = [slope_enclosure(codes, s) for s in SLOPES]
        if name == "pi/4":
            assert all(y.lo > g.hi for y in ends)
        else:
            assert all(0 < y.lo <= y.hi < g.lo for y in ends)
        pred = sum(a*(c+QUARTER*d) for a, (c, d) in zip(A, codes))/33
        errors[name] = score(ends, pred)
        through[name] = score(ends, slope_enclosure(codes, interval(1)))
        gaps[name] = (sum((y-g).square() for y in ends)/(2*g.square())).root()
        # The covariance design uses only 1/sqrt(32) of the fixed step on
        # the active axis. Its free ball and optimal gap are unchanged.
        active_goal = g*interval(32).root()
        covariance_gaps[name] = (sum((y-active_goal).square() for y in ends)/
                                 (2*active_goal.square())).root()
        print(name, "0 < b <= 1/16", "response/b", *(y.bounds() for y in ends),
              "linear", errors[name].bounds(), "through readout", through[name].bounds(),
              "fixed goal", gaps[name].bounds(), "covariance fixed goal", covariance_gaps[name].bounds())
    assert errors["pi/2"].hi < errors["pi/4"].lo
    assert through["pi/2"].hi < through["pi/4"].lo
    assert gaps["pi/2"].lo > gaps["pi/4"].hi
    assert covariance_gaps["pi/2"].lo > covariance_gaps["pi/4"].hi


def prove():
    fitting()
    covariance_design()
    errors, through, gaps = {}, {}, {}
    for name, codes in CODES.items():
        endpoints = []
        for slope in SLOPES:
            bounds = []
            for k in range(-100, 100):
                t = box(k, k+1, 1000)
                _, derivative = response(codes, slope*t, QUARTER*t, slope)
                bounds.append(derivative.lo)
            assert min(bounds) > 0
            y = response(codes, slope*BUDGET, QUARTER*BUDGET)
            if name == "pi/4":
                assert y.lo > GOAL.hi
            else:
                assert 0 < y.lo <= y.hi < GOAL.lo
            endpoints.append(y)
            print(name, slope.bounds(2), "minimum derivative lower bound", min(bounds)//(S//1000),
                  "/ 1000, endpoint", y.bounds())
        pred = BUDGET*sum(a*(c+QUARTER*d) for a, (c, d) in zip(A, codes))/33
        exact_readout = response(codes, BUDGET, QUARTER*BUDGET)
        errors[name] = score(endpoints, pred)
        through[name] = score(endpoints, exact_readout)
        gaps[name] = interval(0) if name == "pi/4" else (
            sum((y-GOAL).square() for y in endpoints)/(2*GOAL.square())).root()
        print(name, "linear", errors[name].bounds(), "through readout", through[name].bounds(),
              "optimal relative residual", gaps[name].bounds())
    assert errors["pi/2"].hi < errors["pi/4"].lo
    assert through["pi/2"].hi < through["pi/4"].lo
    assert gaps["pi/2"].lo > gaps["pi/4"].hi
    continuum()
    print("All interval checks passed.")


if __name__ == "__main__":
    prove()
