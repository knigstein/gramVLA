"""Independent rational enclosures for the two 33-bin heads, Python 3.11+.

No imports of the original proof. Enclose moments of the exponential series,
then divide by t symbolically using E[a] = 0. This also handles t -> 0+.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import factorial, isqrt

if not __debug__:
    raise RuntimeError("Run without -O.")


@dataclass(frozen=True)
class Box:
    lo: F
    hi: F

    def __post_init__(self):
        assert isinstance(self.lo, F) and isinstance(self.hi, F) and self.lo <= self.hi

    def __add__(self, b):
        b = interval(b)
        return Box(self.lo + b.lo, self.hi + b.hi)

    __radd__ = __add__

    def __neg__(self):
        return Box(-self.hi, -self.lo)

    def __sub__(self, b):
        return self + (-b)

    def __mul__(self, b):
        b = interval(b)
        candidates = [x*y for x in (self.lo, self.hi) for y in (b.lo, b.hi)]
        return Box(min(candidates), max(candidates))

    __rmul__ = __mul__

    def __truediv__(self, b):
        b = interval(b)
        assert b.lo > 0
        return self*Box(1/b.hi, 1/b.lo)

    def power(self, n):
        assert isinstance(n, int) and n >= 0
        candidates = [self.lo**n, self.hi**n]
        if n and self.lo <= 0 <= self.hi:
            candidates.append(F(0))
        return Box(min(candidates), max(candidates))

    def sqrt(self):
        assert self.lo >= 0
        scale = 10**18
        def down(x):
            return isqrt((x * scale**2).__floor__())
        return Box(F(down(self.lo), scale), F(down(self.hi)+1, scale))

    def __str__(self):
        scale = 10**7
        lo = (self.lo*scale).__floor__()
        hi = (self.hi*scale).__ceil__()
        def display(x):
            return f"{'-' if x < 0 else ''}{abs(x)//scale}.{abs(x)%scale:07}"
        return f"[{display(lo)}, {display(hi)}]"


def interval(x):
    if isinstance(x, Box):
        return x
    assert isinstance(x, (F, int))
    return Box(F(x), F(x))


def pad(error):
    return Box(-error, error)


a = [F(k, 16) for k in range(-16, 17)]
m = sum(x*x for x in a)/33
v = sum((x*x - m)**2 for x in a)/33
assert not sum(a) and not sum(x**3 for x in a)
assert (m, v, m/v) == (F(17, 48), F(3689, 36864), F(768, 217))
e = [interval(m/v).sqrt() * (x*x - m) for x in a]
s = interval(2).sqrt()
heads = [[(s*(x + (-u)), s*(x+u)/2) for x, u in zip(a, e)],
         [(-2*u, interval(x)) for x, u in zip(a, e)]]
slopes = (F(3, 4), F(5, 4))


def exp_range(z):
    # exp(2) < 8, degree 26. Exploit monotonicity pointwise at both ends.
    assert z.lo > -2 and z.hi < 2
    def series(x):
        return sum(x**j/factorial(j) for j in range(27))
    return Box(series(z.lo), series(z.hi)) + pad(F(8*2**27, factorial(27)))


def check_b():
    g = F(1, 4)
    def residual(head, x, y):
        return sum((u-g)*exp_range(x*p+y*q) for u, (p, q) in zip(a, head))
    for xi, yi, sign in ((25, 7522, -1), (27, 7538, 1)):
        x = F(xi, 1000)
        y = Box(F(yi, 10000), F(yi+1, 10000))
        assert residual(heads[1], x, y.lo).hi < 0 < residual(heads[1], x, y.hi).lo
        assert (sign*residual(heads[0], x, y)).lo > 0
    x, y = Box(F(25, 1000), F(27, 1000)), Box(F(74, 100), F(77, 100))
    assert residual(heads[1], x, y.lo).hi < 0 < residual(heads[1], x, y.hi).lo
    for i, head in enumerate(heads):
        weights = [exp_range(x*p+y*q) for p, q in head]
        for c in slopes:
            # At any common exact fit, mu = g, so this is the derivative there.
            derivative = sum((u-g)*w*(c*p+q/4)
                             for u, w, (p, q) in zip(a, weights, head))/sum(weights)
            assert derivative.lo > 0 or derivative.hi < 0
            print(f"B head={i}, c={c}, derivative at fit {derivative}")


def series(head, c):
    z = [c*p+q/4 for p, q in head]
    assert all(-5 <= u.lo <= u.hi <= 5 for u in z)
    order = 16
    # A=E[a exp(tz)], B=E[exp(tz)]. Store order 0..16 of each.
    ac, bc = [], []
    for n in range(order + 1):
        coeff = [u.power(n)/(33*factorial(n)) for u in z]
        ac.append(sum(u*w for u, w in zip(a, coeff)))
        bc.append(sum(coeff))
    assert ac[0] == interval(0)

    def evaluate(t):
        assert -F(1, 10) <= t.lo <= t.hi <= F(1, 10)
        powers = [t.power(j) for j in range(order + 1)]
        def dot(cs):
            return sum(p*w for p, w in zip(powers, cs))
        def diff(cs):
            return dot([j*w for j, w in enumerate(cs) if j])
        # |tz| <= 1/2 and exp(1/2) < 2. Differentiate A and B first,
        # then truncate the exponential at order 15 for both derivatives.
        err = F(2, 2**17 * factorial(17))
        ratio_num = dot(ac[1:]) + pad(10*err)
        denom = dot(bc) + pad(err)
        derivative_err = pad(F(2*5, 2**16 * factorial(16)))
        da, db = diff(ac) + derivative_err, diff(bc) + derivative_err
        return ratio_num/denom, (da*denom-t*ratio_num*db)/denom.power(2)
    return evaluate, ac[1]


def hull(values):
    return Box(min(u.lo for u in values), max(u.hi for u in values))


def scores(series_for_c, linear, t, goal):
    left, right, forecast = [fn(t)[0] for fn in series_for_c]
    def score(pred, denom):
        return (((left-pred).power(2)+(right-pred).power(2))/denom).sqrt()
    response = left.power(2)+right.power(2)
    return (left, right, score(linear, response), score(forecast, response),
            score(goal, 2*goal**2))


def check_design():
    # Sylvester recursion, the first two columns of each design row have
    # their sqrt(2) multiplier omitted. Residual scale is ell/8 throughout.
    h = [[1]]
    for _ in range(6):
        h = [r+r for r in h] + [r+[-a for a in r] for r in h]
    seen = set()
    for flip in range(5):
        rows = []
        for row in h:
            signs = row[1:-1].copy()
            if flip:
                signs[flip-1] *= -1
            for j in (0, 1):
                v = [1-j, j] + signs
                rows.append(v)
                assert tuple(v) not in seen
                seen.add(tuple(v))
                assert 2*(v[0]-v[1])**2 + sum(x*x for x in signs) == 64
        assert sum(row[-1] for row in h[:32]) == sum(row[-1] for row in h) == 0
        if flip == 0:
            columns = list(zip(*rows))
            for i, x in enumerate(columns):
                for j, y in enumerate(columns):
                    assert sum(u*v for u, v in zip(x, y)) == (64 if i < 2 else 128)*(i == j)
    assert len(seen) == 640
    ell = F(5, 8)
    def eq(beta):
        gamma = beta - ell/8
        return interval(beta**2 + gamma**2 + ell**2/4 - 1) - interval(beta*ell)/interval(32).sqrt()
    assert eq(ell/8).hi < 0 < eq(F(1)).lo
    # The direction w=(v1-v2)/sqrt(2) has squared overlap 1/64 with every d/ell.
    # The two eigenvalues of Q=I-2ww'/3 in the active plane are 1 and 1/3.
    radius2 = 1-F(2, 3)/64
    axis2, component2 = radius2/F(2, 3), 2*radius2
    assert (radius2, axis2, component2) == (F(95, 96), F(95, 64), F(95, 48))
    return interval(axis2).sqrt(), interval(component2).sqrt()


def different_metrics(fns, axis, component):
    # The fixed edit uses b/sqrt(32) in the target dimension. At pi/2 a
    # component bound gives a lower error, and a pure-axis trial an upper.
    g = F(2, 5)
    def goal_loss(factor):
        values = []
        for j in range(32):
            t = Box(F(j, 512), F(j+1, 512))*factor
            scaled = [factor*fn(t)[0] for fn in fns[:2]]
            assert all(0 < x.lo <= x.hi < g for x in scaled)
            values.append((sum((x-g).power(2) for x in scaled)/(2*g*g)).sqrt())
        return hull(values)
    fixed = [goal_loss(interval(1)/interval(32).sqrt())]
    if axis is not None:
        fixed.extend([goal_loss(component), goal_loss(axis)])
    return fixed


def main():
    check_b()
    axis, component = check_design()
    report, extra, metrics = [], [], []
    for i, head in enumerate(heads):
        models = [series(head, c) for c in (*slopes, F(1))]
        fns, linear = [m[0] for m in models], models[-1][1]
        for fn, c in zip(fns, slopes):
            derivative = hull([fn(Box(F(j, 160), F(j+1, 160)))[1] for j in range(-16, 16)])
            assert derivative.lo > 0
            print(f"head={i}, c={c}, derivative over [-0.1,0.1] {derivative}")
        g = F(2, 5)
        by_interval = [scores(fns, linear, Box(F(j, 512), F(j+1, 512)), g)
                       for j in range(32)]
        row = [hull(x) for x in zip(*by_interval)]
        print(f"head={i}, M1/b M2/b P_linear P_readout E", *row)
        for u in row[:2]:
            assert (u.lo > g if i == 0 else 0 < u.lo <= u.hi < g)
        report.append(row)
        metrics.append(different_metrics(fns, axis if i else None, component))
        print(f"head={i}, E15 fixed edit", metrics[-1][0])
        extra.append(scores(fns, linear, interval(F(1, 10)), F(1, 4)))
        print(f"head={i}, ell=1, alpha=0.1", *extra[-1])
    for rows in (report, extra):
        for j in (2, 3):
            assert rows[0][j].lo > rows[1][j].hi
    assert report[0][4].hi < report[1][4].lo and report[1][4].lo > F(77, 100)
    assert metrics[0][0].hi < metrics[1][0].lo
    state = Box(metrics[1][1].lo, metrics[1][2].hi)
    assert F(68, 100) < state.lo <= state.hi < report[1][4].lo
    print("head=1, anisotropic state ellipsoid, optimum", state)
    assert all(w.lo > F(1, 4) for w in extra[0][:2])
    assert all(0 < w.lo <= w.hi < F(1, 4) for w in extra[1][:2])
    assert F("0.6819692") < extra[1][4].lo <= extra[1][4].hi < F("0.6819693")
    print("Independent rational checks passed.")


if __name__ == "__main__":
    main()
