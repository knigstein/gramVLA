"""Analytic, numerical and archived summary checks for the local study."""
from decimal import Decimal, localcontext
from fractions import Fraction
import csv
import random

import bounds
from local import HERE, Ellipse, mul, norm, torch


def test_interval_arithmetic():
    rng = random.Random(733)
    def inside(x, interval):
        assert Fraction(interval.lo, bounds.S) <= x <= Fraction(interval.hi, bounds.S)
    with localcontext() as context:
        context.prec = 70
        for _ in range(60):
            p, q = rng.randint(-100,100), rng.randint(1,100)
            numerator = Fraction(p, 41)
            denominator = Fraction(q, 37)
            x = bounds.fraction(p,41)
            y = bounds.fraction(q,37)
            inside(numerator*denominator, x*y)
            inside(numerator/denominator, x/y)
            inside(numerator+denominator, x+y)
            inside(numerator-denominator, x-y)
            inside(numerator**2, x.square())
            inside(Fraction((Decimal(p)/41).exp()), x.exp())
            inside(Fraction((Decimal(q)/37).sqrt()), y.root())


def test_continuous_counterexample():
    bounds.prove()


def test_analytic_moments():
    a = [Fraction(i,16) for i in range(-16,17)]
    m = sum(x*x for x in a)/33
    assert m == Fraction(17,48)
    var2 = sum((x*x-m)**2 for x in a)/33
    assert var2 == Fraction(3689,36864)
    assert m/var2 == Fraction(768,217)


def test_ball_solver():
    gen = torch.Generator().manual_seed(2027)
    k = torch.randn(120,2,64,dtype=torch.double,generator=gen)
    g = torch.randn(120,2,dtype=torch.double,generator=gen)
    ellipse = Ellipse(k)
    free = mul(torch.linalg.pinv(k),g)
    torch.testing.assert_close(ellipse.minimum(g),norm(free),rtol=1.e-11,atol=1.e-13)
    f = torch.linspace(.012,2.0,len(g),dtype=torch.double)
    budget = f*norm(free)
    x = ellipse.solve(g,budget)
    assert float((norm(x)-budget).max()) < 1.e-12
    torch.testing.assert_close(x[f>=1],free[f>=1],rtol=1.e-10,atol=1.e-12)
    # The dual support-function bound gives a lower bound on the minimum
    # residual. At an optimum both bounds coincide to numerical tolerance.
    residual = g - mul(k,x)
    u = residual/norm(residual).clamp_min(1.e-12)[:,None]
    lower = (g*u).sum(-1)-budget*norm(mul(k.mT,u))
    torch.testing.assert_close(lower.clamp_min(0.),norm(residual),rtol=0.,atol=1.e-11)


def test_archive_local_consistency():
    with (HERE / "budgets.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    index = {(r["data"],r["seed"],r["head"],r["goal"],r["metric"],float(r["budget"])): r for r in rows}
    assert len(index) == len(rows) == 48*4*14
    for key,r in index.items():
        assert float(r["free_gap"]) <= float(r["ray_gap"]) + 1.e-10
        assert float(r["ray_gap"]) <= float(r["step_gap"]) + 1.e-10
        assert float(r["free_gap"]) <= float(r["pred_gap"]) + 1.e-10
        if key[3:] == ("task","rel",.5):
            other = index[*key[:3],"tenth","rel",.05]
            for f in ("free_gap","ray_gap","step_gap","pred_gap"):
                assert abs(float(r[f])-float(other[f])) < 1.e-11
