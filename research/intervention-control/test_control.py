"""Property checks without needing any recorded weights."""
import pytest
from common import build, data, torch, np, verify_protocol, jobs, centered, digest, HERE
from control import linear_ball, calibration, Tail, sample, control, norm, mv
from metric import factor, verify, whiten
from aggregate import combine
from vision import scene, render, Visual


def test_spec():
    verify_protocol()
    for name in ["protocol_rgb", "protocol_metric", "protocol_solvers"]:
        assert (HERE/(name+".sha256")).read_text().split()[0] == digest(HERE/(name+".md"))
    assert len(set(jobs())) == 108
    assert len({j[:2] for j in jobs()}) == 36


def test_pairing():
    a,b,c = [build(job) for job in jobs()[:3]]
    for k,t in a.state_dict().items():
        if k != "psi":
            assert torch.equal(t,b.state_dict()[k]) and torch.equal(t,c.state_dict()[k])
    gram = [centered(m.psi[:,:2].double()) for m in (a,b,c)]
    u,v,w = [torch.linalg.svdvals(x) for x in gram]
    torch.testing.assert_close(u, w, rtol=1e-6, atol=1.e-8)
    torch.testing.assert_close(u.norm(),v.norm(),rtol=1.e-6,atol=1.e-8)
    assert not torch.allclose(gram[0]@gram[0].T,gram[2]@gram[2].T)


@pytest.mark.parametrize("rank", [0,1,2])
def test_kkt(rank):
    rng = torch.Generator().manual_seed(31)
    K = torch.randn((50,2,64), generator=rng, dtype=torch.float64)
    if rank==1:
        K[:,1]=K[:,0]*2
    if rank==0:
        K.zero_()
    g=torch.randn((50,2),generator=rng,dtype=torch.float64)
    b=torch.linspace(0,.4,50,dtype=torch.float64)
    d=linear_ball(K,g,b)
    assert torch.isfinite(d).all() and (norm(d)<=b+1e-12).all()
    assert torch.equal(d[0],torch.zeros_like(d[0]))
    dual=mv(K.mT,g-mv(K,d))
    lam=(d*dual).sum(-1)/norm(d).square().clamp_min(1e-20)
    assert (lam>=-1.e-8).all()
    assert norm(dual-lam[:,None]*d)[1:].max()<1.e-9
    assert (lam*(b-norm(d))).abs().max()<1.e-8
    unconstrained=mv(torch.linalg.pinv(K),g)
    feasible=norm(unconstrained)<=b
    torch.testing.assert_close(d[feasible],unconstrained[feasible])


def test_derivatives_and_monotonicity():
    net=build(jobs()[0]).double().eval().requires_grad_(False)
    sets=data(1599)
    s=sample(net,sets["test"],n=12)
    t=Tail(net,s,calibration(net,sets["calibration"]))
    y,K=t.grad(t.zero)
    assert y.abs().max()<1.e-10
    x=t.swap
    fd=(t(x*1.e-4)-t(-x*1.e-4))/2.e-4
    torch.testing.assert_close(fd,mv(K,x),rtol=1.e-6,atol=1.e-8)
    linear,head=t.predicted(x*1.e-5)
    torch.testing.assert_close(linear,head,atol=1.e-10,rtol=1.e-5)
    g=s["truth"]*.1
    out=control(t,K,g,.05*t.length,rounds=2)
    for d,response in out.values():
        torch.testing.assert_close(t(d),response)
        assert (norm(out["search"][1]-g)<=norm(response-g)+1.e-12).all()


def test_invariance():
    gen=torch.Generator().manual_seed(95)
    def sample_tensor(*shape):
        return torch.randn(shape, generator=gen,dtype=torch.double)
    d=sample_tensor(128,64)
    L=factor(d)
    cov=d.T@d/len(d)
    torch.testing.assert_close(L@L.T,cov)
    torch.testing.assert_close(whiten(L,d).square().sum(-1).mean(),torch.tensor(64.,dtype=torch.double))
    verify(d,d,sample_tensor(12,2,64),sample_tensor(12,2),L,
           torch.full((12,),.2,dtype=torch.double))


def test_paired_aggregation():
    rows=[]
    for split in range(4):
        for seed, ratio in enumerate((.4, .7, 3.)):
            for head in ("Q0.25","C2"):
                r=1 if head=="C2" else ratio
                a=(10.,1.,.1)[seed]
                rows.append(dict(split=split,seed=seed,head=head,pred=a*r,rmse=a*r,
                                 goal=a/r,success=.1 if head=="Q0.25" else .3))
    result=combine(rows,(),4)["effects"][0]
    assert result["pred"]==.7
    assert result["success"]==pytest.approx(-.2)
    assert result["splits_threshold"]==4
    with pytest.raises(AssertionError):
        combine(rows[:-1],(),4)


def test_visual_input_and_gradient():
    pos, vel, gain, grey=scene(1599,32)
    obs=render(pos,vel,gain,grey)
    assert obs.shape==(32,770) and (obs[:,:768]>=0).all() and (obs[:,:768]<=1.).all()
    net=Visual((1599,340,"C2"))
    y=net(obs,torch.arange(32)%2)["action"]
    y[:,0].sum().backward()
    assert net.colour.weight.grad.norm()>0 and net.velocity.weight.grad.norm()>0
    mirrored=obs.clone()
    mirrored[:,:768]=obs[:,:768].reshape(32,16,16,3).flip(1).flatten(1)
    torch.testing.assert_close(net.positions(mirrored)[:,:,0],-net.positions(obs)[:,:,0],
                               atol=5.e-6,rtol=1.e-5)
