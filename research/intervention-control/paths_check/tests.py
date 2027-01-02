"""Run as a script. Does not load or train policies."""
import unittest
from verify import np, t, dividends
from sweep import envelope


class Checks(unittest.TestCase):
    def test_unanimity(self):
        for mask in range(16):
            scores = np.array([[float((mask & j)==mask)] for j in range(16)])
            phi,w = dividends(scores)
            np.testing.assert_equal(w[:,0],np.eye(16)[mask])
            expected = [1/mask.bit_count() if mask & b else 0. for b in (1,2,4,8)]
            np.testing.assert_allclose(phi[:,0],expected)

    def test_enclosure(self):
        rng = t.Generator().manual_seed(1302)

        def random(shape):
            return t.randn(shape,generator=rng,dtype=t.double)

        cells = 128
        c = t.linspace(-1.,1.,33,dtype=t.double)
        for scale in (0., .5, 4., 12.):
            logits = random((8,2,33))
            b = scale*random(logits.shape)
            base,goal = random((8,2)), random((8,2))
            f = [random(goal.shape),random(goal.shape)]
            bounds = t.tensor(envelope(logits,b,c,base,goal,f,cells))
            # Use autodiff of the whole norm, checking endpoints of each
            # subinterval as well as three interior values.
            for offset in (0.,.2,.5,.83,1.):
                x = ((t.arange(cells,dtype=t.double)+offset)/cells).requires_grad_()
                y = (logits+x[:,None,None,None]*b).softmax(-1) @ c-base
                cost = t.linalg.vector_norm(y-goal,dim=(1,2))/goal.norm()
                slope = t.autograd.grad(cost.sum(),x)[0]
                forecast = f[0]+x[:,None,None]*(f[-1]-f[0])
                rel = (t.linalg.vector_norm(y-forecast,dim=(1,2)) /
                       t.linalg.vector_norm(y,dim=(1,2)))
                self.assertTrue(bool((slope>=bounds[:,0]-1.e-12).all()))
                self.assertTrue(bool((slope<=bounds[:,1]+1.e-12).all()))
                self.assertTrue(bool((rel>=bounds[:,2]-1.e-12).all()))
                self.assertTrue(bool((rel<=bounds[:,3]+1.e-12).all()))


if __name__=="__main__":
    unittest.main()
