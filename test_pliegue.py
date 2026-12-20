import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from data import ROOT, SOURCES
from pliegue import holes, predict, repair, read_grid, export, veto

def plane():
    y,x = np.indices((30,32),dtype=np.float32)
    return np.stack([4+2*x, 10+2*y, 60+x-y],axis=-1)

class Tests(unittest.TestCase):
    def test_affine_and_originals(self):
        pristine = plane()
        grid = pristine.copy()
        grid[12:16,13:17] = -1
        source = grid.copy()
        out,log = repair(grid,grid[...,0]>=0)
        np.testing.assert_array_equal(grid,source)
        np.testing.assert_allclose(pristine,out,atol=1e-5)
        self.assertEqual(log[0]["status"],"proposed")

    def test_hidden_values_never_used(self):
        g = plane()
        g[10:14,11:14] = -1
        valid = g[...,0]>=0
        coords = next(holes(valid))
        a = predict(g,valid,coords)[0]
        g[~valid] = np.nan
        b = predict(g,valid,coords)[0]
        np.testing.assert_array_equal(a,b)
        self.assertTrue(np.isfinite(b).all())

    def test_edges_and_diagonal_cracks(self):
        g = plane()
        g[0:3,20:24] = -1
        g[range(14),range(14)] = -1
        self.assertFalse(list(holes(g[...,0]>=0)))
        g[15:24,18:27] = -1
        out,log = repair(g,g[...,0]>=0)
        np.testing.assert_array_equal(out,g)
        self.assertEqual(log[0]["status"],"size or support")

    def test_nearby_gaps_cannot_seed_one_another(self):
        g = plane()
        g[13,12] = g[13,14] = -1
        out,log = repair(g,g[...,0]>=0)
        np.testing.assert_array_equal(out,g)
        self.assertEqual(len(log),2)

    def test_reject_collapsed_and_invalid(self):
        g = plane()
        g[14,14] = -1
        valid = g[...,0]>=0
        coords = next(holes(valid))
        self.assertEqual(veto(g,valid,coords,g[14:15,15]),"edge")
        self.assertEqual(veto(g,valid,coords,np.full((1,3),np.nan)),"invalid")

    def test_rotation(self):
        g = plane()
        g[:,:,2] += np.sin(g[:,:,0]/5)*2
        g[14:18,12:15] = -1
        def result(grid):
            return repair(grid,grid[...,0]>=0)[0]
        np.testing.assert_allclose(result(np.rot90(g)),np.rot90(result(g)),atol=2e-5)

    def test_defer_before_writing(self):
        g = plane()
        g[8:11,9:12] = -1
        g[20:23,19:22] = -1
        valid = g[...,0]>=0
        default,logs = repair(g,valid)
        audited,jobs = repair(g,valid,20)
        self.assertEqual(sorted(j["review_rank"] for j in jobs),[1,2])
        self.assertEqual(sum(j["status"]=="deferred" for j in jobs),1)
        for c,job,old in zip(holes(valid),jobs,logs):
            self.assertEqual(job["spread"],old["spread"])
            target = g if job["review_rank"]==1 else default
            np.testing.assert_array_equal(audited[tuple(c.T)],target[tuple(c.T)])
        np.testing.assert_array_equal(g,repair(g,valid,100)[0])
        for val in (-1,101,3.5):
            with self.assertRaises(ValueError):
                repair(g,valid,val)

    def test_volume_coordinates_and_interpolation(self):
        from ct_check import select_chunk,sample
        p = np.array([[600,1100,1660]],float)
        self.assertEqual(select_chunk("test_500b",p,9),(3,2,1))
        self.assertIsNone(select_chunk("test_500b",p,25))
        field = np.fromfunction(lambda z,y,x: 50*z+5*y+x,(3,3,3)).astype(np.uint8)
        self.assertEqual(sample(field,np.array([[1,.5,.5]]))[0],53.)
        with self.assertRaises(ValueError):
            sample(field,np.array([[-1,0,0]]))

    @unittest.skipUnless((ROOT/"inputs"/"test_500b").exists(),"Run data.py first")
    def test_real_mesh_round_trips(self):
        total = [0,0,0]
        with TemporaryDirectory() as temp:
            for name in SOURCES:
                src = ROOT/"inputs"/name
                dest = Path(temp)/name
                total = np.add(total,export(src,dest))
                old,good,_ = read_grid(src)
                new,seen,_ = read_grid(dest/"surface.tifxyz")
                np.testing.assert_array_equal(old[good],new[good])
                self.assertFalse((good & ~seen).any())
                with self.assertRaises(ValueError):
                    export(src,dest)
                with self.assertRaises(ValueError):
                    export(src,src/"new")
        self.assertEqual(tuple(total),(125,107,1275))

if __name__ == "__main__":
    unittest.main()
