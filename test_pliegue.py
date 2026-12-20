import unittest
import json
from PIL import Image
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from data import ROOT, SOURCES
from pliegue import holes, predict, repair, read_grid, read_surface, export, veto

def plane():
    y,x = np.indices((30,32),dtype=np.float32)
    return np.stack([4+2*x, 10+2*y, 60+x-y],axis=-1)

def fixture(src,grid,mask):
    src.mkdir()
    for i,axis in enumerate("xyz"):
        Image.fromarray(grid[...,i]).save(src/(axis+".tif"))
    (src/"meta.json").write_text(json.dumps(dict(format="tifxyz",type="seg",scale=[1,1],area=50)))
    if mask is not None:
        Image.fromarray(mask).save(src/"mask.tif")

class Tests(unittest.TestCase):
    def test_mask_protects_points_and_gaps(self):
        for dtype in (np.uint8,np.uint16):
            with self.subTest(dtype=dtype), TemporaryDirectory() as work:
                root=Path(work)
                grid=plane()
                grid[9,9:11]=-1
                grid[21,18]=-1
                mask=np.ones((60,96),dtype=dtype)
                # A single excluded pixel anywhere in a 2x3 tile protects its vertex.
                mask[19,29]=0
                mask[11,62]=0
                fixture(root/"input",grid,mask)
                self.assertEqual(export(root/"input",root/"result"),(3,1,1))
                xyz,good,meta,locked=read_surface(root/"result"/"surface.tifxyz")
                self.assertNotIn("area",meta)
                self.assertTrue(locked[5,20] and locked[9,9] and locked.sum()==2)
                self.assertFalse(good[9,10])
                self.assertTrue((xyz[5,20]==-1).all() and good[21,18])
                with Image.open(root/"input"/"x.tif") as f:
                    np.testing.assert_array_equal(np.asarray(f),grid[...,0])
                with Image.open(root/"result"/"proposed.tif") as f:
                    y,x=np.nonzero(np.asarray(f))
                    self.assertEqual((y.tolist(),x.tolist()),([21],[18]))
                f.close()  # Release the TIFF mapping before temp cleanup on Windows.
                with self.assertRaises(ValueError):
                    read_grid(root/"input")

    def test_mask_incompatible_or_empty(self):
        for bad in (np.zeros((30,32)),np.ones((31,32)),np.ones((30,32,3))):
            with self.subTest(shape=bad.shape), TemporaryDirectory() as work:
                root=Path(work)
                fixture(root/"input",plane(),bad.astype(np.uint8))
                with self.assertRaises(ValueError):
                    export(root/"input",root/"result")
                self.assertFalse((root/"result").exists())

    def test_review_round_trip_and_stale_copy(self):
        with TemporaryDirectory() as work:
            root=Path(work)
            src=root/"input"
            trial=root/"preview"
            g=plane()
            g[8:10,9:11]=-1
            g[20:23,19:22]=-1
            fixture(src,g,np.ones((30,32),np.uint8))
            self.assertEqual(export(src,trial),(2,2,13))
            self.assertEqual(export(src,root/"selected",review=trial,keep=[1]),(2,1,9))
            xyz,good,_,_=read_surface(root/"selected"/"surface.tifxyz")
            self.assertFalse(good[8:10,9:11].any())
            np.testing.assert_allclose(xyz[20:23,19:22],plane()[20:23,19:22],atol=1e-5)
            for ids in ([],[-1],[0,0],[2],[True]):
                with self.assertRaises(ValueError):
                    export(src,root/"bad",review=trial,keep=ids)
            g[0,0,0]+=1
            Image.fromarray(g[...,0]).save(src/"x.tif")
            with self.assertRaisesRegex(ValueError,"source"):
                export(src,root/"bad",review=trial,keep=[1])
            g[0,0,0]-=1
            Image.fromarray(g[...,0]).save(src/"x.tif")
            g[8:10,9:11]=97
            Image.fromarray(g[...,0]).save(trial/"surface.tifxyz"/"x.tif")
            with self.assertRaises(ValueError):
                export(src,root/"bad",review=trial,keep=[1])
            self.assertFalse((root/"bad").exists())

    @unittest.skipUnless((ROOT/"inputs"/"test_500b").exists(),"Run data.py first")
    def test_real_selection_from_deferred_preview(self):
        src=ROOT/"inputs"/"test_500b"
        with TemporaryDirectory() as work:
            preview,dest=Path(work)/"trial",Path(work)/"selected"
            self.assertEqual(export(src,preview,20),(65,46,470))
            entries=json.loads((preview/"proposals.json").read_text())
            blocked=next(r["gap_id"] for r in entries if r["status"]=="deferred")
            with self.assertRaises(ValueError):
                export(src,dest,review=preview,keep=[blocked])
            self.assertEqual(export(src,dest,review=preview,keep=[6,14]),(65,2,20))
            xyz,valid,_=read_grid(src)
            final,seen,_=read_grid(dest/"surface.tifxyz")
            np.testing.assert_array_equal(xyz[valid],final[valid])
            expected=valid.copy()
            for i,coords in enumerate(holes(valid)):
                if i in (6,14):
                    expected[tuple(coords.T)]=True
            np.testing.assert_array_equal(seen,expected)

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
