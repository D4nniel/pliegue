import json
import os
import tempfile
import unittest
import urllib.error
from importlib.util import find_spec
from pathlib import Path
from unittest import mock
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import guided
import volume
from pliegue import export, holes, read_surface

SHAPE = np.array([160,512,512])
SIDE = 128
PITCH = 12.                    # Distance between the layers of the synthetic roll, in voxels.

def height(y,x):
    """A bump well inside the gap, over a gentle slope. The rim gives no hint of it."""
    return 80+.08*(x-256)+7*np.exp(-((y-262)**2+(x-250)**2)/(2*32.**2))

def layers():
    z,y,x = np.meshgrid(*(np.arange(n,dtype=np.float32) for n in SHAPE),indexing="ij",sparse=True)
    phase = (z-height(y,x)+PITCH/2)%PITCH-PITCH/2
    return np.where(np.abs(phase)<=1.5,255,0).astype(np.uint8)

def save(folder,data):
    """An uncompressed OME-Zarr v2 level that leaves out empty chunks."""
    level = Path(folder)/"0"
    for key in np.ndindex(*(SHAPE//SIDE+(SHAPE%SIDE>0))):
        part = data[tuple(slice(k*SIDE,(k+1)*SIDE) for k in key)]
        if part.any():
            whole = np.zeros((SIDE,)*3,np.uint8)
            whole[tuple(map(slice,part.shape))] = part
            path = level.joinpath(*map(str,key))
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(whole.tobytes())
    (level/".zarray").write_text(json.dumps(dict(zarr_format=2,shape=SHAPE.tolist(),chunks=[SIDE]*3,dtype="|u1",
        order="C",filters=None,compressor=None,fill_value=0,dimension_separator="/")))

def mesh(offset=0,columns=None):
    """A complete trace of one layer, and the same trace with a 9 x 9 node gap."""
    y,x = np.meshgrid(60+20.*np.arange(20),66+20.*np.arange(19) if columns is None else columns,indexing="ij")
    full = np.stack([x,y,height(y,x)+offset],-1).astype(np.float32)
    good = np.ones(full.shape[:2],bool)
    good[6:15,5:14] = False
    return full,np.where(good[...,None],full,-1),good

class Volumes(unittest.TestCase):
    def test_near_matches_the_whole_array(self):
        rng = np.random.default_rng(3)
        data = ndi.uniform_filter(rng.integers(0,256,SHAPE).astype(np.uint8),3)
        with tempfile.TemporaryDirectory() as folder:
            save(folder,data)
            surface = mesh()[0]
            near = volume.Near(volume.Volume(folder),surface,20)
            points = surface.reshape(-1,3)+rng.uniform(-20,20,(surface.shape[0]*surface.shape[1],3))
            wanted = ndi.map_coordinates(data.astype(float),points[:,::-1].T,order=1)
            np.testing.assert_allclose(near.sample(points),wanted,atol=1e-3)
            self.assertEqual(near.sample(np.array([[-500.,9000,1]])).tolist(),[0])
            with mock.patch.object(volume.Near,"LIMIT",10**5), self.assertRaisesRegex(volume.Unusable,"size"):
                volume.Near(volume.Volume(folder),surface,20)
            with self.assertRaisesRegex(volume.Unusable,"outside"):
                volume.Near(volume.Volume(folder),surface+5000,20)

    def test_only_absent_chunks_count_as_empty(self):
        meta = json.dumps(dict(zarr_format=2,shape=[8,8,8],chunks=[8]*3,dtype="|u1",order="C",filters=None,
                               compressor=None,fill_value=0,dimension_separator="/")).encode()
        class Reply:
            def __init__(self,data): self.data = data
            def __enter__(self): return self
            def __exit__(self,*_): pass
            def read(self): return self.data
        def serve(code,calls):
            def get(url,timeout):
                calls.append(url)
                if url.endswith(".zarray"):
                    return Reply(meta)
                raise urllib.error.HTTPError(url,code,"",{},None)
            return get
        for code,name in ((404,"absent"),(403,"forbidden")):
            with self.subTest(name), tempfile.TemporaryDirectory() as cache:
                calls = []
                with mock.patch("urllib.request.urlopen",serve(code,calls)):
                    v = volume.Volume("https://example.org/a.zarr",cache)
                    if code==404:
                        v.fetch([(0,0,0)])
                        self.assertIsNone(v.read((0,0,0)))
                        self.assertIsNone(volume.Volume("https://example.org/a.zarr",cache).read((0,0,0)))
                        self.assertEqual(len(calls),2)
                    else:
                        with self.assertRaises(urllib.error.HTTPError):
                            v.fetch([(0,0,0)])

    @unittest.skipUnless(find_spec("numcodecs"),"numcodecs is not installed")
    def test_blosc_chunks(self):
        from numcodecs import Blosc
        data = np.arange(512,dtype=np.uint8)
        with mock.patch.dict(os.environ):
            os.environ.pop("PLIEGUE_BLOSC",None)
            raw = bytes(Blosc(cname="zstd").encode(data))
            np.testing.assert_array_equal(volume._decoder()(raw,512),data)

class Guided(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.data = layers()
        save(cls.folder.name,cls.data)
        cls.scan = volume.Volume(cls.folder.name)

    def across(self,points):
        return points[...,2]-height(points[...,1],points[...,0])

    def test_follows_what_the_rim_cannot_show(self):
        full,xyz,good = mesh()
        coords, = holes(good)
        before = xyz.copy()
        points,kind,reason,scatter = guided.fill(xyz,good,coords,self.scan)
        np.testing.assert_array_equal(xyz,before)
        start = guided.seed(xyz.astype(float),~good,np.eye(2))[tuple(coords.T)]
        self.assertGreater(np.abs(self.across(start)).max(),4)
        self.assertLess(np.abs(self.across(points)).max(),.6)
        self.assertLess(np.linalg.norm(points-full[tuple(coords.T)],axis=1).max(),1.5)
        self.assertEqual((reason,set(kind)),("",{1}))
        self.assertLess(scatter,.3)

    def test_neighbouring_layers_bridge_a_hole_in_the_sheet(self):
        data = self.data.copy()
        z,y,x = np.meshgrid(*(np.arange(n,dtype=np.float32) for n in SHAPE),indexing="ij",sparse=True)
        lost = (np.abs(z-height(y,x))<PITCH/2)&((y-262)**2+(x-250)**2<50**2)
        data[lost] = 0
        full,xyz,good = mesh()
        coords, = holes(good)
        with tempfile.TemporaryDirectory() as folder:
            save(folder,data)
            points,kind,reason,_ = guided.fill(xyz,good,coords,volume.Volume(folder))
        self.assertEqual(reason,"")
        self.assertLess(np.abs(self.across(points)).max(),1.5)
        centre = np.hypot(points[:,1]-262,points[:,0]-250)
        self.assertEqual(set(kind[centre<40]),{3})
        self.assertEqual(set(kind[centre>70]),{1})

    def test_uneven_spacing_continues_across_the_gap(self):
        columns = 60+np.cumsum(np.linspace(15,28,18))
        full,xyz,good = mesh(columns=columns)
        coords, = holes(good)
        points = guided.fill(xyz,good,coords,self.scan)[0]
        self.assertLess(np.linalg.norm(points-full[tuple(coords.T)],axis=1).max(),2)

    def test_keeps_the_distance_to_the_sheet(self):
        for offset in (-3,3,PITCH/2):
            with self.subTest(offset=offset):
                full,xyz,good = mesh(offset=offset)
                coords, = holes(good)
                points,_,reason,_ = guided.fill(xyz,good,coords,self.scan)
                self.assertEqual(reason,"")
                self.assertLess(np.abs(self.across(points)-offset).max(),1)

    def test_withholds_what_the_prediction_cannot_guide(self):
        _,xyz,good = mesh()
        coords, = holes(good)
        # A trace that cuts through the layers instead of following one of them.
        crossing = np.where(good[...,None],xyz+np.arange(19)[:,None]*[0,0,4.],-1)
        self.assertEqual(guided.fill(crossing,good,coords,self.scan)[2],"trace off the prediction")
        self.assertEqual(guided.fill(xyz+5000,good,coords,self.scan)[2:],("outside the volume",None))
        narrow = np.s_[8:12,5:14]
        good = good[narrow].copy()
        good[[0,-1]] = good[:,[0,-1]] = True
        coords, = holes(good)
        self.assertEqual(guided.fill(np.where(good[...,None],xyz[narrow],-1),good,coords,self.scan)[2:],("border",None))

    def test_withholds_tears_and_folds(self):
        full,_,good = mesh()
        wanted = np.full((19,19),20.),np.full((20,18),20.)
        broken = lambda nodes: [share>guided.BROKEN for share in guided.damage(nodes,~good,wanted)[1:]]
        self.assertEqual(broken(full),[False,False])
        for shift,expected in (((0,0,45),[True,False]),((12,12,0),[False,True])):
            for nodes,result in (((9,12),expected),((1,17),[False,False])):
                bad = full.astype(float)
                bad[nodes,nodes] += shift
                self.assertEqual(broken(bad),result)
        # A single long edge to a stray node on the rim is marked and does not stop the fill.
        i,j = 10,np.flatnonzero(~good[10])[0]
        bad = full.astype(float)
        bad[i,j-1] += (0,0,45)
        self.assertEqual(broken(bad),[False,False])
        self.assertEqual(np.argwhere(guided.damage(bad,~good,wanted)[0]).tolist(),[[i,j-1],[i,j]])

    def test_export_marks_support_and_replays_a_review(self):
        full,xyz,good = mesh()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"in").mkdir()
            for i,axis in enumerate("xyz"):
                Image.fromarray(xyz[...,i]).save(root/"in"/(axis+".tif"))
            (root/"in"/"meta.json").write_text(json.dumps(dict(format="tifxyz",type="seg",scale=[.05,.05])))
            self.assertEqual(export(root/"in",root/"out",volume=self.scan),(1,1,81))
            filled,valid,_,_ = read_surface(root/"out"/"surface.tifxyz")
            self.assertTrue(valid.all())
            np.testing.assert_array_equal(filled[good],xyz[good])
            support = np.asarray(Image.open(root/"out"/"surface.tifxyz"/"inpaint_support.tif"))
            np.testing.assert_array_equal(support>0,~good)
            job, = json.loads((root/"out"/"proposals.json").read_text())
            self.assertEqual((job["status"],job["classes"],job["doubt"]),("proposed",[81,0,0],0.))
            self.assertEqual(export(root/"in",root/"kept",review=root/"out",keep=[0],volume=self.scan),(1,1,81))
            with self.assertRaisesRegex(ValueError,"do not match"):
                export(root/"in",root/"other",review=root/"out",keep=[0])

if __name__ == "__main__":
    unittest.main()
