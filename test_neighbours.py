"""Checks of neighbours.py, join.py and windings.py on synthetic stacks of sheets. No downloads."""
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import csv
import io
import json
import shutil
import tempfile
import unittest
import numpy as np
from PIL import Image
import join
import neighbours as nb
import windings
from pliegue import read_surface
from volume import Volume

GAP = 16.

class Stack:
    """Wavy parallel sheets three voxels thick. `edit` can move or remove them."""
    name = "synthetic"
    def __init__(self,edit=None):
        self.edit = edit

    @staticmethod
    def height(x,y):
        return 300+18*np.sin(x/140)+14*np.sin(y/110+x/300)

    def nearest(self,xyz):
        x,y,z = np.moveaxis(np.rint(xyz),-1,0)
        rise = z-self.height(x,y)
        out = np.zeros(x.shape,bool)
        for j in range(-7,8):
            shown,at = np.ones(x.shape,bool),np.full(x.shape,GAP*j)
            if self.edit:
                shown,at = self.edit(j,x,y,shown,at)
            out |= shown&(np.abs(rise-at)<=1.5)
        return out.astype(np.uint8)*255

def trace(rows=46,cols=50,step=10.):
    """A grid on sheet 0. Its rows run along y and its columns along x."""
    y,x = np.mgrid[:rows,:cols]*step+100
    xyz = np.stack([x,y,Stack.height(x,y)],-1).astype(np.float32)
    return xyz,np.ones((rows,cols),bool)

class Roll(Stack):
    """The same sheets rolled up around an axis along z."""
    def nearest(self,xyz):
        x,y,z = np.moveaxis(np.rint(xyz),-1,0)
        rise = (np.hypot(x-900,y-900)-400-6*np.sin(z/60))/GAP
        return ((np.abs(rise-np.rint(rise))*GAP<=1.5)&(np.abs(rise)<9)).astype(np.uint8)*255

def turn(j,rows=30,cols=70):
    """Winding j of the roll. The columns run clockwise or not, and so do the normals."""
    z,a = np.mgrid[:rows,:cols]*1.
    z,a = 100+10*z,a*10/400
    r = 400+GAP*j+6*np.sin(z/60)
    return np.stack([900+r*np.cos(a),900+r*np.sin(a),z],-1).astype(np.float32)

def save(folder,xyz):
    folder.mkdir(parents=True)
    for i,axis in enumerate("xyz"):
        Image.fromarray(xyz[...,i]).save(folder/(axis+".tif"))
    (folder/"meta.json").write_text(json.dumps(dict(format="tifxyz",type="seg",scale=[.1,.1],uuid="a")))

def offset(xyz):
    """Position in the stack in units of sheets, positive upwards."""
    return (xyz[...,2]-Stack.height(xyz[...,0],xyz[...,1]))/GAP

def sure(result):
    grid,margin,support = result
    return nb.reliable(grid,(grid!=-1).all(-1),margin,support)

class NeighbourTest(unittest.TestCase):
    def test_intact_stack(self):
        xyz,good = trace()
        found = nb.neighbours(xyz,good,Stack(),3)
        self.assertEqual(sorted(found),[-3,-2,-1,1,2,3])
        # Out is the side of d/dcolumn x d/drow, here +x x +y = +z.
        for k,result in found.items():
            self.assertGreater(sure(result).mean(),.9)
            self.assertLess(np.abs(offset(result[0])-k)[sure(result)].max()*GAP,1.5)

    def test_broken_and_touching_sheets(self):
        rng = np.random.default_rng(4)
        holes = [(j,*rng.uniform(150,500,2),rng.uniform(15,45)) for j in (-2,-1,1,2) for _ in range(5)]
        def edit(j,x,y,shown,at):
            for i,cx,cy,r in holes:
                if i==j:
                    shown = shown&((x-cx)**2+(y-cy)**2>r*r)
            # Sheet 2 comes down onto sheet 1 in one place.
            if j==2:
                at = at-(GAP-3)*np.exp(-((x-420)**2+(y-180)**2)/40**2)
            return shown,at
        xyz,good = trace()
        found = nb.neighbours(xyz,good,Stack(edit),1)
        for k,result in found.items():
            ok = sure(result)
            self.assertGreater(ok.mean(),.75)
            self.assertLess((np.abs(offset(result[0])-k)[ok]*GAP>3).mean(),.01)

    def test_missing_sheet_is_not_replaced_by_the_next(self):
        gone = lambda x,y: (x-330)**2+(y-320)**2<110**2
        def edit(j,x,y,shown,at):
            return (shown&~gone(x,y),at) if j==1 else (shown,at)
        xyz,good = trace()
        grid,margin,support = nb.neighbours(xyz,good,Stack(edit),1)[1]
        ok = sure((grid,margin,support))
        where = gone(xyz[...,0],xyz[...,1])
        self.assertLess(ok[where].mean(),.05)
        self.assertGreater(ok[~where].mean(),.85)
        self.assertLess(np.abs(offset(grid)-1)[ok].max()*GAP,3)
        # Counting on every normal by itself takes the second sheet for the first there.
        counted = np.rint(offset(windings.counting(xyz,good,Stack(edit),2)[1]))
        inner = nb.ndi.binary_erosion(where,iterations=2)
        self.assertTrue((counted[inner]==2).all())
        self.assertGreater((counted[~where]==1).mean(),.95)

    def test_own_sheet(self):
        xyz,good = trace()
        rough = xyz.copy()
        # The trace swings up to seven voxels to both sides of its sheet.
        rough[...,2] += 7*np.sin(xyz[...,0]/50)*np.sin(xyz[...,1]/60)
        self.assertGreater((np.abs(offset(rough))*GAP>3.5).mean(),.2)
        found = nb.neighbours(rough,good,Stack(),1,own=True)
        self.assertEqual(sorted(found),[-1,0,1])
        for k,result in found.items():
            self.assertGreater(sure(result).mean(),.8)
            self.assertLess(np.abs(offset(result[0])-k)[sure(result)].max()*GAP,2)

    def test_join(self):
        xyz,good = trace(40,44)
        full = np.full(good.shape,5.,np.float32)
        a,b,c = (xyz.copy() for _ in range(3))
        a[5:15,5:15,2] += GAP                   # The first version has slipped onto the next sheet here.
        doubt = full.copy()
        doubt[25:35,5:15] = 0                   # It is not sure here, and it is wrong.
        a[25:35,5:15,2] -= GAP
        doubt[:,40:] = 3                        # It is only a little sure here, and the others have no nodes.
        b[...,2] += 1
        some = good.copy()
        some[:,38:] = False
        grid,votes = join.join([(a,good,doubt),(b,some,full*some)])
        self.assertTrue((votes[6:14,6:14]==0).all())            # A tie.
        self.assertTrue((votes[26:34,6:14]==1).all())
        self.assertLess(np.abs(grid[26:34,6:14,2]-b[26:34,6:14,2]).max(),.6)
        self.assertTrue((votes[:,42:]==0).all())
        self.assertTrue((votes[18:22,20:34]==2).all())
        np.testing.assert_array_equal(grid[18:22,20:34],a[18:22,20:34])
        c,seen = c[:,::-1],some[:,::-1]                         # This trace has its side out on the other side.
        grid,votes = join.join([(a,good,doubt),(b,some,full*some),(c,seen,full*seen)])
        self.assertTrue((votes[6:14,6:14]==2).all())            # The majority is right.
        self.assertLess(np.abs(offset(grid[6:14,6:14])).max()*GAP,1.5)
        self.assertTrue((votes[18:22,20:34]==3).all())

    def test_join_files(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for j in (0,2):
                save(folder/f"w{j}",turn(j))
                nb.export(folder/f"w{j}",folder/f"found{j}",Roll(),1,True)
            versions = [folder/"found0"/"out1.tifxyz",folder/"found2"/"in1.tifxyz"]
            nodes,votes = join.export(folder/"w1",versions,2)
            self.assertEqual(votes[0],0)
            self.assertGreater(votes[1],.8*nodes)
            xyz,good,meta,_ = read_surface(folder/"w1")
            self.assertEqual(good.sum(),votes[1])
            self.assertNotIn("winding_offset",meta)
            self.assertLess(np.abs(np.hypot(xyz[good][:,0]-900,xyz[good][:,1]-900)-(400+GAP+6*np.sin(xyz[good][:,2]/60))).max(),1.5)
            with self.assertRaises(ValueError):
                join.export(folder/"w1",versions)

    def test_blocks_agree_with_the_whole(self):
        xyz,good = trace(30,90)
        good[10:14,40:47] = False
        whole = nb.neighbours(xyz,good,Stack(),1)
        before = nb.BLOCK,nb.PAD
        try:
            nb.BLOCK,nb.PAD = 30,20
            parts = nb.neighbours(xyz,good,Stack(),1)
        finally:
            nb.BLOCK,nb.PAD = before
        for k in whole:
            both = sure(whole[k])&sure(parts[k])
            self.assertGreater(both.sum(),.85*good.sum())
            self.assertLess(np.abs(whole[k][0]-parts[k][0])[both].max(),1)
            self.assertTrue((whole[k][0][~good]==-1).all())

    def test_nothing_around(self):
        xyz,good = trace(20,20)
        class Empty(Stack):
            def nearest(self,xyz):
                return np.zeros(xyz.shape[:-1],np.uint8)
        for grid,margin,support in nb.neighbours(xyz,good,Empty(),1).values():
            self.assertTrue((support==3).all())

    def test_reliable_closes_specks_only(self):
        xyz,good = trace(40,40)
        good[:,:3] = False
        margin,support = np.full(good.shape,4.,np.float32),np.ones(good.shape,np.uint8)
        margin[10:13,10:13] = 0                 # A speck.
        margin[20:28,20:28] = 0                 # Too large.
        support[30,3:5] = 3                     # Open to the edge.
        margin[5,30] = 1.9
        ok = nb.reliable(xyz,good,margin,support)
        want = good.copy()
        want[20:28,20:28] = False
        want[30,3:5] = False
        np.testing.assert_array_equal(ok,want)
        xyz[:,25:,2] += 60                      # A tear.
        ok = nb.reliable(xyz,good,margin,support)
        self.assertFalse(ok[:,24:26].any())
        self.assertTrue(ok[15,23]&ok[15,26])

    def test_contract_respects_repulsion(self):
        # 0-1 and 1-2 attract, 0-2 repel more: the stronger link wins and the other is refused.
        got = nb.contract(3,np.array([0,1,0]),np.array([1,2,2]),np.array([9.,8.,-20.]))
        self.assertEqual(got[0],got[1])
        self.assertNotEqual(got[1],got[2])

    def test_nearest_reads_chunks(self):
        rng = np.random.default_rng(1)
        data = rng.integers(0,256,(20,24,28),np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            level = Path(folder)/"0"
            level.mkdir()
            meta = dict(zarr_format=2,shape=data.shape,chunks=[8,8,8],dtype="|u1",order="C",filters=None,
                        fill_value=0,compressor=None)
            (level/".zarray").write_text(json.dumps(meta))
            for key in np.ndindex(3,3,4):
                block = np.zeros((8,8,8),np.uint8)
                part = data[tuple(slice(8*k,8*k+8) for k in key)]
                block[tuple(map(slice,part.shape))] = part
                (level/".".join(map(str,key))).write_bytes(block.tobytes())
            volume = Volume(folder)
            xyz = rng.uniform(-3,30,(50,7,3))
            q = np.rint(xyz[...,::-1]).astype(int)
            inside = ((q>=0)&(q<data.shape)).all(-1)
            want = np.where(inside,data[tuple(np.where(inside[...,None],q,0).reshape(-1,3).T)].reshape(inside.shape),0)
            np.testing.assert_array_equal(volume.nearest(xyz),want)

    def test_export(self):
        xyz,good = trace(24,26)
        good[3,4] = False
        xyz[~good] = -1
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)/"trace"
            save(source,xyz)
            report = nb.export(source,Path(folder)/"out",Stack(),2)
            self.assertEqual([r["winding"] for r in report],[1,2,-1,-2])
            for row in report:
                grid,valid,meta,_ = read_surface(Path(folder)/"out"/row["folder"])
                self.assertEqual(valid.sum(),row["reliable"])
                self.assertEqual(meta["winding_offset"],row["winding"])
                self.assertLess(np.abs(offset(grid[valid])-row["winding"]).max()*GAP,1.5)
                self.assertFalse(valid[3,4])
            with self.assertRaises(ValueError):
                nb.export(source,Path(folder)/"out",Stack(),1)

    def test_score_knows_the_windings(self):
        for flip in (1,-1):
            with tempfile.TemporaryDirectory() as folder:
                traces,found = Path(folder)/"traces",Path(folder)/"found"
                for j in range(-7,8):
                    save(traces/f"w{10+j:03d}",turn(j)[:,::flip])
                xyz = turn(8)[:,::flip]
                xyz[:12] = turn(7)[:12,::flip]              # Half of w018 has slipped onto w017.
                save(traces/"w018",xyz)
                nb.export(traces/"w010",found/"w010",Roll(),2,True)
                shutil.copytree(found/"w010"/"out1.tifxyz",found/"w010"/"in3.tifxyz")      # A wrong copy.
                text = io.StringIO()
                with redirect_stdout(text):
                    windings.score(traces,found)
                rows = list(csv.DictReader(io.StringIO(text.getvalue())))
                self.assertEqual({r["copy"] for r in rows},{"out1","out2","in1","in2","in3"})
                for r in rows:
                    self.assertEqual(int(r["expected"][1:])-10,int(r["copy"][-1])*(1 if r["copy"][0]=="o" else -1)*flip)
                    self.assertEqual(r["traced"],r["checked"])
                    if r["copy"]=="in3":
                        self.assertEqual(int(r["right"]),0)
                    elif r["margin"]!="0":
                        self.assertGreater(int(r["checked"]),0)
                        self.assertEqual(r["right"],r["checked"])
                        self.assertLess(float(r["square"])/int(r["right"]),1)
                # Traces that contradict each other are left out.
                loaded = {j:windings.Reference(traces/f"w{j:03d}") for j in (15,16,17,18)}
                at = turn(7).reshape(-1,3).astype(float)
                traced,agree,right,d = (f.reshape(30,70) for f in windings.compare(at,16,17,loaded))
                self.assertTrue(traced.all()&right.all()&(d<.1).all())
                self.assertFalse(agree[:11].any())
                self.assertTrue(agree[14:].all())
                agree = windings.compare(at,15,16,loaded,{16:loaded[18]})[1]       # Not a second trace of w016.
                self.assertFalse(agree.any())
        self.assertEqual([windings.number(j) for j in (41,42,43,45,46,47)],[41,41,42,44,44,46])

    def test_score_of_joined_windings(self):
        for flip in (1,-1):
            with tempfile.TemporaryDirectory() as folder:
                traces,found = Path(folder)/"traces",Path(folder)/"found"
                for j in range(-1,5):
                    save(traces/f"w{10+j:03d}",turn(j)[:,::flip])
                for name in ("w010","w013"):
                    nb.export(traces/name,found/name,Roll(),2,True)
                text = io.StringIO()
                with redirect_stdout(text),redirect_stderr(io.StringIO()):
                    windings.between(traces,found)
                rows = list(csv.DictReader(io.StringIO(text.getvalue())))
                near,far = ("out1","in2") if flip>0 else ("in1","out2")
                self.assertEqual([(r["winding"],r["versions"]) for r in rows[::3]],
                                 [("w011",f"w010/{near} w013/{far}"),("w012",f"w013/{far[:-1]}1 w010/{near[:-1]}2")])
                for r in rows:
                    if r["votes"]!="0":
                        self.assertEqual(r["right"],r["checked"])
                    if r["votes"]=="2":
                        self.assertGreater(int(r["right"]),1200)

if __name__ == "__main__":
    unittest.main()
