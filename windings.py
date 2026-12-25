"""Blind test of neighbours.py on consecutive windings that were traced one by one.

In PHerc0139 the windings w023 to w059 are published as separate traces, so the winding
next to each of them is known. Every third one is a start. The method, the starts and the
scoring were committed before neighbours.py had been run on this scroll. Three of the traces
had served before, in the tests of the fills in this repository, each on its own: w024, w041
and w047. The last two are starts.

  python windings.py fetch TRACES                         The 37 traces, 55 MB.
  python windings.py find TRACES FOUND CACHE              Three windings on each side of each start.
  python windings.py count TRACES FOUND COUNTED CACHE     The same without looking sideways, see below.
  python windings.py score TRACES FOUND                   One line of CSV per start, winding and margin.
  python windings.py table CSV [CSV ...]                  Totals.

FOUND has one folder per start with out1.tifxyz, in1.tifxyz and so on. Copies made by another
program can be scored under the same names. Without a margin.tif all their nodes count alike.

COUNTED is the simplest way to number the sheets, for comparison: the k-th predicted sheet
beyond the trace on every normal by itself. It gets the margins of FOUND, so that both are
scored at the same nodes.
"""
from pathlib import Path
from time import time
from urllib.request import urlopen
import csv
import re
import sys
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import blind
import neighbours
from pliegue import read_surface
from volume import Volume

SCAN = "20250728140407"
TRACES = """
20260311000000-w023_202603112281 20260215000000-w024_2026021572 20250108000000-w025_2025010863
20250108000001-w026_2025010854 20250108000002-w027_2025010845 20250108000003-w028_2025010836
20250108000004-w029_2025010827 20250108000005-w030_2025010818 20260130000000-w031_2026013019
20260203000000-w032_2026020303 20260219000000-w033_2026021913 20260303000000-w034_2026030317
20260317000000-w035_2026031718 20260316000000-w036_2026031607 20260310000000-w037_2026031015
20260306000000-w038_2026030608 20260302000000-w039_2026030210 20250831000000-w040_2025083102
20260108000000-w041_2026010816 20260206000000-w042_2026020613 20260112000000-w043_2026011217
20260115000000-w044_2026011522 20260126000000-w045_2026012619 20260325000000-w046_20260325
20260206000001-w047_2026020613 20260219000001-w048_2026021912 20260318000000-w049_20260318
20260302000001-w050_2026030220 20260306000001-w051_2026030600 20260227000000-w052_2026022705
20260220000000-w053_2026022021 20260206000002-w054_2026020617 20251226000000-w055_2025122611
20260115000001-w056_2026011514 20260127000000-w057_2026012713 20260210000000-w058_2026021020
20250223000000-w059_2025022312
""".split()
STARTS = range(26,57,3)
COUNT = 3
SPAN = 4                # A node may turn out to be up to this many windings off.
SIDEWAYS = 10.          # A trace covers a point if one of its nodes is this close along the sheet, in voxels.
MARGINS = (0,2,3,4)     # Lower ends of the classes of margin. Zero marks the doubtful nodes.
FIELDS = "start,copy,expected,margin,nodes,checked,right,square,over_4".split(",")

def fetch(folder):
    for name in TRACES:
        out = Path(folder)/re.search(r"w\d{3}",name)[0]
        if out.exists():
            continue
        path = f"PHerc0139/segments/{name}/mesh/{name[:14]}-on-{SCAN}-9.362um.tifxyz/"
        data = {f:urlopen(blind.BUCKET+path+f,timeout=60).read() for f in ("x.tif","y.tif","z.tif","meta.json")}
        out.mkdir(parents=True)
        for f,raw in data.items():
            (out/f).write_bytes(raw)

def find(traces,found,cache):
    prediction = Volume(blind.BUCKET+blind.PREDICTION.format("PHerc0139",SCAN),cache)
    Path(found).mkdir(exist_ok=True)
    for start in STARTS:
        name = f"w{start:03d}"
        if (Path(found)/name).exists():
            continue
        began = time()
        report = neighbours.export(Path(traces)/name,Path(found)/name,prediction,COUNT,True)
        print(name,f"{time()-began:.0f} s",*(f"{r['folder'][:-7]} {r['reliable']/r['nodes']:.0%}" for r in report),flush=True)

def counting(xyz,good,volume,most):
    """The k-th predicted sheet beyond the trace on every normal by itself, for k up to `most` on both sides."""
    base,normal,height = (f[good] for f in neighbours.frame(xyz,good))
    where = np.argwhere(good)
    out = {s*k:np.full(xyz.shape,-1,np.float32) for s in (1,-1) for k in range(1,most+1)}
    for part in np.array_split(np.arange(len(base)),len(base)//8192+1):
        b,n = base[part],normal[part]
        node,centre,_ = neighbours.runs(volume.nearest(b[:,None]+neighbours.DEPTHS[:,None]*n[:,None])>=128)
        depth = centre-neighbours.DEPTH
        offset = depth-height[part][node]
        for side in (1,-1):
            order = np.lexsort((side*offset,node))
            order = order[side*offset[order]>neighbours.OWN]
            i,each = node[order],np.arange(len(order))
            first = np.r_[True,np.diff(i)>0][:len(i)]
            rank = each-np.maximum.accumulate(np.where(first,each,0))+1
            for k in range(1,most+1):
                j,z = i[rank==k],depth[order[rank==k]]
                out[side*k][tuple(where[part[j]].T)] = b[j]+z[:,None]*n[j]
    return out

def count(traces,found,counted,cache):
    prediction = Volume(blind.BUCKET+blind.PREDICTION.format("PHerc0139",SCAN),cache)
    for result in sorted(Path(found).iterdir()):
        xyz,good,_,_ = read_surface(Path(traces)/result.name)
        for k,grid in counting(xyz,good,prediction,COUNT).items():
            name = f"{'out' if k>0 else 'in'}{abs(k)}.tifxyz"
            out = Path(counted)/result.name/name
            out.mkdir(parents=True)
            for i,axis in enumerate("xyz"):
                Image.fromarray(grid[...,i]).save(out/(axis+".tif"),compression="raw")
            for f in ("margin.tif","meta.json"):
                (out/f).write_bytes((result/name/f).read_bytes())

class Reference:
    """A traced winding as a cloud of points with normals, at half the spacing of its grid."""
    def __init__(self,folder):
        xyz,good,_,_ = read_surface(folder)
        n = neighbours.normals(xyz,good)
        points,directions = [xyz[good]],[n[good]]
        for a,b in ((np.s_[1:],np.s_[:-1]),(np.s_[:,1:],np.s_[:,:-1]),(np.s_[1:,1:],np.s_[:-1,:-1])):
            both = good[a]&good[b]
            points.append((xyz[a][both]+xyz[b][both])/2)
            directions.append(n[a][both]+n[b][both])
        self.points = np.concatenate(points)
        directions = np.concatenate(directions)
        self.normals = directions/np.maximum(np.linalg.norm(directions,axis=1,keepdims=True),1e-9)
        self.tree = cKDTree(self.points)

    def distance(self,at):
        """Distance to the sheet along its normal. Infinite where this trace has a hole or ends."""
        _,i = self.tree.query(at)
        d = at-self.points[i]
        along = (d*self.normals[i]).sum(1)
        sideways = np.linalg.norm(d-along[:,None]*self.normals[i],axis=1)
        return np.where(sideways<=SIDEWAYS,np.abs(along),np.inf)

def outward(folder,slab=200.):
    """1 if the side VC3D calls out faces away from the axis of the scroll, else -1."""
    xyz,good,_,_ = read_surface(folder)
    at,n = xyz[good].astype(float),neighbours.normals(xyz,good)[good]
    z = (at[:,2]//slab).astype(int)
    z -= z.min()
    centre = np.stack([np.bincount(z,at[:,i])/np.maximum(np.bincount(z),1) for i in (0,1)],1)
    return int(np.sign(np.median(((at[:,:2]-centre[z])*n[:,:2]).sum(1))))

def compare(at,start,expected,references):
    """Which nodes can be checked, which are right, and their distance to the expected winding.

    A node can be checked where the starting and the expected winding are both traced. It is
    right if no other traced winding is closer than the expected one.
    """
    near = {j:references[j].distance(at) for j in range(expected-SPAN,expected+SPAN+1) if j in references}
    checked = np.isfinite(near[expected])&np.isfinite(near[start])
    return checked,checked&(np.min(list(near.values()),0)==near[expected]),near[expected]

def score(traces,found):
    out = csv.writer(sys.stdout,lineterminator="\n")
    out.writerow(FIELDS)
    folders = {int(p.name[1:]):p for p in sorted(Path(traces).iterdir()) if re.fullmatch(r"w\d{3}",p.name)}
    loaded = {}
    for result in sorted(Path(found).iterdir()):
        start = int(result.name[1:])
        side_out = outward(folders[start])
        wanted = range(start-COUNT-SPAN,start+COUNT+SPAN+1)
        loaded = {j:loaded.get(j) or Reference(folders[j]) for j in wanted if j in folders}
        for copy in sorted(result.glob("*.tifxyz")):
            side,k = re.fullmatch(r"(out|in)(\d).tifxyz",copy.name).groups()
            expected = start+int(k)*(side_out if side=="out" else -side_out)     # The numbers grow outwards.
            if expected not in loaded:
                continue
            grid,good,_,_ = read_surface(copy)
            checked,right,d = compare(grid[good].astype(float),start,expected,loaded)
            margin = np.full(len(d),-1.)
            if (copy/"margin.tif").exists():
                margin = np.asarray(Image.open(copy/"margin.tif"))[good]
            kind = np.digitize(margin,MARGINS)
            for i in np.unique(kind):
                c,r = checked&(kind==i),right&(kind==i)
                out.writerow([f"w{start:03d}",side+k,f"w{expected:03d}",MARGINS[i-1] if i else "all",(kind==i).sum(),
                              c.sum(),r.sum(),f"{(d[r]**2).sum():.1f}",(d[c]>4).sum()])
            sys.stdout.flush()

def table(files):
    rows = [r for f in files for r in csv.DictReader(open(f,encoding="utf8",newline=""))]
    def line(name,chosen,every):
        n,c,r,s,o = (sum(float(q[f]) for q in chosen) for f in FIELDS[4:])
        if c:
            print(f"{name:32s}{n/sum(float(q['nodes']) for q in every):7.1%} of the nodes, {c:9.0f} checked, "
                  f"{r/c:6.1%} on the right winding, {(s/max(r,1))**.5:5.2f} voxels rms, {o/c:6.1%} over 4 voxels")
    for k in "123":
        every = [r for r in rows if r["copy"].endswith(k)]
        if not every:
            continue
        line(f"{k} away, all nodes",every,every)
        line(f"{k} away, reliable",[r for r in every if r["margin"] not in ("0","all")],every)
        for m in map(str,MARGINS):
            line(f"{k} away, margin from {m}",[r for r in every if r["margin"]==m],every)

if __name__ == "__main__":
    tasks = dict(fetch=(fetch,1),find=(find,3),count=(count,4),score=(score,2),table=(lambda *files:table(files),None))
    task,count = tasks.get((sys.argv+[""])[1],(None,0))
    if not task or count not in (None,len(sys.argv)-2) or len(sys.argv)<3:
        raise SystemExit(__doc__)
    task(*sys.argv[2:])
