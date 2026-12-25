"""Blind test of neighbours.py on consecutive windings that were traced one by one.

In PHerc0139 the windings w023 to w059 are published as separate traces, so the winding
next to each of them is known. Every third one is a start. The method, the starts and the
scoring were committed before neighbours.py had been run on this scroll. Three of the traces
had served before, in the tests of the fills in this repository, each on its own: w024, w041
and w047. The last two are starts.

The published traces are not perfect. w042 lies mostly on the sheet of w041, and w046 on that
of w045. w043 is the winding next to w041, and w047 the second one beyond w045. Elsewhere a
trace slips onto the sheet of the next one for a while. The scoring counts accordingly and
skips the places where the traces contradict each other. All this was found by comparing the
traces with each other and with the prediction, before neighbours.py was run.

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
DOUBLE = {42:41,46:45}  # Traces that mostly lie on the sheet of another one.
APART = 5.              # Two traces closer than this are on the same sheet, in voxels.
MARGINS = (0,2,3,4)     # Lower ends of the classes of margin. Zero marks the doubtful nodes.
FIELDS = "start,copy,expected,margin,nodes,traced,traced_right,checked,right,square,over_4".split(",")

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

def number(label):
    """Place of a trace in the roll. w043 is the winding next to w041, so from there on the labels are one too high."""
    label = DOUBLE.get(label,label)
    return label-(label>42)

def outward(xyz,good,n,slab=200.):
    """1 if the normals, on the side VC3D calls out, face away from the axis of the scroll, else -1."""
    at,n = xyz[good].astype(float),n[good]
    z = (at[:,2]//slab).astype(int)
    z -= z.min()
    centre = np.stack([np.bincount(z,at[:,i])/np.maximum(np.bincount(z),1) for i in (0,1)],1)
    return int(np.sign(np.median(((at[:,:2]-centre[z])*n[:,:2]).sum(1))))

class Reference:
    """A traced winding as a cloud of points with normals, at half the spacing of its grid."""
    def __init__(self,folder):
        xyz,good,_,_ = read_surface(folder)
        n = neighbours.normals(xyz,good)
        self.outward = outward(xyz,good,n)
        points,directions = [xyz[good]],[n[good]]
        for a,b in ((np.s_[1:],np.s_[:-1]),(np.s_[:,1:],np.s_[:,:-1]),(np.s_[1:,1:],np.s_[:-1,:-1])):
            both = good[a]&good[b]
            points.append((xyz[a][both]+xyz[b][both])/2)
            directions.append(n[a][both]+n[b][both])
        self.points = np.concatenate(points)
        directions = np.concatenate(directions)*self.outward
        self.normals = directions/np.maximum(np.linalg.norm(directions,axis=1,keepdims=True),1e-9)
        self.tree = cKDTree(self.points)

    def offset(self,at):
        """How far a point lies outside this sheet, along its normal. NaN where the trace has a hole or ends."""
        _,i = self.tree.query(at)
        d = at-self.points[i]
        along = (d*self.normals[i]).sum(1)
        sideways = np.linalg.norm(d-along[:,None]*self.normals[i],axis=1)
        return np.where(sideways<=SIDEWAYS,along,np.nan)

def compare(at,start,expected,references,doubles={}):
    """Which nodes can be compared, where the traces agree, which nodes are right, and their distance.

    A node can be compared where the starting and the expected winding are both traced. It is
    right if no other traced winding is closer than the expected one. The published traces
    contradict each other in places: one of them has slipped onto the sheet of the next. They
    agree at a node if, from the winding before the two to the one after them, they pass in
    the right order and at least APART voxels per winding from each other, and if a second
    trace of the same winding is closer than that.
    """
    near = {j:references[j].offset(at) for j in range(expected-SPAN,expected+SPAN+1) if j in references}
    traced = np.isfinite(near[expected])&np.isfinite(near[start])
    agree = traced.copy()
    last,which = np.full(len(at),np.nan),np.zeros(len(at))
    for j in range(min(start,expected)-1,max(start,expected)+2):
        if j in near:
            place = -near[j]
            here = np.isfinite(place)
            agree &= ~(place-last<APART*(j-which))
            last[here],which[here] = place[here],j
            if j in doubles:
                agree &= ~(np.abs(doubles[j].offset(at)-near[j])>=APART)
    distance = {j:np.nan_to_num(np.abs(d),nan=np.inf) for j,d in near.items()}
    return traced,agree,traced&(np.min(list(distance.values()),0)==distance[expected]),distance[expected]

def score(traces,found):
    out = csv.writer(sys.stdout,lineterminator="\n")
    out.writerow(FIELDS)
    labels = sorted(int(p.name[1:]) for p in Path(traces).iterdir() if re.fullmatch(r"w\d{3}",p.name))
    names = {number(j):f"w{j:03d}" for j in labels if j not in DOUBLE}
    doubles = {number(j):Reference(Path(traces)/f"w{j:03d}") for j in labels if j in DOUBLE}
    loaded = {}
    for result in sorted(Path(found).iterdir()):
        start = number(int(result.name[1:]))
        wanted = range(start-COUNT-SPAN,start+COUNT+SPAN+1)
        loaded = {j:loaded.get(j) or Reference(Path(traces)/names[j]) for j in wanted if j in names}
        for copy in sorted(result.glob("*.tifxyz")):
            side,k = re.fullmatch(r"(out|in)(\d).tifxyz",copy.name).groups()
            expected = start+int(k)*(1 if side=="out" else -1)*loaded[start].outward    # The numbers grow outwards.
            if expected not in loaded:
                continue
            grid,good,_,_ = read_surface(copy)
            traced,agree,right,d = compare(grid[good].astype(float),start,expected,loaded,doubles)
            margin = np.full(len(d),-1.)
            if (copy/"margin.tif").exists():
                margin = np.asarray(Image.open(copy/"margin.tif"))[good]
            kind = np.digitize(margin,MARGINS)
            for i in np.unique(kind):
                on = kind==i
                c,r = on&agree,on&agree&right
                out.writerow([result.name,side+k,names[expected],MARGINS[i-1] if i else "all",on.sum(),(on&traced).sum(),
                              (on&right).sum(),c.sum(),r.sum(),f"{(d[r]**2).sum():.1f}",(d[c]>4).sum()])
            sys.stdout.flush()

def table(files):
    rows = [r for f in files for r in csv.DictReader(open(f,encoding="utf8",newline=""))]
    def line(name,chosen,every):
        n,t,a,c,r,s,o = (sum(float(q[f]) for q in chosen) for f in FIELDS[4:])
        if c:
            print(f"{name:26s}{n/sum(float(q['nodes']) for q in every):6.1%} of the nodes, {c:7.0f} checked, {r/c:6.1%} right, "
                  f"{(s/max(r,1))**.5:4.2f} voxels rms, {o/c:5.1%} over 4 voxels | {t:7.0f} traced, {a/t:6.1%} right")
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
