"""Blind tests of neighbours.py and join.py on consecutive windings that were traced one by one.

First test. In PHerc0139 the windings w023 to w059 are published as separate traces, so the winding
next to each of them is known. Every third one is a start. The method, the starts and the
scoring were committed before neighbours.py had been run on this scroll. Three of the traces
had served before, in the tests of the fills in this repository, each on its own: w024, w041
and w047. The last two are starts.

The published traces are not perfect. w042 lies mostly on the sheet of w041, and w046 on that
of w045. w043 is the winding next to w041, and w047 the second one beyond w045. Elsewhere a
trace slips onto the sheet of the next one for a while. The scoring counts accordingly and
skips the places where the traces contradict each other. All this was found by comparing the
traces with each other and with the prediction, before neighbours.py was run.

Second test. In PHercParis4 (Scroll 1) segment 5753 and its neighbours are published as
5753_0, the outermost, to 5753_-7. They are 12 to 14 voxels apart, closer than in PHerc0139,
and cover the full height of the roll. Here they are w007 to w000. The starts are again
every third one, from the outermost. The scoring is the same. This is the blind test of
join.py, which was written after the first test and got its thresholds there. It was set up
and committed after comparing these traces with each other, and before either program or the
scoring had been run on this scroll. neighbours.py still finds the same windings as in the
first test, only its option --own was added.

  python windings.py fetch SCROLL TRACES                       The traces, 55 MB or 278 MB.
  python windings.py find SCROLL TRACES FOUND CACHE            Three windings on each side of each start.
  python windings.py count SCROLL TRACES FOUND COUNTED CACHE   The same without looking sideways, see below.
  python windings.py score TRACES FOUND                        One line of CSV per start, winding and margin.
  python windings.py table CSV [CSV ...]                       Totals.
  python windings.py between TRACES FOUND                      Join what two starts found between them, and score it.
  python windings.py fill SCROLL TRACES FOUND FILLED CACHE     Fill the holes of these, and score what that adds.

FOUND has one folder per start with out1.tifxyz, in1.tifxyz and so on. Copies made by another
program can be scored under the same names. Without a margin.tif all their nodes count alike.
FILLED gets one folder per winding, with joined.tifxyz by join.py and filled/ by pliegue.py.

COUNTED is the simplest way to number the sheets, for comparison: the k-th predicted sheet
beyond the trace on every normal by itself. It gets the margins of FOUND, so that both are
scored at the same nodes.
"""
from pathlib import Path
from time import time
from urllib.request import urlopen
import csv
import io
import re
import sys
import numpy as np
from PIL import Image
import blind
import join
import neighbours
import pliegue
from pliegue import read_surface
from volume import Volume

# The traces, the scan they belong to, how many of its voxels make one of the prediction, and the starts.
SETS = {
"PHerc0139":dict(scan="20250728140407-9.362um",prediction="20250728140407-surface-20260413222639-surface-m7-L0-th0.2",
                 shrink=1,starts=range(26,57,3),traces="""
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
"""),
"PHercParis4":dict(scan="20260411134726-2.4um",prediction="20260411134726-surface-20260413222639-surface-m7-L2-th0.2",
                   shrink=4,starts=(1,4,7),traces="""
    20260602204401-5753_-7 20260603185441-5753_-6 20260603190005-5753_-5 20260603145540-5753_-4
    20260603042357-5753_-3 20260603024952-5753_-2 20260603005223-5753_-1 20260602225659-5753_0
""")}
COUNT = 3
SPAN = 4                # A node may turn out to be up to this many windings off.
DOUBLE = {42:41,46:45}  # Traces that mostly lie on the sheet of another one.
APART = 5.              # Two traces closer than this are on the same sheet, in voxels.
MARGINS = (0,2,3,4)     # Lower ends of the classes of margin. Zero marks the doubtful nodes.
FIELDS = "start,copy,expected,margin,nodes,traced,traced_right,checked,right,square,over_4".split(",")

def label(name):
    """Number in the name of a trace. The copies 5753_-7 to 5753_0 of segment 5753 become 0 to 7."""
    return int(re.search(r"-w(\d{3})_",name)[1]) if "-w" in name else 7+int(name.split("_")[1])

def prediction(scroll,cache):
    return Volume(f"{blind.BUCKET}{scroll}/representations/predictions/surfaces/{SETS[scroll]['prediction']}.zarr",cache)

def fetch(scroll,folder):
    """Download the traces and bring them to the voxels of the prediction, with nodes about 20 voxels apart."""
    here = SETS[scroll]
    for name in here["traces"].split():
        out = Path(folder)/f"w{label(name):03d}"
        if out.exists():
            continue
        path = f"{scroll}/segments/{name}/mesh/{name[:14]}-on-{here['scan']}.tifxyz/"
        data = {f:urlopen(blind.BUCKET+path+f,timeout=60).read() for f in ("x.tif","y.tif","z.tif","meta.json")}
        out.mkdir(parents=True)
        for f,raw in data.items():
            if (k:=here["shrink"])>1 and f!="meta.json":
                grid = np.asarray(Image.open(io.BytesIO(raw)))[::k,::k]
                Image.fromarray(np.where(grid==-1,-1,grid/k).astype(np.float32)).save(out/f,compression="raw")
            else:
                (out/f).write_bytes(raw)

def find(scroll,traces,found,cache):
    volume = prediction(scroll,cache)
    Path(found).mkdir(exist_ok=True)
    for start in SETS[scroll]["starts"]:
        name = f"w{start:03d}"
        if (Path(found)/name).exists():
            continue
        began = time()
        report = neighbours.export(Path(traces)/name,Path(found)/name,volume,COUNT,True)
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

def count(scroll,traces,found,counted,cache):
    volume = prediction(scroll,cache)
    for result in sorted(Path(found).iterdir()):
        xyz,good,_,_ = read_surface(Path(traces)/result.name)
        for k,grid in counting(xyz,good,volume,COUNT).items():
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

class Reference(join.Sheet):
    """A traced winding with its normals facing outwards."""
    def __init__(self,folder):
        xyz,good,_,_ = read_surface(folder)
        self.outward = outward(xyz,good,neighbours.normals(xyz,good))
        super().__init__(xyz,good,side=self.outward)

    def offset(self,at):
        """How far a point lies outside this sheet, along its normal. NaN where the trace has a hole or ends."""
        return self.project(at)[1]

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

def windings(traces):
    """Folder of every winding, and the second traces of some."""
    labels = sorted(int(p.name[1:]) for p in Path(traces).iterdir() if re.fullmatch(r"w\d{3}",p.name))
    return ({number(j):f"w{j:03d}" for j in labels if j not in DOUBLE},
            {number(j):Reference(Path(traces)/f"w{j:03d}") for j in labels if j in DOUBLE})

def score(traces,found):
    out = csv.writer(sys.stdout,lineterminator="\n")
    out.writerow(FIELDS)
    names,doubles = windings(traces)
    loaded = {}
    for result in sorted(Path(found).iterdir()):
        start = number(int(result.name[1:]))
        wanted = range(start-COUNT-SPAN,start+COUNT+SPAN+1)
        loaded = {j:loaded.get(j) or Reference(Path(traces)/names[j]) for j in wanted if j in names}
        for copy in sorted(result.glob("*[123].tifxyz")):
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

def joints(traces,found):
    """Every winding between two starts, the versions these give of it, and a function to score points on it."""
    names,doubles = windings(traces)
    starts = sorted(int(p.name[1:]) for p in Path(found).iterdir())
    loaded = {}
    for pair in zip(starts[:-1],starts[1:]):
        a,b = map(number,pair)
        loaded = {j:loaded.get(j) or Reference(Path(traces)/names[j]) for j in range(a-SPAN,b+SPAN+1) if j in names}
        for n in range(a+1,b):
            if n not in names:
                continue
            # The nearer start goes first and gives the grid.
            versions = [f"w{j:03d}/{'out' if (n>s)==(loaded[s].outward>0) else 'in'}{abs(n-s)}" for s,j in
                        sorted(zip((a,b),pair),key=lambda p:abs(n-p[0]))]
            def check(at):
                left,right = (compare(at.astype(float),s,n,loaded,doubles) for s in (a,b))
                return left[1]&right[1],left[1]&right[1]&left[2]
            yield names[n],versions,check

def between(traces,found):
    out = csv.writer(sys.stdout,lineterminator="\n")
    out.writerow("winding,versions,votes,nodes,checked,right".split(","))
    total = np.zeros((3,3))
    for name,versions,check in joints(traces,found):
        both = [join.read(Path(found)/f"{v}.tifxyz")[0] for v in versions]
        good = both[0][1]
        grid,votes = join.join(both)
        checked,right = check(grid[good])
        for v in range(3):
            on = votes[good]==v
            row = on.sum(),(on&checked).sum(),(on&right).sum()
            total[v] += row
            out.writerow([name," ".join(versions),v,*row])
        sys.stdout.flush()
    for name,chosen in (("no vote",[0]),("one vote",[1]),("two votes",[2]),("joined",[1,2])):
        n,c,r = total[chosen].sum(0)
        print(f"{name:10s}{n/total[:,0].sum():6.1%} of the nodes, {c:7.0f} checked, {r/c:6.1%} right",file=sys.stderr)

def fill(scroll,traces,found,filled,cache):
    volume = prediction(scroll,cache)
    out = csv.writer(sys.stdout,lineterminator="\n")
    out.writerow("winding,source,nodes,checked,right".split(","))
    total = np.zeros((2,3))
    for name,versions,check in joints(traces,found):
        folder = Path(filled)/name
        if not (folder/"filled").exists():
            if not (folder/"joined.tifxyz").exists():
                join.export(folder/"joined.tifxyz",[Path(found)/f"{v}.tifxyz" for v in versions])
            pliegue.export(folder/"joined.tifxyz",folder/"filled",volume=volume)
        grid,good,_,_ = read_surface(folder/"filled"/"surface.tifxyz")
        new = np.asarray(Image.open(folder/"filled"/"proposed.tif"))>0
        for i,on in enumerate((good&~new,good&new)):
            checked,right = check(grid[on])
            row = on.sum(),checked.sum(),right.sum()
            total[i] += row
            out.writerow([name,("joined","filled")[i],*row])
        sys.stdout.flush()
    for name,(n,c,r) in zip(("joined","filled","together"),(*total,total.sum(0))):
        print(f"{name:10s}{n:8.0f} nodes, {c:7.0f} checked, {r/c:6.1%} right",file=sys.stderr)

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
    tasks = dict(fetch=(fetch,2),find=(find,4),count=(count,5),score=(score,2),between=(between,2),fill=(fill,5),table=(lambda *files:table(files),None))
    task,count = tasks.get((sys.argv+[""])[1],(None,0))
    if not task or count not in (None,len(sys.argv)-2) or len(sys.argv)<3:
        raise SystemExit(__doc__)
    task(*sys.argv[2:])
