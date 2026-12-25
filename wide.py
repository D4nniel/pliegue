"""Compare fills of wide test gaps with the traces they were cut from.

Development: the four PHerc0814 traces and punched copies published with VC3D pull request
2790, 80 gaps, and the first pick of blind.py, 27 gaps. Blind test: its second pick, 21 gaps.

  python wide.py inputs WORK punched-inputs.zip                prepare every case
  python wide.py fill WORK CACHE [CASE ...]                    fill every test gap with guided.py, and from its rim
  python wide.py score WORK CACHE CASE METHOD INPUT FILLED     measure the output of another program
  python wide.py table                                         print the totals of wide.csv

A published trace is not always on papyrus. Some cut straight across a stretch where the scan
shows the sheet going elsewhere, and a fill that follows the sheet is then counted as wrong.
The columns on_* repeat each measurement on the nodes where the original trace itself lies
within two voxels of a predicted sheet. That choice does not depend on any fill.
"""
from pathlib import Path
import csv
import hashlib
import sys
import zipfile
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import blind
import guided
from pliegue import direction
from volume import Near, Volume

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT/"wide.csv"
PUNCHED = "de01fa9ff6de703fe367a8dd7363f760a7b590403924dde9fa18082dcfb8dfdf"
TRACE = "PHerc0814/segments/{0}-auto_grown_{0}{1}/mesh/{2}"
TRACES = {
    "20250925161630":TRACE.format("20250925161630","635","20250925161630-on-20250804134230-9.362um.tifxyz"),
    "20250930083742":TRACE.format("20250930083742","882","intermediate/tifxyz_original"),
    "20251001060526":TRACE.format("20251001060526","760","intermediate/tifxyz_original"),
    "20250926051122":TRACE.format("20250926051122","829","intermediate/tifxyz_original"),
}
FIELDS = ("case","gap","method","nodes","across_rms","across_p95","distance_rms","over_4",
          "on_nodes","on_rms","on_over_4","status","classes")

def load(folder):
    return np.stack([np.asarray(Image.open(Path(folder)/(a+".tif")),np.float32) for a in "xyz"],-1)

def inputs(work,archive):
    work = Path(work)
    if hashlib.sha256(Path(archive).read_bytes()).hexdigest()!=PUNCHED:
        raise SystemExit("Expected punched-inputs.zip from the release tracer-inpaint-attachments")
    with zipfile.ZipFile(archive) as z:
        for case,path in TRACES.items():
            xyz,meta,_ = blind.surface(path)
            blind.write(work/case/"truth.tifxyz",xyz,meta)
            folder = work/case/"punched.tifxyz"
            folder.mkdir()
            for part in ("x.tif","y.tif","z.tif","meta.json"):
                (folder/part).write_bytes(z.read(f"inp/{case}-punched.tifxyz/{part}"))
            punched = load(folder)
            kept = (punched>=0).all(-1)
            if not np.array_equal(punched[kept],xyz[kept]):
                raise SystemExit(f"{case}: the public trace has changed")
    blind.make(picked(),work)

def picked():
    plan = blind.plan()
    return plan["first"]|plan["second"]

def prediction(case):
    name = blind.PREDICTION.format("PHerc0814","20250804134230") if case in TRACES else picked()[case]["prediction"]
    return blind.BUCKET.replace("s3.","s3.us-east-1.")+name

def gaps(truth,punched):
    """Nodes that were cut out, one array per gap, named after the centre."""
    labels,n = ndi.label((truth>=0).all(-1)&~(punched>=0).all(-1))
    for i in range(1,n+1):
        coords = np.argwhere(labels==i)
        yield "-".join(map(str,np.rint(coords.mean(0)).astype(int))),coords

def normals(truth,coords):
    known = (truth>=0).all(-1)
    g = np.where(known[...,None],truth,np.nan).astype(float)
    i,j = coords.T
    n = np.cross(g[i+1,j]-g[i-1,j],g[i,j+1]-g[i,j-1])
    return g[i,j],n/np.linalg.norm(n,axis=-1,keepdims=True)

def on_sheet(truth,coords,volume):
    """Nodes of the original trace within two voxels of a predicted sheet, along its normal."""
    points,n = normals(truth,coords)
    depth = np.arange(-2,2.01,.5)
    return (Near(volume,points,8).sample(points[:,None]+depth[:,None]*n[:,None])>=128).any(-1)

def row(case,gap,method,truth,coords,points,volume,status="",classes=""):
    original,n = normals(truth,coords)
    e = points-original
    across,distance = np.abs((e*n).sum(-1)),np.linalg.norm(e,axis=-1)
    if not np.isfinite(across).all():
        raise ValueError(f"{case} {gap}: incomplete fill or trace")
    rms = lambda v: f"{np.sqrt((v**2).mean()):.4f}" if len(v) else ""
    on = across[on_sheet(truth,coords,volume)]
    return dict(case=case,gap=gap,method=method,nodes=len(coords),across_rms=rms(across),
                across_p95=f"{np.percentile(across,95):.4f}",distance_rms=rms(distance),
                over_4=int((across>4).sum()),on_nodes=len(on),on_rms=rms(on),
                on_over_4=int((on>4).sum()),status=status,classes=classes)

def save(rows):
    """Merge new measurements into wide.csv."""
    old = {}
    if RESULTS.exists():
        with RESULTS.open(encoding="utf8",newline="") as f:
            old = {(r["case"],r["method"],r["gap"]):r for r in csv.DictReader(f)}
    old.update({(r["case"],r["method"],r["gap"]):r for r in rows})
    with RESULTS.open("w",encoding="utf8",newline="") as f:
        out = csv.DictWriter(f,FIELDS,lineterminator="\n")
        out.writeheader()
        out.writerows(old[k] for k in sorted(old))

def rim(xyz,good,coords,margin=guided.MARGIN):
    """The grid around a gap, interpolated from its rim alone, the missing nodes and the place of `coords`.

    This is where the guided fill starts.
    """
    lo = np.maximum(coords.min(0)-margin,0)
    crop = tuple(map(slice,lo,coords.max(0)+margin+1))
    missing = ~good[crop]
    nodes = guided.seed(xyz[crop].astype(float),missing,direction(xyz,good,coords)[0])
    return nodes,missing,tuple((coords-lo).T)

def fill(work,cache,cases):
    """Every fill is measured, including those that pliegue.py would withhold."""
    for case in cases:
        truth,punched = (load(Path(work)/case/f"{n}.tifxyz") for n in ("truth","punched"))
        good = (punched>=0).all(-1)
        volume = Volume(prediction(case),cache)
        for gap,coords in gaps(truth,punched):
            points,kind,status,_ = guided.fill(punched,good,coords,volume)
            points = points.astype(np.float32)
            r = row(case,gap,"guided",truth,coords,points,volume,status,
                    "/".join(map(str,np.bincount(kind,minlength=4)[1:])))
            np.savez(Path(work)/case/f"guided-{gap}.npz",coords=coords,points=points,kind=kind)
            nodes,_,at = rim(punched,good,coords)
            save([r,row(case,gap,"rim",truth,coords,nodes[at],volume)])
            print(*r.values(),flush=True)

def score(work,cache,case,method,source,filled):
    truth,punched,filled = load(Path(work)/case/"truth.tifxyz"),load(source),load(filled)
    if filled.shape!=truth.shape or not np.array_equal(filled[(punched>=0).all(-1)],punched[(punched>=0).all(-1)]):
        print(f"{case}: {method} changed the original nodes or the grid")
    rows = []
    volume = Volume(prediction(case),cache)
    for gap,coords in gaps(truth,punched):
        points = filled[tuple(coords.T)]
        if (points<0).any():
            print(f"{case} {gap}: left open by {method}")
            continue
        rows.append(row(case,gap,method,truth,coords,points,volume))
        print(*rows[-1].values())
    save(rows)

def total(rows):
    """Pooled error across the sheet, share over four voxels and error in position, then the first two on a sheet."""
    add = lambda c: sum(int(r[c]) for r in rows)
    rms = lambda c,n: (sum(float(r[c] or 0)**2*int(r[n]) for r in rows)/add(n))**.5
    return (f"{rms('across_rms','nodes'):.2f}",f"{100*add('over_4')/add('nodes'):.1f}%",f"{rms('distance_rms','nodes'):.2f}",
            f"{rms('on_rms','on_nodes'):.2f}",f"{100*add('on_over_4')/add('on_nodes'):.1f}%")

def table():
    with RESULTS.open(encoding="utf8",newline="") as f:
        rows = {(r["method"],r["case"],r["gap"]):r for r in csv.DictReader(f)}
    plan = blind.plan()
    sets = {"PHerc0814":list(TRACES),"first pick":list(plan["first"]),"blind test":list(plan["second"])}
    groups = [g for title,cases in sets.items() for g in [*((c,[c]) for c in cases),(f"**{title}**",cases)]]
    line = lambda *cells: print("|",*(f"{c} |" for c in cells))
    print("\nGaps closed by both\n")
    line("Set","Gaps","Method","Across, rms","Over 4","Gaps with an rms over 4","Median gap")
    line("---","---:","---",*["---:"]*4)
    for title,cases in sets.items():
        keys = [k for m,*k in rows if m=="vc3d" and k[0] in cases and ("guided",*k) in rows]
        for method in ("rim","vc3d","guided"):
            each = [float(rows[method,*k]["across_rms"]) for k in keys]
            line(title,len(keys),method,*total([rows[method,*k] for k in keys])[:2],sum(e>4 for e in each),f"{np.median(each):.2f}")
    for heading,methods in (("Gaps closed by both, VC3D / guided fill",("vc3d","guided")),("All gaps, guided fill",("guided",))):
        print(f"\n{heading}\n")
        line("Surface","Gaps","Across, rms","Over 4","Position, rms","On a sheet: across, rms","Over 4")
        line("---",*["---:"]*6)
        for title,cases in groups:
            keys = [k for m,*k in rows if m=="guided" and k[0] in cases and (methods[0],*k) in rows]
            if keys:
                line(title,len(keys),*map(" / ".join,zip(*(total([rows[m,*k] for k in keys]) for m in methods))))

if __name__ == "__main__":
    match sys.argv[1:]:
        case ["inputs",work,archive]:
            inputs(work,archive)
        case ["fill",work,cache,*cases]:
            fill(work,cache,cases or [*TRACES,*picked()])
        case ["score",work,cache,name,method,source,filled]:
            score(work,cache,name,method,source,filled)
        case ["table"]:
            table()
        case _:
            raise SystemExit(__doc__)
