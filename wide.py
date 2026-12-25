"""Compare fills of wide test gaps with the traces they were cut from.

Development: the four PHerc0814 traces and punched copies published with VC3D pull request
2790, 80 gaps, and the first pick of blind.py, 27 gaps. Blind test: its second pick, 21 gaps.

  python wide.py inputs WORK punched-inputs.zip          prepare every case
  python wide.py fill WORK CACHE [CASE ...]              fill every test gap with guided.py
  python wide.py score WORK CASE METHOD INPUT FILLED     measure the output of another program
  python wide.py table                                   print the totals of wide.csv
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
FIELDS = ("case","gap","method","nodes","across_rms","across_p95","distance_rms","over_4","status","classes")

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

def errors(truth,coords,points):
    """Displacement across the sheet and in space, in voxels."""
    known = (truth>=0).all(-1)
    g = np.where(known[...,None],truth,np.nan).astype(float)
    i,j = coords.T
    n = np.cross(g[i+1,j]-g[i-1,j],g[i,j+1]-g[i,j-1])
    e = points-g[i,j]
    return np.abs((e*n).sum(-1))/np.linalg.norm(n,axis=-1),np.linalg.norm(e,axis=-1)

def row(case,gap,method,truth,coords,points,status="",classes=""):
    across,distance = errors(truth,coords,points)
    if not np.isfinite(across).all():
        raise ValueError(f"{case} {gap}: incomplete fill or trace")
    rms = lambda v: f"{np.sqrt((v**2).mean()):.4f}"
    return dict(case=case,gap=gap,method=method,nodes=len(coords),across_rms=rms(across),
                across_p95=f"{np.percentile(across,95):.4f}",distance_rms=rms(distance),
                over_4=int((across>4).sum()),status=status,classes=classes),across,distance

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

def fill(work,cache,cases):
    """Every fill is measured, including those that pliegue.py would withhold."""
    from guided import fill as guided
    from volume import Volume
    for case in cases:
        truth,punched = (load(Path(work)/case/f"{n}.tifxyz") for n in ("truth","punched"))
        good = (punched>=0).all(-1)
        volume = Volume(prediction(case),cache)
        for gap,coords in gaps(truth,punched):
            points,kind,status,_ = guided(punched,good,coords,volume)
            points = points.astype(np.float32)
            r,_,_ = row(case,gap,"guided",truth,coords,points,status,
                        "/".join(map(str,np.bincount(kind,minlength=4)[1:])))
            np.savez(Path(work)/case/f"guided-{gap}.npz",coords=coords,points=points,kind=kind)
            save([r])
            print(*r.values(),flush=True)

def score(work,case,method,source,filled):
    truth,punched,filled = load(Path(work)/case/"truth.tifxyz"),load(source),load(filled)
    if filled.shape!=truth.shape or not np.array_equal(filled[(punched>=0).all(-1)],punched[(punched>=0).all(-1)]):
        print(f"{case}: {method} changed the original nodes or the grid")
    rows = []
    for gap,coords in gaps(truth,punched):
        points = filled[tuple(coords.T)]
        if (points<0).any():
            print(f"{case} {gap}: left open by {method}")
            continue
        rows.append(row(case,gap,method,truth,coords,points)[0])
        print(*rows[-1].values())
    save(rows)

def table():
    with RESULTS.open(encoding="utf8",newline="") as f:
        rows = list(csv.DictReader(f))
    plan = blind.plan()
    sets = {"PHerc0814":list(TRACES),"first pick":list(plan["first"]),"blind test":list(plan["second"])}
    groups = [(c,[c]) for cases in sets.values() for c in cases]+list(sets.items())
    print("| Gaps | Method | Number | Across the sheet, rms | Over 4 voxels | Position, rms | Median gap |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for title,cases in groups:
        here = {m:{(r["case"],r["gap"]):r for r in rows if r["case"] in cases and r["method"]==m} for m in ("guided","vc3d")}
        both = sorted(here["guided"].keys()&here["vc3d"].keys())
        for name,method,keys in (("both, VC3D","vc3d",both),("both, guided","guided",both),
                                 ("all, guided","guided",sorted(here["guided"]))):
            if keys and (name[0]=="b" or len(keys)>len(both)):
                r = [here[method][k] for k in keys]
                n = np.array([int(t["nodes"]) for t in r])
                pooled = lambda c: np.sqrt((np.array([float(t[c]) for t in r])**2*n).sum()/n.sum())
                print(f"| {title} | {name} | {len(r)} | {pooled('across_rms'):.2f} | "
                      f"{100*sum(int(t['over_4']) for t in r)/n.sum():.1f}% | {pooled('distance_rms'):.2f} | "
                      f"{np.median([float(t['across_rms']) for t in r]):.2f} |")

if __name__ == "__main__":
    match sys.argv[1:]:
        case ["inputs",work,archive]:
            inputs(work,archive)
        case ["fill",work,cache,*cases]:
            fill(work,cache,cases or [*TRACES,*picked()])
        case ["score",work,name,method,source,filled]:
            score(work,name,method,source,filled)
        case ["table"]:
            table()
        case _:
            raise SystemExit(__doc__)
