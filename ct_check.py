"""Optional CT test for Pliegue. See CT.md for scope and limitations."""
import csv
import gzip
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
import numpy as np
from scipy.ndimage import map_coordinates

from data import ROOT, BASE
from measure import patterns
from pliegue import read_grid, holes, repair, predict, operator, evaluate, KERNELS

SCANS = {
    "test_009": "PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr/",
    "test_306": "PHerc0306B/volumes/20250521133212-8.640um-1.2m-116keV-masked.zarr/",
    "test_343": "PHerc0343/volumes/20250521140437-8.640um-1.2m-116keV-masked.zarr/",
    "test_841": "PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr/",
    "test_500b": "PHerc0500P2/volumes/20250526151718-2.215um-0.4m-111keV-masked.zarr/",
}
SCANS["dev_500"] = SCANS["test_500b"]
CACHE = ROOT / "ct_cache"
N = 128
METHODS = ("harmonic","biharmonic","triharmonic","pliegue")

def level(name):
    return 2 if name in ("dev_500","test_500b") else 0

def select_chunk(name, xyz, margin):
    pos = xyz / 2**level(name)
    key = np.floor_divide(pos,N).astype(int)
    within = pos % N
    if np.any(key != key[0]) or min(within.min(), N-1-within.max()) < margin:
        return None
    return tuple(int(n) for n in key[0,::-1])

def cases():
    # Freeze the subset before reading any CT. No sorting by error or contrast.
    shapes = patterns()
    with (ROOT/"test.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["method"]=="local"]
    for name in SCANS:
        xyz,good,_ = read_grid(ROOT/"inputs"/name)
        if name.startswith("test_"):
            seen = 0
            for row in rows:
                if row["source"] != name:
                    continue
                patch = shapes[int(row["mask"])] + [int(row["row"]),int(row["col"])]
                chunk = select_chunk(name,xyz[tuple(patch.T)],9)
                if chunk:
                    yield (name,"held",int(row["patch"]),chunk,patch)
                    seen += 1
                    if seen==5:
                        break
            if seen!=5:
                raise ValueError("Need five eligible patches per test grid")
        if level(name)==2:
            out,log = repair(xyz,good)
            seen = 0
            for i,(patch,entry) in enumerate(zip(holes(good),log)):
                if entry["status"]!="proposed" or len(patch)<6:
                    continue
                chunk = select_chunk(name,out[tuple(patch.T)],12)
                if chunk:
                    yield (name,"natural",i,chunk,patch)
                    seen += 1
                    if seen==2:
                        break
            if seen!=2:
                raise ValueError("Need two natural examples per grid")

def block_path(name, chunk):
    return SCANS[name]+str(level(name))+"/"+"/".join(map(str,chunk))

def fetch(key):
    url = BASE+key
    with urlopen(url,timeout=22) as r:
        if r.geturl()!=url:
            raise ValueError("Unexpected redirect")
        compressed = r.headers.get("Content-Encoding","").lower()=="gzip"
        buf = r.read(N**3+8193)
    if compressed or (len(buf)!=N**3 and buf.startswith(b"\x1f\x8b")):
        with gzip.GzipFile(fileobj=io.BytesIO(buf)) as g:
            buf = g.read(N**3+1)
    return buf

def validate_metadata(name):
    base = SCANS[name]
    lvl = level(name)
    meta = json.loads(fetch(base+".zattrs"))["multiscales"][0]
    if [a["name"] for a in meta["axes"]]!=["z","y","x"]:
        raise ValueError("Check axes")
    info = next(d for d in meta["datasets"] if d["path"]==str(lvl))
    if info["coordinateTransformations"]!=[{"type":"scale","scale":[2**lvl]*3}]:
        raise ValueError("Check coordinate system")
    spec = json.loads(fetch(base+str(lvl)+"/.zarray"))
    expected = dict(dtype="|u1",order="C",compressor=None,filters=None,chunks=[N]*3,
                    dimension_separator="/",zarr_format=2)
    if any(spec[k]!=v for k,v in expected.items()):
        raise ValueError("Unexpected Zarr encoding")

def cache_path(key):
    return CACHE/(hashlib.sha256(key.encode()).hexdigest()+".bin")

def download(batch):
    if CACHE.resolve().parent!=ROOT or CACHE.is_symlink():
        raise ValueError("Unexpected cache path")
    CACHE.mkdir(exist_ok=True)
    keys = sorted({block_path(n,c) for n,_,_,c,_ in batch})
    if len(keys)>29:
        raise ValueError("Unexpected number of chunks")
    def read_one(key):
        file = cache_path(key)
        if file.is_symlink() or file.resolve().parent!=CACHE:
            raise ValueError("Unexpected file path")
        data = file.read_bytes() if file.exists() else fetch(key)
        if len(data)!=N**3:
            raise ValueError("Not a complete CT block")
        if not file.exists():
            with file.open("xb") as f:
                f.write(data)
        return key,hashlib.sha256(data).hexdigest()
    with ThreadPoolExecutor(3) as pool:
        if not all(cache_path(k).is_file() for k in keys):
            list(pool.map(validate_metadata, list(SCANS)[:-1]))
        entries = dict(pool.map(read_one,keys))
    manifest = ROOT/"ct.lock.json"
    if manifest.exists():
        if json.loads(manifest.read_text())!=entries:
            raise ValueError("CT content changed")
    else:
        with manifest.open("x") as f:
            json.dump(entries,f,indent=2)
            f.write("\n")
    print(len(entries),"CT blocks verified")

def data_for(case):
    name,kind,patch,chunk,coords = case
    xyz,good,_ = read_grid(ROOT/"inputs"/name)
    y,x = coords.T
    real = xyz[y,x].copy()
    good[y,x] = False
    xyz[y,x] = np.nan
    origin = coords.min(0)
    results = [evaluate(xyz,operator(coords-origin,k),origin[None])[0] for k in KERNELS]
    results.append(predict(xyz,good,coords)[0])
    # All methods are tested against the same orientation. Only the evaluator
    # uses the reference to compute normals. No learner can access those values.
    xyz[y,x] = real if kind=="held" else results[-1]
    normal = np.cross(xyz[y+1,x]-xyz[y-1,x],xyz[y,x+1]-xyz[y,x-1]).astype(float)
    lengths = np.linalg.norm(normal,axis=1,keepdims=True)
    if np.any(lengths<1e-9):
        raise ValueError("Degenerate local cell")
    normal /= lengths
    ct = np.fromfile(cache_path(block_path(name,chunk)),np.uint8).reshape(N,N,N)
    def to_local(pts):
        return pts[:,::-1]/(2**level(name))-np.array(chunk)*N
    return ct,to_local(real) if kind=="held" else None,normal[:,::-1],np.array([to_local(r) for r in results])

def sample(ct,points):
    if not np.isfinite(points).all() or points.min()<0 or np.any(points>np.array(ct.shape)-1):
        raise ValueError("Sample outside chunk")
    return map_coordinates(ct, np.moveaxis(points,-1,0), output=float,order=1)

def metrics(batch):
    table=[]
    for case in batch:
        name,kind,patch,chunk,coords=case
        if kind!="held":
            continue
        ct,ref,norm,options=data_for(case)
        offsets=norm[:,None,:]*np.arange(-6,7)[None,:,None]
        target=sample(ct,ref[:,None,:]+offsets)
        actual=sample(ct,options[:,:,None,:]+offsets)
        error=np.abs(actual-target).mean(axis=(1,2))
        table.append([name,patch,len(coords),*error])
    with (ROOT/"ct.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["name","patch","nodes",*METHODS])
        w.writerows(table)
    return table

if __name__=="__main__":
    batch=list(cases())
    download(batch)
    values=metrics(batch)
    print("Sites",sum(r[2] for r in values),"per-method mean absolute error")
    for name in list(SCANS)[:-1]+["all"]:
        arr=np.array([r[3:] for r in values if r[0]==name or name=="all"])
        print(name,arr.mean(0).round(4), "wins vs tri",sum(arr[:,3]<arr[:,2]))
