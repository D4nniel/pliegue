"""Test gaps picked at random in published surfaces, before the guided fill has seen them.

`first` holds 27 gaps in five scrolls. They were the blind test of the first version of
guided.py (commit 9cb4577). It showed that many public traces run a few voxels off the
prediction, which that version could not handle. The method was changed, so these gaps
count as development data since.
`second` is the blind test of the changed version, in three more scrolls and in another
surface of PHerc0500P2. It was picked and committed before that version had filled any of
its gaps. The older test of small gaps used some of the same surfaces, the guided fill did not.

With a fixed seed, `pick` goes through the published surfaces of each scroll in random
order and keeps the first random window of 120 x 120 nodes, or the full height of a
narrower surface, with room for six discs, or for fewer if no surface has room for six.
blind.json records the choice. `make` rebuilds the windows from the public bucket.

VC3D reads up to 1.3 GB of normal grids per gap here. `vc3d` in blind.json is how many gaps,
in the recorded order, are filled with VC3D as well. It was set from the size of the grids,
before filling any gap, to stay within a fixed download allowance.
"""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote, urlencode
from urllib.request import urlopen
import hashlib
import html
import io
import json
import re
import sys
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parent
PLAN = ROOT/"blind.json"
BUCKET = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
SCANS = {"PHerc0211":"20250821151803","PHerc0306B":"20250521133212","PHerc0343":"20250521140437",
         "PHerc0500P2":"20250820143440"}
PREDICTION = "{0}/representations/predictions/surfaces/{1}-surface-20260413222639-surface-m7-L0-th0.2.zarr"
SEED = 20261226
WINDOW = 120
DISCS = 6
RADIUS = 12             # 441 nodes, as in the published VC3D inpainting test.
CLEAR = 20              # The trace must be complete this far around each centre. VC3D needs 19.
APART = 32
TRIES = 40

def listing(prefix):
    files,folders,token = [],[],None
    while True:
        query = {"list-type":2,"prefix":prefix,"delimiter":"/"}
        if token:
            query["continuation-token"] = token
        text = urlopen(BUCKET+"?"+urlencode(query),timeout=30).read().decode()
        files += [(html.unescape(k),int(n)) for k,n in re.findall(r"<Key>(.*?)</Key>.*?<Size>(\d+)</Size>",text,re.S)]
        folders += [html.unescape(p) for p in re.findall(r"<CommonPrefixes><Prefix>(.*?)</Prefix>",text)]
        more = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>",text)
        if not more:
            return files,folders
        token = html.unescape(more.group(1))

def candidates(scroll):
    """Published surfaces in the frame of the scan, with at least 10,000 grid nodes."""
    def look(segment):
        out = []
        for d in listing(segment+"mesh/")[1]:
            if d.endswith(".tifxyz/") and f"-on-{SCANS[scroll]}-" in d and "-t2" not in d:
                size = dict(listing(d)[0]).get(d+"x.tif",0)
                if size>=40_000:
                    out.append(d.rstrip("/"))
        return out
    with ThreadPoolExecutor(12) as pool:
        return sorted(sum(pool.map(look,listing(scroll+"/segments/")[1]),[]))

def disc(radius):
    r = np.arange(-12,13)
    y,x = np.meshgrid(r,r,indexing="ij")
    keep = y*y+x*x<=radius**2
    return np.stack([y[keep],x[keep]],1)

def choose(good,rng,need):
    """The first random window with room for every disc: its corner, its size and the centres."""
    size = [min(WINDOW,n) for n in good.shape]
    room = ndi.binary_erosion(good,np.ones((3,3)),iterations=CLEAR)
    if not room.any():
        return None
    for _ in range(TRIES):
        corner = [int(rng.integers(n-s+1)) for n,s in zip(good.shape,size)]
        # Keep every disc and its complete surroundings inside the window.
        inner = tuple(slice(c+CLEAR,c+s-CLEAR) for c,s in zip(corner,size))
        centres = []
        for p in rng.permutation(np.argwhere(room[inner]))+CLEAR:
            if all(np.hypot(*(p-q))>=APART for q in centres):
                centres.append(p)
            if len(centres)==need:
                return dict(corner=corner,size=size,centres=[c.tolist() for c in centres])
    return None

def surface(path):
    """XYZ planes, metadata and digests of a public tifxyz folder."""
    data = {n:urlopen(BUCKET+quote(f"{path}/{n}"),timeout=60).read() for n in ("x.tif","y.tif","z.tif","meta.json")}
    xyz = np.stack([np.asarray(Image.open(io.BytesIO(data[a+".tif"])),np.float32) for a in "xyz"],-1)
    return xyz,json.loads(data["meta.json"]),{n:hashlib.sha256(b).hexdigest() for n,b in data.items()}

def write(folder,xyz,meta):
    folder.mkdir(parents=True)
    for i,axis in enumerate("xyz"):
        Image.fromarray(xyz[...,i]).save(folder/(axis+".tif"),compression="raw")
    good = xyz[...,0]>=0
    meta = {k:meta[k] for k in ("format","type","scale") if k in meta}
    meta.update(uuid=folder.parent.name+"-"+folder.name.split(".")[0],
                bbox=[xyz[good].min(0).tolist(),xyz[good].max(0).tolist()])
    (folder/"meta.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf8")

def pick(used):
    out = {}
    for k,scroll in enumerate(sorted(SCANS)):
        rng = np.random.default_rng([SEED,k])
        names = [n for n in candidates(scroll) if n not in used]
        order = [str(n) for n in rng.permutation(names)]
        load = lru_cache(None)(surface)
        for need,path in ((n,p) for n in range(DISCS,2,-1) for p in order):
            xyz,meta,digests = load(path)
            found = choose((xyz>=0).all(-1),rng,need)
            if found:
                break
        else:
            raise SystemExit(f"{scroll}: no surface has room for the test gaps")
        case = scroll+"-b" if any(n.startswith(scroll+"/") for n in used) else scroll
        out[case] = dict(surface=path,among=len(names),**found,radius=RADIUS,vc3d=DISCS,sha256=digests,
                         prediction=PREDICTION.format(scroll,SCANS[scroll]))
        print(case,len(names),path.split("/")[-1],xyz.shape[:2],found)
    return out

def plan():
    return json.loads(PLAN.read_text(encoding="utf8"))

def make(cases,destination):
    for case,p in cases.items():
        xyz,meta,digests = surface(p["surface"])
        if digests!=p["sha256"]:
            raise SystemExit(f"{case}: the public surface has changed")
        crop = xyz[tuple(slice(c,c+s) for c,s in zip(p["corner"],p["size"]))].copy()
        crop[~(crop>=0).all(-1)] = -1
        write(Path(destination)/case/"truth.tifxyz",crop,meta)
        for n,c in enumerate(p["centres"],1):
            crop[tuple((np.array(c)+disc(p["radius"])).T)] = -1
            if n==p["vc3d"]:
                write(Path(destination)/case/"vc3d-input.tifxyz",crop,meta)
        write(Path(destination)/case/"punched.tifxyz",crop,meta)

if __name__ == "__main__":
    if sys.argv[1:]!=["pick"] or "second" in plan():
        raise SystemExit("The picks are made. Use wide.py to rebuild and fill them.")
    record = plan()
    record["second"] = pick({p["surface"] for p in record["first"].values()})
    PLAN.write_text(json.dumps(record,indent=1)+"\n",encoding="utf8")
