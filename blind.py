"""Test gaps in five scrolls that played no part in developing the guided fill.

`pick` was run before any of these surfaces had been filled. With a fixed seed it goes
through the published surfaces of each scroll in random order and keeps the first random
120 x 120 node window with room for six discs of 441 nodes, or for fewer if none has room
for six. blind.json records the choice.
`make` rebuilds the windows from the public bucket.

VC3D reads normal grids of up to 1.7 GB per gap here. `vc3d` in blind.json is the number of
gaps, in the recorded order, to fill with VC3D as well. It was set from those sizes alone, to
stay within a fixed download allowance and still cover every scroll, before filling anything.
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
BUCKET = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
SCANS = {"PHerc0139":"20250728140407","PHerc0500P2":"20250820143440","PHerc0800":"20250521135224",
         "PHerc0841":"20250821151531","PHerc1447":"20250521151220"}
PREDICTION = "{0}/representations/predictions/surfaces/{1}-surface-20260413222639-surface-m7-L0-th0.2.zarr"
SEED = 20261225
WINDOW = 120
DISCS = 6
RADIUS = 11.8           # 441 nodes, as in the published VC3D inpainting test.
CLEAR = 17              # The trace must be complete this far around each centre.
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

def disc():
    r = np.arange(-12,13)
    y,x = np.meshgrid(r,r,indexing="ij")
    keep = y*y+x*x<=RADIUS**2
    return np.stack([y[keep],x[keep]],1)

def choose(good,rng,need):
    """The first random window with room for every disc, as a corner and disc centres."""
    size = min(WINDOW,*good.shape)
    room = ndi.binary_erosion(good,np.ones((3,3)),iterations=CLEAR)
    if not room.any():
        return None
    for _ in range(TRIES):
        y,x = (int(rng.integers(n-size+1)) for n in good.shape)
        # Keep every disc and its complete surroundings inside the window.
        inner = np.s_[y+CLEAR:y+size-CLEAR,x+CLEAR:x+size-CLEAR]
        centres = []
        for p in rng.permutation(np.argwhere(room[inner]))+CLEAR:
            if all(np.hypot(*(p-q))>=APART for q in centres):
                centres.append(p)
            if len(centres)==need:
                return [y,x,size],[c.tolist() for c in centres]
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

def pick():
    out = {}
    for k,scroll in enumerate(sorted(SCANS)):
        rng = np.random.default_rng([SEED,k])
        names = candidates(scroll)
        order = [str(n) for n in rng.permutation(names)]
        load = lru_cache(None)(surface)
        found = None
        for need,path in ((n,p) for n in range(DISCS,2,-1) for p in order):
            xyz,meta,digests = load(path)
            found = choose((xyz>=0).all(-1),rng,need)
            if found:
                break
        else:
            raise SystemExit(f"{scroll}: no surface has room for the test gaps")
        out[scroll] = dict(surface=path,among=len(names),window=found[0],centres=found[1],
                           sha256=digests,prediction=PREDICTION.format(scroll,SCANS[scroll]))
        print(scroll,len(names),path.split("/")[-1],xyz.shape[:2],found[0],len(found[1]),"discs")
    return out

def make(plan,destination):
    for scroll,p in plan.items():
        xyz,meta,digests = surface(p["surface"])
        if digests!=p["sha256"]:
            raise SystemExit(f"{scroll}: the public surface has changed")
        y,x,size = p["window"]
        crop = xyz[y:y+size,x:x+size].copy()
        crop[~(crop>=0).all(-1)] = -1
        write(Path(destination)/scroll/"truth.tifxyz",crop,meta)
        for n,c in enumerate(p["centres"],1):
            crop[tuple((np.array(c)+disc()).T)] = -1
            if n==p["vc3d"]:
                write(Path(destination)/scroll/"vc3d-input.tifxyz",crop,meta)
        write(Path(destination)/scroll/"punched.tifxyz",crop,meta)

if __name__ == "__main__":
    plan = ROOT/"blind.json"
    if sys.argv[1:]==["pick"] and not plan.exists():
        plan.write_text(json.dumps(pick(),indent=1)+"\n",encoding="utf8")
    elif len(sys.argv)==3 and sys.argv[1]=="make":
        make(json.loads(plan.read_text(encoding="utf8")),sys.argv[2])
    else:
        raise SystemExit("Usage: blind.py make DESTINATION")
