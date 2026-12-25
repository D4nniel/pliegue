"""Check the support maps against the scan itself, which the guided fill never reads.

  python support_check.py WORK CACHE VC3D GUIDED [--cached] CASE [CASE ...]

The folders are those of natural.py. For the nodes of each class this prints the brightness of
the scan at the surface minus the mean brightness six voxels above and below it. A surface
that runs along a sheet is brighter than its surroundings, one that has left it is not.
It reads the scan at half resolution, about 700 MB per trace. With --cached it only uses gaps
whose part of the scan is already in CACHE. Results go to support.csv.
"""
from pathlib import Path
import csv
import sys
import numpy as np
from PIL import Image
import guided
import wide
from pliegue import holes
from views import LEVEL, scan
from volume import Near

RESULTS = Path(__file__).resolve().parent/"support.csv"
DEPTH = np.array([-6.,0,6])

def cached(volume,points):
    """Whether the chunks around the points have been downloaded."""
    q = points.reshape(-1,3)[:,::-1]
    reach = 2*Near.SIDE     # Near keeps whole cubes on every side.
    corners = np.array(list(np.ndindex(2,2,2)))*2*reach-reach
    keys = np.unique(np.concatenate([np.floor((q+c)/volume.chunk) for c in corners]).astype(int),axis=0)
    limit = -(-volume.shape//volume.chunk)
    keys = keys[((keys>=0)&(keys<limit)).all(1)]
    return all((volume.cache/volume._key(k).replace("/","_")).exists() for k in keys)

def measure(work,cache,folders,case,only):
    truth,punched = (wide.load(Path(work)/case/f"{n}.tifxyz") for n in ("truth","punched"))
    good = (punched>=0).all(-1)
    volume = scan(case,cache)
    meshes = {n:(wide.load(f),np.asarray(Image.open(f/"inpaint_support.tif"))) for n,f in folders.items()}
    for coords in holes(good):
        at = tuple(coords.T)
        if any((m[at]<0).any() for m,_ in meshes.values()):
            continue
        real = not (truth[at]>=0).any()
        base,_,inside = wide.rim(punched,good,coords)
        surfaces = {n:(m[at],s[at]) for n,(m,s) in meshes.items()}
        if not real:
            surfaces["trace"] = truth[at],np.ones(len(coords),np.uint8)
        points = []
        for nodes,_ in surfaces.values():
            grid = base.copy()
            grid[inside] = nodes
            points.append(((grid[...,None,:]+DEPTH[:,None]*guided.normals(grid)[...,None,:])[inside]+.5)/2**LEVEL-.5)
        points = np.stack(points)
        if only and not cached(volume,points):
            continue
        light = Near(volume,points,2).sample(points)
        for (name,(_,kind)),v in zip(surfaces.items(),light):
            yield "real" if real else "test",name,kind,v[:,1]-(v[:,0]+v[:,2])/2

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a!="--cached"]
    if len(args)<5:
        raise SystemExit(__doc__)
    work,cache,vc3d,other,*cases = args
    parts,count = {},{"test":0,"real":0}
    for case in cases:
        folders = {"vc3d":Path(vc3d)/case,"guided":Path(other)/case/"surface.tifxyz"}
        for gaps,name,kind,v in measure(work,cache,folders,case,"--cached" in sys.argv):
            count[gaps] += name=="guided"
            for k in (1,2,3):
                parts.setdefault((gaps,name,k),[]).append(v[kind==k])
    print(count)
    with RESULTS.open("w",encoding="utf8",newline="") as f:
        out = csv.writer(f,lineterminator="\n")
        out.writerow(("gaps","surface","class","nodes","contrast"))
        for key in sorted(parts):
            v = np.concatenate(parts[key])
            if len(v):
                out.writerow((*key,len(v),f"{v.mean():.2f}"))
                print(*key,len(v),f"{v.mean():.1f}")
