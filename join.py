"""Join versions of one winding that neighbours.py found from different traces.

  python join.py OUT VERSION VERSION [VERSION ...] [--least 2]

A winding between two traces is found twice, once from each side, and the two rarely make the
same mistake. VERSION is a tifxyz folder written with --all, such as w026/out1.tifxyz and
w029/in2.tifxyz. OUT has the grid of the first one, and votes.tif tells how many versions
agree at each node. Where they contradict each other the majority wins, and a tie is left out.
A node that only one version is sure of needs a higher margin.
"""
from pathlib import Path
import argparse
import json
from uuid import uuid4
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from neighbours import normals, whole
from pliegue import read_surface

NEAR = 3.               # Versions this close to each other agree, in voxels.
FAR = 40.               # A node is moved at most this far onto another version, in voxels.
SIDEWAYS = 10.          # A surface covers a point if one of its nodes is this close along the sheet, in voxels.
ALONE = 4.              # Least margin of a node without a second vote.

class Sheet:
    """A surface as a cloud of points with normals, at half the spacing of its grid."""
    def __init__(self,xyz,good,value=None,side=1):
        n = normals(xyz,good)*side
        value = np.zeros(good.shape) if value is None else value
        points,directions,values = [xyz[good]],[n[good]],[value[good]]
        for a,b in ((np.s_[1:],np.s_[:-1]),(np.s_[:,1:],np.s_[:,:-1]),(np.s_[1:,1:],np.s_[:-1,:-1])):
            both = good[a]&good[b]
            points.append((xyz[a][both]+xyz[b][both])/2)
            directions.append(n[a][both]+n[b][both])
            values.append(np.minimum(value[a][both],value[b][both]))
        self.points,directions,self.values = map(np.concatenate,(points,directions,values))
        self.normals = directions/np.maximum(np.linalg.norm(directions,axis=1,keepdims=True),1e-9)
        self.tree = cKDTree(self.points)

    def project(self,at):
        """Foot of each point on the sheet, its distance along the normal, and the value there.

        The distance is positive on the side of the normals and NaN where the sheet has a hole or ends.
        """
        _,i = self.tree.query(at)
        d = at-self.points[i]
        along = (d*self.normals[i]).sum(1)
        sideways = np.linalg.norm(d-along[:,None]*self.normals[i],axis=1)
        return at-along[:,None]*self.normals[i],np.where(sideways<=SIDEWAYS,along,np.nan),self.values[i]

def join(versions):
    """Positions on the grid of the first version and the votes for each. Versions are (xyz, good, margin)."""
    xyz,good,margin = versions[0]
    at,normal = xyz[good].astype(float),normals(xyz,good)[good]
    place,offset,sure = [at],[np.zeros(len(at))],[margin[good]]
    for points,valid,m in versions[1:]:
        q,d,m = Sheet(points,valid&(m>0),m).project(at)
        place.append(q)
        offset.append(((q-at)*normal).sum(1))
        sure.append(np.where(np.abs(d)<=FAR,m,0))       # Not where d is NaN.
    place,offset,sure = map(np.stack,(place,offset,sure))
    offset = np.where(sure>0,offset,np.nan)
    agree = np.abs(offset[:,None]-offset[None])<=NEAR
    votes = agree.sum(1)
    best = votes.argmax(0)                  # The first version wins among equals.
    each = np.arange(len(at))
    most = votes[best,each]
    keep = 2*most>(sure>0).sum(0)
    keep &= (most>1)|(sure[best,each]>=ALONE)
    grid,count = xyz.copy(),np.zeros(good.shape,np.uint8)
    grid[good] = place[best,each]
    count[good] = np.where(keep,most,0)
    return grid,np.where(whole(grid,count>0),count,0).astype(np.uint8)

def read(folder):
    xyz,good,meta,_ = read_surface(folder)
    return (xyz,good,np.asarray(Image.open(Path(folder)/"margin.tif"))),meta

def export(dest,folders,least=1):
    dest = Path(dest)
    if dest.exists():
        raise ValueError("Use a new directory")
    versions,metas = zip(*map(read,folders))
    grid,votes = join(versions)
    keep = votes>=least
    grid = np.where(keep[...,None],grid,-1).astype(np.float32)
    dest.mkdir(parents=True)
    for i,axis in enumerate("xyz"):
        Image.fromarray(grid[...,i]).save(dest/(axis+".tif"),compression="raw")
    Image.fromarray(np.where(keep,votes,0).astype(np.uint8)).save(dest/"votes.tif",compression="raw")
    box = [grid[keep].min(0).tolist(),grid[keep].max(0).tolist()] if keep.any() else None
    info = {k:v for k,v in metas[0].items() if k not in ("area","winding_offset")}
    (dest/"meta.json").write_text(json.dumps(dict(info,uuid=uuid4().hex,bbox=box),indent=2)+"\n",encoding="utf8")
    return versions[0][1].sum(),np.bincount(votes[keep],minlength=len(folders)+1)[1:]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Join versions of one winding found from different traces.")
    parser.add_argument("out",type=Path)
    parser.add_argument("versions",type=Path,nargs="+")
    parser.add_argument("--least",type=int,default=1,help="Keep only nodes on which so many versions agree")
    args = parser.parse_args()
    nodes,votes = export(args.out,args.versions,args.least)
    print(f"{votes.sum()/nodes:.0%} of the grid:",", ".join(f"{v/nodes:.0%} with {k} vote{'s'*(k>1)}" for k,v in enumerate(votes,1)))
