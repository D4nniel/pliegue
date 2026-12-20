"""Local, geometry-only interpolator for small enclosed gaps in a tifxyz grid."""
from pathlib import Path
import json
import argparse
from uuid import uuid4
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.signal import convolve2d

LAP = np.array([[0., -1, 0], [-1, 4, -1], [0, -1, 0]])
BI = convolve2d(LAP, LAP)
TRI = convolve2d(BI, LAP)
KERNELS = (LAP, BI, TRI)

def read_grid(folder):
    planes = []
    for axis in "xyz":
        with Image.open(Path(folder) / (axis + ".tif")) as f:
            if f.mode != "F" or f.n_frames != 1 or f.width * f.height > 4_000_000:
                raise ValueError("Expected single-plane Float32 coordinates, at most 4M nodes")
            planes.append(np.asarray(f, dtype=np.float32))
    xyz = np.stack(planes, -1)
    good = np.isfinite(xyz).all(-1) & (xyz >= 0).all(-1)
    if not np.all(xyz[~good] == -1) or not good.any():
        raise ValueError("Expected valid coordinates or (-1,-1,-1)")
    meta = json.loads((Path(folder) / "meta.json").read_text(encoding="utf8"))
    if meta.get("format") != "tifxyz" or meta.get("type") != "seg":
        raise ValueError("Expected tifxyz surface metadata")
    return xyz, good, meta

def holes(good):
    # Use 8-connectivity even on the exterior so diagonal slits stay open.
    structure = np.ones((3,3), bool)
    enclosed = ndi.binary_fill_holes(good, structure=structure) & ~good
    labels, _ = ndi.label(enclosed, structure=structure)
    for i, box in enumerate(ndi.find_objects(labels), start=1):
        yield np.argwhere(labels[box] == i) + [s.start for s in box]

def operator(shape, kernel):
    """Return interpolation weights from boundary sites. No hidden coordinates."""
    k = len(kernel)//2
    dy,dx = np.nonzero(kernel)
    offsets = np.stack([dy-k,dx-k],1)
    sites = shape[:,None,:] + offsets
    points, idx = np.unique(sites.reshape(-1,2), axis=0, return_inverse=True)
    matrix = np.zeros((len(shape),len(points)))
    matrix[np.arange(len(shape))[:,None],idx.reshape(len(shape),-1)] = kernel[dy,dx]
    unknown = idx.reshape(len(shape),-1)[:,(dy==k)&(dx==k)].ravel()
    known = np.ones(len(points),bool)
    known[unknown] = False
    weights = np.linalg.solve(matrix[:,unknown],-matrix[:,known])
    return points[known], weights

def supported(good, sites):
    ok = ((sites >= 0) & (sites < good.shape)).all(axis=(-1,-2))
    if not ok.any():
        return ok
    p = sites[ok]
    ok[ok] = good[p[...,0],p[...,1]].all(-1)
    return ok

def evaluate(xyz, op, origins):
    sites, weights = op
    pos = origins[:,None,:] + sites
    return weights @ xyz[pos[...,0],pos[...,1]]

def direction(xyz, good, coords):
    """Estimate the smooth direction from *complete* 3x3 patches around a gap."""
    lo = np.maximum(coords.min(0) - 7, 0)
    hi = np.minimum(coords.max(0) + 8, good.shape)
    region = np.s_[lo[0]:hi[0],lo[1]:hi[1]]
    y,x = np.nonzero(ndi.binary_erosion(good[region],structure=np.ones((3,3))))
    if len(y) < 12:
        return np.eye(2),len(y)
    g = xyz[region].astype(float)
    yy = g[y+1,x] + g[y-1,x] - 2*g[y,x]
    xx = g[y,x+1] + g[y,x-1] - 2*g[y,x]
    xy = (g[y+1,x+1] + g[y-1,x-1] - g[y+1,x-1] - g[y-1,x+1])/4
    hess = np.array([[yy,xy],[xy,xx]])
    # Sum H H^T for all three coordinates. Along a fold the curvature is
    # small, so smoothing should be stronger along it than across it.
    energy = np.einsum("ijkl,ajkl->ia",hess,hess)
    e, basis = np.linalg.eigh(energy)
    ratio = min(6.,np.sqrt((e[1]+1e-8)/(max(e[0],0.)+1e-8)))
    return (basis * [ratio,1.]) @ basis.T, len(y)

def predict(xyz, good, coords):
    if not 0 < len(coords) <= 64 or np.ptp(coords,axis=0).max() >= 16:
        return None
    origin = coords.min(0)
    d,count = direction(xyz,good,coords)
    a,b,c = d[0,0],d[0,1]/2,d[1,1]
    stencil = np.array([[-b,-a,b],[-c,2*(a+c),-c],[b,-a,-b]])
    kernel = convolve2d(convolve2d(stencil,stencil),stencil)
    op = operator(coords-origin,kernel)
    if not supported(good, (op[0]+origin)[None])[0]:
        return None
    return evaluate(xyz,op,origin[None])[0], np.array([a,2*b,c]), count

def veto(xyz,good,coords,estimate):
    """Veto gross jumps or flips compared with the immediately adjacent quads."""
    if (not np.isfinite(estimate).all()) or np.any(estimate < 0):
        return "invalid"
    lo = coords.min(0)-3
    hi = coords.max(0)+4
    if np.any(lo < 0) or np.any(hi > good.shape):
        return "border"
    crop = np.s_[lo[0]:hi[0],lo[1]:hi[1]]
    patch = xyz[crop].astype(float)
    missing = ~good[crop]
    target = np.zeros_like(missing)
    u,v = (coords-lo).T
    target[u,v] = True
    if np.any(missing & ~target):
        return "nearby gap"
    patch[u,v] = estimate
    # Both triangles on each cell diagonal. The winding of each triangle
    # is consistent, so the sign of a dot product catches orientation flips.
    p,q,r,s = patch[:-1,:-1],patch[1:,:-1],patch[:-1,1:],patch[1:,1:]
    touched = target[:-1,:-1] | target[1:,:-1] | target[:-1,1:] | target[1:,1:]
    for e,f in [(q-p,r-p),(r-s,q-s),(p-r,s-r),(s-q,p-q)]:
        for edge in (e,f):
            norm = np.linalg.norm(edge,axis=-1)
            scale = np.median(norm[~touched])
            if scale <= 0 or np.any(norm[touched] < .5*scale) or np.any(norm[touched] > 2*scale):
                return "edge"
        normal = np.cross(e,f)
        ref = np.median(normal[~touched],axis=0)
        if np.any(normal[touched] @ ref <= 0):
            return "orientation"
    return ""

def spread(xyz,coords,proposal):
    """RMS displacement from a harmonic extension of the same rim, in voxels."""
    origin = coords.min(0)
    linear = evaluate(xyz,operator(coords-origin,LAP),origin[None])[0]
    return float(np.sqrt(np.mean(np.sum((proposal-linear)**2,axis=1))))

def rank(jobs):
    """Largest disagreement first, breaking ties in original component order."""
    return sorted((i for i,j in enumerate(jobs) if j['status']=='proposed'),
                  key=lambda i:-jobs[i]['spread'])

def repair(xyz,good,defer=0):
    """Generate proposals from the original observation mask only."""
    if not isinstance(defer,int) or not 0<=defer<=100:
        raise ValueError("Use an integer percentage from 0 to 100")
    out = xyz.copy()
    log = []
    accepted = {}
    for coords in holes(good):
        origin = coords.min(0)
        job = dict(row=int(origin[0]),col=int(origin[1]),size=len(coords))
        log.append(job)
        result = predict(xyz,good,coords)
        if result is None:
            job["status"] = "size or support"
            continue
        est,tensor,count = result
        est = est.astype(np.float32)
        reason = veto(xyz,good,coords,est)
        job.update(status=reason or "proposed",patches=count,tensor=tensor.tolist())
        if not reason:
            job["spread"] = spread(xyz,coords,est)
            accepted[len(log)-1] = coords,est
    priority = rank(log)
    reserve = (defer*len(priority)+99)//100
    for n,i in enumerate(priority,1):
        log[i]["review_rank"] = n
        if n<=reserve:
            log[i]["status"] = "deferred"
        else:
            coords,est = accepted[i]
            out[tuple(coords.T)] = est
    return out,log

def export(source,dest,defer=0):
    source,dest = Path(source).resolve(),Path(dest).resolve()
    if dest.is_relative_to(source) or dest.exists():
        raise ValueError("Use a new directory outside the source")
    xyz,good,meta = read_grid(source)
    out,log = repair(xyz,good,defer)
    valid = out[...,0] >= 0
    meta = dict(meta,uuid="proposal-"+uuid4().hex,
                bbox=[out[valid].min(0).tolist(),out[valid].max(0).tolist()])
    dest.mkdir()
    mesh = dest / "surface.tifxyz"
    mesh.mkdir()
    for i,axis in enumerate("xyz"):
        Image.fromarray(out[...,i]).save(mesh/(axis+".tif"),compression="raw")
    (mesh/"meta.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf8")
    restored,_,_ = read_grid(mesh)
    if not np.array_equal(restored,out) or not np.array_equal(restored[good],xyz[good]):
        raise RuntimeError("Round-trip verification failed")
    Image.fromarray((valid & ~good).astype(np.uint8)*255).save(dest/"proposed.tif")
    (dest/"proposals.json").write_text(json.dumps(log,indent=2)+"\n",encoding="utf8")
    return len(log),sum(r["status"]=="proposed" for r in log),int((valid & ~good).sum())

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Propose small gap fills in a new tifxyz copy.")
    parser.add_argument("source",type=Path)
    parser.add_argument("destination",type=Path)
    parser.add_argument("--defer",type=int,default=0,
                        help="Leave this percentage of proposals blank for review, largest spread first")
    args = parser.parse_args()
    print("Gaps, proposals, proposed coordinates:",export(args.source,args.destination,args.defer))
