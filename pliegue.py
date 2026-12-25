"""Propose fills for the enclosed gaps of a tifxyz grid in a separate copy.

Without a scan, small gaps are interpolated from the surrounding geometry. With a surface
prediction, gaps of any size follow its layers, see guided.py.
"""
from pathlib import Path
import json
import argparse
import hashlib
import sys
from uuid import uuid4
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.signal import convolve2d

LAP = np.array([[0., -1, 0], [-1, 4, -1], [0, -1, 0]])
BI = convolve2d(LAP, LAP)
TRI = convolve2d(BI, LAP)
KERNELS = (LAP, BI, TRI)

def exclusions(folder, shape):
    """A single zero in a mask tile protects the entire corresponding vertex."""
    mask = Path(folder)/"mask.tif"
    if mask.is_symlink():
        raise ValueError("Use a regular mask.tif")
    if not mask.exists():
        return None
    rows,cols = shape
    with Image.open(mask) as image:
        h,w = image.height,image.width
        if (image.format!="TIFF" or image.mode not in ("1","L","I;16","I;16B") or
            image.n_frames!=1 or h*w>32_000_000 or h%rows or w%cols or
            image.tag_v2.get(262,1)!=1 or image.tag_v2.get(274,1)!=1):
            raise ValueError("Unsupported mask.tif format or grid dimensions")
        pixels = np.asarray(image)
        return (pixels==0).reshape(rows,h//rows,cols,w//cols).any(axis=(1,3))

def read_surface(folder):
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
    locked = exclusions(folder,good.shape)
    if locked is not None:
        good = good & ~locked
        if not good.any():
            raise ValueError("Mask excludes all observations")
        xyz[locked] = -1
    return xyz, good, meta, locked

def read_grid(folder):
    """Unmasked benchmark inputs only. Use read_surface for user meshes."""
    xyz,good,meta,locked = read_surface(folder)
    if locked is not None:
        raise ValueError("Use read_surface and pass locked to repair for masked grids")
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
    """Largest doubt or disagreement first, breaking ties in original component order."""
    return sorted((i for i,j in enumerate(jobs) if j['status']=='proposed'),
                  key=lambda i:-jobs[i].get('doubt',jobs[i].get('spread')))

def interpolate(xyz,good,coords,job):
    """Fill one small gap from its surroundings. Returns None if it is withheld."""
    result = predict(xyz,good,coords)
    if result is None:
        job["status"] = "size or support"
        return None
    est,tensor,count = result
    est = est.astype(np.float32)
    reason = veto(xyz,good,coords,est)
    job.update(status=reason or "proposed",patches=count,tensor=tensor.tolist())
    if reason:
        return None
    job["spread"] = spread(xyz,coords,est)
    return est,None

def follow_layers(xyz,good,coords,job,volume):
    """Fill one gap along the layers of a surface prediction. Returns None if it is withheld."""
    from guided import fill
    est,kind,reason,rim = fill(xyz,good,coords,volume)
    est = est.astype(np.float32)
    if not reason and not (np.isfinite(est).all() and np.all(est>=0)):
        reason = "invalid"
    job.update(status=reason or "proposed",rim_on_prediction=rim)
    if reason:
        return None
    # Nodes on a sheet and parallel to it, doubtful nodes, nodes with no sheet nearby.
    job["classes"] = np.bincount(kind,minlength=4)[1:].tolist()
    job["doubt"] = float((kind>1).mean())
    return est,kind

def repair(xyz,good,defer=0,locked=None,volume=None,support=None):
    """Generate proposals from the original observation mask only.

    With a `volume`, `support` receives the class of every proposed node.
    """
    if not isinstance(defer,int) or not 0<=defer<=100:
        raise ValueError("Use an integer percentage from 0 to 100")
    if locked is not None and (locked.shape!=good.shape or locked.dtype!=bool or np.any(locked & good)):
        raise ValueError("Conflicting exclusion mask")
    out = xyz.copy()
    if locked is not None:
        out[locked] = -1
    log = []
    accepted = {}
    for coords in holes(good):
        origin = coords.min(0)
        job = dict(gap_id=len(log),row=int(origin[0]),col=int(origin[1]),size=len(coords))
        log.append(job)
        if locked is not None and locked[tuple(coords.T)].any():
            job["status"] = "protected"
            continue
        if volume is None:
            result = interpolate(xyz,good,coords,job)
        else:
            if sys.stderr.isatty():
                print(f"Gap {len(log)-1}: {len(coords)} nodes",file=sys.stderr)
            result = follow_layers(xyz,good,coords,job,volume)
        if result is not None:
            accepted[len(log)-1] = coords,*result
    priority = rank(log)
    reserve = (defer*len(priority)+99)//100
    for n,i in enumerate(priority,1):
        log[i]["review_rank"] = n
        if n<=reserve:
            log[i]["status"] = "deferred"
        else:
            coords,est,kind = accepted[i]
            out[tuple(coords.T)] = est
            if support is not None:
                support[tuple(coords.T)] = kind
    return out,log

def fingerprint(xyz,locked,scale):
    h = hashlib.sha256()
    h.update(json.dumps([xyz.shape,scale],allow_nan=False).encode())
    h.update(xyz.astype("<f4",copy=False).tobytes())
    if locked is not None:
        h.update(locked.tobytes())
    return h.hexdigest()

def select_review(review,keep,xyz,good,meta,locked,out,log,prediction=None):
    """Replay selected geometry only if it matches the previously exported copy."""
    if not keep or any(type(i)!=int for i in keep) or len(set(keep))!=len(keep):
        raise ValueError("Supply distinct integer gap IDs")
    folder = Path(review)
    report = json.loads((folder/"review.json").read_text(encoding="utf8"))
    previous = json.loads((folder/"proposals.json").read_text(encoding="utf8"))
    expected = fingerprint(xyz,locked,meta.get("scale"))
    if (report.get("source")!=expected or report.get("mode")!="preview" or
        report.get("prediction")!=prediction or len(previous)!=len(log)):
        raise ValueError("Review and source do not match")
    seen,valid,info,prior = read_surface(folder/"surface.tifxyz")
    if (fingerprint(seen,prior,info.get("scale"))!=report.get("candidate") or
        seen.shape!=xyz.shape or not np.array_equal(seen[good],xyz[good])):
        raise ValueError("Preview geometry changed")
    selected = set(keep)
    if not selected.issubset(range(len(log))):
        raise ValueError("Unknown gap ID")
    for i,coords in enumerate(holes(good)):
        target = tuple(coords.T)
        if i in selected:
            if (previous[i]!=log[i] or log[i]["status"]!="proposed" or
                not valid[target].all() or not np.array_equal(seen[target],out[target])):
                raise ValueError("Selected gap was withheld or changed")
        elif log[i]["status"]=="proposed":
            out[target] = -1
            log[i]["status"] = "unselected"

def export(source,dest,defer=0,*,review=None,keep=None,volume=None):
    source,dest = Path(source).resolve(),Path(dest).resolve()
    if dest.is_relative_to(source) or dest.exists():
        raise ValueError("Use a new directory outside the source")
    if (review is None)!=(keep is None) or (review is not None and defer!=0):
        raise ValueError("Use --review and --keep together, separately from --defer")
    xyz,good,meta,locked = read_surface(source)
    prediction = volume and volume.name
    support = None if volume is None else np.zeros(good.shape,np.uint8)
    out,log = repair(xyz,good,defer,locked,volume,support)
    if review is not None:
        select_review(review,keep,xyz,good,meta,locked,out,log,prediction)
    valid = out[...,0] >= 0
    meta.pop("area",None)
    meta = dict(meta,uuid="proposal-"+uuid4().hex,
                bbox=[out[valid].min(0).tolist(),out[valid].max(0).tolist()])
    dest.mkdir()
    mesh = dest / "surface.tifxyz"
    mesh.mkdir()
    for i,axis in enumerate("xyz"):
        Image.fromarray(out[...,i]).save(mesh/(axis+".tif"),compression="raw")
    if locked is not None:
        Image.fromarray((~locked).astype(np.uint8)*255).save(mesh/"mask.tif",compression="raw")
    if support is not None:
        # Same name and codes as the channel written by VC3D: 0 is an original or empty node.
        support[~valid] = 0
        Image.fromarray(support).save(mesh/"inpaint_support.tif",compression="raw")
    (mesh/"meta.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf8")
    restored,observed,_,check = read_surface(mesh)
    if (not np.array_equal(restored,out) or not np.array_equal(restored[good],xyz[good]) or
        not np.array_equal(observed,valid) or not np.array_equal(check,locked)):
        raise RuntimeError("Round-trip verification failed")
    Image.fromarray((valid & ~good).astype(np.uint8)*255).save(dest/"proposed.tif")
    (dest/"proposals.json").write_text(json.dumps(log,indent=2)+"\n",encoding="utf8")
    record = dict(mode="preview" if review is None else "selection",keep=keep,
                  source=fingerprint(xyz,locked,meta.get("scale")),
                  candidate=fingerprint(out,locked,meta.get("scale")),prediction=prediction)
    (dest/"review.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf8")
    return len(log),sum(r["status"]=="proposed" for r in log),int((valid & ~good).sum())

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Propose gap fills in a new tifxyz copy.")
    parser.add_argument("source",type=Path)
    parser.add_argument("destination",type=Path)
    parser.add_argument("--prediction",help="Surface prediction in the frame of the mesh, an OME-Zarr folder "
                        "or https address. Its layers guide the fill of every gap")
    parser.add_argument("--cache",type=Path,help="Where to keep the downloaded parts of the prediction")
    parser.add_argument("--defer",type=int,default=0,
                        help="Leave this percentage of proposals blank for review, most doubtful first")
    parser.add_argument("--review",type=Path,help="Previously exported preview folder")
    parser.add_argument("--keep",type=int,nargs="+",help="Only retain these reviewed gap_id values")
    args = parser.parse_args()
    volume = None
    if args.prediction:
        from volume import Volume
        volume = Volume(args.prediction,args.cache)
    print("Gaps, proposals, proposed coordinates:",export(args.source,args.destination,args.defer,
          review=args.review,keep=args.keep,volume=volume))
