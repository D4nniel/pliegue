"""Fill enclosed gaps by following the papyrus layers in a surface prediction.

pliegue.py interpolates from the rim alone, which cannot show how the sheet bends
inside a wide gap. Here that kind of interpolation is only the starting guess.

1. Sample the prediction along the normals of the guess, one column per grid node.
2. Measure how far the whole stack of layers shifts between neighbouring columns.
   Every visible layer votes, so a break in one sheet is bridged by the sheets around it.
3. Integrate those slopes over the gap with the rim fixed and move the surface.
   Repeat with narrower windows, then on a finer grid.
4. Attach the surface to the predicted sheet it now runs along.
5. Slide the nodes within the surface until grid spacing and angles continue
   the ones measured around the rim.

Known nodes are never moved. All lengths are in voxels of the mesh coordinates.
"""
import numpy as np
from scipy import ndimage as ndi, sparse as sp
from scipy.interpolate import RectBivariateSpline
from scipy.sparse.linalg import splu
from pliegue import direction
from volume import Near, Unusable

MARGIN = 4
BLUR = 1.5              # Gaussian along each column, so binary sheets have usable gradients.
# Passes that follow the layers: grid refinement, half length and step of the columns, and
# the Gaussian weight around the surface. It spans a few windings on purpose: one layer
# can break or touch its neighbour, the stack as a whole seldom does.
FOLLOW = ((2,40,2,24),(2,40,2,24),(2,40,2,24),(4,32,2,24))
# Passes that also attach the surface to the predicted sheet within SNAP_REACH.
SNAP = ((4,16,1,7),)*4
SNAP_REACH = 4
PULL = .02
BEND = (2.,20.)         # Resistance to bending while following and while attaching.
REACH = 48
SLOPE = .4              # Steeper than this against the nearest layers counts as doubtful.
RIM = .5                # Share of the rim that must lie on the prediction.

def refine(grid,k):
    """Bicubic grid with k intervals per original interval. Original nodes are kept."""
    h,w = grid.shape[:2]
    u = np.linspace(0,h-1,(h-1)*k+1)
    v = np.linspace(0,w-1,(w-1)*k+1)
    return np.stack([RectBivariateSpline(range(h),range(w),grid[...,i],s=0)(u,v) for i in range(3)],-1)

def normals(grid):
    n = np.cross(np.gradient(grid,axis=0),np.gradient(grid,axis=1))
    return n/np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-9)

def seed(patch,free,tensor):
    """Minimise the squared directional Laplacian of XYZ with every known node fixed."""
    h,w = free.shape
    a,b,c = tensor[0,0],tensor[0,1]/2,tensor[1,1]
    index = np.arange(h*w).reshape(h,w)
    centre = index[1:-1,1:-1].ravel()
    offsets = np.array([-w-1,-w,-w+1,-1,0,1,w-1,w,w+1])
    # The second set of rows only matters where missing nodes reach the edge of the patch.
    rules = [(1.,(-b,-a,b,-c,2*(a+c),-c,b,-a,-b)),(.03,(0,1,0,0,-2,0,0,1,0)),
             (.03,(0,0,0,1,-2,1,0,0,0)),(.03,(.5,0,-.5,0,0,0,-.5,0,.5))]
    m = len(centre)
    rows = [sp.csr_matrix((np.repeat(np.array(r,float)*s,m),
            (np.tile(np.arange(m),9),(centre+offsets[:,None]).ravel())),(m,h*w)) for s,r in rules]
    edge = _differences(np.ones_like(free))
    rows = sp.vstack([*rows,edge*1e-3]).tocsr()
    unknown = free.ravel()
    A,known = rows[:,unknown],rows[:,~unknown]
    flat = patch.reshape(-1,3).copy()
    flat[unknown] = splu((A.T@A).tocsc()).solve(-(A.T@(known@flat[~unknown])))
    return flat.reshape(h,w,3)

def _edges(shape):
    index = np.arange(shape[0]*shape[1]).reshape(shape)
    return ((index[:-1],index[1:]),(index[:,:-1],index[:,1:]))

def _differences(free):
    """Forward differences along rows, then columns, for edges with a free end."""
    out = []
    size = free.size
    f = free.ravel()
    for p,q in _edges(free.shape):
        keep = f[p]|f[q]
        p,q = p[keep],q[keep]
        m = len(p)
        out.append(sp.csr_matrix((np.r_[-np.ones(m),np.ones(m)],(np.tile(np.arange(m),2),np.r_[p,q])),(m,size)))
    return sp.vstack(out).tocsr()

class Grid:
    """Least-squares integration of edge slopes over the free nodes of a grid."""
    def __init__(self,free):
        self.free = free
        self.diff = _differences(free)[:,free.ravel()]
        self.bend = None
        f = free.ravel()
        self.keep = [f[p]|f[q] for p,q in _edges(free.shape)]

    def gather(self,rows,cols):
        return np.concatenate([rows[self.keep[0]],cols[self.keep[1]]])

    def integrate(self,slope,weight,bending,target=None,pull=None):
        if self.bend is None:
            lap = self.diff.T@self.diff
            self.bend = (lap@lap).tocsc()
        w = weight+.05
        A = self.diff.T@sp.diags(w)@self.diff+bending*self.bend
        rhs = self.diff.T@(slope*weight)
        if target is not None:
            A = A+sp.diags(pull)
            rhs = rhs+pull*target
        out = np.zeros(self.free.shape)
        out[self.free] = splu(A.tocsc(),permc_spec="MMD_AT_PLUS_A",options=dict(SymmetricMode=True)).solve(rhs)
        return out

def free_nodes(missing,k):
    """Nodes of the refined grid that lie strictly inside the missing region."""
    out = np.zeros(((missing.shape[0]-1)*k+1,(missing.shape[1]-1)*k+1),bool)
    for y,x in np.argwhere(missing):
        out[max(y*k-k+1,0):y*k+k,max(x*k-k+1,0):x*k+k] = True
    return out

def columns(scan,surface,depth,step):
    """Prediction (0 to 1) along the normals of the surface."""
    n = normals(surface)
    values = scan.sample(surface[...,None,:]+depth[:,None]*n[...,None,:])/255
    return n,ndi.gaussian_filter1d(values,BLUR/step,axis=-1)

def slopes(values,depth,width):
    """Shift of the layer stack along each grid edge, with the evidence behind it."""
    window = np.exp(-.5*(depth/width)**2).astype(np.float32)
    step = depth[1]-depth[0]
    shift,evidence = [],[]
    for a,b in ((values[:-1],values[1:]),(values[:,:-1],values[:,1:])):
        g = np.gradient((a+b)/2,step,axis=-1)
        num = ndi.gaussian_filter(-((b-a)*g)@window,.8,mode="nearest")
        den = ndi.gaussian_filter((g*g)@window,.8,mode="nearest")
        shift.append(num/(den+2e-4*window.sum()))
        evidence.append(den)
    return shift,evidence

def nearest_sheet(values,depth,k):
    """Subvoxel depth of the predicted sheet in reach and how much to trust it."""
    p = np.where(np.abs(depth)<=SNAP_REACH,values,0)
    i = np.argmax(p*np.exp(-.5*(depth/SNAP_REACH)**2),-1)
    at = lambda j: np.take_along_axis(p,np.clip(j,0,len(depth)-1)[...,None],-1)[...,0]
    lo,mid,hi = at(i-1),at(i),at(i+1)
    curve = lo-2*mid+hi
    sub = np.where(np.abs(curve)>1e-6,.5*(lo-hi)/np.where(np.abs(curve)>1e-6,curve,1),0)
    found = depth[i]+np.clip(sub,-.5,.5)
    mean = ndi.gaussian_filter(found*mid,k)/(ndi.gaussian_filter(mid,k)+1e-3)
    # A stretch that disagrees with its surroundings is more likely to be another sheet.
    return found,np.minimum(mid/.6,1)*np.exp(-.5*((found-mean)/1.2)**2)

def follow(start,missing,scan):
    """Return the refined surface and its refinement factor."""
    surface,k,grids = start,1,{}
    for i,(factor,half,step,width) in enumerate(FOLLOW+SNAP):
        if factor!=k:
            surface,k = refine(surface,factor//k),factor
        if k not in grids:
            grids[k] = Grid(free_nodes(missing,k))
        grid = grids[k]
        depth = np.arange(-half,half+1,step,dtype=np.float32)
        n,values = columns(scan,surface,depth,step)
        shift,evidence = slopes(values,depth,width)
        slope = np.clip(grid.gather(*shift),-10/k,10/k)
        weight = grid.gather(*evidence)
        weight = np.minimum(weight/(np.median(weight)+1e-9),3)
        target = pull = None
        attach = i>=len(FOLLOW)
        if attach:
            target,trust = nearest_sheet(values,depth,k)
            target,pull = target[grid.free],PULL*trust[grid.free]
        move = grid.integrate(slope,weight,BEND[attach]*(k/2)**2,target,pull)
        surface = surface+np.clip(move,-14,14)[...,None]*n
    return surface,k

def _extend(field,bending=5.):
    """Continue a field with NaNs smoothly from its known values."""
    free = ~np.isfinite(field)
    if not free.any():
        return field
    D = _differences(np.ones_like(free))
    K = D.T@D
    K = (K+bending*(K@K)).tocsr()
    f = free.ravel()
    out = field.ravel().copy()
    out[f] = splu(K[f][:,f].tocsc()).solve(-(K[f][:,~f]@out[~f]))
    return out.reshape(field.shape)

def spacing(patch,missing):
    """Edge lengths and cell angles of the grid, continued into the missing region."""
    grid = np.where(missing[...,None],np.nan,patch)
    r,c = np.diff(grid,axis=0),np.diff(grid,axis=1)
    p,q = (r[:,1:]+r[:,:-1])/2,(c[1:]+c[:-1])/2
    norm = lambda v: np.linalg.norm(v,axis=-1)
    rows,cols,cosine = norm(r),norm(c),(p*q).sum(-1)/(norm(p)*norm(q))
    # A trace can be torn next to a gap. Those jumps say nothing about its spacing.
    for a,b,length in ((np.s_[:,:-1],np.s_[:,1:],rows),(np.s_[:-1],np.s_[1:],cols)):
        usual = np.nanmedian(length)
        torn = (length>2*usual)|(length<usual/2)
        cosine[torn[a]|torn[b]] = np.nan
        length[torn] = np.nan
    return _extend(rows),_extend(cols),np.clip(_extend(cosine),-.6,.6)

def place(surface,k,patch,missing,passes=6):
    """Slide the missing nodes within the surface to match the spacing around the gap."""
    h,w = missing.shape
    u,v = np.arange(surface.shape[0])/k,np.arange(surface.shape[1])/k
    splines = [RectBivariateSpline(u,v,surface[...,i],s=0) for i in range(3)]
    at = lambda y,x,dy=0,dx=0: np.stack([s.ev(y,x,dx=dy,dy=dx) for s in splines],-1)
    y,x = np.meshgrid(np.arange(h,dtype=float),np.arange(w,dtype=float),indexing="ij")
    grid = Grid(missing)
    count = int(missing.sum())
    lr,lc,cosine = spacing(patch,missing)
    sine = np.sqrt(1-cosine**2)
    a,b = (lr[:,1:]+lr[:,:-1])/2,(lc[1:]+lc[:-1])/2
    norm = lambda t: np.linalg.norm(t,axis=-1,keepdims=True)+1e-9
    D = sp.block_diag([grid.diff]*3).tocsr()
    for _ in range(passes):
        X = at(y,x)
        r,c = np.diff(X,axis=0),np.diff(X,axis=1)
        p,q = (r[:,1:]+r[:,:-1])/2,(c[1:]+c[:-1])/2
        e = np.cross(p,q)
        e /= norm(e)
        s = p/norm(p)
        t = np.cross(e,s)
        # Best in-plane rotation of the wanted cell onto the current one.
        qs,qt = (q*s).sum(-1),(q*t).sum(-1)
        turn = np.arctan2(b*cosine*qt-b*sine*qs,a*norm(p)[...,0]+b*cosine*qs+b*sine*qt)
        cos,sin = np.cos(turn),np.sin(turn)
        row = cos[...,None]*s+sin[...,None]*t
        col = (cosine*cos-sine*sin)[...,None]*s+(cosine*sin+sine*cos)[...,None]*t
        want_r,want_c = np.zeros_like(r),np.zeros_like(c)
        nr,nc = np.zeros(r.shape[:2]),np.zeros(c.shape[:2])
        for cut in (np.s_[:,:-1],np.s_[:,1:]):
            want_r[cut] += row
            nr[cut] += 1
        for cut in (np.s_[:-1],np.s_[1:]):
            want_c[cut] += col
            nc[cut] += 1
        want_r *= (lr/nr)[...,None]
        want_c *= (lc/nc)[...,None]
        Xy,Xx = at(y,x,1,0)[missing],at(y,x,0,1)[missing]
        J = D@sp.vstack([sp.hstack([sp.diags(Xy[:,i]),sp.diags(Xx[:,i])]) for i in range(3)]).tocsr()
        gap = np.concatenate([grid.gather((want_r-r)[...,i],(want_c-c)[...,i]) for i in range(3)])
        d = splu((J.T@J+1e-6*sp.identity(2*count)).tocsc()).solve(J.T@gap)
        y[missing] = np.clip(y[missing]+np.clip(d[:count],-1,1),0,h-1)
        x[missing] = np.clip(x[missing]+np.clip(d[count:],-1,1),0,w-1)
    return at(y,x)

def support(scan,nodes):
    """Distance from each node to the nearest predicted sheet along the normal, up to four voxels."""
    depth = np.arange(-4,4.01,.5)
    n = normals(nodes)
    near = scan.sample(nodes[...,None,:]+depth[:,None]*n[...,None,:])>=128
    return np.where(near,np.abs(depth),np.inf).min(-1)

def misalignment(scan,surface,k):
    """Mean slope between the surface and the closest layers around each grid node."""
    depth = np.arange(-16,17,dtype=np.float32)
    (r,c),_ = slopes(columns(scan,surface,depth,1)[1],depth,7)
    worst = np.zeros(surface.shape[:2])
    for cut,s in ((np.s_[:-1],r),(np.s_[1:],r),(np.s_[:,:-1],c),(np.s_[:,1:],c)):
        worst[cut] = np.maximum(worst[cut],np.abs(s))
    return ndi.uniform_filter(worst,2*k+1)[::k,::k]

def classes(distance,slope):
    """1 on a predicted sheet and parallel to it, 2 doubtful, 3 no sheet within four voxels."""
    good = (distance<=1)&(slope<=SLOPE)
    return np.where(good,1,np.where(np.isfinite(distance),2,3)).astype(np.uint8)

def fault(nodes,gap,wanted):
    """Reason to withhold a fill that tears or folds the grid, or an empty string."""
    for edge,length,free in ((np.diff(nodes,axis=0),wanted[0],gap[1:]|gap[:-1]),
                             (np.diff(nodes,axis=1),wanted[1],gap[:,1:]|gap[:,:-1])):
        length,edge = length[free],np.linalg.norm(edge,axis=-1)[free]
        if np.any((edge<length/2)|(edge>2*length)):
            return "edge"
    touched = gap[:-1,:-1]|gap[1:,:-1]|gap[:-1,1:]|gap[1:,1:]
    p,q,r,s = nodes[:-1,:-1],nodes[1:,:-1],nodes[:-1,1:],nodes[1:,1:]
    smooth = np.cross((q+s-p-r)/2,(r+s-p-q)/2)
    smooth = np.stack([ndi.uniform_filter(smooth[...,i],3) for i in range(3)],-1)
    for e,f in ((q-p,r-p),(r-s,q-s),(p-r,s-r),(s-q,p-q)):
        if np.any(((np.cross(e,f)*smooth).sum(-1)<=0)&touched):
            return "orientation"
    return ""

def fill(xyz,good,coords,volume,reach=REACH):
    """Fill one enclosed gap.

    Returns the positions of the nodes `coords`, their class (see `classes`), the reason to
    withhold the fill, if any, and the share of the rim that lies on the prediction.
    """
    lo = np.maximum(coords.min(0)-MARGIN,0)
    hi = np.minimum(coords.max(0)+MARGIN+1,good.shape)
    crop = np.s_[lo[0]:hi[0],lo[1]:hi[1]]
    missing = ~good[crop]
    patch = xyz[crop].astype(float)
    at = tuple((coords-lo).T)
    nothing = np.full(len(coords),3,np.uint8)
    if min(missing.shape)<5:
        return patch[at],nothing,"border",None
    start = seed(patch,missing,direction(xyz,good,coords)[0])
    try:
        scan = Near(volume,refine(start,2),reach)
    except Unusable as e:
        return start[at],nothing,str(e),None
    gap = np.zeros_like(missing)
    gap[at] = True
    # The method assumes that the trace runs along this prediction in the first place.
    rim = ndi.binary_dilation(gap,np.ones((3,3)),iterations=2)&~missing
    on_sheet = float((support(scan,start)[rim]<=1).mean())
    if on_sheet<RIM:
        return start[at],nothing,"rim off prediction",on_sheet
    surface,k = follow(start,missing,scan)
    nodes = place(surface,k,patch,missing)
    kind = classes(support(scan,nodes),misalignment(scan,surface,k))[at]
    return nodes[at],kind,fault(nodes,gap,spacing(patch,missing)),on_sheet
