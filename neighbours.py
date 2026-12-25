"""Find the windings next to a traced one in a surface prediction.

VC3D's Copy Out and Copy In first walk from every node of a trace to the next sheet, each node
on its own, and then refine the new surface. Here all the sheets around the trace are followed
together from the start.

1. Sample the prediction along the normals of the trace, one column per grid node.
2. Measure how far the stack of layers shifts from each column to the next, at every depth.
3. Cut the columns into runs of predicted papyrus and join the runs into sheets. The shift
   of the stack carries a run onto its continuation. Two runs of one column always belong
   to different sheets, so a few wrong links cannot merge two windings.
4. Number the sheets outwards from the trace, by majority in every neighbourhood.
5. For each winding, find the surface of least cost that follows the runs with its number
   and moves with the stack where they are broken. How much worse the best other surface
   is at a node tells how far to trust it there.

The trace is taken as it is. Where it jumps to another sheet, its neighbours jump with it.
All lengths are in voxels of the mesh coordinates.
"""
from pathlib import Path
import argparse
import heapq
import json
from uuid import uuid4
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from pliegue import read_surface

DEPTH = 80              # Half length of the columns.
DEPTHS = np.arange(-DEPTH,DEPTH+1,dtype=np.float32)
SIZE = len(DEPTHS)
OWN = 3.5               # A run this close to the trace is the sheet of the trace.
SHIFT = 5               # Largest shift of the stack between neighbouring columns.
LINKS = (1,2,3,4,6,8,12)        # Runs are linked over these numbers of grid steps.
DIRECTIONS = ((0,1),(1,0),(1,1),(1,-1))
REPEL = 10.             # Weight of one shared column against one link.
TILE = 5                # Sheets are assembled from patches of at most TILE x TILE nodes.
VOTERS = 10             # Side of the tiles in which the runs of a sheet vote for its number.
COMMON = 30             # Runs in smaller sheets do not count as a layer.
STEP,JUMP = .6,25.      # Cost of a sheet leaving the stack by one voxel, and by any distance.
REACH = 10.             # The sheet of the trace is looked for within this distance of it.
SLIP = 4.               # A surface that leaves the stack by more than this changes sheet.
SURE = 2.               # Least margin of a reliable node.
SPECK = 15              # Doubtful spots of up to this many nodes are kept when all around is reliable.
BLOCK,PAD = 160,40      # Columns of the grid solved at a time, and their overlap.

def _blur(field,sigma):
    return ndi.gaussian_filter(field.astype(np.float32),(sigma,sigma)+(0,)*(field.ndim-2),mode="constant",truncate=3)

def normals(xyz,good,sigma=1.25):
    """Unit normals from masked and smoothed differences. They point to the side VC3D calls out."""
    tangents = []
    for axis in (1,0):
        a,b = np.moveaxis(xyz,axis,0),np.moveaxis(good,axis,0)
        both = b[1:]&b[:-1]
        d = np.where(both[...,None],a[1:]-a[:-1],0)
        total,count = np.zeros_like(a),np.zeros(b.shape)
        for cut in (np.s_[1:],np.s_[:-1]):
            total[cut] += d
            count[cut] += both
        t = _blur(np.moveaxis(total,0,axis),sigma)
        tangents.append(t/np.maximum(_blur(np.moveaxis(count,0,axis),sigma),1e-4)[...,None])
    n = np.cross(*tangents)
    return n/np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-9)

def smooth(field,good,sigma=1.):
    """Gaussian local fit of a plane in grid coordinates. It uses the good nodes only and keeps slopes."""
    y,x = np.mgrid[:good.shape[0],:good.shape[1]].astype(np.float32)
    weight = np.maximum(_blur(good,sigma),1e-6)
    mean = lambda f: _blur(np.where(good,f,0),sigma)/weight
    my,mx = mean(y),mean(x)
    yy,xx,yx = mean(y*y)-my*my+.1,mean(x*x)-mx*mx+.1,mean(y*x)-my*mx
    out = np.empty_like(field)
    for i in range(field.shape[-1]):
        f = field[...,i]
        m = mean(f)
        cy,cx = mean(f*y)-my*m,mean(f*x)-mx*m
        out[...,i] = m+((xx*cy-yx*cx)*(y-my)+(yy*cx-yx*cy)*(x-mx))/(yy*xx-yx*yx)
    return out

def frame(xyz,good):
    """A slightly smoothed copy of the trace, its normals and the height of the trace over it."""
    base = xyz.astype(np.float32)
    for _ in range(2):
        n = normals(base,good)
        base = base+((smooth(base,good)-base)*n).sum(-1,keepdims=True)*n
    n = normals(base,good)
    return base,n,((xyz-base)*n).sum(-1)

class Nodes:
    """The valid nodes of a grid as a list, with their neighbours."""
    def __init__(self,good):
        self.good = good
        self.y,self.x = np.nonzero(good)
        self.count = len(self.y)
        self.index = np.pad(np.full(good.shape,-1),1,constant_values=-1)
        self.index[1:-1,1:-1][good] = np.arange(self.count)

    def next(self,i,dy,dx):
        return self.index[self.y[i]+1+dy,self.x[i]+1+dx]

def _average(a,r):
    """Moving average along the columns with repeated ends."""
    c = np.cumsum(np.concatenate([np.repeat(a[:,:1],r+1,1),a,np.repeat(a[:,-1:],r,1)],1),1,dtype=np.float32)
    return (c[:,2*r+1:]-c[:,:-2*r-1])/(2*r+1)

def shifts(p,nodes):
    """Shift of the stack towards each neighbour at every depth, and its quality from 0 to 1."""
    shift,quality = {},{}
    for dy,dx in ((0,1),(1,0)):
        b = nodes.next(np.arange(nodes.count),dy,dx)
        a = np.flatnonzero(b>=0)
        b = b[a]
        edge = np.full(nodes.count+1,-1)
        edge[a] = np.arange(len(a))
        around = [edge[nodes.next(a,*s)] for s in ((0,0),(1,0),(-1,0),(0,1),(0,-1))]
        window = lambda v: _average(_average(v,5),2)
        q = np.pad(p[b],((0,0),(SHIFT,SHIFT)),mode="edge")
        best = np.full((len(a),SIZE),np.inf,np.float32)
        found = np.zeros((len(a),SIZE),np.int8)
        for j in sorted(range(-SHIFT,SHIFT+1),key=abs):
            cost = window((p[a]-q[:,SHIFT+j:SHIFT+j+SIZE])**2)
            total,votes = np.zeros_like(cost),np.zeros((len(a),1),np.float32)
            for e in around:                # The edge and the parallel ones next to it.
                has = e>=0
                total[has] += cost[e[has]]
                votes[has] += 1
            total = total/votes+.002*j*j
            better = total<best
            best[better],found[better] = total[better],j
        fit = np.clip(1.15-1.6*best/(window(p[a]**2+p[b]**2)+.02),0,1)
        for s,i,sign in (((dy,dx),a,1),((-dy,-dx),b,-1)):
            shift[s] = np.zeros(p.shape,np.int8)
            quality[s] = np.zeros(p.shape,np.float32)
            shift[s][i],quality[s][i] = sign*found,fit
    return shift,quality

def runs(sheet):
    """Node and centre of every run of predicted papyrus, and the run at each sample of each column."""
    edges = np.diff(np.pad(sheet,((0,0),(1,1))).astype(np.int8),axis=1)
    node,start = np.nonzero(edges==1)
    end = np.nonzero(edges==-1)[1]
    keep = end-start>=2
    node,start,end = node[keep],start[keep],end[keep]
    centre = (start+end-1)/2
    half = np.maximum((end-start)/2-2,0)
    table = np.full(sheet.shape,-1)
    away = np.full(sheet.shape,9.)
    for e in range(-7,8):                   # Up to three samples from the run belong to it.
        i = np.rint(centre+e).astype(int)
        d = np.maximum(np.abs(i-centre)-half,0)
        k = np.flatnonzero((i>=0)&(i<SIZE)&(d<=3))
        k = k[d[k]<away[node[k],i[k]]]
        away[node[k],i[k]] = d[k]
        table[node[k],i[k]] = k
    return node,centre.astype(np.float32),table

def _carry(at,i,step,nodes,shift,quality):
    """Depth and quality after following the stack from nodes i over one grid step."""
    look = lambda f,n,z: f[n,np.clip(np.rint(z).astype(np.int64),0,SIZE-1)]
    dy,dx = step
    if not dy or not dx:
        return at+look(shift[step],i,at),look(quality[step],i,at)
    # Diagonal: over the row first, or over the column where that node is missing.
    down,side = nodes.next(i,dy,0),nodes.next(i,0,dx)
    out,fit = at.copy(),np.zeros(len(i),np.float32)
    for first,second,middle,use in (((dy,0),(0,dx),down,down>=0),((0,dx),(dy,0),side,(down<0)&(side>=0))):
        z = at[use]+look(shift[first],i[use],at[use])
        out[use] = z+look(shift[second],middle[use],z)
        fit[use] = look(quality[first],i[use],at[use])*look(quality[second],middle[use],z)
    return out,fit

def _components(size,i,j):
    return connected_components(coo_matrix((np.ones(len(i),bool),(i,j)),shape=(size,size)),directed=False)[1]

def contract(size,i,j,weight,least=3.):
    """Greedy additive edge contraction: join the pair with the largest total weight, add up, repeat."""
    near = [{} for _ in range(size)]
    for a,b,w in zip(i.tolist(),j.tolist(),weight.tolist()):
        near[a][b] = near[b][a] = w
    heap = [(-w,a,b) for a,b,w in zip(i.tolist(),j.tolist(),weight.tolist()) if w>least]
    heapq.heapify(heap)
    parent = np.arange(size)
    while heap:
        w,a,b = heapq.heappop(heap)
        if near[a].get(b)!=-w:              # One of them has been joined or their weight has changed.
            continue
        if len(near[a])<len(near[b]):
            a,b = b,a
        del near[a][b],near[b][a]
        for k,v in near[b].items():
            del near[k][b]
            v += near[a].get(k,0.)
            near[a][k] = near[k][a] = v
            if v>least:
                heapq.heappush(heap,(-v,a,k))
        near[b] = {}
        parent[b] = a
    while (parent[parent]!=parent).any():
        parent = parent[parent]
    return parent

def sheets(nodes,node,centre,table,shift,quality,height):
    """Sheet of every run."""
    size = len(node)
    everyone = np.arange(size)
    tile = (nodes.y//TILE)*10**6+nodes.x//TILE
    # Patches: runs of one tile whose links agree in both directions.
    I,J,W = [],[],[]
    for step in ((0,1),(1,0)):
        b = nodes.next(node,*step)
        i = everyone[(b>=0)&(tile[node]==tile[b])]
        b = b[i]
        z,fit = _carry(centre[i],node[i],step,nodes,shift,quality)
        k = np.rint(z).astype(int)
        j = np.where((k>=0)&(k<SIZE),table[b,np.clip(k,0,SIZE-1)],-1)
        back = _carry(centre[j],b,(-step[0],-step[1]),nodes,shift,quality)[0]
        ok = (j>=0)&(np.abs(centre[j]-z)<=2.5)&(np.abs(back-centre[i])<=2.5)
        I.append(i[ok])
        J.append(j[ok])
        W.append(fit[ok])
    I,J,W = map(np.concatenate,(I,J,W))
    clash = np.ones(size,bool)
    for least in (.5,.8,.95,2.):            # A patch with two runs of one column is linked more strictly.
        use = np.where(clash[I],W>=least,W>=.5)
        patch = _components(size,I[use],J[use])
        order = np.lexsort((node,patch))
        same = (np.diff(patch[order])==0)&(np.diff(node[order])==0)
        clash = np.isin(patch,patch[order[1:][same]])
        if not same.any():
            break
    # The trace is one sheet by definition.
    own = table[np.arange(nodes.count),np.clip(np.rint(height+DEPTH).astype(int),0,SIZE-1)]
    patch += 1
    patch[own[own>=0]] = 0
    patch = np.unique(patch,return_inverse=True)[1]
    size = patch.max()+1
    pairs = lambda i,j,w: coo_matrix((w,(i,j)),shape=(size,size)).tocsr()
    total = pairs([],[],np.zeros(0,np.float32))
    for step in DIRECTIONS:
        i,at,run,fit = node,centre,everyone,np.ones(len(node),np.float32)
        for length in range(1,LINKS[-1]+1):
            b = nodes.next(i,*step)
            on = b>=0
            z,q = _carry(at[on],i[on],step,nodes,shift,quality)
            i,at,run,fit = b[on],z,run[on],fit[on]*q
            on = (fit>.05)&(at>=2)&(at<=SIZE-3)
            i,at,run,fit = i[on],at[on],run[on],fit[on]
            if length in LINKS:
                j = table[i,np.rint(at).astype(int)]
                ok = (j>=0)&(np.abs(centre[j]-at)<=3)
                total = total+pairs(patch[run[ok]],patch[j[ok]],fit[ok])
    total = total+total.T
    order = np.lexsort((centre,node))
    for d in range(1,np.bincount(node).max()):
        i,j = order[:-d],order[d:]
        same = node[i]==node[j]
        i,j = patch[i[same]],patch[j[same]]
        against = pairs(i,j,np.full(len(i),-REPEL,np.float32))
        total = total+against+against.T
    total = total.tocoo()
    half = total.row<total.col
    return contract(size,total.row[half],total.col[half],total.data[half])[patch]

def number(nodes,node,centre,sheet,height,most=7,passes=25,own_too=False):
    """Winding of every run, counted from the trace, and the share of its surroundings that agrees.

    Only runs at the trace get number 0, unless `own_too` lets the rest of their sheet have it.
    """
    count = nodes.count
    counts = np.bincount(sheet)[sheet]>=COMMON
    offset = centre-(height[node]+DEPTH)
    nearest = np.full(count,np.inf)
    np.minimum.at(nearest,node,np.abs(offset))
    own = (np.abs(offset)<=OWN)&(np.abs(offset)==nearest[node])
    rank = np.zeros(len(node),int)
    for side in (1,-1):
        order = np.lexsort((side*offset,node))
        here = (side*offset[order]>0)&~own[order]
        layer = here&counts[order]
        before = np.cumsum(layer)-layer
        first = np.r_[True,np.diff(node[order])>0]
        before -= np.maximum.accumulate(np.where(first,before,0))
        rank[order[here]] = side*(before[here]+1)
    rank = np.clip(rank,-most,most)
    # Votes of each sheet in each tile, spread over the rest of the same sheet.
    wide = nodes.x.max()//VOTERS+2
    key = sheet.astype(np.int64)*(wide*(nodes.y.max()//VOTERS+2))+((nodes.y//VOTERS)*wide+nodes.x//VOTERS)[node]
    place,at = np.unique(key,return_inverse=True)
    votes = np.zeros((len(place),2*most+1),np.float32)
    np.add.at(votes,(at,rank+most),np.where(counts,1,.2).astype(np.float32))
    I,J = [],[]
    for step in (1,wide):
        j = np.searchsorted(place,place+step)
        i = np.flatnonzero(place[np.minimum(j,len(place)-1)]==place+step)
        I += [i,j[i]]
        J += [j[i],i]
    I,J = np.concatenate(I),np.concatenate(J)
    spread = coo_matrix((np.ones(len(I),np.float32),(I,J)),shape=(len(place),)*2).tocsr()
    degree = np.maximum(np.bincount(I,minlength=len(place)),1)[:,None].astype(np.float32)
    score = votes
    for _ in range(passes):
        score = votes+.9*(spread@score)/degree
    if not own_too:
        score[:,most] = 0
    share = score.max(1)/np.maximum(score.sum(1),1e-6)
    return np.where(own,0,(score.argmax(1)-most)[at]),share[at]

def _paths(nodes,cost,shift):
    """Semi-global matching: cost of the best path to every sample, summed over eight directions."""
    total = np.zeros_like(cost)
    path = np.empty_like(cost)
    depth = np.arange(SIZE)[None]
    for dy in (-1,0,1):
        for dx in (-1,0,1):
            if not dy and not dx:
                continue
            before = nodes.next(np.arange(nodes.count),-dy,-dx)
            front = dx*nodes.x if dx else dy*nodes.y
            order = np.argsort(front,kind="stable")
            move = (shift[dy,dx],) if not dy or not dx else (shift[dy,0],shift[0,dx])
            for i in np.split(order,np.flatnonzero(np.diff(front[order]))+1):
                here = cost[i]
                on = before[i]>=0
                j = before[i[on]]
                if len(j):
                    past = path[j]
                    source = depth-sum(m[j].astype(int) for m in move)
                    moved = np.take_along_axis(past,np.clip(source,0,SIZE-1),1)
                    low = past.min(1,keepdims=True)
                    best = np.minimum(moved,low+JUMP)
                    for s in range(1,5):
                        np.minimum(best[:,s:],moved[:,:-s]+STEP*s,out=best[:,s:])
                        np.minimum(best[:,:-s],moved[:,s:]+STEP*s,out=best[:,:-s])
                    here[on] += .98*(best-low)
                path[i] = here
                total[i] += here
    return total

def winding(k,nodes,p,shift,height,label,trust):
    """Depth of winding k at every node, its margin over other sheets, and its support.

    Support is 1 on a run with this number, 3 off the predicted sheets, and 2 on any other
    run or where the surface slips from one sheet of the stack to another.
    """
    mine = -p*(.4+.6*trust) if k else -p
    cost = np.where(label==k,mine,np.where(label==99,-.3*p,p*trust)).astype(np.float32)
    rise = DEPTHS-height[:,None]
    cost[rise*np.sign(k)<5 if k else np.abs(rise)>REACH] = 3
    total = _paths(nodes,cost,shift)
    i = total.argmin(1)
    each = np.arange(len(i))
    low = total[each,i]
    np.put_along_axis(total,np.clip(i[:,None]+np.arange(-6,7),0,SIZE-1),np.inf,1)
    margin = (total.min(1)-low)/8
    near = np.clip(i[:,None]+np.arange(-2,3),0,SIZE-1)
    w = np.take_along_axis(p,near,1)
    on = p[each,i]>.4
    depth = np.where(on,(w*near).sum(1)/np.maximum(w.sum(1),1e-6),i)-DEPTH
    support = np.where(~on,3,np.where(label[each,i]==k,1,2)).astype(np.uint8)
    for step in ((0,1),(1,0)):
        j = nodes.next(each,*step)
        a = each[j>=0]
        b = j[a]
        slip = np.abs(depth[b]-depth[a]-shift[step][a,i[a]])>SLIP
        for ends in (a[slip],b[slip]):
            support[ends] = np.maximum(support[ends],2)
    return depth,margin,support

def solve(xyz,good,volume,wanted):
    """Positions, margins and support of the wanted windings of one block."""
    nodes = Nodes(good)
    base,normal,height = (f[good] for f in frame(xyz,good))
    sheet = np.concatenate([volume.nearest(b[:,None]+DEPTHS[:,None]*n[:,None])>=128 for b,n in
                            zip(*(np.array_split(f,len(f)//8192+1) for f in (base,normal)))])
    node,centre,table = runs(sheet)
    if not len(node):
        return [(k,base,np.zeros(nodes.count,np.float32),np.full(nodes.count,3,np.uint8)) for k in wanted]
    p = ndi.gaussian_filter1d(sheet.astype(np.float32),1,axis=1)
    shift,quality = shifts(p,nodes)
    of = sheets(nodes,node,centre,table,shift,quality,height)
    def numbered(own_too):
        k,share = number(nodes,node,centre,of,height,own_too=own_too)
        weight = np.minimum(np.bincount(of)[of]*np.clip(2*share-1,0,1)/300,1)
        return np.where(table>=0,k[table],99),np.where(table>=0,weight[table],0).astype(np.float32)
    names = {own_too:numbered(own_too) for own_too in {k==0 for k in wanted}}
    out = []
    for k in wanted:
        depth,margin,support = winding(k,nodes,p,shift,height,*names[k==0])
        out.append((k,base+depth[:,None]*normal,margin,support))
    return out

def neighbours(xyz,good,volume,count=1,progress=None,own=False):
    """Solve a trace of any length in overlapping blocks of columns.

    Returns, per winding, a grid of positions, the margin and the support of its nodes.
    With `own`, winding 0 is the trace itself, laid on its sheet.
    """
    wide = good.shape[1]
    wanted = (*range(1,count+1),*range(-1,-count-1,-1))+(0,)*own
    out = {k:(np.full(xyz.shape,-1,np.float32),np.zeros(good.shape,np.float32),np.zeros(good.shape,np.uint8))
           for k in wanted}
    for a in range(0,wide,BLOCK):
        lo,hi = max(a-PAD,0),min(a+BLOCK+PAD,wide)
        part = good[:,lo:hi]
        rows = np.flatnonzero(part.any(1))
        if not good[:,a:a+BLOCK].any():
            continue
        cut = np.s_[rows[0]:rows[-1]+1,lo:hi]
        keep = np.zeros_like(good)
        keep[:,a:a+BLOCK] = good[:,a:a+BLOCK]
        keep = keep[cut]
        inside = keep[good[cut]]
        for k,*fields in solve(xyz[cut],good[cut],volume,wanted):
            for whole,f in zip(out[k],fields):
                whole[cut][keep] = f[inside]
        if progress:
            progress(min(a+BLOCK,wide)/wide)
    return out

def reliable(xyz,good,margin,support,least=25):
    """Nodes on a run with the number of the winding and a sufficient margin, and specks of doubt inside them."""
    keep = good&(support==1)&(margin>SURE)
    part,_ = ndi.label(good&~keep)
    speck = np.bincount(part.ravel())<=SPECK
    speck[np.unique(part[ndi.binary_dilation(~good,np.ones((3,3)),border_value=1)])] = False
    speck[0] = False
    return whole(xyz,keep|speck[part],least)

def whole(xyz,keep,least=25):
    """Leave out nodes on torn edges and islands of fewer than `least` nodes.

    An edge is torn if it is twice as long as usual in this winding, or half.
    """
    keep = keep.copy()
    for axis in (0,1):
        a,b = np.moveaxis(xyz,axis,0),np.moveaxis(keep,axis,0)
        length = np.linalg.norm(a[1:]-a[:-1],axis=-1)
        both = b[1:]&b[:-1]
        usual = np.median(length[both]) if both.any() else 1
        torn = both&((length>2*usual)|(length<usual/2))
        b[1:] &= ~torn
        b[:-1] &= ~torn
    part,_ = ndi.label(keep)
    size = np.bincount(part.ravel())
    size[0] = 0
    return size[part]>=least

def area(xyz,good):
    """Area of the grid cells with four good corners, in square voxels."""
    corners = (np.s_[:-1,:-1],np.s_[1:,:-1],np.s_[:-1,1:],np.s_[1:,1:])
    p,q,r,t = (xyz[c].astype(float) for c in corners)
    whole = np.all([good[c] for c in corners],0)
    norm = lambda a,b: np.linalg.norm(np.cross(a,b),axis=-1)/2
    return float((norm(q-p,r-p)+norm(q-t,r-t))[whole].sum())

def export(source,dest,volume,count=1,everything=False,progress=None,own=False):
    """Write each winding as a tifxyz of its own, on the grid of the trace, with the margin of every node.

    Doubtful nodes are left out. With `everything` they stay, and their margin is written as zero.
    """
    source,dest = Path(source).resolve(),Path(dest).resolve()
    if dest.is_relative_to(source) or dest.exists():
        raise ValueError("Use a new directory outside the source")
    if not 1<=count<=3:
        raise ValueError("Ask for one to three windings on each side")
    xyz,good,meta,_ = read_surface(source)
    found = neighbours(xyz,good,volume,count,progress,own)
    meta.pop("area",None)
    dest.mkdir(parents=True)
    report = []
    for k,(grid,margin,support) in found.items():
        sure = reliable(grid,good,margin,support)
        keep = good if everything else sure
        grid = np.where(keep[...,None],grid,-1).astype(np.float32)
        name = f"{'out' if k>0 else 'in'}{abs(k)}" if k else "own"
        folder = dest/(name+".tifxyz")
        folder.mkdir()
        for i,axis in enumerate("xyz"):
            Image.fromarray(grid[...,i]).save(folder/(axis+".tif"),compression="raw")
        Image.fromarray(np.where(sure,margin,0).astype(np.float32)).save(folder/"margin.tif",compression="raw")
        box = [grid[keep].min(0).tolist(),grid[keep].max(0).tolist()] if keep.any() else None
        info = dict(meta,uuid=f"{name}-{uuid4().hex}",bbox=box,winding_offset=k)
        (folder/"meta.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf8")
        report.append(dict(winding=k,folder=folder.name,nodes=int(good.sum()),reliable=int(sure.sum()),
                           area=round(area(grid,sure))))
    (dest/"neighbours.json").write_text(json.dumps(dict(prediction=volume.name,trace_area=round(area(xyz,good)),
                                                        windings=report),indent=2)+"\n",encoding="utf8")
    return report

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Find the windings next to a tifxyz trace.")
    parser.add_argument("source",type=Path)
    parser.add_argument("destination",type=Path)
    parser.add_argument("--prediction",required=True,help="Surface prediction in the frame of the mesh, "
                        "an OME-Zarr folder or https address")
    parser.add_argument("--cache",type=Path,help="Where to keep the downloaded parts of the prediction")
    parser.add_argument("--count",type=int,default=1,help="Windings on each side of the trace, 1 to 3")
    parser.add_argument("--all",action="store_true",help="Keep the doubtful nodes too, with a margin of zero")
    parser.add_argument("--own",action="store_true",help="Also lay the trace itself on its sheet")
    args = parser.parse_args()
    from volume import Volume
    for row in export(args.source,args.destination,Volume(args.prediction,args.cache),args.count,args.all,own=args.own):
        print(f"{row['folder']}: {row['reliable']} of {row['nodes']} nodes, {row['area']} square voxels")
