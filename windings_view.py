"""Draw windings found by neighbours.py on the scan or on an ink prediction.

  python windings_view.py beside TRACE FOUND SCAN CACHE OUT.jpg ROW COLUMN
  python windings_view.py same TRACE JOINED SCAN CACHE OUT.jpg ROW COLUMN
  python windings_view.py ink INK CACHE OUT.jpg ROWS TRACE FILLED [TRACE FILLED ...]

`beside` shows a trace and the six windings of FOUND, which comes from neighbours.py --count 3
--all. The flat views show the window of 64 x 64 nodes around ROW and COLUMN, the slice a detail
of the XY plane at its centre. `same` compares a trace with the same winding found from other
traces, all of it and the window. SCAN is the masked volume the traces belong to. Reads up to
1 GB of the scan at half resolution.

`ink` compares the first ROWS rows of traces with the same windings found from other traces and
filled by pliegue.py, on a published ink prediction, INK. It reads this at half the resolution
of the traces, shows the strongest ink within 5 voxels of the surface, and prints how much of
it both have in common.
"""
from pathlib import Path
import re
import sys
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from neighbours import normals
from pliegue import read_surface
from views import FINE, INK, LEVEL, clean, cut, flatten, look, trail
from volume import Volume

FOUND,DOUBT = "#3d8ef0","#ff8a3c"
SIDE = 64               # Nodes shown in each direction.
HALF = 150              # Half the width of the slice, in voxels.
DOTS = 10               # Samples per node of the ink, one every two voxels.
DEEP = np.arange(-5,5.1,2)      # Where they look for it, in voxels from the surface.

def load(folder):
    """A grid with NaN where it has no nodes, and its doubtful nodes."""
    xyz,good,_,_ = read_surface(folder)
    path = Path(folder)/"margin.tif"
    doubt = good&(np.asarray(Image.open(path))<=0) if path.exists() else np.zeros(good.shape,bool)
    return np.where(good[...,None],xyz,np.nan).astype(float),doubt

def window(row,column):
    return tuple(slice(max(c-SIDE//2,0),c+SIDE//2) for c in (row,column))

def label(ax,x,y,text,**where):
    ax.text(x,y,text,color="white",bbox=dict(facecolor="black",alpha=.65,lw=0,pad=1.6),**where)

def bar(ax,x,y,length,text):
    ax.plot([x,x+length],[y,y],color="white",lw=3,solid_capstyle="butt")
    ax.annotate(text,(x+length/2,y),(0,5),textcoords="offset points",color="white",ha="center",va="bottom",fontsize=9,
                bbox=dict(facecolor="black",alpha=.65,lw=0,pad=1.6))

def drawn(volume,grid):
    """The scan on a surface of any size, read in blocks."""
    size = [(n-1)*FINE+1 for n in grid.shape[:2]]
    out = np.full(size,np.nan)
    for y in range(0,len(grid)-1,SIDE):
        for x in range(0,grid.shape[1]-1,SIDE):
            part = grid[y:y+SIDE+1,x:x+SIDE+1]
            if np.isfinite(ndi.minimum_filter(np.nan_to_num(part[...,0],nan=-np.inf),2)[1:,1:]).any():
                out[y*FINE:(y+SIDE)*FINE+1,x*FINE:(x+SIDE)*FINE+1] = flatten(volume,part)
    return out

def flat(ax,volume,grid,doubt,title):
    image = drawn(volume,grid)
    h,w = doubt.shape
    size = (-.5/FINE,w-1+.5/FINE,h-1+.5/FINE,-.5/FINE)
    lo,hi = np.nanpercentile(image,(1,99.5))
    shade = np.clip((image-lo)/(hi-lo),0,1)
    fine = ndi.map_coordinates(doubt.astype(np.float32),np.meshgrid(*(np.arange((n-1)*FINE+1)/FINE for n in (h,w)),
                                                                    indexing="ij"),order=1)>.5
    shade = np.where(fine,.55*shade,shade)
    ax.imshow(np.where(np.isfinite(shade),shade,1),cmap="gray",vmin=0,vmax=1,extent=size,interpolation="bilinear")
    if doubt.any():
        ax.contour(doubt.astype(float),[.5],colors=DOUBT,linewidths=1.3)
    ax.set_title(title,loc="left",color=INK,fontsize=11)
    clean(ax)

def nearest(lines):
    """The point of some lines that is closest to the origin."""
    q = np.concatenate([p for p,_ in lines])
    return q[np.linalg.norm(q,axis=1).argmin()]

def slice_view(ax,volume,grids,centre,voxel):
    """XY slice with all the surfaces, turned so that the trace runs from left to right and out is up."""
    lines = {name:cut(grid,centre[2],doubt) for name,(grid,doubt) in grids.items()}
    own = min((q for q,_ in lines["trace"]),key=lambda q:np.linalg.norm(q-centre[:2],axis=1).min())
    i = np.linalg.norm(own-centre[:2],axis=1).argmin()
    along = own[min(i+4,len(own)-1)]-own[max(i-4,0)]
    along /= np.linalg.norm(along)
    across = np.array([-along[1],along[0]])
    turn = lambda q: np.stack([(q-centre[:2])@along,(q-centre[:2])@across],-1)
    if nearest([(turn(q),m) for q,m in lines["out1"]])[1]>0:
        across = -across
    lines = {name:[(turn(q),m) for q,m in l] for name,l in lines.items()}
    s = np.arange(-HALF,HALF,.5)
    plane = centre[:2]+s[None,:,None]*along+s[:,None,None]*across
    image = look(volume,np.concatenate([plane,np.full((*plane.shape[:2],1),centre[2])],-1))
    lo,hi = np.percentile(image[image>0],(1,99.7))
    ax.imshow(np.clip((image-lo)/(hi-lo),0,1),cmap="gray",extent=(-HALF,HALF,HALF,-HALF),interpolation="bilinear")
    marks = []
    for name,l in lines.items():
        for doubt,colour in ((False,"white" if name=="trace" else FOUND),(True,DOUBT)):
            trail(ax,l,doubt,color=colour,lw=2)
        q = np.concatenate([p for p,_ in l])
        q = q[(np.abs(q[:,0]+HALF-12)<12)&(np.abs(q[:,1])<HALF)]
        if len(q):              # The winding meets the left edge here.
            marks.append((q[np.abs(q[:,1]).argmin(),1],name))
    last = -np.inf
    for y,name in sorted(marks):
        last = max(y,last+15)
        label(ax,-HALF+5,last,name if name=="trace" else f"{name[:-1]} {name[-1]}",fontsize=8,va="center")
    ax.set(xlim=(-HALF,HALF),ylim=(HALF,-HALF))
    ax.set_title("Slice through the centre",loc="left",color=INK,fontsize=11)
    clean(ax)
    bar(ax,HALF-12-500/voxel,HALF-10,500/voxel,"0.5 mm")

def beside(trace,found,volume,voxel,row,column):
    names = [f"{side}{k}" for side in ("out","in") for k in (1,2,3)]
    at = window(row,column)
    grids = {n:tuple(f[at] for f in load(p)) for n,p in
             (("trace",trace),*((n,Path(found)/f"{n}.tifxyz") for n in names))}
    grid = grids["trace"][0]
    known = np.argwhere(np.isfinite(grid[...,0]))
    centre = grid[tuple(known[np.linalg.norm(known-np.array(grid.shape[:2])/2,axis=1).argmin()])]
    fig,axes = plt.subplots(2,4,figsize=(13,7.2),dpi=150,layout="constrained",facecolor="white")
    fig.get_layout_engine().set(w_pad=.03,h_pad=.07,wspace=.01,hspace=.0)
    flat(axes[0,0],volume,*grids["trace"],"Public trace")
    bar(axes[0,0],2,SIDE-3,2000/voxel/20,"2 mm")
    for ax,name in zip(axes[:,1:].ravel(),names):
        flat(ax,volume,*grids[name],f"{name[:-1].capitalize()} {name[-1]}")
    slice_view(axes[1,0],volume,grids,centre,voxel)
    fig.legend(handles=[Line2D([],[],color="#bbbbbb",lw=2.5,label="public trace (white)"),
                        Line2D([],[],color=FOUND,lw=2.5,label="windings found"),
                        Line2D([],[],color=DOUBT,lw=2.5,label="doubtful, shaded in the flat views")],
               loc="outside lower center",ncols=3,frameon=False,fontsize=10,labelcolor=INK)
    return fig

def same(trace,joined,volume,voxel,row,column):
    a,b = load(trace)[0],load(joined)[0]
    here = window(row,column)
    # The window of the other grid that shows the same piece of papyrus.
    centre = a[here][np.isfinite(a[here][...,0])].mean(0)
    known = np.argwhere(np.isfinite(b[...,0]))
    there = window(*(int(v) for v in known[cKDTree(b[tuple(known.T)]).query(centre)[1]]))
    rows,columns = np.maximum(a.shape[:2],b.shape[:2])
    fig,axes = plt.subplots(2,2,figsize=(13,6.5*(rows/columns+1)+.75),dpi=110,layout="constrained",facecolor="white",
                            height_ratios=(rows/columns,1))
    fig.get_layout_engine().set(w_pad=.04,h_pad=.05,wspace=.01,hspace=.0)
    for (whole,part),grid,at,title in zip(axes.T,(a,b),(here,there),("Public trace","The same winding, found from its neighbours")):
        none = np.zeros(grid.shape[:2],bool)
        flat(whole,volume,grid,none,title)
        whole.set(xlim=(-.5,columns),ylim=(rows+4,-.5))
        whole.add_patch(Rectangle((at[1].start,at[0].start),SIDE-1,SIDE-1,fill=False,ec=DOUBT,lw=2))
        flat(part,volume,grid[at],none[at],"")
        part.set_title("Detail",loc="left",color=INK,fontsize=11)
    length = 10000/voxel/20
    axes[0,0].plot([2,2+length],[rows,rows],color=INK,lw=3,solid_capstyle="butt")
    axes[0,0].annotate("1 cm",(2+length/2,rows),(0,5),textcoords="offset points",color=INK,ha="center",va="bottom",fontsize=9)
    bar(axes[1,0],2,SIDE-3,2000/voxel/20,"2 mm")
    return fig

def inked(volume,folder,rows):
    """Strongest ink near the surface, with NaN where there is none, and the position of every sample."""
    xyz,_ = load(folder)
    good = np.isfinite(xyz[...,0])
    normal = normals(np.nan_to_num(xyz).astype(np.float32),good)[:rows]
    xyz = xyz[:rows]
    at = np.meshgrid(*(np.arange((n-1)*DOTS+1)/DOTS for n in xyz.shape[:2]),indexing="ij")
    p,n = (np.stack([ndi.map_coordinates(f[...,i],at,order=1) for i in range(3)],-1) for f in (xyz,normal))
    known = np.isfinite(p[...,0])
    out = np.full(known.shape,np.nan)
    for part in np.array_split(np.flatnonzero(known),max(known.sum()//10**6,1)):
        q = p.reshape(-1,3)[part,None]+DEEP[:,None]*n.reshape(-1,3)[part,None]
        out.reshape(-1)[part] = volume.nearest((q+.5)/2-.5).max(1)
    return out,p

def common(a,b,p,q):
    """Share of the ink of A that B has too where B is known, the reverse, and the part of A that B covers."""
    thin = np.s_[::2,::2]
    a,b,p,q = a[thin],b[thin],p[thin],q[thin]
    p,a,q,b = p[np.isfinite(a)],a[np.isfinite(a)]>=128,q[np.isfinite(b)],b[np.isfinite(b)]>=128
    facing = cKDTree(p).query(q)[1]
    close = lambda points,others: np.isfinite(cKDTree(others).query(points,distance_upper_bound=6)[0])
    expected = facing[a[facing]]
    return close(p[expected],q[b]),close(q[b],p[a]),len(q)/len(p)

def ink(volume,rows,pairs):
    views = []
    for trace,filled in pairs:
        (a,p),(b,q) = (inked(volume,folder,rows) for folder in (trace,Path(filled)/"surface.tifxyz"))
        new = np.asarray(Image.open(Path(filled)/"proposed.tif"))[:rows]>0
        # A cell with a new node at any corner did not exist before.
        cell = ndi.maximum_filter(new,2)[1:,1:]
        new = np.pad(np.kron(cell,np.ones((DOTS,DOTS),bool)),((0,1),(0,1)))&np.isfinite(b)
        there,back,part = common(a,b,p,q)
        before = common(a,np.where(new,np.nan,b),p,q)
        name = Path(trace).stem
        for text,(there,back,part) in (("found",before),("filled",(there,back,part))):
            print(f"{name} {text}: covers {part:.0%} of the piece. {there.mean():.1%} of the ink of the trace is there too, "
                  f"{back.mean():.1%} of its own is on the trace.")
        views.append((f"Public trace {name}",a,np.zeros(a.shape,bool)))
        views.append(("The same winding, found and filled",b,new))
    edges = [np.flatnonzero(np.isfinite(image).any(0))[[0,-1]] for _,image,_ in views]
    width = max(np.ptp(e) for e in edges)+2*DOTS        # Every view gets the width of the widest piece.
    high = max(len(image) for _,image,_ in views)
    fig,axes = plt.subplots(len(pairs),2,figsize=(12.9,len(pairs)*(6.4*high/width+.32)),dpi=110,layout="constrained",facecolor="white")
    fig.get_layout_engine().set(w_pad=.03,h_pad=.03,wspace=.01,hspace=.01)
    for ax,(title,image,new),(first,last) in zip(axes.ravel(),views,edges):
        shade = np.where(np.isfinite(image),1-np.nan_to_num(image)/255,.8)[...,None]*np.where(new[...,None],(1,.92,.76),1)
        ax.imshow(shade,interpolation="antialiased")
        ax.set(xlim=((first+last-width)/2,(first+last+width)/2),ylim=(high,-DOTS),facecolor="#cccccc")
        ax.set_title(title,loc="left",color=INK,fontsize=12)
        clean(ax)
    return fig

if __name__ == "__main__":
    if len(sys.argv)>=8 and sys.argv[1]=="ink" and len(sys.argv)%2==0:
        source,cache,out,rows,*folders = sys.argv[2:]
        ink(Volume(source,cache,2),int(rows),list(zip(folders[::2],folders[1::2]))).savefig(out,pil_kwargs=dict(quality=88))
        raise SystemExit
    if len(sys.argv)!=9 or sys.argv[1] not in ("beside","same"):
        raise SystemExit(__doc__)
    trace,found,scan,cache,out = sys.argv[2:7]
    voxel = float(re.search(r"-([\d.]+)um-",scan)[1])
    draw = beside if sys.argv[1]=="beside" else same
    draw(trace,found,Volume(scan,cache,LEVEL),voxel,*map(int,sys.argv[7:])).savefig(out,pil_kwargs=dict(quality=88))
