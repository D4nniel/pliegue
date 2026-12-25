"""Draw the fills of test gaps on the scan, those of VC3D beside the guided ones.

  python views.py sheet WORK CACHE VC3D OUT.jpg CASE:GAP [CASE:GAP ...]
  python views.py slice WORK CACHE VC3D OUT.jpg CASE:GAP [CASE:GAP ...]

WORK is the folder of wide.py and VC3D holds one filled surface per case. `sheet` flattens the
surface around each gap and shows the scan on it, for the original trace and for both fills.
`slice` shows the XY slice through the centre of the gap, turned so that the trace runs from
left to right. Both read the scan at half resolution, up to 100 MB and 40 MB per gap.
"""
from pathlib import Path
import csv
import sys
import numpy as np
from contourpy import contour_generator
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import blind
import guided
import wide
from volume import Near, Volume

SCAN = "{0}/volumes/{1}um-1.2m-{2}keV-masked.zarr"
SCANS = {"PHerc0814":"20250804134230-9.362 113","PHerc0500P2":"20250820143440-9.362 113",
         "PHerc0211":"20250821151803-9.362 113","PHerc0306B":"20250521133212-8.640 116",
         "PHerc0343":"20250521140437-8.640 116"}
VC3D,GUIDED,TRACE,INK = "#f47230","#257de0","#00b894","#191919"
LEVEL = 1
HALF,MARGIN,ZOOM = 290,45,2     # Slices, in voxels at full resolution and pixels per voxel.
AROUND,FINE = 6,12              # Flat views, nodes around the gap and pixels per node.
LAYERS = (-3,-1,1,3)            # Depths averaged in a flat view, in voxels.

def scroll(case):
    return "PHerc0814" if case in wide.TRACES else case.removesuffix("-b")

def scan(case,cache):
    name = scroll(case)
    return Volume(blind.BUCKET+SCAN.format(name,*SCANS[name].split()),cache,LEVEL)

def millimetre(case):
    """One millimetre in voxels."""
    return 1000/float(SCANS[scroll(case)].split()[0].split("-")[1])

def look(volume,points):
    """The scan at positions given in full resolution voxels."""
    q = (points+.5)/2**LEVEL-.5
    return Near(volume,q,1).sample(q)

def grids(work,vc3d,case,name,around):
    """The original trace and both fills around a gap, with NaN where there is no trace."""
    truth,punched = (wide.load(Path(work)/case/f"{n}.tifxyz") for n in ("truth","punched"))
    coords = dict(wide.gaps(truth,punched))[name]
    truth = np.where(truth>=0,truth,np.nan).astype(float)
    lo = np.maximum(coords.min(0)-around,0)
    crop = truth[tuple(map(slice,lo,coords.max(0)+around+1))]
    at = tuple((coords-lo).T)
    gap = np.zeros(crop.shape[:2],bool)
    gap[at] = True
    out = [crop]
    for points in (wide.load(Path(vc3d)/case)[tuple(coords.T)],np.load(Path(work)/case/f"guided-{name}.npz")["points"]):
        out.append(crop.copy())
        out[-1][at] = points
    return out,gap,truth[tuple(np.rint(coords.mean(0)).astype(int))]

def flatten(volume,grid):
    """Scan on the surface, averaged over a few layers. Bilinear between nodes, as VC3D draws it."""
    h,w = grid.shape[:2]
    at = np.meshgrid(np.arange((h-1)*FINE+1)/FINE,np.arange((w-1)*FINE+1)/FINE,indexing="ij")
    p = np.stack([ndi.map_coordinates(grid[...,i],at,order=1) for i in range(3)],-1)
    known = np.isfinite(p).all(-1)
    n = guided.normals(np.nan_to_num(p))[known]
    out = np.full(known.shape,np.nan)
    out[known] = look(volume,p[known]+np.array(LAYERS)[:,None,None]*n).mean(0)
    return out

def cut(grid,z,gap):
    """Lines where a grid crosses the plane at height z, each with a mark for its steps inside the gap."""
    near = gap[:-1,:-1]|gap[1:,:-1]|gap[:-1,1:]|gap[1:,1:]
    out = []
    for line in contour_generator(z=np.ma.masked_invalid(grid[...,2])).lines(z):
        at = line[:,::-1]
        xy = np.stack([ndi.map_coordinates(grid[...,i],at.T,order=1) for i in range(2)],-1)
        cell = np.minimum(((at[:-1]+at[1:])/2).astype(int),np.array(near.shape)-1)
        out.append((xy,near[tuple(cell.T)]))
    return out

def profile(volume,surfaces,gap,centre):
    """The slice, its vertical range and the lines of each surface in its frame."""
    lines = [cut(g,centre[2],gap) for g in surfaces]
    # The horizontal axis joins both ends of the hidden stretch through the centre of the gap.
    xy,hidden = min(lines[0],key=lambda l:np.linalg.norm(l[0]-centre[:2],axis=1).min())
    i = min(np.linalg.norm(xy-centre[:2],axis=1).argmin(),len(hidden)-1)
    shown = np.flatnonzero(~hidden)
    ends = xy[max(shown[shown<i],default=-1)+1],xy[min(shown[shown>i],default=len(hidden))]
    along = (ends[1]-ends[0])/np.linalg.norm(ends[1]-ends[0])
    across = np.array([-along[1],along[0]])
    middle = (ends[0]+ends[1])/2
    turn = lambda q: np.stack([(q-middle)@along,(q-middle)@across],-1)
    lines = [[(turn(q),m) for q,m in l] for l in lines]
    seen = np.concatenate([q[:-1][m] for l in lines for q,m in l])[:,1]
    top,bottom = seen.min()-MARGIN,seen.max()+MARGIN
    s,d = np.arange(-HALF,HALF,1/ZOOM),np.arange(top,bottom,1/ZOOM)
    plane = middle+s[None,:,None]*along+d[:,None,None]*across
    return look(volume,np.concatenate([plane,np.full((*plane.shape[:2],1),centre[2])],-1)),(top,bottom),lines

def trail(ax,lines,inside,**style):
    """Draw the steps of each line that lie inside or outside the gap."""
    for q,hidden in lines:
        steps = np.stack([q[:-1],q[1:],np.full_like(q[1:],np.nan)],1)[hidden==inside]
        ax.plot(*steps.reshape(-1,2).T,solid_capstyle="round",**style)

def clean(ax):
    ax.set(xticks=[],yticks=[])
    ax.spines[:].set_visible(False)

def note(ax,text,x=.985,ha="right"):
    ax.text(x,.02,text,transform=ax.transAxes,color="white",fontsize=8.5,ha=ha,va="bottom",
            bbox=dict(facecolor="black",alpha=.6,lw=0,pad=2.5))

def errors():
    with wide.RESULTS.open(encoding="utf8",newline="") as f:
        return {(r["method"],r["case"],r["gap"]):f"{float(r['across_rms']):.1f} voxels off" for r in csv.DictReader(f)}

def figure(heights,columns,width):
    """Rows with the given heights relative to the width of a column."""
    column = (width-.4)/columns
    fig,axes = plt.subplots(len(heights),columns,figsize=(width,sum(heights)*column+.08*len(heights)+.55),dpi=150,
                            squeeze=False,gridspec_kw=dict(height_ratios=heights),layout="constrained")
    fig.patch.set_facecolor("white")
    fig.get_layout_engine().set(w_pad=.025,h_pad=.025,wspace=.005,hspace=.005)
    return fig,axes

def sheet(work,cache,vc3d,places):
    off = errors()
    fig,axes = figure([1]*len(places),3,11)
    for row,(case,name) in zip(axes,places):
        surfaces,gap,_ = grids(work,vc3d,case,name,AROUND)
        volume = scan(case,cache)
        images = [flatten(volume,g) for g in surfaces]
        lo,hi = np.nanpercentile(images[0],(1,99.5))
        for ax,image,method in zip(row,images,(None,"vc3d","guided")):
            size = (-.5/FINE,gap.shape[1]-1+.5/FINE,gap.shape[0]-1+.5/FINE,-.5/FINE)
            ax.imshow(np.clip((np.nan_to_num(image)-lo)/(hi-lo),0,1),cmap="gray",extent=size,interpolation="bilinear")
            ax.contour(ndi.binary_dilation(gap).astype(float),[.5],colors=TRACE,linewidths=1.3,linestyles="dashed")
            clean(ax)
            if method:
                note(ax,off[method,case,name])
        row[0].set_ylabel(f"{scroll(case)}, gap {name}",color=INK,fontsize=9.5)
    for ax,title in zip(axes[0],("Original trace","VC3D","Guided fill")):
        ax.set_title(title,loc="left",color=INK,fontsize=11)
    fig.legend(handles=[Line2D([],[],color=TRACE,lw=1.6,ls="dashed",label="part of the trace that was hidden and filled again")],
               loc="outside lower center",frameon=False,fontsize=9.5,labelcolor=INK)
    return fig

def slices(work,cache,vc3d,places):
    off = errors()
    views = []
    for case,name in places:
        surfaces,gap,centre = grids(work,vc3d,case,name,7)
        views.append(profile(scan(case,cache),surfaces,gap,centre))
    fig,axes = figure([(bottom-top)/(2*HALF) for _,(top,bottom),_ in views],2,12)
    for row,(case,name),(image,(top,bottom),(truth,*fills)) in zip(axes,places,views):
        lo,hi = np.percentile(image[image>0],(1,99.7))
        for ax,fill,colour,method in zip(row,fills,(VC3D,GUIDED),("vc3d","guided")):
            ax.imshow(np.clip((image-lo)/(hi-lo),0,1),cmap="gray",extent=(-HALF,HALF,bottom,top),interpolation="bilinear")
            trail(ax,truth,False,color="white",lw=1.8)
            trail(ax,truth,True,color=TRACE,lw=1.5)
            trail(ax,fill,True,color=colour,lw=1.8)
            ax.set(xlim=(-HALF,HALF),ylim=(bottom,top))
            clean(ax)
            note(ax,off[method,case,name])
        row[0].set_ylabel(f"{scroll(case)}\ngap {name}",color=INK,fontsize=9)
        row[0].plot([-HALF+12,-HALF+12+millimetre(case)],[bottom-9]*2,color="white",lw=3,solid_capstyle="butt")
        row[0].text(-HALF+12+millimetre(case)/2,bottom-13,"1 mm",color="white",ha="center",va="bottom",fontsize=8)
    for ax,title in zip(axes[0],("VC3D","Guided fill")):
        ax.set_title(title,loc="left",color=INK,fontsize=11)
    fig.legend(handles=[Line2D([],[],color=c,lw=2.5,label=n) for c,n in
                        (("#bbbbbb","known trace (white)"),(TRACE,"hidden part of the trace"),(VC3D,"VC3D"),(GUIDED,"guided fill"))],
               loc="outside lower center",ncols=4,frameon=False,fontsize=9.5,labelcolor=INK)
    return fig

if __name__ == "__main__":
    if len(sys.argv)<7 or sys.argv[1] not in ("sheet","slice"):
        raise SystemExit(__doc__)
    draw = sheet if sys.argv[1]=="sheet" else slices
    fig = draw(*sys.argv[2:5],[p.split(":") for p in sys.argv[6:]])
    fig.savefig(sys.argv[5],pil_kwargs=dict(quality=88) if sys.argv[5].endswith(".jpg") else None)
