"""Compare the shape of two fills of the natural holes of a trace, where nobody knows the answer.

  python natural.py WORK VC3D GUIDED CASE [CASE ...]                  count torn and folded parts
  python natural.py --draw OUT.jpg WORK VC3D GUIDED CASE [CASE ...]   draw the largest hole of each trace

WORK is the folder of wide.py. VC3D and GUIDED hold one result per case, a tifxyz folder and an
output of pliegue.py, both made from the same punched copy. A torn edge is under half or over
twice the length expected from its surroundings. A folded cell has a triangle that faces away
from the surrounding surface. The counts go to natural.csv. The drawing takes the largest hole
that both programs closed.
"""
from pathlib import Path
import csv
import json
import sys
import numpy as np
from scipy import ndimage as ndi
import guided
import wide
from pliegue import holes

RESULTS = Path(__file__).resolve().parent/"natural.csv"
FIELDS = ("case","row","col","nodes","guided_status","vc3d_torn","vc3d_folded","guided_torn","guided_folded")
AROUND,FINE = 8,10              # Drawing, nodes around the hole and pixels per node.
LIGHT = np.array([-.55,-.55,.63])
FOLD = "#d42a2a"

def read(work,vc3d,other,case):
    """The punched copy, its mask, both fills, and the record and nodes of every natural hole."""
    truth,punched = (wide.load(Path(work)/case/f"{n}.tifxyz") for n in ("truth","punched"))
    good = (punched>=0).all(-1)
    meshes = dict(vc3d=wide.load(Path(vc3d)/case),guided=wide.load(Path(other)/case/"surface.tifxyz"))
    log = json.loads((Path(other)/case/"proposals.json").read_text(encoding="utf8"))
    natural = [(job,coords) for job,coords in zip(log,holes(good),strict=True) if not (truth[tuple(coords.T)]>=0).any()]
    return punched,good,meshes,natural

def shape(xyz,good,coords,points):
    """Number of torn edges and folded cells of a fill."""
    # Neighbouring holes inside the crop get plausible positions, only this one is counted.
    nodes,missing,at = wide.rim(xyz,good,coords)
    nodes[at] = points
    gap = np.zeros_like(missing)
    gap[at] = True
    _,edges,cells = guided.damage(nodes,gap,guided.spacing(nodes,missing))
    touched = (gap[:-1]|gap[1:]).sum()+(gap[:,:-1]|gap[:,1:]).sum()
    corners = (gap[:-1,:-1]|gap[1:,:-1]|gap[:-1,1:]|gap[1:,1:]).sum()
    return round(edges*touched),round(cells*corners)

def compare(work,vc3d,other,case):
    punched,good,meshes,natural = read(work,vc3d,other,case)
    for job,coords in natural:
        at = tuple(coords.T)
        row = dict(case=case,row=job["row"],col=job["col"],nodes=len(coords),guided_status=job["status"])
        for name,mesh in meshes.items():
            if (mesh[at]>=0).all():
                row[name+"_torn"],row[name+"_folded"] = shape(punched,good,coords,mesh[at].astype(float))
        yield row

def relief(nodes,smooth):
    """Brightness of a grid lit from its upper left corner, and where it faces backwards.

    Directions are relative to a smooth surface, so the curve of the scroll itself does not show.
    """
    h,w = nodes.shape[:2]
    at = np.meshgrid((np.arange((h-1)*FINE)+.5)/FINE,(np.arange((w-1)*FINE)+.5)/FINE,indexing="ij")
    draw = lambda g: np.stack([ndi.map_coordinates(g[...,i],at,order=1) for i in range(3)],-1)
    blur = lambda g: ndi.gaussian_filter(g,(FINE,FINE,0))
    unit = lambda v: v/np.linalg.norm(v,axis=-1,keepdims=True)
    n,smooth = guided.normals(draw(nodes)),draw(smooth)
    up = unit(blur(guided.normals(smooth)))
    down = blur(np.gradient(smooth,axis=0))
    down = unit(down-(down*up).sum(-1,keepdims=True)*up)
    local = np.stack([(n*axis).sum(-1) for axis in (down,np.cross(up,down),up)],-1)
    return local@LIGHT,local[...,2]<=0

def draw(work,vc3d,other,cases):
    import views
    rows = []
    for case in cases:
        punched,good,meshes,natural = read(work,vc3d,other,case)
        coords = max((c for _,c in natural if all((m[tuple(c.T)]>=0).all() for m in meshes.values())),key=len)
        smooth,missing,at = wide.rim(punched,good,coords,AROUND)
        gap = np.zeros_like(missing)
        gap[at] = True
        views_of = []
        for mesh in meshes.values():
            nodes = smooth.copy()
            nodes[at] = mesh[tuple(coords.T)]
            views_of.append(relief(nodes,smooth))
        rows.append((case,gap,missing&~gap,views_of))
    fig,axes = views.figure([gap.shape[0]/gap.shape[1] for _,gap,_,_ in rows],2,12)
    for row,(case,gap,other_gaps,images) in zip(axes,rows):
        size = (0,gap.shape[1]-1,gap.shape[0]-1,0)
        cells = lambda m: np.kron(m[:-1,:-1]|m[1:,:-1]|m[:-1,1:]|m[1:,1:],np.ones((FINE,FINE),bool))
        for ax,(light,back) in zip(row,images):
            colour = np.repeat(np.clip(light,0,1)[...,None],3,-1)
            colour[cells(other_gaps)&~cells(gap)] = 1
            colour[back&cells(gap)] = views.matplotlib.colors.to_rgb(FOLD)
            ax.imshow(colour,extent=size,interpolation="nearest")
            ax.contour(ndi.binary_dilation(gap).astype(float),[.5],colors=views.TRACE,linewidths=1.3,linestyles="dashed")
            views.clean(ax)
        row[0].set_ylabel(f"{views.scroll(case)}\n{gap.sum():,} nodes",color=views.INK,fontsize=9)
    for ax,title in zip(axes[0],("VC3D","Guided fill")):
        ax.set_title(title,loc="left",color=views.INK,fontsize=11)
    fig.legend(handles=[views.Line2D([],[],color=views.TRACE,lw=1.6,ls="dashed",label="hole in the published trace"),
                        views.Line2D([],[],color=FOLD,lw=6,label="folded over")],
               loc="outside lower center",ncols=2,frameon=False,fontsize=9.5,labelcolor=views.INK)
    return fig

def count(work,vc3d,other,cases):
    rows = [r for case in cases for r in compare(work,vc3d,other,case)]
    with RESULTS.open("w",encoding="utf8",newline="") as f:
        out = csv.DictWriter(f,FIELDS,lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    both = [r for r in rows if "vc3d_torn" in r and "guided_torn" in r]
    print(len(rows),"natural holes,",len(both),"filled by both,",sum(r["nodes"] for r in both),"nodes")
    for name in ("vc3d","guided"):
        print(name,"torn edges",sum(r[name+"_torn"] for r in both),"folded cells",sum(r[name+"_folded"] for r in both),
              "in",sum(r[name+"_folded"]>0 for r in both),"holes")

if __name__ == "__main__":
    match sys.argv[1:]:
        case ["--draw",out,work,vc3d,other,*cases] if cases:
            draw(work,vc3d,other,cases).savefig(out,pil_kwargs=dict(quality=88) if out.endswith(".jpg") else None)
        case [work,vc3d,other,*cases] if cases and work!="--draw":
            count(work,vc3d,other,cases)
        case _:
            raise SystemExit(__doc__)
