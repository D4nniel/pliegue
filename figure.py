"""Generate an SVG of paired errors. Does not include any input coordinates."""
from html import escape
import csv
import numpy as np
from data import ROOT, SOURCES
from measure import patterns
from pliegue import operator, predict, evaluate, read_grid, KERNELS

ink,teal,rust,paper = "#192d3b","#00695d","#a13419","#fffdf6"
out = ['<svg xmlns="http://www.w3.org/2000/svg" width="980" height="912" viewBox="0 0 980 912" role="img">',
       '<title>Errors in voxels across five test meshes. Smaller is better.</title>',
       '<rect width="980" height="912" fill="'+paper+'"/>']
def text(x,y,s,size=16,color=ink,bold=False,anchor="start"):
    weight = 700 if bold else 400
    out.append(f'<text x="{x}" y="{y}" font-family="Arial,sans-serif" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escape(s)}</text>')

def rect(x,y,w,h,color):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}" rx="1.2"/>')

def table():
    text(36,41,"PLIEGUE   /   HELD-OUT COORDINATES",14,teal,True)
    text(36,83,"What happens when a small patch goes missing?",32,ink,True)
    text(36,116,"320 gaps  ·  4,020 hidden nodes  ·  Mean distance to recorded XYZ, in voxels  ·  Lower is better",18)
    labels=["Harmonic","Biharmonic","Triharmonic","Pliegue"]
    for k,label in enumerate(labels):
        text(343+163*k,165,label,17,ink,True,"middle")
    text(36,165,"Mesh  /  patch ID",16,ink,True)
    shapes = patterns()
    with (ROOT/"test.csv").open() as f:
        measurements = list(csv.DictReader(f))
    for row,name in enumerate([s for s in SOURCES if s.startswith("test_")]):
        rows = [r for r in measurements if r["source"]==name]
        errors = np.array([float(r["xyz"]) for r in rows]).reshape(-1,4)
        # Always show the upper middle case by paired change, even if it lost.
        delta = errors[:,3]-errors[:,2]
        patch = np.argsort(delta,kind="stable")[len(delta)//2]
        rec = rows[4*patch]
        shape = shapes[int(rec["mask"])]
        origin = np.array([int(rec["row"]),int(rec["col"])])
        xyz,valid,_ = read_grid(ROOT/"inputs"/name)
        pos = tuple((shape+origin).T)
        observed = xyz[pos].copy()
        xyz[pos] = np.nan
        valid[pos] = False
        variants = [evaluate(xyz,operator(shape,k),origin[None])[0] for k in KERNELS]
        variants.append(predict(xyz,valid,shape+origin)[0])
        y = 180+row*110
        rect(36,y,906,1,"#c9d1ce")
        text(36,y+29,SOURCES[name].split("/")[0]+"   #"+str(patch),17,ink,True)
        text(36,y+56,"Lower than triharmonic",14)
        text(36,y+78,f"{(delta<0).sum()} of 64 gaps",16,teal if (delta<0).sum()>32 else rust,True)
        for k,estimate in enumerate(variants):
            err = np.linalg.norm(estimate-observed,axis=1)
            assert np.isclose(err.mean(),errors[patch,k])
            col = 343+k*163
            step = min(12,62/(shape.max()+1))
            for (u,v),e in zip(shape,err):
                rect(col+(v-(shape[:,1].max()+1)/2)*step,
                     y+39+(u-(shape[:,0].max()+1)/2)*step,step-.7,step-.7,
                     colors[np.searchsorted(levels,e)])
            text(col,y+94,f"{errors[:,k].mean():.3f}",18,teal if k==3 else ink,True,"middle")
    rect(36,730,906,1,"#c9d1ce")
    text(36,760,"All gaps",17,ink,True)
    means = np.array([float(r["xyz"]) for r in measurements]).reshape(-1,4).mean(0)
    for k,m in enumerate(means):
        text(343+k*163,760,f"{m:.3f}",19,teal if k==3 else ink,True,"middle")
    text(36,803,"Node error",15,ink,True)
    for k,label in enumerate(["≤ 0.25","≤ 0.5","≤ 1","≤ 2","≤ 4","> 4"]):
        rect(180+123*k,789,16,16,colors[k])
        text(204+123*k,803,label,15)
    text(36,845,"Color shows one patch per mesh, selected by the median paired change against triharmonic.",16)
    text(36,871,"Numbers average all 64 gaps per row, including rejected proposals. This measures geometry only.",16)
    text(36,897,"Source grids from Vesuvius Challenge  ·  CC BY-NC 4.0  ·  See README for attribution and protocol.",13)
    out.append("</svg>")
    (ROOT/"comparison.svg").write_text("\n".join(out)+"\n",encoding="utf8")

levels = [.25,.5,1,2,4]
colors = ["#aededa","#49a499","#00695d","#ecb456","#d15e35","#782637"]
if __name__ == "__main__":
    table()
