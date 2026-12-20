"""Plot derived XY intensity bins and registered normal profiles, offline."""
import numpy as np
from ct_check import cases, data_for, ROOT, sample
from pliegue import repair, read_grid
from html import escape

BLUE, RED, DARK, LINE = "#02766b","#ad441e","#162d38","#d0d9d7"
out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="986" viewBox="0 0 1040 986" role="img">',
       '<title>CT profiles through four natural gaps in PHerc0500P2</title>',
       '<rect width="1040" height="986" fill="#fffdf7"/>']

def text(x,y,s,size=16,c=DARK,bold=False):
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" font-family="Arial,sans-serif" fill="{c}">{escape(s)}</text>')

def line(x,y,u,v,c=LINE):
    out.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}"/>')

def xy_panel(ct,center,y):
    z,cy,cx = np.rint(center).astype(int)
    block = ct[z,cy-8:cy+9,cx-12:cx+13]
    assert block.shape==(17,25)
    # The same 16 intensity bins for every panel.
    shade = np.floor(np.clip((block.astype(float)-32)/144,0,1)*15).astype(int)
    for i in np.unique(shade):
        value = int(22+i*14)
        coords = np.argwhere(shade==i)
        # Square sampling in the displayed XY plane.
        d = "".join(f"M{35+8*v} {y+8*u}h8v8h-8Z" for u,v in coords)
        out.append(f'<path d="{d}" fill="#{value:02x}{value:02x}{value:02x}"/>')
    x0,y0=135+8*(center[2]-cx),y+68+8*(center[1]-cy)
    for radius,color in ((8,DARK),(6,"#ffe863")):
        out.append(f'<circle cx="{x0:.2f}" cy="{y0:.2f}" r="{radius}" fill="none" stroke="{color}" stroke-width="2"/>')

def profiles(ct,p,n,y):
    t = np.linspace(-8,8,81)
    curves = sample(ct,p[:,None,:] + t[None,:,None]*n)
    for val in (0,100,200):
        ty = y+135-0.53*val
        line(310,ty,662,ty)
        text(274,ty+4,str(val),13)
    line(486,y,486,y+135,"#697b80")
    for i,label in enumerate(["−8","0","+8"]):
        text(301+i*176,y+153,label,13)
    for idx,color in [(0,RED),(3,BLUE)]:
        points = " ".join(f"{486+22*x:.1f},{y+135-.53*v:.1f}" for x,v in zip(t,curves[idx]))
        extra = ' stroke-dasharray="6 4"' if idx==0 else ''
        out.append(f'<polyline points="{points}" stroke="{color}" stroke-width="2.5" fill="none"{extra}/>')

def plot():
    text(35,37,"PLIEGUE   /   PHerc0500P2   /   NATURAL GAPS",14,BLUE,True)
    text(35,78,"Where does a proposed point fall in the scan?",32,DARK,True)
    text(35,108,"XY at the nearest slice. The ring marks the central proposed node. Both profiles use its local normal.",17)
    text(35,146,"CT slice  /  25 × 17",16,DARK,True)
    text(271,146,"Intensity",16,DARK,True)
    text(380,146,"– –  Harmonic",15,RED,True)
    text(532,146,"—  Pliegue",15,BLUE,True)
    text(701,146,"Review queue",16,DARK,True)
    items = [case for case in cases() if case[1]=="natural"]
    for i,case in enumerate(items):
        name,_,idx,chunk,coords = case
        ct,_,n,points = data_for(case)
        k = np.argmin(np.sum((coords-coords.mean(0))**2,axis=1))
        y=173+i*176
        line(35,y-14,1004,y-14)
        xy_panel(ct,points[-1,k],y)
        profiles(ct,points[:,k],n[k],y)
        grid,mask,_ = read_grid(ROOT/"inputs"/name)
        _,log = repair(grid,mask,20)
        job=log[idx]
        count=sum("review_rank" in j for j in log)
        text(701,y+20,name+"   /   gap "+str(idx),19,DARK,True)
        text(701,y+47,f"{len(coords)} nodes   ·   rank {job['review_rank']} of {count}")
        text(701,y+74,f"Spread   {job['spread']:.2f} native voxels")
        text(701,y+101,"20% review budget",14)
        defer=job["status"]=="deferred"
        text(701,y+125,"Leave open" if defer else "Propose for review",17,RED if defer else BLUE,True)
    line(35,865,1004,865)
    text(35,895,"Profiles show 8-bit CT intensity versus offset in level-2 voxels (8.86 µm). Zero is each method’s estimate.",16)
    text(35,923,"These are inspection views. A bright band alone cannot identify the correct winding or confirm ink.",16,DARK,True)
    text(35,960,"Derived from Vesuvius Challenge CT scans of Herculaneum Papyri  ·  CC BY-NC 4.0  ·  See CT.md for selection and units.",14)
    out.append("</svg>")
    (ROOT/"sections.svg").write_text("\n".join(out)+"\n",encoding="utf8")

if __name__=="__main__":
    plot()
