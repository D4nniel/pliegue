"""Draw the error of every test gap that both VC3D and the guided fill closed, from wide.csv."""
from pathlib import Path
import csv
import sys
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "pliegue"
import matplotlib.pyplot as plt
import blind

ROOT = Path(__file__).resolve().parent
INK,MUTED,GRID = "#191919","#666666","#e4e4e4"

def main(out):
    with (ROOT/"wide.csv").open(encoding="utf8",newline="") as f:
        rows = {(r["method"],r["case"],r["gap"]):float(r["across_rms"]) for r in csv.DictReader(f)}
    test = blind.plan()["second"]
    pairs = [(case in test,v,rows["guided",case,gap]) for (m,case,gap),v in rows.items() if m=="vc3d"]
    fig,ax = plt.subplots(figsize=(6.4,5.6),dpi=150)
    fig.patch.set_facecolor("white")
    low,high = .2,16
    ax.plot((low,high),(low,high),color=MUTED,lw=1,zorder=1)
    for blindly,face,label in ((False,"#9a9a9a","development"),(True,"#257de0","blind test")):
        x,y = zip(*[(v,g) for b,v,g in pairs if b==blindly])
        ax.scatter(x,y,s=52,color=face,edgecolor="white",linewidth=1.2,zorder=2+blindly,label=f"{label}, {len(x)} gaps")
    ax.set(xscale="log",yscale="log",xlim=(low,high),ylim=(low,high),aspect="equal")
    ticks = (.25,.5,1,2,4,8,16)
    for axis,name in ((ax.xaxis,"VC3D"),(ax.yaxis,"Guided fill")):
        axis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v,_:f"{v:g}"))
        axis.set_minor_locator(matplotlib.ticker.NullLocator())
        axis.set_label_text(f"{name}: error across the sheet, rms in voxels",color=INK)
    ax.grid(color=GRID,lw=.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,labelcolor=MUTED)
    ax.text(.97,.06,"guided fill closer",transform=ax.transAxes,ha="right",color=MUTED)
    ax.text(.03,.80,"VC3D closer",transform=ax.transAxes,color=MUTED)
    ax.legend(loc="upper left",frameon=False,labelcolor=INK,handletextpad=.3)
    fig.tight_layout()
    svg = str(out).endswith(".svg")
    fig.savefig(out,metadata={"Date":None} if svg else None)
    print(len(pairs),"gaps, guided fill closer in",sum(g<v for _,v,g in pairs))

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv)>1 else ROOT/"wide.svg")
