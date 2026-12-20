"""Retrospective: can disagreement prioritize errors for a limited review budget?"""
import csv
import numpy as np
from data import ROOT, SOURCES, EXTRA
from measure import patterns
from pliegue import read_grid, predict, spread, rank

def run(split):
    masks=patterns()
    with (ROOT/(split+".csv")).open() as f:
        rows=[r for r in csv.DictReader(f) if r["method"]=="local" and r["status"]=="proposed"]
    table=[]
    for name in SOURCES | EXTRA:
        if not name.startswith(split+"_"):
            continue
        grid,good,_=read_grid(ROOT/"inputs"/name)
        jobs=[]
        for rec in rows:
            if rec["source"]!=name:
                continue
            coords=masks[int(rec["mask"])]+[int(rec["row"]),int(rec["col"])]
            hidden=tuple(coords.T)
            observed=grid[hidden].copy()
            good[hidden]=False
            grid[hidden]=np.nan
            try:
                estimate=predict(grid,good,coords)[0].astype(np.float32)
                score=spread(grid,coords,estimate)
                assert np.isfinite(score)
            finally:
                grid[hidden]=observed
                good[hidden]=True
            jobs.append(dict(patch=int(rec["patch"]),spread=score,status="proposed",error=float(rec["xyz"])))
        order=rank(jobs)
        reference=sorted(order,key=lambda i:-jobs[i]["error"])
        limit=(len(order)+4)//5
        largest=(len(order)+9)//10
        sizes=[int(r["size"]) for r in rows if r["source"]==name]
        baseline=sorted(range(len(jobs)),key=lambda i:-sizes[i])[:limit]
        for pos,i in enumerate(order,1):
            job=jobs[i]
            table.append([name,job["patch"],pos,int(pos<=limit),int(i in reference[:largest]),
                          job["spread"],job["error"],int(i in baseline)])
    with (ROOT/(split+"_review.csv")).open("w",newline="") as out:
        w=csv.writer(out)
        w.writerow(["name","patch","rank","deferred","top_decile","spread","error","by_size"])
        w.writerows(table)
    for name in sorted({r[0] for r in table})+["all"]:
        sub=[r for r in table if name=="all" or r[0]==name]
        print(name,"proposed",len(sub),"deferred",sum(r[3] for r in sub),
              "captured",sum(r[3]*r[4] for r in sub),"/",sum(r[4] for r in sub),
              "by size",sum(r[7]*r[4] for r in sub),
              "means (all, retained, deferred)",
              [round(float(np.mean([r[6] for r in sub if flag is None or r[3]==flag])),3) for flag in (None,0,1)])

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--extra",action="store_true")
    if parser.parse_args().extra:
        run("extra")
    else:
        run("dev")
        run("test")
