"""Independent SciPy control for the two geometric penalties used by VC3D.

Reference: ScrollPrize/villa @ 728f25be9a, volume-cartographer/core/src/InpaintSurface.cpp
This is a proxy objective. Different optimizers need not give identical results.
"""
import numpy as np
from scipy.optimize import least_squares

def control(xyz,coords,initial):
    lower = coords.min(0)-2
    height,width = coords.max(0)-lower+3
    y,x = lower
    p = xyz[y:y+height,x:x+width].astype(float).reshape(-1,3)
    cells = np.arange(len(p)).reshape(height,width)
    unknown = cells[tuple((coords-lower).T)]
    index = np.full(len(p),len(unknown),dtype=int)
    index[unknown] = np.arange(len(unknown))
    def groups(k):
        runs = np.concatenate([np.lib.stride_tricks.sliding_window_view(g,k,axis=1).reshape(-1,k)
                               for g in (cells,cells.T)])
        return runs[(index[runs]<len(unknown)).any(1)],runs[(index[runs]==len(unknown)).all(1)]
    edges,fixed = groups(2)
    runs,_ = groups(3)
    lengths = np.linalg.norm(p[fixed[:,1]]-p[fixed[:,0]],axis=1)
    unit = np.sort(lengths)[len(lengths)//2]
    assert unit > 0 and np.isfinite(unit)
    a,b = edges.T
    i,j,k = runs.T
    n,m = len(edges),len(runs)
    er = np.arange(n)
    tr = np.arange(m)+n
    def value(z,grad=False):
        p[unknown] = z.reshape(-1,3)
        def unitvec(vec):
            length = np.maximum(np.linalg.norm(vec,axis=1),1e-12)
            return vec/length[:,None],length
        u,d = unitvec(p[b]-p[a])
        v,r = unitvec(p[j]-p[i])
        w,s = unitvec(p[k]-p[j])
        dot = (v*w).sum(1)
        if not grad:
            return np.r_[np.maximum(d/unit,unit/d)-1,1-dot]
        deriv = u*np.where(d<unit,-unit/(d*d),1/unit)[:,None]
        left = (w-v*dot[:,None])/r[:,None]
        right = (v-w*dot[:,None])/s[:,None]
        jac = np.zeros((m+n,len(unknown)+1,3))
        jac[er,index[a]] = -deriv
        jac[er,index[b]] = deriv
        jac[tr,index[i]] = left
        jac[tr,index[k]] = -right
        jac[tr,index[j]] = right-left
        return jac[:,:-1,:].reshape(n+m,-1)
    fit = least_squares(value,initial.ravel(),jac=lambda z:value(z,True),method="lm",
                        ftol=1e-6,xtol=1e-8,gtol=1e-9,max_nfev=2000)
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x.reshape(-1,3)

if __name__ == "__main__":
    from data import SOURCES, ROOT
    from measure import patterns
    from pliegue import read_grid,operator,LAP,evaluate
    import csv
    all_shapes = patterns()
    for split in ["dev","test"]:
        outcomes = []
        with (ROOT/(split+".csv")).open() as f:
            rows = list(csv.DictReader(f))
        for name in SOURCES:
            if not name.startswith(split+"_"):
                continue
            xyz,good,_ = read_grid(ROOT/"inputs"/name)
            for row in rows:
                if row["source"]!=name or row["method"]!="local":
                    continue
                shape = all_shapes[int(row["mask"])]
                origin = np.array([int(row["row"]),int(row["col"])])
                coords = shape + origin
                idx = tuple(coords.T)
                truth = xyz[idx].copy()
                xyz[idx] = np.nan
                try:
                    initial = evaluate(xyz,operator(shape,LAP),origin[None])[0]
                    estimate = control(xyz,coords,initial)
                finally:
                    xyz[idx] = truth
                err = np.linalg.norm(estimate-truth,axis=1)
                outcomes.append([name,row["patch"],float(row["xyz"]),err.mean(),err.max()])
            subset = np.array([r[2:4] for r in outcomes if r[0]==name])
            print(name,len(subset),"local and control",subset.mean(0).round(3),flush=True)
        with (ROOT/(split+"_control.csv")).open("w",newline="") as out:
            writer=csv.writer(out)
            writer.writerow(["source","patch","local","control","max_control"])
            writer.writerows(outcomes)
