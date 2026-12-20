"""Transfer real gap shapes to observed regions. Ground truth stays out of fitting."""
import csv
import sys
import numpy as np
from scipy import ndimage as ndi
from data import ROOT, SOURCES, EXTRA
from pliegue import read_grid,holes,predict,operator,KERNELS,evaluate,veto

def patterns():
    _, good, _ = read_grid(ROOT/"inputs"/"dev_500")
    return [h - h.min(0) for h in holes(good) if 4 <= len(h) <= 64]

def sample(name):
    rng = np.random.default_rng(1220)
    xyz, good, _ = read_grid(ROOT/"inputs"/name)
    shapes = patterns()
    available = ndi.distance_transform_cdt(good,metric="chessboard") > 8
    positions = np.argwhere(available)
    rng.shuffle(positions)
    order = rng.permutation(len(shapes))
    i = 0
    for center in positions:
        if not available[tuple(center)]:
            continue
        shape = shapes[order[i%len(order)]]
        origin = center - shape.max(0)//2
        coords = shape + origin
        if np.any(coords < 3) or np.any(coords >= np.array(good.shape)-3):
            continue
        y,x = coords.T
        value = xyz[y,x].copy()
        seen = good.copy()
        seen[y,x] = False
        xyz[y,x] = np.nan
        try:
            result = predict(xyz,seen,coords)
            if result is None:
                continue
            pred, weights, count = result
            reason = veto(xyz,seen,coords,pred.astype(np.float32))
            estimates = [evaluate(xyz,operator(shape,k),origin[None])[0] for k in KERNELS]
        finally:
            xyz[y,x] = value
        assert np.isfinite(pred).all()
        normal = np.cross(xyz[y+1,x]-xyz[y-1,x],xyz[y,x+1]-xyz[y,x-1])
        normal = normal/np.maximum(1e-8,np.linalg.norm(normal,axis=1,keepdims=True))
        for method, estimate in zip(["harmonic","biharmonic","triharmonic","local"],estimates+[pred]):
            diff = estimate-value
            err = np.linalg.norm(diff,axis=1)
            perp = np.abs((diff*normal).sum(1))
            yield [name,i,order[i%len(order)],*origin,method,len(value),count,*weights,reason or "proposed",
                   err.mean(),err.max(),perp.mean(),perp.max()]
        i += 1
        u,v = center
        available[max(u-12,0):u+13,max(v-12,0):v+13] = False
        if i == 64:
            return

def run(split):
    results = []
    for name in SOURCES | EXTRA:
        if not name.startswith(split+'_'):
            continue
        rows = list(sample(name))
        results += rows
        print(name,len(rows)//4,"gaps, XYZ and normal errors for harmonic, bi, tri, local")
        for k in (-4,-2):
            err = np.array([r[k] for r in rows]).reshape(-1,4)
            print(np.round(err.mean(0),4),"wins vs bi",round(np.mean(err[:,-1]<err[:,1]),3))
        print('weights',np.mean([r[8:11] for r in rows],0).round(2))
    with (ROOT / (split+".csv")).open("w",newline="") as f:
        out = csv.writer(f)
        out.writerow("source patch mask row col method size support d00 d01 d11 status xyz max_xyz normal max_normal".split())
        out.writerows(results)

if __name__ == "__main__":
    assert sys.argv[1] in ("dev","test","extra")
    run(sys.argv[1])
