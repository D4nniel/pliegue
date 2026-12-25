"""Read the surroundings of a surface from a uint8 OME-Zarr v2 volume, on disk or over HTTPS."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote, urlsplit
import ctypes
import json
import os
import urllib.error
import urllib.request
import numpy as np
from scipy import ndimage as ndi

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"

def _decoder():
    """Blosc from numcodecs, or from the shared library named in PLIEGUE_BLOSC."""
    path = os.environ.get("PLIEGUE_BLOSC")
    if not path:
        try:
            from numcodecs import Blosc
        except ImportError:
            raise RuntimeError("Install numcodecs, or set PLIEGUE_BLOSC to a libblosc library") from None
        return lambda raw,size: np.frombuffer(Blosc().decode(raw),np.uint8)
    path = Path(path).resolve()
    if hasattr(os,"add_dll_directory"):
        os.add_dll_directory(str(path.parent))
    lib = ctypes.CDLL(str(path))
    lib.blosc_decompress.argtypes = [ctypes.c_char_p,ctypes.c_void_p,ctypes.c_size_t]
    lib.blosc_decompress.restype = ctypes.c_int
    def decode(raw,size):
        out = np.empty(size,np.uint8)
        if lib.blosc_decompress(raw,out.ctypes.data,size) != size:
            raise ValueError("Damaged chunk")
        return out
    return decode

class Volume:
    """One level, by default the full resolution. Absent chunks are empty, any other read error stops the run."""
    def __init__(self,root,cache=None,level=0):
        self.level = str(level)
        self.remote = str(root).startswith("https://")
        self.root = str(root).rstrip("/") if self.remote else Path(root)
        self.name = self.root if self.remote else self.root.resolve().name
        self.cache = None
        if self.remote:
            place = urlsplit(self.root)
            self.cache = Path(cache or Path.home()/".cache"/"pliegue")/place.netloc/place.path.strip("/")
            if level:
                self.cache = self.cache/self.level
            self.cache = self.cache.resolve()       # Windows counts every ".." towards its limit of 260 characters.
        meta = json.loads(self._bytes(".zarray") or b"null")
        if (not meta or meta.get("zarr_format")!=2 or meta.get("dtype")!="|u1" or meta.get("order")!="C" or
            meta.get("filters") or meta.get("fill_value") or len(meta["shape"])!=3):
            raise ValueError("Expected a three-dimensional uint8 Zarr v2 array with empty background")
        codec = meta.get("compressor")
        if codec and codec.get("id")!="blosc":
            raise ValueError("Only raw or Blosc chunks are supported")
        self.shape = np.array(meta["shape"])
        self.chunk = np.array(meta["chunks"])
        self.separator = meta.get("dimension_separator",".")
        self.decode = _decoder() if codec else None

    def _bytes(self,name):
        """Raw contents of a file in this level, or None if it does not exist."""
        if not self.remote:
            path = self.root/self.level/name
            return path.read_bytes() if path.exists() else None
        path = self.cache/name.replace("/","_")
        if path.exists():
            return path.read_bytes() or None
        for attempt in range(4):
            try:
                url = f"{self.root}/{self.level}/{name}"
                with urllib.request.urlopen(quote(url,safe=":/"),timeout=30) as r:
                    data = r.read()
                break
            except urllib.error.HTTPError as e:
                if e.code==404:
                    data = b""
                    break
                if attempt==3 or e.code<500:
                    raise
            except (urllib.error.URLError,TimeoutError,ConnectionError):
                if attempt==3:
                    raise
        path.parent.mkdir(parents=True,exist_ok=True)
        part = path.with_name(f"{path.name}.{os.getpid()}.part")
        part.write_bytes(data)
        os.replace(part,path)
        return data or None

    def _key(self,key):
        return self.separator.join(map(str,key))

    def fetch(self,keys):
        """Download the missing chunks in parallel. Nothing to do for a local array."""
        if self.remote:
            todo = [k for k in map(self._key,keys) if not (self.cache/k.replace("/","_")).exists()]
            with ThreadPoolExecutor(12) as pool:
                for _ in pool.map(lambda k: self._bytes(k) and None,todo):
                    pass

    def read(self,key):
        """One decoded chunk, or None when it is absent and therefore zero."""
        raw = self._bytes(self._key(key))
        if raw is None:
            return None
        flat = self.decode(raw,int(self.chunk.prod())) if self.decode else np.frombuffer(raw,np.uint8)
        return flat.reshape(self.chunk)

    def nearest(self,xyz):
        """Value of the voxel nearest to each XYZ, read chunk by chunk. Zero outside the volume."""
        voxel = np.rint(xyz[...,::-1].reshape(-1,3)).astype(np.int32)
        out = np.zeros(len(voxel),np.uint8)
        inside = np.flatnonzero(((voxel>=0)&(voxel<self.shape)).all(1))
        chunk = voxel[inside]//self.chunk
        grid = -(-self.shape//self.chunk)
        key = np.ravel_multi_index(tuple(chunk.T),tuple(grid))
        order = np.argsort(key,kind="stable")
        inside,key = inside[order],key[order]
        first = np.flatnonzero(np.r_[True,np.diff(key)>0]) if len(key) else []
        keys = [tuple(int(v) for v in np.unravel_index(key[i],tuple(grid))) for i in first]
        self.fetch(keys)
        for where,k in zip(np.split(inside,first[1:]),keys):
            data = self.read(k)
            if data is not None:
                out[where] = data[tuple((voxel[where]-np.array(k)*self.chunk).T)]
        return out.reshape(xyz.shape[:-1])

class Unusable(ValueError):
    """The message is the reason to leave a gap open."""

class Near:
    """The part of a volume within `reach` voxels of a surface, kept as small overlapping cubes."""
    SIDE = 32
    LIMIT = 10**9           # Bytes
    def __init__(self,volume,surface,reach):
        side = self.SIDE
        self.count = -(-volume.shape//side)
        cell = np.floor(surface.reshape(-1,3)[:,::-1]/side).astype(int)
        low = cell.min(0)
        grid = np.zeros(cell.max(0)-low+1,bool)
        grid[tuple((cell-low).T)] = True
        k = int(np.ceil(reach/side))
        grid = ndi.maximum_filter(np.pad(grid,k),2*k+1)
        cubes = np.argwhere(grid)+low-k
        cubes = cubes[((cubes>=0)&(cubes<self.count)).all(1)]
        if not len(cubes):
            raise Unusable("outside the volume")
        if len(cubes)*(side+1)**3>self.LIMIT:
            raise Unusable("size")
        self.low = cubes.min(0)
        self.table = np.full(cubes.max(0)-self.low+1,-1)
        self.table[tuple((cubes-self.low).T)] = np.arange(len(cubes))
        # Cubes are stacked along the first axis. One extra layer per cube keeps all
        # eight corners of a sample inside the same cube.
        self.data = np.zeros((len(cubes)*(side+1),side+1,side+1),np.uint8)
        jobs = {}
        for i,c in enumerate(cubes):
            lo = c*side
            hi = np.minimum(lo+side+1,volume.shape)
            a,b = lo//volume.chunk,(hi-1)//volume.chunk
            for key in np.ndindex(*(b-a+1)):
                jobs.setdefault(tuple(int(v) for v in a+key),[]).append((i,lo,hi))
        volume.fetch(jobs)
        view = self.data.reshape(-1,side+1,side+1,side+1)
        for key,parts in jobs.items():
            chunk = volume.read(key)
            if chunk is None:
                continue
            origin = np.array(key)*volume.chunk
            for i,lo,hi in parts:
                a,b = np.maximum(lo,origin),np.minimum(hi,origin+volume.chunk)
                view[(i,*map(slice,a-lo,b-lo))] = chunk[tuple(map(slice,a-origin,b-origin))]

    def sample(self,xyz):
        """Trilinear interpolation at XYZ. Points outside the kept region read as zero."""
        side = self.SIDE
        q = xyz[...,::-1].reshape(-1,3).astype(float)
        cube = np.floor(q/side).astype(np.int64)
        q -= cube*side
        cube -= self.low
        inside = ((cube>=0)&(cube<self.table.shape)).all(1)
        slot = np.full(len(q),-1)
        slot[inside] = self.table[tuple(cube[inside].T)]
        q[:,0] += slot*(side+1)
        q[slot<0] = -9
        out = ndi.map_coordinates(self.data,q.T,output=np.float32,order=1,mode="constant",prefilter=False)
        return out.reshape(xyz.shape[:-1])
