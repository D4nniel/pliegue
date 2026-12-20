"""Retrieve a fixed list of public *coordinate grids*, never CT volumes or code."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
BASE = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
SOURCES = {
    "dev_500": "PHerc0500P2/segments/20250716055234-z_dbg_gen_00709_inp_hr/mesh/20250716055234-on-20250526151718-2.215um-t2.tifxyz",
    "dev_211": "PHerc0211/segments/20261028201525-crop1711-lines123-v9/mesh/20261028201525-on-20250821151803-9.362um.tifxyz",
    "dev_139": "PHerc0139/segments/20260206000001-w047_2026020613/mesh/20260206000001-on-20250728140407-9.362um-t2.tifxyz",
    "test_009": "PHerc0009B/segments/20250919125754-auto_grown_20250919055754487_inp_hr/mesh/20250919125754-on-20250521125136-8.64um.tifxyz",
    "test_306": "PHerc0306B/segments/20261028110559-w074own_touchup_V5Rc/mesh/20261028110559-on-20250521133212-8.64um.tifxyz",
    "test_343": "PHerc0343/segments/20261007213123-concat_w047-w048_R5B2_z9500-11000/mesh/20261007213123-on-20250521140437-8.64um.tifxyz",
    "test_841": "PHerc0841/segments/20260220214732-auto_grown_20260220144552896/mesh/20260220214732-on-20250821151531-9.366um.tifxyz",
    "test_500b": "PHerc0500P2/segments/20250716055231-z_dbg_gen_00473_inp_hr/mesh/20250716055231-on-20250526151718-2.215um-t2.tifxyz",
}
PARTS = ("meta.json", "x.tif", "y.tif", "z.tif")
EXTRA = {
    "extra_009": "PHerc0009B/segments/20250919123506-auto_grown_20250919053506178_inp_hr/mesh/20250919123506-on-20250521125136-8.64um.tifxyz",
    "extra_139": "PHerc0139/segments/20260108000000-w041_2026010816/mesh/20260108000000-on-20250728140407-9.362um-t2.tifxyz",
    "extra_841": "PHerc0841/segments/20260220213127-w00/mesh/20260220213127-on-20250821151531-9.366um.tifxyz",
    "extra_500": "PHerc0500P2/segments/20250611171318-z_dbg_gen_00440_inp_hr/mesh/20250611171318-on-20250526151718-2.215um-t2.tifxyz",
}

def get(pair):
    name, part = pair
    folder = ROOT / "inputs" / name
    if not (folder / part).resolve().is_relative_to(ROOT):
        raise ValueError("Unexpected path")
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / part
    if not path.exists():
        url = BASE + (SOURCES | EXTRA)[name] + "/" + part
        with urlopen(url, timeout=20) as r:
            if r.geturl() != url:
                raise ValueError("Unexpected redirect")
            body = r.read(4_000_001)
        if len(body) > 4_000_000 or not body.startswith((b"{", b"II*\x00", b"MM\x00*")):
            raise ValueError(name + "/" + part)
        with path.open("xb") as f:
            f.write(body)
    data = path.read_bytes()
    return name, part, len(data), hashlib.sha256(data).hexdigest()

if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra",action="store_true",help="Download the four additional review meshes only")
    extra = parser.parse_args().extra
    source = EXTRA if extra else SOURCES
    with ThreadPoolExecutor(3) as pool:
        entries = list(pool.map(get, [(k, f) for k in source for f in PARTS]))
    print(len(entries), "files,", sum(x[2] for x in entries), "bytes")
    lock = ROOT / ("extra.lock.json" if extra else "inputs.lock.json")
    if lock.exists() and json.loads(lock.read_text()) != list(map(list,entries)):
        raise SystemExit("Public data changed. Check the input manifest.")
    if not lock.exists():
        lock.write_text(json.dumps(entries, indent=2) + "\n")
