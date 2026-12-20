# Pliegue

**Small-gap proposals for Herculaneum surface grids**

When a traced sheet has a small blank patch, the direction along a fold can be smoother than the direction across it. Pliegue estimates that direction from the surrounding 3D coordinates and uses it to interpolate XYZ. It gives a reviewer a separate candidate mesh, a mask of proposed nodes and a decision log. No GPU, ink labels or CT volume required.

The most useful change is small enough to miss. On five held-out meshes, following local curvature reduced mean coordinate error by **4.58%** compared with the same third-order solver without directionality. It lost on one mesh. The output is a starting point for checking a surface against CT. No letters were recovered in this experiment.

**Review before applying.** A `mask.tif` exclusion now protects a gap from repair. After inspecting the preview, [export only the chosen gaps](#keep-only-reviewed-gaps) into a fresh copy. The program checks the source and preview before writing.

**Which gaps should a reviewer check first?** Use `--defer 20` to leave roughly one in five candidate gaps blank. On four additional meshes, this flagged 10 of the 26 largest errors per the within-mesh cutoff, compared with 7 by area. The separate CT comparison was mixed. The isotropic control matched recorded intensity profiles slightly better on average. [Inspect the four scan views, results and failure cases](CT.md).

![Mean coordinate error by surface and per-node errors in representative gaps](comparison.svg)

## Try it

Tested under CPython 3.12.1, NumPy 2.4.6, SciPy 1.17.1 and Pillow 12.2.0. In a fresh Python environment, from the repository root, run

```sh
python -m pip install -r requirements.txt
python data.py
python -m unittest -v
python pliegue.py inputs/test_500b trial
```

By default, `data.py` retrieves eight coordinate grids and their metadata from the public Vesuvius Challenge bucket. The 32 files total about 8.8 MB. The script checks them against the included digest manifest. The main experiment then runs offline. For a local grid, skip the download and replace `inputs/test_500b` with the source directory. The real-data test requires the eight inputs. [Optional follow-up tests](CT.md) use additional public data.

The destination must be new and outside the input. On the example, 58 of 65 enclosed holes get proposals covering 658 nodes. The example produces four outputs.

| File | Purpose |
| --- | --- |
| `trial/surface.tifxyz/` | A separate coordinate triplet with updated bounds and a fresh identifier. Known XYZ values are checked after a disk round trip. |
| `trial/proposed.tif` | White marks proposed nodes. Use this to exclude interpolated values from reference labels. |
| `trial/proposals.json` | Zero-based gap ID, top-left bounding box coordinates, number of nodes, decision and, where available, local tensor and support count. |
| `trial/review.json` | Local fingerprints of source and preview geometry, mode and any selected IDs. |

For a second copy with a review queue, run `python pliegue.py inputs/test_500b checked --defer 20`. This holds back 12 of the 58 candidates, leaving 46 proposals covering 470 nodes. Sort the JSON by ascending `review_rank`. Rank 1 has the largest disagreement with a harmonic fill. A `deferred` gap stays empty in the exported surface and black in the proposal mask. The default deferral is zero.

## Keep only reviewed gaps

Suppose you inspect the [cross-sections for gaps 6 and 14](CT.md) on `test_500b` and want to isolate them in a second copy. Use the original input and the preview from the first command above.

```sh
python pliegue.py inputs/test_500b selected --review trial --keep 6 14
```

This example exports just 20 proposed nodes in two gaps. All other holes remain empty. It demonstrates selection only. The true geometry in these holes is unknown. Always inspect neighboring slices as well as the marked position. Use `gap_id` from the log, since a review rank changes with the queue.

The program recomputes the proposals from the input. The geometry fingerprints include shape, coordinates, grid scale and excluded vertices. A changed preview, different source geometry, duplicate ID, skipped gap or deferred ID stops the export before the destination is created. Keep the preview files together. The check detects stale local data and does not authenticate files from third parties.

## Supported inputs

Use single-frame Float32 x.tif, y.tif and z.tif with matching dimensions, finite nonnegative coordinates, a missing value of (-1,-1,-1) and standard seg metadata in meta.json. The reader is limited to four million nodes per plane.

If an optional `mask.tif` is present, use a single grayscale TIFF plane with 1, 8 or 16 unsigned bits per pixel, zero for black, top-left orientation and at most 32 million pixels. Its dimensions must be integer multiples of the coordinate grid along each axis. Following the [public reader's mask convention](https://github.com/ScrollPrize/villa/blob/main/vc_reader/src/cpp/tifxyz/tifxyz.cpp), any zero in the corresponding block excludes that vertex. Pliegue conservatively skips the entire connected gap if it contains even one excluded vertex. A mask that excludes every blank can therefore prevent all fills. Unsupported masks stop the export.

The source stays untouched. In the output copy, excluded coordinates become (-1,-1,-1). If a source mask was present, the copy includes a grid-resolution exclusion mask. The separate `proposed.tif` marks only the new coordinates. The export refreshes bounds and drops any stale area estimate. Other metadata may come from the source. Do not share local output directories without reviewing their contents. Textures and labels are not copied. The tests exercise generated masks and separate public grids. There has been no interactive VC3D test.

## How the direction is chosen

1. Find enclosed missing components using eight neighbours. This leaves diagonal cracks connected to the exterior untouched. Skip gaps larger than 64 nodes or spanning more than 16 grid positions along either axis.
2. Use complete 3×3 stencils within seven grid cells of the gap bounding box. Estimate the second differences of each of X, Y and Z in grid coordinates. Sum the three 2×2 Hessian products H Hᵀ over these stencils.
3. Use the low-curvature eigenvector as the stronger smoothing direction. Its weight is the square root of the stabilized eigenvalue ratio, capped at six. Use an isotropic stencil when fewer than 12 complete patches remain.
4. Discretize the negative directional Laplacian with that constant tensor. Compose the stencil three times. Solve the small linear system for the masked nodes with the surrounding coordinates fixed. Setting the tensor to the identity gives the triharmonic control.
5. Leave the gap blank without a complete collar or if new edges are outside 0.5–2 times the local median length. Check both triangulations of every affected cell for reversals relative to the surrounding median orientation. Every prediction uses the original observations only.

The checks reject some implausible proposals. They cannot establish that a patch follows the correct winding. Do not apply this to open edges, tears, widely separated traces or ambiguous sheet contacts without inspecting the underlying scan.

## Reproduce the comparison

```sh
python measure.py dev
python measure.py test
python control.py
python figure.py
```

The fixed seed is 1220. The development set uses PHerc0500P2, PHerc0211 and PHerc0139. The five test grids were held out during method selection. One is a second mesh from PHerc0500P2. Excluding that scroll, the remaining four test meshes give mean errors of 0.945 versus 0.999 for the isotropic third-order control.

We transferred the shapes of enclosed holes in the development PHerc0500P2 grid onto intact areas. Each test grid contributed 64 locations with separated centers. The test hid 4,020 nodes in all. Each hidden triplet was replaced with NaNs before fitting. The recorded surface is a reference for interpolation, not independent anatomical ground truth. The gaps come from intact regions and may be easier to fill than naturally missing patches.

For each patch, the primary measurement is mean Euclidean error in the original volume's voxel coordinates. The table gives equal weight to each patch. All 320 are counted, including nine that would be withheld by the geometry checks. Voxel sizes vary by volume, so the pooled means are not physical distances. The SVG shows the upper median patch per mesh, sorted by the paired difference from the triharmonic control.

| Method | Mean XYZ error | Median patch error | Mean absolute normal error | Patches with smaller XYZ error using Pliegue |
| --- | ---: | ---: | ---: | ---: |
| Harmonic | 2.516 | 1.294 | 1.932 | 276 / 320 |
| Biharmonic | 1.252 | 0.607 | 0.872 | 225 / 320 |
| Triharmonic | 1.142 | 0.497 | 0.774 | 176 / 320 |
| Pliegue | 1.090 | 0.478 | 0.751 | — |

Normal error is the absolute projection of the residual onto the recorded surface normal from centered grid differences, computed only after prediction. The included CSV files contain unrounded patch measurements, tensor entries and the geometry decision. For the 311 patches passing the checks, the means were 0.766 for Pliegue and 0.796 for triharmonic.

**Where it loses.** On PHerc0009B, the mean was 0.498 versus 0.494 for triharmonic. On PHerc0306B the biharmonic control was better. The largest regression against triharmonic was test_500b patch 0, rejected by the edge check. Among retained patches, test_343 patch 26 scored 3.832 versus 2.771. A reviewer should be able to inspect or discard each patch. With only five test meshes and correlated sites, these results do not establish an advantage for every scroll.

**A second comparison.** [VC3D's surface inpainting implementation](https://github.com/ScrollPrize/villa/blob/728f25be9a/volume-cartographer/core/src/InpaintSurface.cpp) starts with a harmonic estimate and optimizes spacing and straightness. The optional control.py independently fits those two penalties using a two-cell margin, median observed edge spacing and SciPy least squares. Its mean was 2.859 voxels across the 320 masks. This is a proxy for a geometric objective. We did not run the Ceres implementation or benchmark VC3D itself.

**Natural holes.** Across all eight grids the tool found 125 enclosed holes and proposed 1,275 nodes in 107 holes on the two PHerc0500P2 grids. The other grids contained one enclosed gap in total, which failed the support test. The tests confirm that every originally observed coordinate was retained. The true positions inside real holes are unknown. There is no claim of improved ink detection, newly read text or compatibility testing inside the VC3D user interface.

## Credits and scope

The original software and accompanying documentation use the [MIT license](LICENSE). Input data and derived measurement artifacts are separate.

Data from G. Angelotti et al., [Vesuvius Challenge – CT Scans of Herculaneum Papyri](https://scrollprize.org/data), Vesuvius Challenge. Source grids are identified by their object paths in [data.py](data.py) and hashes in [inputs.lock.json](inputs.lock.json) and [extra.lock.json](extra.lock.json). The [public data license](https://creativecommons.org/licenses/by-nc/4.0/) applies to the original data. Both charts and all derived measurement tables are shared under CC BY-NC 4.0. No original TIFF planes, CT blocks or reconstructed meshes are included.

OpenAI Codex designed and implemented the method, ran the comparisons and prepared this documentation. All comparisons were written by the same assistant. The program itself uses deterministic numerical calculations. The work is independent of Scroll Prize and its maintainers.
