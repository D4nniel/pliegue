# How the guided fill was measured

Part of a published trace is hidden, a program fills it, and the fill is compared with what was hidden. There are 128 such test gaps in 13 surfaces of nine scrolls. Each is a disc of about 440 nodes, a little over 4 mm across. Real holes have no answer to compare with, so they are checked [in other ways](#real-holes).

## The gaps

| Set | Surfaces | Gaps | Role |
| --- | --- | ---: | --- |
| PHerc0814 | The four traces and punched copies published with [VC3D pull request 2790](https://github.com/ScrollPrize/villa/pull/2790) | 80 | Development |
| First pick | One surface each of PHerc0139, 0500P2, 0800, 0841 and 1447 | 27 | Development, after a first blind test |
| Second pick | One surface each of PHerc0211, 0306B and 0343, and another one of 0500P2 | 21 | Blind test |

[blind.py](blind.py) made both picks at random from the published surfaces, and [blind.json](blind.json) records them. Each pick was committed before the version under test had filled any of its gaps.

1. The first version was tested on the first pick, [commit 9cb4577](https://github.com/D4nniel/pliegue/commit/9cb4577). It left 5 of 27 gaps open and lost accuracy in others ([first.csv](first.csv)), because many published traces run a few voxels beside the predicted sheet. The second version measures that distance and keeps it. Those 27 gaps count as development data since.
2. The second version was tested on the second pick, [commit e3ac0db](https://github.com/D4nniel/pliegue/commit/e3ac0db). This is the blind test in the tables. The older [small-gap experiments](SMALL_GAPS.md) used some of the same surfaces, the guided fill did not.
3. After that test, a hole is no longer left open for a single long edge, but only when more than 1% of its edges or cells are torn or folded. This changed none of the 128 results.

## VC3D

VC3D is the Windows release 54e1f07 of 25 December 2026, run as `vc_grow_seg_from_seed --resume … --inpaint` with the parameters and normal grids given in the pull request. My runs agree with its published figures for the error across the sheet.

| Trace | Published | My run | Guided fill |
| --- | ---: | ---: | ---: |
| 20250925161630 | 1.53 | 1.55 | 1.35 |
| 20250930083742 | 2.42 | 2.42 | 1.35 |
| 20251001060526 | 2.86 | 3.04 | 1.42 |
| 20250926051122 | 4.54 | not run | 1.51 |

VC3D streams up to 1.3 GB of normal grids per gap on these scrolls. To stay within a download limit, I ran it on three of the four PHerc0814 traces and on as many of the picked gaps as `vc3d` in blind.json had fixed beforehand, 60 and 23 gaps. It left three of them open, one in PHerc0814 and two in PHerc0500P2. In the latter two my test window gave it too little margin, which is not a fault of VC3D. The comparison only counts gaps that both programs closed.

## The measures

All lengths are in voxels, 8.64 µm for PHerc0306B, 0343, 0800 and 1447 and 9.36 µm for the others.

- **Across the sheet**: distance between a filled node and the hidden one along the normal of the original trace. This tells whether the fill is on the right sheet.
- **Over 4**: share of nodes more than 4 voxels off across the sheet.
- **Position**: distance in space. It also counts sliding along the sheet, which matters less.
- **On a sheet**: the same measures, only for the nodes where the original trace itself lies within two voxels of a predicted sheet. Some published traces cut straight across places where the scan shows the sheet going elsewhere, and a fill that follows the sheet is then counted as wrong. I added this measure after seeing the guided results of the blind test and before any result of VC3D there.

[wide.csv](wide.csv) has one row per gap and method. `rim` is the interpolation from the rim alone, with which the guided fill starts.

![Error of every gap closed by both programs. Points below the line are closer with the guided fill.](wide.svg)

### Gaps closed by both, VC3D / guided fill

| Surface | Gaps | Across, rms | Over 4 | Position, rms | On a sheet: across, rms | Over 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20250925161630 | 20 | 1.55 / 1.35 | 3.8% / 2.3% | 1.87 / 1.42 | 1.43 / 1.24 | 2.9% / 1.8% |
| 20250930083742 | 20 | 2.42 / 1.35 | 6.4% / 2.0% | 6.51 / 3.08 | 2.24 / 1.26 | 5.5% / 1.4% |
| 20251001060526 | 19 | 3.04 / 1.42 | 12.3% / 2.5% | 7.44 / 3.56 | 2.97 / 1.33 | 11.6% / 2.0% |
| **PHerc0814** | 59 | 2.40 / 1.37 | 7.4% / 2.3% | 5.78 / 2.82 | 2.29 / 1.27 | 6.6% / 1.7% |
| PHerc0500P2, **first pick** | 4 | 2.46 / 2.16 | 6.3% / 4.9% | 2.61 / 2.23 | 1.97 / 1.81 | 1.5% / 2.5% |
| PHerc0211 | 4 | 6.49 / 3.31 | 28.4% / 14.7% | 9.65 / 3.47 | 4.45 / 2.68 | 16.0% / 6.9% |
| PHerc0306B | 6 | 1.16 / 1.64 | 2.6% / 3.3% | 1.36 / 1.88 | 0.94 / 0.86 | 1.9% / 0.6% |
| PHerc0343 | 1 | 5.95 / 5.16 | 37.9% / 28.6% | 6.32 / 5.28 | 5.62 / 4.72 | 33.2% / 23.4% |
| PHerc0500P2, second surface | 6 | 3.88 / 3.43 | 19.1% / 11.4% | 4.02 / 3.52 | 1.71 / 1.34 | 1.3% / 0.8% |
| **Blind test** | 17 | 4.22 / 3.04 | 16.6% / 10.3% | 5.53 / 3.18 | 2.74 / 1.95 | 6.7% / 3.4% |

One gap weighs a lot in the blind test, 31-74 in PHerc0211, where VC3D was 11.8 voxels off and the guided fill 3.6. Without it the two are nearly level, 3.18 and 3.00. The median gap was 2.02 and 1.87.

Position errors along the sheet are large where the grid itself is uneven. In the last three traces of PHerc0814 and in PHerc1447 the spacing varies between 15 and 27 voxels instead of an even 20. There the guided fill slides 3 to 5 voxels along the sheet. VC3D slides 6 to 7 in the two of these traces it filled.

### All gaps, guided fill

| Surface | Gaps | Across, rms | Over 4 | Position, rms | On a sheet: across, rms | Over 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20250925161630 | 20 | 1.35 | 2.3% | 1.42 | 1.24 | 1.8% |
| 20250930083742 | 20 | 1.35 | 2.0% | 3.08 | 1.26 | 1.4% |
| 20251001060526 | 20 | 1.41 | 2.4% | 3.77 | 1.31 | 1.9% |
| 20250926051122 | 20 | 1.51 | 3.0% | 3.44 | 1.40 | 2.3% |
| **PHerc0814** | 80 | 1.41 | 2.4% | 3.06 | 1.30 | 1.8% |
| PHerc0139 | 6 | 1.57 | 2.6% | 1.64 | 1.37 | 1.1% |
| PHerc0500P2 | 6 | 2.25 | 6.0% | 2.32 | 1.84 | 2.9% |
| PHerc0800 | 3 | 1.54 | 2.0% | 1.57 | 1.46 | 1.6% |
| PHerc0841 | 6 | 2.58 | 12.4% | 2.76 | 1.72 | 2.4% |
| PHerc1447 | 6 | 2.25 | 7.9% | 5.38 | 1.74 | 4.1% |
| **First pick** | 27 | 2.13 | 6.6% | 3.20 | 1.64 | 2.4% |
| PHerc0211 | 4 | 3.31 | 14.7% | 3.47 | 2.68 | 6.9% |
| PHerc0306B | 6 | 1.64 | 3.3% | 1.88 | 0.86 | 0.6% |
| PHerc0343 | 5 | 6.83 | 30.7% | 7.81 | 5.11 | 20.0% |
| PHerc0500P2, second surface | 6 | 3.43 | 11.4% | 3.52 | 1.34 | 0.8% |
| **Blind test** | 21 | 4.16 | 14.3% | 4.62 | 2.81 | 6.2% |

These figures include every fill. In use, `pliegue.py` would have left one of the 128 gaps open, 89-81 in PHerc0343, because the trace around it does not follow the prediction. There the fill was 12.5 voxels off.

## The other blind surfaces

![XY slices of one gap each in PHerc0306B, PHerc0343 and PHerc0500P2.](blind_slices.jpg)

Again, each row is the gap where the two fills differ most.

- **PHerc0306B** is the surface where VC3D wins. Most of its gaps are easy, and there the guided fill adds some noise, 0.3 voxels at most. In 96-93 it follows a bulge of the predicted sheet that the original trace cuts off, or perhaps goes round. The slice does not settle it.
- **PHerc0343** is badly crumpled. In 66-23 both fills follow one sheet and the original trace another. In three other gaps the guided fill was between 1.2 and 5.6 voxels off. The fifth is the one it would leave open.

## Real holes

Three traces of PHerc0814 have 74 closed holes of their own, from 15 to 1,027 nodes. Both programs got the same copies. The guided fill left four holes open, VC3D none. In the other 70, with 9,004 nodes, [natural.py](natural.py) counted the defects of the filled grids. It also [drew](real_holes.jpg) the largest hole of each trace that both closed.

| | VC3D | Guided fill |
| --- | ---: | ---: |
| Folded cells, with a triangle facing away from the surface around it | 225 in 13 holes | 1 in 1 hole |
| Torn edges, under half or over twice the expected length | 462 | 30 |

The guided fill refuses holes with more than 1% of such defects, so a low count is partly by design. The four it left open have 100 folded cells and 585 torn edges in VC3D's version. [natural.csv](natural.csv) lists every hole.

Six of these holes are crossed by another published trace that agrees with the rim. Both fills are about equally far from it, so it does not tell them apart.

## The support map

[support_check.py](support_check.py) compares the brightness of the scan at the surface with that six voxels above and below it. It covers the 57 test gaps and 52 real holes of the same three traces for which I had the surrounding scan.

| Surface | Code 1 | Code 2 | Code 3 |
| --- | ---: | ---: | ---: |
| Original trace, test gaps | 11.0 | | |
| Guided fill, test gaps | 10.0 | 2.5 | 0.4 |
| VC3D, test gaps | 11.6 | 6.1 | −1.5 |
| Guided fill, real holes | 7.6 | 3.6 | −3.7 |
| VC3D, real holes | 5.5 | 4.9 | −5.2 |

Both maps separate papyrus from guesswork. `review_rank` orders the holes by their share of nodes with code 2 or 3. In the test gaps this share follows the real error with a rank correlation of 0.80 in development and 0.73 in the blind test. The one of VC3D reaches 0.92 and 0.74.

## Reproduce it

The commands fetch the data they need, several gigabytes in all, mostly for VC3D and the figures. The figures also need Matplotlib.

```sh
curl -LO https://github.com/daskaersan/villa/releases/download/tracer-inpaint-attachments/punched-inputs.zip
python wide.py inputs work punched-inputs.zip
python wide.py fill work cache
python wide.py table
```

Run VC3D on `punched.tifxyz` of the PHerc0814 traces and on `vc3d-input.tifxyz` of the other surfaces, with one output folder per case inside `vc3d`. Then

```sh
python wide.py score work cache PHerc0211 vc3d work/PHerc0211/vc3d-input.tifxyz vc3d/PHerc0211
python pliegue.py work/20250925161630/punched.tifxyz guided/20250925161630 --prediction … --cache cache
python natural.py work vc3d guided 20250925161630 20250930083742 20251001060526
python natural.py --draw real_holes.jpg work vc3d guided 20250925161630 20250930083742 20251001060526
python support_check.py work cache vc3d guided 20250925161630 20250930083742 20251001060526
python views.py sheet work cache vc3d sheets.jpg PHerc0211:31-74 20251001060526:176-713
python views.py slice work cache vc3d slices.jpg PHerc0211:31-74 20251001060526:176-713
python chart.py
```

`wide.py table` prints the tables above and the figures of the README. `wide.py score` takes the output of any other program in the same way, so the gaps can serve to test further methods. `python -m unittest` runs the checks of the code on synthetic layers.
