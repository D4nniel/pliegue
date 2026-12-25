# Which gaps need a second look?

At the bottom of this figure, both methods put the central node of gap 3 in a dark region. Despite their agreement, the sheet might be missing or misaligned there. Inspect adjacent slices and the traced boundary before using any proposed geometry.

![Four XY views of PHerc0500P2. The last estimate falls in a dark region where both profiles are low near zero.](sections.svg)

Each ring marks the proposed node closest to the gap centroid in grid coordinates. The XY view shows the nearest Z slice in 16 grayscale bins over intensities 32–176. Each curve samples 81 locations along the same local normal, centered on its own estimate. The normal comes from the proposed Pliegue surface. The four examples are the first two accepted gaps on each PHerc0500P2 grid with at least six nodes and a 12-voxel margin inside one scan block. Gap numbers index the JSON log from zero. All four passed the 20% review cutoff, including the ambiguous last case. The scan offers context. These natural holes have no reference positions.

## Leave uncertain patches open

Two plausible interpolations can disagree in a tight fold. For each candidate that passes the geometry checks, Pliegue computes a second, harmonic fill using the same observations. The root mean square 3D distance between the two fills, in native voxels, is recorded as `spread`. Within one mesh, rank 1 has the greatest spread. Ties follow component order. This score needs neither CT data nor known answers.

```sh
python pliegue.py inputs/test_500b checked --defer 20
```

For a budget of 20%, the first ceil(0.20 × candidate count) gaps stay empty. Across the two PHerc0500P2 grids this holds back 22 of 107 candidate gaps. The separate output copies contain 85 proposals covering 904 nodes. Every observed coordinate is preserved. The log also lists gaps that failed the initial geometry checks.

## Does the queue flag large errors?

The budget and ranking rule were fixed before testing four additional meshes. The development and original test rows below are retrospective. The extra meshes are different segments of scrolls already represented in the project. They cannot establish performance on an unseen scroll. Each experiment transfers real hole shapes to known positions, one patch at a time. The true XYZ coordinates stay hidden until scoring.

For each mesh, use only candidates that passed the original geometry checks. Mark the worst ceil(0.10 × candidate count) by mean XYZ error. Count how many fall in the review budget. The baseline holds back the same number of patches by descending node count, with ties in patch order. The last two columns give mean XYZ error in native voxels, with equal weight per patch.

| Data | Candidates | Held back | Worst cases flagged by spread | By size | All candidates | Remaining |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Development](dev_review.csv) | 185 | 38 | 11 / 20 | 3 / 20 | 0.537 | 0.415 |
| [Original test](test_review.csv) | 311 | 65 | 23 / 35 | 14 / 35 | 0.766 | 0.542 |
| [Four extra meshes](extra_review.csv) | 238 | 49 | 10 / 26 | 7 / 26 | 0.836 | 0.682 |

The rule missed 16 of 26 high-error cases on the extra meshes. On extra_009 it found only one of seven, against three by size. On extra_500 it found all six, against two by size. On the original test_500b grid it found just one of seven. The smaller mean after deferral describes the selected subset. No coordinates were improved by ranking alone.

As a separate check, [all 256 additional masks](extra.csv), including 18 rejected by the geometry checks, cover 3,226 hidden nodes. Mean patch XYZ errors were 5.790 for harmonic, 3.011 for biharmonic, 2.783 for triharmonic and 2.699 for Pliegue. Pliegue reduced mean error by 3.03% against triharmonic and won on 135 of 256 patches. Large errors on extra_500 have a strong influence on that average. The four inputs are pinned in [data.py](data.py) and [extra.lock.json](extra.lock.json).

## How well do the CT profiles match?

For each of the five original test grids we took the first five masks in file order whose reference points fit in one 128³ block with a nine-voxel margin. This selects for compact patches away from block boundaries. There was no filtering by contrast or error. The 25 patches contain 227 hidden nodes.

After estimating XYZ, compute the reference normal at each node by centered differences. Sample each method and the reference at 13 offsets from −6 to +6 along that same normal. Trilinearly interpolate 8-bit intensity, then average the absolute intensity differences over nodes and offsets within each patch. Give every patch equal weight. Lower values mean closer profiles.

| Grid | Harmonic | Biharmonic | Triharmonic | Pliegue | Pliegue wins vs. triharmonic |
| --- | ---: | ---: | ---: | ---: | ---: |
| test_009 | 11.127 | 9.058 | 8.703 | 9.395 | 2 / 5 |
| test_306 | 6.199 | 2.198 | 1.562 | 1.897 | 1 / 5 |
| test_343 | 13.913 | 8.889 | 8.889 | 8.105 | 5 / 5 |
| test_841 | 19.357 | 12.815 | 12.654 | 12.867 | 1 / 5 |
| test_500b | 4.288 | 2.167 | 2.041 | 1.906 | 1 / 5 |
| [Mean](ct.csv) | 10.977 | 7.025 | 6.770 | 6.834 | 10 / 25 |

Triharmonic had the lowest average profile error. Pliegue's mean was about 0.95% higher. The 4.58% geometric gain in the [main experiment](SMALL_GAPS.md) does not imply a better CT profile, accurate winding identification, or ink recovery.

## Reproduce

Install the dependencies listed in the [README](README.md). The first two review tables use the included development and test measurements. The extra run downloads about 4.5 MB of mesh inputs. The scan comparison downloads public metadata and 29 blocks, totaling 58 MiB uncompressed. Subsequent runs reuse the local files and verify their digests.

```sh
python data.py
python -m unittest -v
python review_test.py
python data.py --extra
python measure.py extra
python review_test.py --extra
python ct_check.py
python ct_figure.py
```

[ct_check.py](ct_check.py) converts native XYZ to ZYX and divides by the declared scale. PHerc0500P2 uses level 2, a scale factor of four and 8.86 µm per sample. The others use level 0. The loader checks axes, scale, block format and [content digests](ct.lock.json). Blocks stay in the ignored local `ct_cache` folder.

Source data from G. Angelotti et al., [Vesuvius Challenge – CT Scans of Herculaneum Papyri](https://scrollprize.org/data). The figure contains quantized views and sampled profiles. The derived figures and measurements are shared under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The original software uses the [MIT license](LICENSE). OpenAI Codex implemented the follow-up, ran the comparisons and prepared this report.
