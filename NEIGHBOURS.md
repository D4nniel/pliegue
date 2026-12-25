# The windings next to a trace

[neighbours.py](neighbours.py) takes one traced winding of a scroll and finds up to three more on each side of it. [join.py](join.py) then joins what two traces find of the same winding, and [pliegue.py](README.md) fills the holes that remain. In blind tests on two scrolls, 93.6% and 95.2% of the nodes it was sure of lay on the right sheet when it looked one winding away. Joined windings reached 98.5%.

It reads the published surface prediction, follows all the sheets around the trace together, and says at every node how sure it is. It needs no GPU, no training and no normal grids. The windings beside a trace take half a minute to four minutes on one core of a laptop, plus the download of 150 to 770 MB of prediction.

![Two pieces of Scroll 1 with Greek writing. The public traces and the windings found by the programs show the same letters.](same_text.jpg)

Two windings of Scroll 1 (PHercParis4) at the end where their writing is clearest, in the published ink prediction. Left are the public traces 5753_-1 and 5753_-2, here called w006 and w005. Right are the same windings as the programs found them without knowing these traces, from w004 and w007, which lie on either side of the two. The cream parts are holes that pliegue.py filled. Where both have papyrus, 97% and 98% of the ink on the public traces is on the right too, and the right side covers 96% and 88% of the two pieces. Each view is 29 mm wide.

## Windings to download

[This release](https://github.com/D4nniel/pliegue/releases/tag/v3.0) has the windings beside nine public traces. PHerc0211, PHerc0306B and PHerc0343 had one public trace each until now. `filled-windings.zip` has the same windings with their closed holes filled, which adds 3% to the nodes.

| Scroll | Public traces | Their area | New area |
| --- | ---: | ---: | ---: |
| PHerc0211 | 1 | 8 cm² | 26 cm² |
| PHerc0306B | 1 | 24 cm² | 68 cm² |
| PHerc0343 | 1 | 8 cm² | 12 cm² |
| PHerc0841 | 3 | 37 cm² | 28 cm² |
| PHerc1447 | 18 | 140 cm² | 91 cm² |
| **Together** | 24 | 216 cm² | **225 cm²** |

New area is what the program was sure of and no public trace of 25 December 2026 covers, with every place counted once. Nobody has checked it by hand. The tests below tell how much of it to expect on the right winding.

![The scan drawn on the only public trace of PHerc0306B and on six windings found beside it. The papyrus fibres run through wherever the program is sure.](windings.jpg)

The only public trace of PHerc0306B and the six windings found beside it, 11 mm wide. The fibres of the papyrus run through where the program is sure. In the doubtful parts, orange and shaded, the surface often cuts across several sheets. They are left out of the result.

![The scan drawn on a public trace and on the same winding as the program found it. Both show the same fibres and the same marks.](same_winding.jpg)

Left, the public trace w060 of PHerc1447. Right, the same winding as the program found it from the traces w058 and w062, two sheets further in and two further out. It had not been given w060. It is sure of 48% of the grid, and 95% of that lies within 8 voxels of the public trace, half the distance between two sheets.

## Blind tests

Some scrolls have consecutive windings that were traced one by one. There the right answer is known. The program started from every third of them and had to find the three on each side.

| | Windings away | Nodes it is sure of | On the right winding | Counting sheets |
| --- | ---: | ---: | ---: | ---: |
| **PHerc0139**, 11 starts | 1 | 73% | **93.6%** | 90.2% |
| | 2 | 66% | **88.7%** | 81.4% |
| | 3 | 52% | **85.4%** | 77.5% |
| **PHercParis4** (Scroll 1), 3 starts | 1 | 67% | **95.2%** | 93.2% |
| | 2 | 63% | **94.6%** | 90.5% |
| | 3 | 50% | **96.0%** | 91.5% |

A node is right if no other traced winding is closer to it than the expected one. The last column is the simplest way to do it, taking the first, second or third predicted sheet beyond the trace on each normal by itself. It is scored at the same nodes.

The two windings between a start and the next one were found twice. This is what join.py makes of them, and what pliegue.py adds when it fills their holes.

| | Windings | Joined | On the right winding | Filled in | On the right winding |
| --- | ---: | ---: | ---: | ---: | ---: |
| **PHerc0139** | 18 | 51% of the nodes | **98.0%** | 5% | **92.5%** |
| **PHercParis4** | 4 | 58% of the nodes | **98.5%** | 4% | **95.8%** |

Each of the 22 joined windings was between 95% and 99% right. The nodes filled in vary more. In 19 windings over 90% of them were right, in the worst 74%.

**How blind it was.** For each scroll the method, the starts and the scoring were committed before the program had seen it, in [3c3e212](https://github.com/D4nniel/pliegue/commit/3c3e212) and [9b64dda](https://github.com/D4nniel/pliegue/commit/9b64dda) for PHerc0139 and in [b6a62f9](https://github.com/D4nniel/pliegue/commit/b6a62f9) for PHercParis4. 9b64dda changed the scoring, because some of the published traces of PHerc0139 repeat each other. By the first version the three numbers for this scroll would be 75%, 69% and 65%. The thresholds of join.py were set on PHerc0139, so for joined windings only PHercParis4 is a blind test. [windings.py](windings.py) has the details.

**Where it does not help.** With the doubtful nodes included it beats counting by 1 to 7 points, and three windings away in PHercParis4 it is 1 point behind.

VC3D has Copy Out and Copy In for the same task. They have not been compared with this program.

## Try it

This finds the windings beside the only public trace of PHerc0211. It was tested with Python 3.12, reads 155 MB of the prediction and then takes about half a minute.

```sh
python -m pip install -r requirements.txt
scroll=https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0211
mesh=segments/20261028201525-crop1711-lines123-v9/mesh/20261028201525-on-20250821151803-9.362um.tifxyz
curl --create-dirs --output-dir trace0211 --remote-name-all "$scroll/$mesh/{x.tif,y.tif,z.tif,meta.json}"
python neighbours.py trace0211 beside0211 --count 3 --prediction $scroll/representations/predictions/surfaces/20250821151803-surface-20260413222639-surface-m7-L0-th0.2.zarr
```

The first line it prints is `out1.tifxyz: 20741 of 22420 nodes, 8060306 square voxels`.

| Output | |
| --- | --- |
| `beside0211/out1.tifxyz/`, `in1.tifxyz/` … | One winding each, on the grid of the trace. *Out* and *in* are the sides VC3D calls so, and its command line reads these files. |
| `margin.tif` in each of them | How much worse the best other surface is at this node. Higher is safer, see below. |
| `beside0211/neighbours.json` | Nodes and area of every winding. |

Doubtful nodes are left out. `--all` keeps them, with a margin of zero. [pliegue.py](README.md) can fill the holes that remain.

Windings between two traces can be found from both sides, if these lie no more than six windings apart. Run neighbours.py on both with `--all` and join the versions. For the winding between w058 and w060 of PHerc1447:

```sh
python join.py w059.tifxyz beside058/out1.tifxyz beside060/in1.tifxyz
```

The result has a `votes.tif` with the number of versions that agree at each node. `--least 2` keeps only the nodes with two votes or more.

## How far to trust a winding

Share of nodes on the right winding in the blind tests:

| | PHerc0139, 1 away | 2 away | 3 away | PHercParis4, 1 away | 2 away | 3 away |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Margin over 4 | 97% | 93% | 90% | 98% | 98% | 99% |
| Margin 3 to 4 | 92% | 87% | 84% | 93% | 93% | 96% |
| Margin 2 to 3 | 84% | 79% | 77% | 85% | 83% | 89% |
| Doubtful | 77% | 65% | 54% | 77% | 63% | 64% |

In the joined windings 98.8% and 98.7% of the nodes with two votes were right, and 92.3% and 96.3% of those with one.

## How it works

1. **Look.** Sample the prediction along the normals of the trace, one column of 161 voxels per grid node.
2. **Compare neighbours.** Between one column and the next, measure how far the stack of layers shifts, at every depth.
3. **Join.** Cut the columns into runs of predicted papyrus. Each shift carries a run onto its continuation, up to twelve nodes away, and votes for joining the two. Two runs in the same column can never be one sheet, so they vote against it. The strongest votes are joined first, and a few wrong ones cannot merge two windings.
4. **Number.** Count the sheets outwards from the trace in every neighbourhood and let each sheet take the number most of its parts agree on.
5. **Lay the surface.** For each winding, find the surface of least cost that follows the runs with its number and moves with the stack where they are broken. The margin is the extra cost of the best surface elsewhere.

Two traces rarely lead to the same mistake. join.py lays all versions of a winding on one grid and keeps a node where most of them agree within three voxels. A node that only one version is sure of needs a margin over 4.

## Limits

- The trace is taken as it is. Where it jumps to another sheet, the windings beside it jump too.
- Around the crumpled edges of a scroll little is left. The windings are pieces of papyrus, not closed turns.
- A patch it is sure of with doubt all around may carry the number of the next winding. Joining removes most of these.
- It reaches 80 voxels to each side, about 0.7 mm. That is three windings where the roll is tight and fewer where it is loose.
- It was tested on scans at 9.4 and 8.6 µm with the m7 predictions, and on their level for 9.6 µm in PHercParis4. Its distances are in voxels.
- It follows the prediction and never looks at the scan itself. The model behind the prediction may have learned from traces of the test scrolls. Elsewhere it may do worse, and the windings with it.

## Reproduce the tests

`python windings.py` prints the commands. They download the published traces and write these tables: [windings.csv](windings.csv) and [windings2.csv](windings2.csv) for the first and second test, [windings_counted.csv](windings_counted.csv) and [windings2_counted.csv](windings2_counted.csv) for counting sheets, [joined.csv](joined.csv) and [joined2.csv](joined2.csv) for the joined windings, [filled.csv](filled.csv) and [filled2.csv](filled2.csv) for the holes filled in them. [windings_view.py](windings_view.py) draws the figures and needs matplotlib. It also prints the shares of ink given above.
