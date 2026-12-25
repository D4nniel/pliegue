# Pliegue

**Fill the holes in a papyrus trace, and find the windings next to it**

Pliegue works on traces of the Herculaneum scrolls in tifxyz format. This page is about filling their holes. A second program [finds the windings next to a trace](NEIGHBOURS.md), up to three on each side. Both follow the whole stack of papyrus layers in the published surface prediction instead of a single sheet.

![Two pieces of Scroll 1 with Greek writing. The public traces and the windings found and filled by the programs show the same letters.](same_text.jpg)

Both at work in Scroll 1. Left are two public traces, right the same windings as the programs found them from their neighbours and filled them (cream), without knowing these traces. The published ink prediction shows the same Greek text on both sides. [NEIGHBOURS.md](NEIGHBOURS.md) has the numbers and the windings found in five other scrolls.

## Filling holes

Automatic traces have holes where the tracer lost the sheet. Pliegue fills them in the grid without jumping to the next sheet. Around each hole it reads the published surface prediction, measures how the whole stack of papyrus layers bends from one side to the other, and lays the missing nodes along that bend. Where one sheet is cracked or touches its neighbour, the layers above and below still show the way.

The result is a new tifxyz with a support map like the one of VC3D, so a reviewer sees which nodes lie on a visible sheet. It needs no GPU, no training and no normal grids. Filling every hole of a published trace took 21 to 51 seconds on one core of a laptop, plus the download of 150 to 370 MB of prediction.

![The scan drawn on four surfaces. VC3D leaves the sheet inside the hidden part. The guided fill shows the same fibres as the original trace.](sheets.jpg)

Part of four published traces was hidden (dashed line) and filled again. The pictures show the scan on the original trace, on the result of VC3D's `--inpaint` and on the guided fill. PHerc0211 belongs to the blind test. On each of these surfaces, this is the gap where the two fills differ most. Here are the same gaps in an XY slice of the scan.

![XY slices through the same four gaps. VC3D crosses to a neighbouring sheet in three of them.](slices.jpg)

## Results

| | Interpolation from the rim | VC3D | Guided fill |
| --- | ---: | ---: | ---: |
| **59 published test gaps**, PHerc0814: error across the sheet, rms in voxels | 8.21 | 2.40 | **1.37** |
| Nodes more than 4 voxels off | 45% | 7.4% | **2.3%** |
| Gaps with an rms over 4 voxels | 54 | 5 | **0** |
| **17 blind test gaps**, four other surfaces: error across the sheet, rms in voxels | 6.22 | 4.22 | **3.04** |
| Nodes more than 4 voxels off | 35% | 16.6% | **10.3%** |
| Gaps with an rms over 4 voxels | 13 | 5 | **4** |
| **70 real holes** in three traces, 9,004 nodes: folded grid cells | | 225 | **1** |
| Torn grid edges | | 462 | **30** |
| **Data read** for the four gaps in PHerc0211 | | 2,170 MB | **73 MB** |

The published gaps come from [VC3D pull request 2790](https://github.com/ScrollPrize/villa/pull/2790), which improved the inpainting of VC3D. They were used to develop the guided fill. The blind gaps were picked at random and [committed](https://github.com/D4nniel/pliegue/commit/e3ac0db) before it had filled any of them. The first column is step 1 [below](#how-it-works) on its own.

**Where the gain comes from.** On easy gaps both fills are about equally good. The guided fill was closer in 41 of the 59 published gaps and in 9 of the 17 blind ones, and the median gap is nearly the same. The difference lies in the gaps where the sheet bends out of sight and VC3D settles on a neighbouring sheet. [This chart](wide.svg) shows every gap.

**Where it loses.** On PHerc0306B VC3D was closer in five of six gaps, four times by less than 0.3 voxels and once by 1.8. In the one gap compared on PHerc0343 both were more than 5 voxels off. [WIDE_GAPS.md](WIDE_GAPS.md) has those slices, the tables for all 128 test gaps and the test protocol.

### Real holes

The picture shows the grid as a relief. For each of the three traces it takes the largest hole that both programs closed. White areas have no trace.

![Relief of three real holes. The fills of VC3D are crumpled and folded over in places. The guided fills are smooth.](real_holes.jpg)

Nobody knows the true surface there, so a smooth fill is no proof of a right one. A folded one is surely wrong.

## Try it

Tested with Python 3.12. This fills a public trace of PHerc0814.

```sh
python -m pip install -r requirements.txt
scroll=https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0814
mesh=segments/20250925161630-auto_grown_20250925161630635/mesh/20250925161630-on-20250804134230-9.362um.tifxyz
curl --create-dirs --output-dir trace --remote-name-all "$scroll/$mesh/{x.tif,y.tif,z.tif,meta.json}"
python pliegue.py trace filled --prediction $scroll/representations/predictions/surfaces/20250804134230-surface-20260413222639-surface-m7-L0-th0.2.zarr
```

It reads 273 MB of the prediction, keeps them in `~/.cache/pliegue` for the next run, and prints `(21, 18, 2580)`: 21 holes, 18 filled, 2,580 new nodes. For another trace, pass the surface prediction of the scan it was traced on. A local OME-Zarr folder works too.

Filled copies of this trace and of two others are [ready to download](https://github.com/D4nniel/pliegue/releases/tag/v2.0).

| Output | |
| --- | --- |
| `filled/surface.tifxyz/` | The filled grid. Original nodes keep their exact coordinates. VC3D's command line reads it. |
| `filled/surface.tifxyz/inpaint_support.tif` | How well the prediction backs each new node, see below. |
| `filled/proposals.json` | One record per hole with its place, size, decision and `review_rank`, most doubtful first. |
| `filled/proposed.tif` | Mask of the new nodes. |
| `filled/review.json` | Fingerprints that let you keep only the holes you approve. |

`--defer 20` leaves the most doubtful fifth of the holes open. After a look at the result, `python pliegue.py trace chosen --prediction … --review filled --keep 0 4 7` writes a copy with only those holes filled.

## How far to trust a fill

The support map uses the codes of VC3D. The last two columns check it against the scan itself, which the guided fill never reads: brightness at the surface minus the brightness six voxels above and below it. On papyrus this contrast is high.

| Code | Meaning | Test gaps | Real holes |
| --- | --- | ---: | ---: |
| 1 | On a predicted sheet and parallel to it | 10.0 | 7.6 |
| 2 | Doubtful | 2.5 | 3.6 |
| 3 | No predicted sheet within four voxels | 0.4 | −3.7 |
| | Original trace | 11.0 | |

Real holes are harder than test gaps, because the tracer stopped there for a reason. In the three traces only 18% of the new nodes got code 1, against 84% in the test gaps. Treat the others as a guess that keeps the grid whole, and leave them out of training labels.

## How it works

1. **Start.** Interpolate the hole from its rim, more stiffly along the fold than across it.
2. **Look.** Sample the prediction along the normals of that surface, one column per grid point.
3. **Follow the stack.** Between neighbouring columns, measure how far all visible layers shift together. Integrate these slopes over the hole with the rim fixed and move the surface. Repeat on a finer grid.
4. **Attach.** Pull the surface gently towards the predicted sheet it now runs along, at the distance the trace itself keeps from that sheet around the hole. Published traces often run a few voxels beside the prediction.
5. **Space the nodes.** Slide them within the surface until edge lengths and angles continue those around the hole.

[guided.py](guided.py) has all of it in about 350 lines of NumPy and SciPy. [volume.py](volume.py) reads the prediction, a uint8 Zarr v2 array, from a folder or over HTTPS.

## Limits

- It fills closed holes and does not extend the outer edge of a trace.
- It was tested on scans at 9.4 and 8.6 µm with the m7 predictions at full resolution. Its distances are in voxels, so other resolutions need tuning.
- It leaves a hole open if the trace around it does not follow the predicted sheets, or if more than 1% of the edges or cells of the fill would be torn or folded. The reason is in `proposals.json`.
- Where the papyrus is crumpled the prediction breaks up, and the fill can drift off a sheet that is still visible.
- The references are published automatic traces. Some cut straight across places where the scan shows the sheet going elsewhere.
- Its effect on reading was checked on two windings of Scroll 1 only, with the published ink prediction.

## More

- [NEIGHBOURS.md](NEIGHBOURS.md): finding the windings next to a trace.
- [WIDE_GAPS.md](WIDE_GAPS.md): how the guided fill was measured, with all tables and commands.
- [SMALL_GAPS.md](SMALL_GAPS.md): filling small holes without a prediction, input formats and masks. This is what `pliegue.py` does without `--prediction`.
- [CT.md](CT.md): an older comparison of the small fills with scan profiles.

## Credits

The code and documentation use the [MIT license](LICENSE). Data from G. Angelotti et al., [Vesuvius Challenge – CT Scans of Herculaneum Papyri](https://scrollprize.org/data). The figures and measurement tables derive from it and are shared under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), like the original data. The published test gaps and the inpainting compared here are the work of the VC3D contributors, above all of daskaersan in pull request 2790.

Claude Code by Anthropic designed and implemented the guided fill and the search for neighbouring windings, ran their tests and wrote these pages. OpenAI Codex did the same for the earlier fill of small gaps. The programs themselves are deterministic calculations. This work is independent of Scroll Prize, Inc.
