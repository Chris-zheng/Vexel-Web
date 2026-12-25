# Large images (>1 GB): why opening and stepping through Z / T is slow, and what was fixed

2026-12-25. Report: opening a large image is very slow, and moving through the z-stack or the time series after that is slow too.

## How it was measured

- Machine: Apple silicon, 18 cores, 64 GB RAM, internal SSD. The files had just been written, so they were in the OS file cache. Numbers here are best case. On a tester laptop (4–8 cores, 16 GB, a slower disk or a network share) expect 3–10× longer, and anything near the RAM size swaps.
- Synthetic OME-TIFFs, uint16, written to a scratch folder (never the repo):

  | file | axes | shape | on disk |
  |---|---|---|---|
  | stack, raw | CZYX | 3 × 50 × 2048 × 2048 | 1.26 GB |
  | stack, zlib | CZYX | same | 0.61 GB (1.26 GB of pixels) |
  | stack, 512² tiles, zstd | CZYX | same | 0.60 GB |
  | stack 2 GB | CZYX | 2 × 120 × 2048 × 2048 | 2.0 GB |
  | stack 4.2 GB (above `STACK_LIMIT`) | CZYX | 2 × 250 × 2048 × 2048 | 4.2 GB |
  | series, zlib | TCZYX | 20 × 2 × 30 × 1024 × 1024 | 1.24 GB |
  | series, raw | TCZYX | 4 × 3 × 50 × 2048 × 2048 | 5.0 GB (1.26 GB per time point) |

- Two public large TIFFs from the local dataset folder: a 1 GB pyramidal 2D OME-TIFF (32768 × 32256, uint8, 6 levels) and a 588 MB ImageJ z-stack (501 × 788 × 1490, uint8).
- CZI, ND2 and LIF were not measured: the dev environment does not have the `fluo-formats` extra and there is no sample file. Those paths are assessed from the code only (below).
- Scripts (scratch only): `io.read` on its own, with phases and peak RSS; the fluo window offscreen (`open_path`, then z steps in 单层 and 正交, the first 三维投影, T steps new and cached, ▶ ticks), with cProfile.

## Where the time and memory go (before)

### Opening (`FluoWindow.open_path`)

1. **`packs/fluo/io.read`**: `np.asarray(vol.data[t])` computes the dask graph over the zarr view of the TIFF, one chunk per page. Every chunk is held, then they are all concatenated, so **peak memory is 2× the time point**. It also goes through dask's and zarr's async machinery for each page.
   - 1.26 GB stack: 0.29 s, peak 2.7 GB.
   - 4.2 GB stack: the whole stack is read only to keep its projection (it is over `STACK_LIMIT` = 3 GB). 0.81 s, **peak 8.6 GB**.
2. **The file's SHA-256** (`content_sha256`, for the audit trail and to offer an earlier result) reads the whole file a second time. This takes 0.48 s for 1.26 GB and **~2 s for a 5 GB time series** whose window only shows one time point. With a cold cache or a slow disk, this is a full extra pass over the file. It is the largest single cost of opening a big time series.
3. **Display**: `composite` (float32, all channels) of the shown picture costs 30–40 ms at 2048². At full resolution it does not scale. On the 1 GB 2D image, **opening took 134 s with a 38 GB peak**:
   - 52 s in `composite` (2 calls).
   - **71 s in `prep_panel._auto_background_radius` → `analysis.adapt` on the full image, on the main thread** (the new ② preview).
   - 23 s more for the preview when ② opens.

   The SEM window opens the same file in 0.03 s, because it shows pyramids through `PyramidViewportController`.
4. Small costs: `auto_range` (already sampled), `channel_qc`, `likely_bit_depth` (`stack.max()`), which is 0.1 s at 1.26 GB.

### Moving through Z

- 单层: 43 ms per step at 3 × 2048² (`composite` 29 ms, `nan_to_num` 9 ms, the plane 3 ms). 正交: 61 ms. This is acceptable for one step. But **every pixel of a slider drag is a step** (`valueChanged` with tracking): on a slower laptop at 150–200 ms a step, the picture lags the handle by seconds and the queued steps keep running after the mouse stops.
- **三维投影 (first time): 5.5 s and +1.7 GB** for the 1.26 GB stack, 2.0 s for the 588 MB stack. `volume.prepare` copies each channel to float32, then runs a full-size `uniform_filter` before shrinking it to 192³.

### Moving through T

- Each new time point is `read(path, timepoint=t)`, synchronous on the main thread. It reopens the file, reads the time point (all its planes, because the analysis image is the projection) and projects it. 1.26 GB time point: **544 ms** (read 315 ms, `show_timepoint` 236 ms). In `show_timepoint`, `_auto_background_radius` → `adapt` runs again for every frame (176 ms), because its cache is keyed by `id(img)`.
- Dragging the T slider reads **every** frame the handle passes.
- **The frame cache holds 16 time points regardless of size**: 16 × 1.26 GB = 20 GB.
- ▶ reads the next frame only when its tick comes, so a tick blocks for the whole read.

### Other readers and modules

- **CZI / ND2 / LIF** (`_read_bioio`): each T step or scene change makes a new `BioImage`, which parses the file's metadata again. That can be seconds for a large multi-scene CZI or LIF. `get_image_data("CZYX", T=t)` then reads the time point in one go. A stack over `STACK_LIMIT` is read whole before it is dropped. Not measured (see above).
- **SEM**: a pyramidal TIFF opens lazily (0.03 s, 0.38 GB). A z-stack TIFF opens as 2D in 2.1 s. SEM is not the problem.
- **液滴** reads videos and image sequences frame by frame. These files were not measured there.

## Options

| option | expected gain | risk / cost | done? |
|---|---|---|---|
| A. Read a time point straight into one array (tifffile decodes only that time point's pages, in parallel, into one buffer; any other reader: `da.store` into one buffer) | read 2–3× faster; peak memory 2× → 1× the time point | an unusual TIFF layout: falls back to the generic path (checked on 7 layouts) | **yes** |
| B. Project a stack over `STACK_LIMIT` a few planes at a time | 4.2 GB stack: 8.6 GB → 0.46 GB peak | none (same values) | **yes** |
| C. Bound the T cache by bytes (2 GB) as well as by count | 20 GB → ≤ 2 GB + the frame shown | revisiting frames of a huge series reads them again | **yes** |
| D. Slider drags read or draw where the handle rests (T: after 120 ms, or on release; Z: once the queued moves are handled) | a drag no longer queues seconds of work | none for keys, wheel or code: they still update at once | **yes** |
| E. ▶ reads the next frame on a worker thread while this one is shown | tick blocks for show only: 103 ms → 12 ms (1.2 GB series) | one extra frame in memory | **yes** |
| F. 三维投影: average whole pixel blocks a few planes at a time, then fit the small array | 5.5 s → 0.6 s, no float32 copy of the stack | the preview's voxels are sampled on a slightly different grid (display only) | **yes** |
| G. Hash the file in the background: show the image first, then write the audit entry and offer the earlier result when the digest is ready | removes ~0.4 s per GB from opening (5 GB series: 2.0 of 2.5 s) | the "以前分析过" question comes a moment after the picture (dropped if the image was analysed or moved on by then); audit entries made meanwhile wait and keep their order | **yes** (decided 2026-12-25; files of 256 MB or more, 荧光细胞 only) |
| H. Show huge 2D planes at screen resolution (fluo on `PyramidViewportController` as SEM, or a capped display composite with the pixmap scaled) | 1 GB 2D: 134 s / 38 GB → a few seconds | the canvas, the 卷帘, the tiles, export of the view and the overlays all assume full resolution; an architectural change | **yes** (decided 2026-12-25: the SEM pyramid viewport, shared; see H below) |
| I. ② preview: `adapt` on a downsampled copy, cached per file rather than per `id(img)` | 71 s → under a second (1 GB 2D); 176 ms per T step → 0 | the other session's area (`ui/fluo/prep_panel.py`) | **yes** (by the prep session: at most 2048 px a side, radius scaled back, cached per path and picture shape) |
| J. Read a new time point on a worker thread with a progress bar and 停止 (also for opening) | the window never freezes | the window has many synchronous callers (`open_path` returns the result, tests) | later |
| K. bioio: keep the `BioImage` between T steps of the same file and scene; project big stacks from `get_image_dask_data` plane by plane | T step without re-parsing metadata; same memory gain as B | file handles stay open (Windows locks), so it needs a close on image change; cannot be tested without sample files | later (needs sample CZI / LIF) |
| L. Keep integer pixels (`channels` uint16 instead of float32) | 2–4× less memory per image | every analysis takes float32 channels; results must not change | no |
| M. Memory-map uncompressed TIFFs | near-zero open time for raw files | only raw files; Windows keeps the mapping's file locked | no (the fast reads in A already decode into one buffer) |

## What changed

- `SpatialVolume.read_timepoint(t, z=None)` → `(C, Z, Y, X)` ndarray in one allocation. A reader can register a fast path (`_fast_read`). Otherwise `da.store` into one array. `close()` drops the fast path.
- `TiffReader.open` keeps the `TiffFile` open for that fast path, and `close()` closes it as well as the zarr store (Windows locks unchanged: `read` closes the volume once the pixels are in). `_page_reader` maps (t, z) to page numbers. It is used when the series' pages map onto its leading axes, which covers OME, ImageJ hyperstacks, plain multi-page files, RGB and tiled/compressed files. Otherwise the generic path is used.
- `packs/fluo/io.read` uses it. A stack over `STACK_LIMIT` goes through `_stream_projection` (256 MB at a time, the same max / mean / plane values, `stack_dropped` as before).
- `packs/fluo/volume.prepare` bins whole pixel blocks per chunk of planes. The output shape is unchanged.
- `ui/fluo/zstack_controller`: `T_CACHE_BYTES`, `_keep_timepoint`, `_read_ahead` (one worker thread), T drag (`T_DRAG_MS`, `sliderReleased`) and Z drag (`_z_drag`) coalescing.
- Analysis results do not change. The analysis still gets the full-resolution time point, projected as before. Only the 3D view's preview is binned differently.

## After

| case | before | after |
|---|---|---|
| `io.read`, 1.26 GB stack | 0.29 s, peak 2.71 GB | 0.12 s, peak 1.44 GB |
| `io.read`, 1.26 GB stack, zlib / tiled zstd | 0.60 / 0.53 s, 2.75 GB | 0.24 / 0.22 s, 1.56 GB |
| `io.read`, 2 GB stack | 0.45 s, 4.24 GB | 0.22 s, 2.17 GB |
| `io.read`, 4.2 GB stack (projection only) | 0.81 s, **8.60 GB** | 0.31 s, **0.46 GB** |
| `io.read` one time point, 5 GB series | 0.25 s, 2.73 GB | 0.13 s, 1.44 GB |
| window open, 1.26 GB stack | 1.27 s, 2.94 GB | 1.16 s, 2.04 GB; with G: picture after 0.70 s |
| window open, 4.2 GB stack | read alone 0.81 s / 8.6 GB | 2.26 s (1.7 s of it the file hash), 0.99 GB; with G: picture after 0.89 s, digest done at 1.6 s |
| window open, 5 GB series | 2.62 s, 2.94 GB | 2.53 s (≈2 s hash), 2.04 GB; with G: picture after 0.71 s, digest done at 2.0 s |
| window open, 1.2 GB zlib series | 0.79 s | with G: picture after 0.35 s |
| 三维投影 first view, 1.26 GB stack | 5.5 s, → 4.4 GB | 0.63 s, → 2.5 GB |
| 三维投影 first view, 588 MB ImageJ stack | 2.0 s, → 6.5 GB | 0.82 s, → 1.3 GB |
| T step (new frame), 1.26 GB per frame | 544 ms | 139 ms (with I) |
| ▶ tick, 1.2 GB zlib series | 103 ms (a new frame per tick) | 12 ms (read ahead) |
| ▶ tick, 1.26 GB per frame | ~544 ms | 53 ms (read ahead, with I) |
| frames kept, 1.26 GB per frame | up to 16 (20 GB) | ≤ 2 GB + the frame shown |
| T / Z slider drag | one read or draw per position passed | one where the handle rests |
| window open, 1 GB 2D image | 134 s, 38 GB | 48–64 s, 43 GB with I; **2.2 s, 11 GB with H** |

z steps in 单层 / 正交 are unchanged on their own (42 / 61 ms at 3 × 2048²). A faster `composite` with identical output was tried and gained only ~10 %, so it was not kept.

## G: the digest in the background (built)

`engine/provenance.content_sha256_async(path)` works the digest out on a daemon thread, so quitting does not wait for it. A `content_sha256` call for the same file while it runs waits for that thread instead of reading the file again. The 荧光细胞 window (`ui/fluo/opening.FluoOpenMixin`) starts it before reading a file of `DIGEST_AHEAD_BYTES` (256 MB) or more:
- Audit entries made before the digest is known wait in order and are written to that file's trail once it is known (or when the window closes).
- 载入上次分析结果 is asked then, if the same image is still shown with no result.
- Smaller files behave exactly as before.

SEM and 液滴 still digest at open. SEM opens pyramids lazily; 液滴 recordings can be several GB, so they are the next candidate.

## H: huge 2D planes through the shared pyramid viewport (built)

Before H, the 1 GB 2D image (32768 × 32256) still took 48–64 s to open with I done. The profile: `composite` over the whole picture 36 s (two calls), the pixmap from it 17 s, channel QC 6 s, the read 1 s.

What changed:
- `ui/shared/pyramid_canvas` (SEM's controller, already shared) now also serves 荧光细胞:
  - `PyramidImageSource.from_planes` builds a pyramid over an array already in memory without copying it (each level a strided view, exact scales). With `channels=True` the levels are `(C, Y, X)`.
  - `PyramidViewportController` takes a `render` (tile → pixmap), an `origin` and a `parent` item, and leaves the scene rect alone when several share a scene. `set_render` redraws with new colours.
  - `MappedSource` derives tiles (label outlines) and reads a halo around each, so they match the whole picture at full resolution.
  - SEM's use is unchanged.
- `ui/shared/compare.CompareCurtain.set_before_tiles`: the 卷帘's before picture as tiles, clipped left of the line.
- `ui/fluo_canvas.FluoView.set_tiled`: a picture over `TILED_PIXELS` (`PYRAMID_PIXEL_THRESHOLD`, 40 MP) is drawn tile by tile at the level the zoom needs. Tiles are coloured with the same `composite`, and only the tiles on screen are drawn.
  - Cell fills and nucleus outlines are tiles too, under their layer items, so the 叠加层 eye and opacity apply as before. Each cell's colour is worked out once for the whole label image (`label_colours`, in bands of rows: same colours, no whole-image temporaries).
  - The side-by-side view is one controller per tile.
  - The picked cell is drawn as its bounding box only (every size).
  - 导出当前显示的图 renders the whole picture at most `EXPORT_MAX_SIDE` (8192) px a side from the matching level and says so in the status line.
- `ui/fluo/channel_panel._show_tiled` (side by side, ② preview with its 卷帘) and `ui/fluo/prep_panel._prep_source` (the preview's channels and colours, shared with `_prep_picture`).
- Scene coordinates stay full-resolution pixels: clicks, the readout, editing tools, spots and track marks are unchanged.
- The analysis never sees the tiles. A test checks that the same image gives the same segmentation with and without tiles, and that at full resolution the tiled view (picture, outlines, side by side) is pixel-identical to the whole-picture view.

| 1 GB 2D image in 荧光细胞 (1400 × 900 window) | before H | after H |
|---|---|---|
| open until shown | 48–64 s, peak 43.8 GB | **2.2 s, peak 11.2 GB** |
| zoom step (wheel) | redraw of a 1 G-pixel pixmap | 2 ms median, 38 ms worst |
| pan step (300 px, zoomed in) | — | 5 ms |
| display range change (fitted) | ~27 s (one `composite` 18 s + its pixmap 9 s) | 13 ms |
| 导出当前显示的图 | 1 G-pixel PNG (~3 GB image) | 9.6 s, 8192 × 8064 PNG |

What is left of the 11 GB is the image data itself: the read keeps the uint8 plane and its float32 copy (6.6 GB peak, `channels` are float32: L), and `channel_qc` makes float temporaries of the whole plane (+4 GB, 1 s). Both are on the analysis side and unchanged.

Limits:
- Coarser levels take every 2nd/4th/… pixel (as SEM, and as Qt does when it draws a pixmap scaled down), so a single bright pixel can drop out when zoomed far out; zoomed in to 1:1 it is exact.
- 正交 views of a stack with huge planes still composite the mosaic whole.
- The ② preview itself is still computed at full resolution on its thread.
