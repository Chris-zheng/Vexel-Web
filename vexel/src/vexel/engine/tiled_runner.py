"""Out-of-core 2D and 3D tiled instance segmentation with cross-halo Union-Find stitching (M1.2).

Enables arbitrary-size 2D images (>100 MP SEM mosaics / WSI) and 3D confocal Z-stacks to be
segmented tile-by-tile with bounded RAM while guaranteeing that objects straddling tile
boundaries are merged seamlessly into a single global instance ID instead of being cut in half.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[int, int] = {}

    def add(self, x: int) -> None:
        if x not in self.parent:
            self.parent[x] = x

    def find(self, x: int) -> int:
        r = x
        while self.parent.get(r, r) != r:
            r = self.parent[r]
        cur = x
        while self.parent.get(cur, cur) != r:
            nxt = self.parent[cur]
            self.parent[cur] = r
            cur = nxt
        return r

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _tile_intervals(length: int, tile: int, overlap: int) -> list[tuple[int, int, int, int]]:
    """Return ``[(start, stop, core_start, core_stop), ...]`` tiling ``[0, length)``."""
    if length <= tile:
        return [(0, length, 0, length)]
    step = max(1, tile - overlap)
    starts = list(range(0, max(1, length - tile), step))
    last = length - tile
    if not starts or starts[-1] != last:
        starts.append(last)

    out: list[tuple[int, int, int, int]] = []
    for i, s in enumerate(starts):
        e = min(length, s + tile)
        cs = 0 if i == 0 else (starts[i - 1] + tile + s) // 2
        ce = length if i == len(starts) - 1 else (s + tile + starts[i + 1]) // 2
        out.append((s, e, cs, ce))
    return out


def _pair_overlap(a: np.ndarray, b: np.ndarray, *, iou_threshold: float, contain_threshold: float) -> list[tuple[int, int]]:
    """Find label pairs ``(la, lb)`` across two overlapping tile predictions that belong to the same object."""
    m = (a > 0) & (b > 0)
    if not m.any():
        return []
    la = a[m].astype(np.int64)
    lb = b[m].astype(np.int64)
    k = int(lb.max()) + 1
    codes, inter = np.unique(la * k + lb, return_counts=True)
    ua, ub = codes // k, codes % k
    area_a = np.bincount(a[a > 0].ravel())
    area_b = np.bincount(b[b > 0].ravel())
    pairs: list[tuple[int, int]] = []
    for x, y, cnt in zip(ua.tolist(), ub.tolist(), inter.tolist()):
        aa = int(area_a[x]) if x < len(area_a) else cnt
        ab = int(area_b[y]) if y < len(area_b) else cnt
        iou = cnt / max(aa + ab - cnt, 1)
        contain = cnt / max(min(aa, ab), 1)
        if iou >= iou_threshold or contain >= contain_threshold:
            pairs.append((int(x), int(y)))
    return pairs


def _relabel_with_uf(out: np.ndarray, uf: _UnionFind, max_id: int) -> np.ndarray:
    if max_id == 0:
        return out
    lut = np.zeros(max_id + 1, dtype=np.int32)
    root_to_seq: dict[int, int] = {}
    nxt = 1
    for gid in range(1, max_id + 1):
        if gid not in uf.parent:
            continue
        root = uf.find(gid)
        if root not in root_to_seq:
            root_to_seq[root] = nxt
            nxt += 1
        lut[gid] = root_to_seq[root]
    return lut[out].astype(np.int32)


def tiled_segment_2d(
    image: Any,
    segment_tile: Callable[[np.ndarray], np.ndarray],
    *,
    tile_size: int = 512,
    overlap: int = 64,
    iou_threshold: float = 0.3,
    contain_threshold: float = 0.5,
) -> np.ndarray:
    """Run ``segment_tile(patch) -> int32 labels`` over a large 2D array (NumPy / Dask / Zarr)
    and stitch instances seamlessly across tile overlaps via Union-Find."""
    h, w = int(image.shape[0]), int(image.shape[1])
    if h <= tile_size and w <= tile_size:
        return np.asarray(segment_tile(np.asarray(image)), dtype=np.int32)

    y_tiles = _tile_intervals(h, tile_size, overlap)
    x_tiles = _tile_intervals(w, tile_size, overlap)
    out = np.zeros((h, w), dtype=np.int32)
    uf = _UnionFind()
    next_id = 1

    # Keep only the active previous row's tiles and the left neighbor tile for overlap matching
    prev_row: dict[int, tuple[int, int, int, int, np.ndarray]] = {}

    for yi, (y0, y1, cy0, cy1) in enumerate(y_tiles):
        cur_row: dict[int, tuple[int, int, int, int, np.ndarray]] = {}
        left_tile: tuple[int, int, int, int, np.ndarray] | None = None

        for xi, (x0, x1, cx0, cx1) in enumerate(x_tiles):
            patch = np.asarray(image[y0:y1, x0:x1])
            local = np.asarray(segment_tile(patch), dtype=np.int32)
            core_slice = local[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0]

            # Assign global provisional IDs only to labels present in the tile's inner core
            core_ids = np.unique(core_slice)
            core_ids = core_ids[core_ids > 0]
            local_to_global = np.zeros(int(local.max()) + 1, dtype=np.int32) if local.size and local.max() > 0 else np.zeros(1, dtype=np.int32)
            for lid in core_ids.tolist():
                local_to_global[lid] = next_id
                uf.add(next_id)
                next_id += 1

            mapped = local_to_global[local]
            out[cy0:cy1, cx0:cx1] = mapped[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0]

            # Match against left neighbor across the horizontal overlap strip
            if left_tile is not None:
                ly0, ly1, lx0, lx1, lmap = left_tile
                ox0, ox1 = max(x0, lx0), min(x1, lx1)
                if ox1 > ox0:
                    a_ov = lmap[:, ox0 - lx0 : ox1 - lx0]
                    b_ov = mapped[:, ox0 - x0 : ox1 - x0]
                    for ga, gb in _pair_overlap(a_ov, b_ov, iou_threshold=iou_threshold, contain_threshold=contain_threshold):
                        uf.union(ga, gb)

            # Match against top neighbor (same column) across the vertical overlap strip
            if xi in prev_row:
                ty0, ty1, tx0, tx1, tmap = prev_row[xi]
                oy0, oy1 = max(y0, ty0), min(y1, ty1)
                if oy1 > oy0:
                    a_ov = tmap[oy0 - ty0 : oy1 - ty0, :]
                    b_ov = mapped[oy0 - y0 : oy1 - y0, :]
                    for ga, gb in _pair_overlap(a_ov, b_ov, iou_threshold=iou_threshold, contain_threshold=contain_threshold):
                        uf.union(ga, gb)

            # Diagonal top-left corner overlap (handles objects sitting right on a 4-tile corner)
            if xi - 1 in prev_row:
                dy0, dy1, dx0, dx1, dmap = prev_row[xi - 1]
                oy0, oy1 = max(y0, dy0), min(y1, dy1)
                ox0, ox1 = max(x0, dx0), min(x1, dx1)
                if oy1 > oy0 and ox1 > ox0:
                    a_ov = dmap[oy0 - dy0 : oy1 - dy0, ox0 - dx0 : ox1 - dx0]
                    b_ov = mapped[oy0 - y0 : oy1 - y0, ox0 - x0 : ox1 - x0]
                    for ga, gb in _pair_overlap(a_ov, b_ov, iou_threshold=iou_threshold, contain_threshold=contain_threshold):
                        uf.union(ga, gb)

            left_tile = (y0, y1, x0, x1, mapped)
            cur_row[xi] = (y0, y1, x0, x1, mapped)
        prev_row = cur_row

    return _relabel_with_uf(out, uf, next_id - 1)


def tiled_segment_3d(
    volume: Any,
    segment_block: Callable[[np.ndarray], np.ndarray],
    *,
    tile_xy: int = 512,
    tile_z: int = 32,
    overlap_xy: int = 48,
    overlap_z: int = 4,
    iou_threshold: float = 0.25,
    contain_threshold: float = 0.5,
) -> np.ndarray:
    """Out-of-core 3D block segmentation ``(Z, Y, X)`` with cross-halo Union-Find instance merging."""
    nz, ny, nx = int(volume.shape[0]), int(volume.shape[1]), int(volume.shape[2])
    if nz <= tile_z and ny <= tile_xy and nx <= tile_xy:
        return np.asarray(segment_block(np.asarray(volume)), dtype=np.int32)

    z_tiles = _tile_intervals(nz, tile_z, overlap_z)
    y_tiles = _tile_intervals(ny, tile_xy, overlap_xy)
    x_tiles = _tile_intervals(nx, tile_xy, overlap_xy)
    out = np.zeros((nz, ny, nx), dtype=np.int32)
    uf = _UnionFind()
    next_id = 1

    prev_slab: dict[tuple[int, int], tuple[int, int, int, int, int, int, np.ndarray]] = {}
    for zi, (z0, z1, cz0, cz1) in enumerate(z_tiles):
        cur_slab: dict[tuple[int, int], tuple[int, int, int, int, int, int, np.ndarray]] = {}
        for yi, (y0, y1, cy0, cy1) in enumerate(y_tiles):
            for xi, (x0, x1, cx0, cx1) in enumerate(x_tiles):
                block = np.asarray(volume[z0:z1, y0:y1, x0:x1])
                local = np.asarray(segment_block(block), dtype=np.int32)
                core_slice = local[cz0 - z0 : cz1 - z0, cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0]
                core_ids = np.unique(core_slice)
                core_ids = core_ids[core_ids > 0]
                l2g = np.zeros(int(local.max()) + 1, dtype=np.int32) if local.size and local.max() > 0 else np.zeros(1, dtype=np.int32)
                for lid in core_ids.tolist():
                    l2g[lid] = next_id
                    uf.add(next_id)
                    next_id += 1
                mapped = l2g[local]
                out[cz0:cz1, cy0:cy1, cx0:cx1] = mapped[cz0 - z0 : cz1 - z0, cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0]

                neighbors = []
                if (yi, xi - 1) in cur_slab:
                    neighbors.append(cur_slab[(yi, xi - 1)])
                if (yi - 1, xi) in cur_slab:
                    neighbors.append(cur_slab[(yi - 1, xi)])
                if (yi, xi) in prev_slab:
                    neighbors.append(prev_slab[(yi, xi)])
                for nz0, nz1, ny0, ny1, nx0, nx1, nmap in neighbors:
                    oz0, oz1 = max(z0, nz0), min(z1, nz1)
                    oy0, oy1 = max(y0, ny0), min(y1, ny1)
                    ox0, ox1 = max(x0, nx0), min(x1, nx1)
                    if oz1 > oz0 and oy1 > oy0 and ox1 > ox0:
                        a_ov = nmap[oz0 - nz0 : oz1 - nz0, oy0 - ny0 : oy1 - ny0, ox0 - nx0 : ox1 - nx0]
                        b_ov = mapped[oz0 - z0 : oz1 - z0, oy0 - y0 : oy1 - y0, ox0 - x0 : ox1 - x0]
                        for ga, gb in _pair_overlap(a_ov, b_ov, iou_threshold=iou_threshold, contain_threshold=contain_threshold):
                            uf.union(ga, gb)

                cur_slab[(yi, xi)] = (z0, z1, y0, y1, x0, x1, mapped)
        prev_slab = cur_slab

    return _relabel_with_uf(out, uf, next_id - 1)
