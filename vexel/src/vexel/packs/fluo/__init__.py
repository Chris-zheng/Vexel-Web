"""Fluorescence pack: multichannel fluorescence images of cells (2D widefield and confocal).

- ``io``: read multichannel images into a :class:`~vexel.packs.fluo.io.FluoImage`
  (channels, names, colours, pixel size); z-stacks are projected to 2D.
- ``prep``: corrections before measuring: camera offset, flat field, background,
  bleed-through and linear unmixing, channel registration, saturation check.
- ``segment``: nuclei and cells, classical or with a model (CellSAM by default, StarDist and
  InstanSeg as the commercial-use fallback), models run in a separate process.
- ``measure``: per cell and channel: shape, intensity, CTCF, nucleus/cytoplasm ratio,
  positivity, spots, colocalisation.

Plan and decisions: ``docs/plan_0.9_cloud_gpu_and_fluorescence.md``.
"""
