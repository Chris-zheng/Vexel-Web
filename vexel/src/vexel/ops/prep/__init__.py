"""Image preprocessing shared by every module (droplets, SEM, fluorescence).

Plain functions on numpy arrays, no interface and no module imports, so any module's pack
can call them (``tests/test_architecture.py``):

- :mod:`.noise`: pixel-noise level, denoising filters;
- :mod:`.background`: large-scale background estimates (polynomial, blurs, rolling ball,
  top-hat, a surface through the background pixels);
- :mod:`.flatfield`: camera offset / dark image, flat-field estimate and correction;
- :mod:`.psf`: point spread functions and the blur estimate from an image's edges;
- :mod:`.decon`: deconvolution (Wiener/Tikhonov in one FFT, Richardson-Lucy in 2-D and 3-D).

Several background estimators look alike but give different numbers (the SEM window's
rolling ball scales grey levels to the ball, the fluorescence one rolls in camera units on a
decimated image). They are kept as separate, named functions so each module's results stay
as they were; see ``docs/eval_preprocessing_decon.md``.
"""
