/**
 * The browser engine's particle (bright-edge watershed) and cell -> nucleus segmentation on raw
 * float32 images written by a Python caller: one JSON object per case on stdout.
 * Usage: npx tsx web/scripts/seg-parity.ts <dir>  (dir holds cases.json and <name>.f32)
 */
import { readFileSync } from 'node:fs';
import { segmentSemBrightEdgeParticles } from '../src/engine/semParticles';
import { runParentRegionSegmentation, runConstrainedSubRegionSegmentation } from '../src/engine/hierarchicalSeg';
const dir = process.argv[2];
const cases = JSON.parse(readFileSync(`${dir}/cases.json`, 'utf8'));
for (const [name, c] of Object.entries<any>(cases)) {
  const buf = readFileSync(`${dir}/${name}.f32`);
  const gray = new Float32Array(buf.buffer, buf.byteOffset, c.w * c.h);
  const t0 = performance.now();
  if (c.kind === 'particles') {
    const comps = segmentSemBrightEdgeParticles(gray, c.w, c.h, {
      isBright: true, minDiameterPx: 16, edgeBarrierStrength: 0.7, splitSensitivity: 0.58, occlusionSensitivity: 0.52,
      excludeBorder: false, edgeRefinement: 'sobel_3x3', ...(c.options || {}),
    } as any);
    console.log(JSON.stringify({ name, ms: performance.now() - t0, objects: comps.map((p) => ({ contour: p.contour, occluded: p.occluded, area: p.areaPx })) }));
  } else {
    const par = runParentRegionSegmentation(gray, c.w, c.h, { mode: 'dark_membrane', minRadiusPct: 14, maxRadiusPct: 44, membraneSensitivity: 0.58, minAreaPx: 800, ...(c.parent || {}) });
    const sub = runConstrainedSubRegionSegmentation(gray, c.w, c.h, par, { polarity: 'dark', contrastZ: 2.1, smoothSigma: 3.5, borderMarginPx: 12, minAreaRatioPct: 0.4, maxAreaRatioPct: 65, maxSubregionsPerParent: 1 });
    console.log(JSON.stringify({ name, ms: performance.now() - t0, parents: par.parents.map((p) => p.polygon), children: sub.subRegions.map((s) => s.polygon) }));
  }
}
