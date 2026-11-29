"""Export Meta's SAM 2.1 (Apache 2.0) to ONNX for click-to-outline on the desktop: an image
encoder and a prompt decoder, checked against Meta's own ``SAM2ImagePredictor``, packed as an
importable model folder (``vexel models import``).

    uv run --extra train --with hydra-core --with iopath --with torchvision \\
        python -m vexel.train.sam_export SAM2_REPO CHECKPOINT OUT_DIR [--config configs/sam2.1/sam2.1_hiera_t.yaml]

``SAM2_REPO`` is a checkout of github.com/facebookresearch/sam2 (imported from there, never
installed into the desktop app); ``CHECKPOINT`` the matching ``.pt`` from Meta. Torch is only
needed here: the desktop runs the two ONNX files with onnxruntime (``vexel.runtime.prompt``).

The encoder takes (1, 3, 1024, 1024) ImageNet-normalised RGB and gives the image embedding and
the two high-resolution feature maps; the decoder takes them with points in that 1024 frame
(labels 1 = object, 0 = not the object) and gives three candidate masks as 256 x 256 logits
and their predicted quality.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

SIZE = 1024
ENCODER, DECODER = "encoder.onnx", "decoder.onnx"


def _wrappers(model):  # noqa: ANN001, ANN202
    import torch
    from torch import nn

    sizes = [(256, 256), (128, 128), (64, 64)]

    class Encoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.m = model

        def forward(self, x):  # noqa: ANN001, ANN202
            out = self.m.forward_image(x)
            _, feats, _, _ = self.m._prepare_backbone_features(out)
            if self.m.directly_add_no_mem_embed:
                feats[-1] = feats[-1] + self.m.no_mem_embed
            maps = [f.permute(1, 2, 0).reshape(1, -1, *s) for f, s in zip(feats[::-1], sizes[::-1])][::-1]
            return maps[2], maps[0], maps[1]  # image_embed (1,256,64,64), high_res_0 (1,32,256,256), high_res_1 (1,64,128,128)

    class Decoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.m = model

        def forward(self, image_embed, high_res_0, high_res_1, point_coords, point_labels):  # noqa: ANN001, ANN202
            sparse, dense = self.m.sam_prompt_encoder(points=(point_coords, point_labels), boxes=None, masks=None)
            masks, iou, _, _ = self.m.sam_mask_decoder(
                image_embeddings=image_embed, image_pe=self.m.sam_prompt_encoder.get_dense_pe(), sparse_prompt_embeddings=sparse,
                dense_prompt_embeddings=dense, multimask_output=True, repeat_image=False, high_res_features=[high_res_0, high_res_1])  # fmt: skip
            return torch.clamp(masks, -32.0, 32.0), iou

    return Encoder().eval(), Decoder().eval()


def export(repo: Path, checkpoint: Path, out: Path, config: str = "configs/sam2.1/sam2.1_hiera_t.yaml") -> dict:
    import torch

    sys.path.insert(0, str(repo))
    from sam2.build_sam import build_sam2  # type: ignore[import-not-found]
    from sam2.sam2_image_predictor import SAM2ImagePredictor  # type: ignore[import-not-found]

    model = build_sam2(config, str(checkpoint), device="cpu")
    enc, dec = _wrappers(model)
    out.mkdir(parents=True, exist_ok=True)
    x = torch.randn(1, 3, SIZE, SIZE)
    with torch.no_grad():
        feats = enc(x)
        torch.onnx.export(enc, (x,), str(out / ENCODER), input_names=["image"], output_names=["image_embed", "high_res_0", "high_res_1"],
                          dynamo=False, opset_version=17)  # fmt: skip
        pts, lab = torch.tensor([[[500.0, 400.0], [100.0, 120.0]]]), torch.tensor([[1, 0]], dtype=torch.int32)
        torch.onnx.export(dec, (*feats, pts, lab), str(out / DECODER),
                          input_names=["image_embed", "high_res_0", "high_res_1", "point_coords", "point_labels"], output_names=["masks", "iou"],
                          dynamic_axes={"point_coords": {1: "n"}, "point_labels": {1: "n"}}, dynamo=False, opset_version=17)  # fmt: skip
    # check against Meta's predictor on a test image (grey particles on a textured background)
    from vexel.runtime.prompt import SamOnnx

    rng = np.random.default_rng(0)
    img = rng.normal(100, 8, (600, 600)).astype(np.float32)
    yy, xx = np.mgrid[0:600, 0:600]
    img[(yy - 300) ** 2 + (xx - 280) ** 2 < 60**2] += 90
    img[(yy - 150) ** 2 + (xx - 450) ** 2 < 30**2] += 70
    pred = SAM2ImagePredictor(model)
    rgb = np.repeat(np.clip(img, 0, 255).astype(np.uint8)[..., None], 3, -1)
    pred.set_image(rgb)
    ref, ref_iou, _ = pred.predict(point_coords=np.array([[280.0, 300.0]]), point_labels=np.array([1]), multimask_output=True, return_logits=True)
    sam = SamOnnx(out / ENCODER, out / DECODER)
    got = sam.predict(img, [(280.0, 300.0)], [1], crop=(0, 0, 600, 600), gain=(0.0, 255.0))
    agree = [float(np.mean((ref[k] > 0) == (got.logits[k] > 0))) for k in range(3)]
    if min(agree) < 0.995 or np.abs(ref_iou - got.iou).max() > 0.02:
        raise RuntimeError(f"ONNX differs from SAM2ImagePredictor: mask agreement {agree}, iou {ref_iou} vs {got.iou}")
    return {"mask_agreement": agree, "iou_difference": float(np.abs(ref_iou - got.iou).max())}


def card(out: Path, checkpoint: Path, version: str = "2.1-hiera-tiny") -> dict:
    def sha(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    c = {"id": "sam", "version": version, "task": "segment.prompt", "framework": "onnx",
         "license": "Apache-2.0 (Meta Segment Anything 2.1)", "file": ENCODER, "sha256": sha(out / ENCODER),
         "url": "https://github.com/facebookresearch/sam2",
         "training_data": [{"name": "SA-1B and SA-V (Meta)", "license": "Apache-2.0 (weights); used by Meta to train SAM 2.1", "url": "https://ai.meta.com/datasets/segment-anything/"}],
         "input": {"size": SIZE, "channels": "grey repeated to RGB, ImageNet mean/std", "crop": "square around the click"},
         "output": {"files": {"decoder": {"file": DECODER, "sha256": sha(out / DECODER)}}, "masks": 3, "logit_threshold": 0.0},
         "description": f"Segment Anything 2.1 hiera-tiny, exported to ONNX from {checkpoint.name} (sha256 {sha(checkpoint)[:16]}…)",
         "citation": "Ravi et al., SAM 2: Segment Anything in Images and Videos, 2024"}  # fmt: skip
    (out / "card.json").write_text(json.dumps(c, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "LICENSE").write_text("Segment Anything 2.1 weights and code: Apache License 2.0, Copyright (c) Meta Platforms, Inc.\n"
                                 "https://github.com/facebookresearch/sam2/blob/main/LICENSE\n", encoding="utf-8")  # fmt: skip
    return c


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo", type=Path)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--config", default="configs/sam2.1/sam2.1_hiera_t.yaml")
    args = ap.parse_args()
    check = export(args.repo, args.checkpoint, args.out, args.config)
    c = card(args.out, args.checkpoint)
    from vexel.runtime.model_store import write_prompt_acceptance

    write_prompt_acceptance(args.out)
    print(json.dumps({"check": check, "card": {k: c[k] for k in ("id", "version", "sha256")}}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
