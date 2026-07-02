"""Export the P2PNet crowd-counting model to ONNX for TensorRT.

The exported graph is fixed-shape and inference-optimized:
  - FPN dead branches (P3, P5_2) are skipped via forward_inference
  - Anchor points are baked as constants for the given resolution
  - with --fuse-preprocess, the whole pre-processing pipeline (uint8 cast,
    BGR->RGB, resize, ImageNet normalization) is baked into the graph: the
    engine then takes the raw uint8 BGR HWC frame and the Python side only
    does a single H2D copy.

Outputs:
    - scores: (1, N) person probability (softmax already applied)
    - points: (1, N, 2) predicted (x, y) in the resized space

Example:
    uv run python export_p2pnet_onnx.py \
        --cfg processor/modules/detector/p2pnet/conf/p2p.yaml \
        --weight weights/p2pnet/cutout.pth \
        --img-size 4320 7680 \
        --fuse-preprocess \
        --out weights/p2pnet/cutout_8k_fused.onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch import nn

from processor.modules.detector.p2pnet.network.backbone import Backbone_VGG
from processor.modules.detector.p2pnet.network.p2pnet import P2PNet

# ImageNet stats used by albumentations' A.Normalize() defaults.
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class P2PNetONNX(nn.Module):
    """Wrap P2PNet for ONNX: slim forward, baked anchors, softmax in-graph."""

    def __init__(self, model: nn.Module, anchors: torch.Tensor):
        super().__init__()
        self.model = model
        self.register_buffer("anchors", anchors)

    def forward(self, x):
        out = self.model.forward_inference(x, self.anchors)
        scores = torch.softmax(out["pred_logits"], dim=-1)[..., 1]
        points = out["pred_points"]
        return scores, points


class P2PNetONNXFused(P2PNetONNX):
    """Same as P2PNetONNX but with pre-processing fused into the graph.

    Input: (1, H, W, 3) uint8 BGR raw frame (H, W = raw image size).
    In-graph: cast -> NCHW -> bilinear resize to (h, w) -> BGR->RGB ->
    fused normalize ``x * 1/(255*std) - mean/std``.

    Note: the resize uses ``bilinear`` because ONNX Resize has no ``area``
    mode. The downscale here is tiny (e.g. 4320 -> 4224 in H only) so the
    numeric difference vs the PyTorch detector is negligible, but validate
    with validate_trt.py after building an engine.
    """

    def __init__(
        self,
        model: nn.Module,
        anchors: torch.Tensor,
        resize_size: tuple[int, int],
    ):
        super().__init__(model, anchors)
        self.resize_size = list(resize_size)
        mean = torch.tensor(_IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(_IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
        # (x/255 - mean)/std == x * scale + bias
        self.register_buffer("pre_scale", 1.0 / (255.0 * std))
        self.register_buffer("pre_bias", -mean / std)

    def forward(self, x):
        x = x.float().permute(0, 3, 1, 2)  # (1,3,H,W) BGR (cast first: TRT rejects UINT8 intermediates)
        x = F.interpolate(
            x, size=self.resize_size, mode="bilinear", align_corners=False
        )
        x = x[:, [2, 1, 0]]  # BGR -> RGB (on the resized tensor)
        x = x * self.pre_scale + self.pre_bias
        return super().forward(x)


def build_model(cfg_path: str, weight_path: str, device: str) -> P2PNet:
    cfg = OmegaConf.load(cfg_path)
    backbone = Backbone_VGG(cfg.network.backbone, True, False)
    model = P2PNet(backbone, cfg.network.row, cfg.network.line, device)
    state_dict = torch.load(weight_path, weights_only=True, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def resize_size_from_img_size(img_size) -> tuple[int, int]:
    """Match P2PNetDetector: snap each side down to a multiple of 128."""
    return (int(img_size[0]) // 128 * 128, int(img_size[1]) // 128 * 128)


def bake_anchors(model: P2PNet, h: int, w: int, device: str) -> torch.Tensor:
    dummy = torch.zeros(1, 3, h, w, device=device)
    with torch.no_grad():
        return model.anchor_points(dummy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cfg",
        default="processor/modules/detector/p2pnet/conf/p2p.yaml",
    )
    parser.add_argument("--weight", default="weights/p2pnet/cutout.pth")
    parser.add_argument(
        "--img-size",
        type=int,
        nargs=2,
        default=[4320, 7680],
        metavar=("H", "W"),
        help="Raw image size (height width); resized down to a multiple of 128.",
    )
    parser.add_argument("--out", default="weights/p2pnet/cutout.onnx")
    parser.add_argument("--device", default="cpu", help="cpu or cuda:0")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument(
        "--fuse-preprocess",
        action="store_true",
        help="bake uint8 cast + BGR->RGB + resize + normalize into the graph "
        "(engine input becomes the raw uint8 BGR HWC frame)",
    )
    args = parser.parse_args()

    assert Path(args.cfg).exists(), f"cfg not found: {args.cfg}"
    assert Path(args.weight).exists(), f"weight not found: {args.weight}"

    device = args.device
    raw_h, raw_w = int(args.img_size[0]), int(args.img_size[1])
    h, w = resize_size_from_img_size(args.img_size)
    if args.fuse_preprocess:
        print(
            f"[export] raw img-size=({raw_h},{raw_w}) -> input (1,{raw_h},{raw_w},3) uint8"
            f" -> in-graph resize to (1,3,{h},{w})"
        )
    else:
        print(f"[export] raw img-size={tuple(args.img_size)} -> input (1,3,{h},{w})")
    print(f"[export] device={device}")

    model = build_model(args.cfg, args.weight, device)
    anchors = bake_anchors(model, h, w, device)
    print(f"[export] baked anchors: {tuple(anchors.shape)}")

    if args.fuse_preprocess:
        wrapper = P2PNetONNXFused(model, anchors, (h, w)).eval()
        dummy = torch.randint(
            0, 256, (1, raw_h, raw_w, 3), dtype=torch.uint8, device=device
        )
    else:
        wrapper = P2PNetONNX(model, anchors).eval()
        dummy = torch.randn(1, 3, h, w, device=device)

    with torch.no_grad():
        scores, points = wrapper(dummy)
    print(f"[export] sanity forward: scores={tuple(scores.shape)} points={tuple(points.shape)}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        wrapper,
        dummy,
        str(out_path),
        input_names=["input"],
        output_names=["scores", "points"],
        opset_version=args.opset,
        do_constant_folding=True,
    )
    print(f"[export] wrote ONNX: {out_path}")


if __name__ == "__main__":
    main()
