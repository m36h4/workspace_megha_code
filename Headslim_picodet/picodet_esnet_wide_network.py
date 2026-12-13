"""PicoDet with a hardware-aligned ESNet: the Exp-2.1.1 and Exp-3 designs (strides 8/16, LeakyReLU,
slim head) rebuilt as the Nikon team suggested -- every channel count a multiple of 32 (so each
conv fills the chip's 16-input / 32-output batches), wider stages, fewer blocks.

Exp-2.1.1 (picodet_esnet_small.py, neck 64) for comparison, 0.56 GFLOPs:
    stem 24 | stride-8 stage 96 ch x 3 blocks | stride-16 stage 192 ch x 7 blocks | neck/head 64
    odd channel counts: 11, 12, 24, 30, 33, 44, 60, 120 ; 10 SE blocks

Presets (stem | stride-8 stage | stride-16 stage, as "channels x blocks"; neck and head 64 for all):
    a0  32 | 128 x 3 | 256 x 7   same depth as Exp-2.1.1, wider, all aligned          ~0.79 GFLOPs
    a1  32 | 128 x 2 | 256 x 4   shallower (6 blocks instead of 10), wider            ~0.67 GFLOPs
    a2  32 | 128 x 2 | 256 x 3   shallowest (5 blocks), double-width inner branches   ~0.81 GFLOPs
    a3  32 |  64 x 2 | 256 x 4   shallower, same GFLOPs as Exp-2.1.1                  ~0.53 GFLOPs
Exp-3 family (Exp-3 = tiny preset t1, picodet_esnet_tiny.py) for comparison, 0.22 GFLOPs:
    stem 24 | stride-8 stage 48 ch x 3 blocks | stride-16 stage 96 ch x 4 blocks | neck/head 48

Presets of the Exp-3 family (neck and head 64: a 48 or 32 neck creates 24/16-wide layers inside
the neck, so 64 is the smallest fully aligned neck -- this is where most of the extra GFLOPs come from):
    b0  32 |  64 x 3 | 128 x 4   same depth as Exp-3, aligned                         ~0.39 GFLOPs
    b1  32 |  64 x 2 | 128 x 3   shallower (5 blocks instead of 7), wider branches    ~0.39 GFLOPs
    b2  32 |  64 x 1 | 128 x 2   shallowest (3 blocks)                                ~0.36 GFLOPs
--neck 32 overrides the neck width (smaller, but the neck then has 16-wide layers).

All block convs are multiples of 32. Only exceptions: the 3-channel input, the head's final
output (33 = 1 score + 32 GFL bins), and the SE squeeze layers (8/16) if SE is kept --
--se none or pa removes those; --se tail keeps SE only in two blocks whose squeeze is 32.
Run --profile-only to print GFLOPs / params / channel check for a preset.

SE options (same as the tiny script): --se se | none | tail | pa   (see picodet_esnet_tiny.py)

Usage:
    python picodet_esnet_aligned.py --preset a1 --profile-only
    python picodet_esnet_aligned.py --data <yaml> --preset a1 --se none --epochs 300 --device 0
    PICODET_GEN_AUG=1 python picodet_esnet_aligned.py ...        # with the generalization augmentation
    python picodet_esnet_aligned.py --preset a1 --save-untrained a1.pt   # untrained file for timing

Reload / export: load_aligned(path) rebuilds the exact structure from the checkpoint itself.
These are new shapes, so training starts from scratch (no warm start from Exp-2.1.1).
"""
import argparse

import torch
import torch.nn as nn
import libreyolo.training.trainer as _trainer
from libreyolo.models.picodet.model import LibrePICODET
from libreyolo.models.picodet.nn import CSPPAN, ConvBNAct, ESBlock, ESBlockDS, PicoHead, LibrePICODETModel

import picodet_letterbox  # noqa: F401  -- letterbox + augmentation, same as the other scripts
from picodet_activation import ACTS, GATES, set_activation
from picodet_esnet_headslim import _act_candidates, _force_activation, _force_gate
from picodet_esnet_tiny import SE_MODES, replace_se, _se_from_checkpoint

STRIDES = (8, 16)
STACKED_CONVS = 1
_trainer.RECTANGULAR_TRAINING_FAMILIES["picodet"] = 16

# preset: stem, (stage-8 out, blocks, mid), (stage-16 out, blocks, mid), neck
# mid = the width of the block's inner branch (ESBlock uses mid/2 in its pointwise/depthwise)
PRESETS = {
    "a0": dict(stem=32, s8=(128, 3, 64), s16=(256, 7, 128), neck=64),
    "a1": dict(stem=32, s8=(128, 2, 64), s16=(256, 4, 128), neck=64),
    "a2": dict(stem=32, s8=(128, 2, 128), s16=(256, 3, 256), neck=64),
    "a3": dict(stem=32, s8=(64, 2, 64), s16=(256, 4, 128), neck=64),
    # Exp-3 family
    "b0": dict(stem=32, s8=(64, 3, 64), s16=(128, 4, 64), neck=64),
    "b1": dict(stem=32, s8=(64, 2, 64), s16=(128, 3, 128), neck=64),
    "b2": dict(stem=32, s8=(64, 1, 64), s16=(128, 2, 128), neck=64),
}


def _spec_from_preset(p):
    """[(kind, in, mid, out), ...] for the blocks, plus stem width."""
    blocks, cin = [], p["stem"]
    for out, n, mid in (p["s8"], p["s16"]):
        for i in range(n):
            blocks.append(("ds" if i == 0 else "es", cin if i == 0 else out, mid, out))
        cin = out
    return p["stem"], blocks


class ESNetAligned(nn.Module):
    """Same block types and module names as ESNet (conv1, max_pool, blocks.N), configurable widths."""

    def __init__(self, stem, blocks):
        super().__init__()
        # the activation name differs between libreyolo versions ("hswish", "hardswish", ...):
        # try the names the installed version accepts (it is replaced by --act afterwards anyway)
        for act in _act_candidates():
            try:
                self.conv1 = ConvBNAct(3, stem, 3, stride=2, act=act)
                break
            except ValueError:
                continue
        else:
            raise RuntimeError("no activation name accepted by the installed ConvBNAct")
        self.max_pool = nn.MaxPool2d(3, stride=2, padding=1)
        self.blocks = nn.ModuleList([(ESBlockDS if k == "ds" else ESBlock)(i, m, o) for k, i, m, o in blocks])
        ds = [j for j, b in enumerate(blocks) if b[0] == "ds"]
        self.idx = (ds[1] - 1, len(blocks) - 1)                    # last block of each stage
        self.out_channels = (blocks[self.idx[0]][3], blocks[-1][3])
        self.spec = (stem, blocks)

    def forward(self, x):
        x = self.max_pool(self.conv1(x))
        outs = []
        for i, b in enumerate(self.blocks):
            x = b(x)
            if i in self.idx:
                outs.append(x)
        return outs


class PicoDetAlignedModel(LibrePICODETModel):
    def __init__(self, size="s", nb_classes=80, stem=32, blocks=None, neck_ch=64, se="se"):
        super().__init__(size=size, nb_classes=nb_classes)
        self.backbone = ESNetAligned(stem, blocks)
        err = None
        for act in _act_candidates():
            try:
                self.neck = CSPPAN(in_channels=self.backbone.out_channels, out_channels=neck_ch, kernel_size=5,
                                   num_features=3, expansion=1.0, num_csp_blocks=1, use_depthwise=True, act=act)
                self.head = PicoHead(in_channels=neck_ch, num_classes=nb_classes, feat_channels=neck_ch,
                                     stacked_convs=STACKED_CONVS, kernel_size=5, reg_max=7, strides=STRIDES,
                                     share_cls_reg=True, use_depthwise=True, act=act)
                break
            except ValueError as e:
                if "activation" not in str(e).lower():
                    raise
                err = e
        else:
            raise RuntimeError("no activation name accepted by the installed CSPPAN/PicoHead") from err
        for part in (self.backbone, self.neck):
            for m in part.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)
        for part in (self.backbone, self.neck, self.head):
            _force_activation(part)
        _force_gate(self.backbone)
        replace_se(self.backbone, se)


class PicoDetAligned(LibrePICODET):
    """Constructor kwargs become attributes before _init_model()."""
    stem, blocks, neck_ch, se = 32, None, 64, "se"

    def _init_model(self):
        return PicoDetAlignedModel(self.size, self.nb_classes, self.stem, self.blocks, self.neck_ch, self.se)


def _state(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt


def _spec_from_state(sd):
    """Rebuilds (stem, blocks, neck) from tensor shapes -- no preset name needed."""
    stem = sd["backbone.conv1.conv.weight"].shape[0]
    blocks, j = [], 0
    while any(k.startswith(f"backbone.blocks.{j}.") for k in sd):
        p = f"backbone.blocks.{j}."
        if p + "conv_dw_1.conv.weight" in sd:                     # ESBlockDS
            cin = sd[p + "conv_dw_1.conv.weight"].shape[0]
            mid = 2 * sd[p + "conv_pw_2.conv.weight"].shape[0]
            out = sd[p + "conv_pw_mv1.conv.weight"].shape[0]
            blocks.append(("ds", cin, mid, out))
        else:                                                     # ESBlock
            cin = 2 * sd[p + "conv_pw.conv.weight"].shape[1]
            mid = 2 * sd[p + "conv_pw.conv.weight"].shape[0]
            out = 2 * sd[p + "conv_linear.conv.weight"].shape[0]
            blocks.append(("es", cin, mid, out))
        j += 1
    return stem, blocks, sd["neck.trans.0.conv.weight"].shape[0]


def load_aligned(path, size="s"):
    sd = _state(path)
    stem, blocks, neck = _spec_from_state(sd)
    nc = sd["head.gfl_cls.0.weight"].shape[0] - 32
    return PicoDetAligned(path, size=size, nb_classes=nc, stem=stem, blocks=blocks, neck_ch=neck,
                          se=_se_from_checkpoint(path))


def channel_report(net):
    widths = set()
    for m in net.modules():
        if isinstance(m, nn.Conv2d):
            if m.in_channels > 3:
                widths.add(m.in_channels)
            widths.add(m.out_channels)
    w = sorted(widths)
    return w, [c for c in w if c % 16], [c for c in w if c % 32]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=None)
    p.add_argument("--preset", default="a1", choices=sorted(PRESETS))
    p.add_argument("--neck", type=int, default=None, help="override the preset's neck/head width")
    p.add_argument("--se", default="se", choices=SE_MODES)
    p.add_argument("--se-tail", type=int, default=2)
    p.add_argument("--act", default="leakyrelu", choices=sorted(ACTS))
    p.add_argument("--gate", default="sigmoid", choices=sorted(GATES))
    p.add_argument("--imgsz", type=int, nargs=2, default=[320, 480], metavar=("H", "W"))
    p.add_argument("--device", default="")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr0", type=float, default=0.1)
    p.add_argument("--warmup-epochs", type=float, default=None)
    p.add_argument("--min-lr-ratio", type=float, default=None)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--resume", default=None, metavar="LAST_PT")
    p.add_argument("--project", default=None)
    p.add_argument("--name", default=None)
    p.add_argument("--save-untrained", default=None, metavar="OUT_PT")
    p.add_argument("--profile-only", action="store_true")
    a = p.parse_args()
    if a.se == "tail":
        a.se = f"tail{a.se_tail}"

    set_activation(a.act, gate=a.gate)
    if a.resume:
        model = load_aligned(a.resume)
    else:
        stem, blocks = _spec_from_preset(PRESETS[a.preset])
        model = PicoDetAligned(size="s", nb_classes=1, stem=stem, blocks=blocks,
                               neck_ch=a.neck or PRESETS[a.preset]["neck"], se=a.se)

    if a.profile_only or a.save_untrained:
        from torchinfo import summary
        s = summary(model.model.eval(), input_size=(1, 3, *a.imgsz), verbose=0)
        w, n16, n32 = channel_report(model.model)
        print(f"preset {a.preset}, se={a.se}, {a.imgsz[0]}x{a.imgsz[1]}: {s.total_mult_adds / 1e9:.4f} GMACs, "
              f"{2 * s.total_mult_adds / 1e9:.4f} GFLOPs, {s.total_params:,} params, "
              f"{len(model.model.backbone.blocks)} backbone blocks")
        print(f"conv widths: {w}\n  not multiple of 16: {n16 or 'none'} | not multiple of 32: {n32 or 'none'}")
        if a.save_untrained:
            torch.save({"model": model.model.state_dict(), "preset": a.preset, "se": a.se, "act": a.act},
                       a.save_untrained)
            print(f"saved untrained {a.save_untrained}")
        return
    if not a.data:
        p.error("--data is required for training")

    extra = {}
    for k in ("warmup_epochs", "min_lr_ratio", "project", "name"):
        if getattr(a, k) is not None:
            extra[k] = getattr(a, k)
    if a.resume:
        extra["resume"] = True
    print(model.train(data=a.data, epochs=a.epochs, batch=a.batch, lr0=a.lr0, device=a.device,
                      workers=a.workers, imgsz=tuple(a.imgsz), **extra))


if __name__ == "__main__":
    main()
