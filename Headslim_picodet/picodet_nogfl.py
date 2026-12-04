"""No-GFL PicoDet head support (reg_max = 0): training loss + inference decode.

The head predicts 4 numbers per location (left, top, right, bottom distance, in strides) instead of
a 4 x 8 distribution. Box = centre -/+ ReLU(x) * stride -- exactly what export_onnx.py puts in the
ONNX graph, so training, PyTorch eval and the exported model all decode the same way.

Loss: same SimOTA assignment, same Varifocal class loss, same GIoU box loss as the stock PicoDet;
only the DFL term is gone (it needs the distribution). ReLU uses a straight-through gradient in
training (forward = ReLU, backward = identity) so a side that goes negative can still recover
instead of being stuck at zero.

Importing this module installs the inference decode; it only acts on heads with 4 box channels,
so GFL models are untouched. The loss is picked by picodet_esnet_tiny._install_loss when reg_max=0.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import libreyolo.postprocess.picodet as _pp
from libreyolo.models.picodet.loss import PICODETLoss

REG_BIAS_INIT = 1.0   # start every side at 1 stride (8 / 16 px): non-zero boxes, no dead ReLU


def _relu_st(x):
    """ReLU forward, identity gradient (straight-through)."""
    return x + (F.relu(x) - x).detach()


class _NoDFL(nn.Module):
    def forward(self, pred, target):
        return pred.new_zeros(pred.shape[0])


class NoGFLLoss(PICODETLoss):
    def __init__(self, *args, **kw):
        kw["reg_max"] = 0
        super().__init__(*args, **kw)
        self.dfl = _NoDFL()

    def _decode_distance(self, bbox_pred, stride):
        return _relu_st(bbox_pred.reshape(-1, 4)) * stride

    def _batch_decode(self, bbox_flat, priors, strides_per_prior):
        B, N, _ = bbox_flat.shape
        d = _relu_st(bbox_flat.reshape(B, N, 4)) * strides_per_prior[None, :, None]
        cx, cy = priors[None, :, 0], priors[None, :, 1]
        return torch.stack([cx - d[..., 0], cy - d[..., 1], cx + d[..., 2], cy + d[..., 3]], dim=-1)


def init_nogfl_head(head):
    """Positive bias on the 4 box channels of each level's final conv (shared cls/reg conv)."""
    nc = head.num_classes
    for conv in head.gfl_cls:
        if conv is not None and conv.bias is not None and conv.out_channels == nc + 4:
            with torch.no_grad():
                conv.bias[nc:nc + 4].fill_(REG_BIAS_INIT)


# ---- inference decode (PyTorch eval / validation during training) -------------------------------
_orig_filter = _pp._per_level_filter_topk


def _filter_topk(cls_scores, bbox_preds, strides, reg_max, score_thr, nms_pre, canvas_size=None):
    if bbox_preds[0].shape[1] != 4:                      # GFL head -> stock decode
        return _orig_filter(cls_scores, bbox_preds, strides, reg_max, score_thr, nms_pre, canvas_size)
    device, dtype = cls_scores[0].device, cls_scores[0].dtype
    nc = cls_scores[0].shape[1]
    S, C, Bx = [], [], []
    for cls_score, bbox_pred, stride in zip(cls_scores, bbox_preds, strides):
        _, _, h, w = cls_score.shape
        n = h * w
        flat = torch.sigmoid(cls_score[0]).permute(1, 2, 0).reshape(-1)
        idx = (flat > score_thr).nonzero(as_tuple=False).squeeze(1)
        if idx.numel() == 0:
            continue
        sc = flat[idx]
        if sc.numel() > nms_pre:
            sc, top = torch.topk(sc, nms_pre)
            idx = idx[top]
        a = idx // nc
        d = F.relu(bbox_pred[0].permute(1, 2, 0).reshape(n, 4)[a]) * stride
        c = _pp._grid_centers(h, w, stride, device, dtype)[a]
        boxes = torch.stack([c[:, 0] - d[:, 0], c[:, 1] - d[:, 1], c[:, 0] + d[:, 2], c[:, 1] + d[:, 3]], -1)
        if canvas_size is not None:
            ch, cw = canvas_size
            boxes[:, 0::2] = boxes[:, 0::2].clamp(0, cw)
            boxes[:, 1::2] = boxes[:, 1::2].clamp(0, ch)
        S.append(sc); C.append(idx % nc); Bx.append(boxes)
    if not S:
        return (torch.zeros(0, device=device, dtype=dtype), torch.zeros(0, device=device, dtype=torch.long),
                torch.zeros((0, 4), device=device, dtype=dtype))
    return torch.cat(S), torch.cat(C), torch.cat(Bx)


_pp._per_level_filter_topk = _filter_topk
