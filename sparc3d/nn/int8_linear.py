"""The transformer blocks' token-sized linear layers as int8 tensor-core GEMMs (W8A8), with kernels an engine
hands in.

Spellcast3D addition (not part of Hi3D v1.0). A guided sampling step at the finest pass (13k tokens) spends
58 % of its time in cuBLAS fp16 GEMMs that already run at the card's fp32-accumulate tensor peak; int8 x int8
into int32 runs 2.5-3x faster on the same card (sm_80 and up). The kernels are not here: ``install`` takes a
module shaped like Spellcast3D's Pixal3D fork's ``pixal3d.modules.int8mm`` (Triton GEMMs with the scaling, the
bias and the GELU fused into the epilogue, and the quantisers), so sparc3d carries no second copy of them and no
Triton code of its own for this.

The cost is the quantisation of the activations: a symmetric int8 code per value with one scale per row (token),
or per row and a group of input channels (closer to the exact value); the weights are quantised once at conversion
with one scale per output channel. It changes the numbers - a different rounding, which the samplers amplify into a
different sample of the same quality, judged end to end against their own rounding class before an engine turns it
on. Which layers and how is a policy (POLICIES):

    "rows"    one scale per token on every converted layer (the default: the GEMMs at 83-88 TOPS on an RTX 3060
              against the group path's 66, a pass-3 step 2.5 % shorter; judged on the knight's and the boy's
              pass 3 at the same distances from the reference path as "group")
    "group"   scales per token and 64 input channels on to_qkv and fc1 (the layers that carry the error), fc2's
              input quantised per 128 channels inside fc1's epilogue, per-token scales on the three 2112 -> 2112
              layers (self to_out, cross to_q and to_out)

A block's fused norm may hand a layer its rows quantised already (PREQUANT, ``quant_group``): the fp16 row is
then never written or read back.

The cross-attention's to_kv (the context, 2917 rows a pass) stays fp16: it is not token-sized. The GEMMs want K and
N in multiples of 16 and the group a power of two dividing K (2112 = 33 x 64; 8448 = 66 x 128).

    install(kernels)                 the kernels (None uninstalls); ``ready(device)`` on them gates the path
    convert(transformer, policy)     the blocks' linears replaced in place (on the card, at load): the counts
    converted(transformer)           whether it was
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

KERNELS: Any = None
"""The int8mm-like module: quantize_rows(x, group) -> (int8 [M, K], fp32 scales), quantize_weight(w) -> (int8
[N, K], fp32 [N]), gemm(xq, xs, wq, ws, bias, *, gelu, out, group, cfg), dequantize_rows(q, s), ready(device)."""

POLICIES: dict[str, dict[str, str]] = {
    "rows": {"qkv": "rows", "out": "rows", "xq": "rows", "xout": "rows", "mlp": "rows"},
    "group": {"qkv": "group", "out": "rows", "xq": "rows", "xout": "rows", "mlp": "group"},
}
DEFAULT_POLICY = "rows"
HIDDEN_GROUP = 128
"""fc2's input is quantised per this many channels by fc1's epilogue (the GEMM's BLOCK_N)."""

# Triton GEMM configurations (BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, num_stages, num_warps), measured on an RTX 3060
# at 13k tokens (the transformer's shapes: K 2112 and 8448, N 2112 to 8448).
CFG_ROWS = (128, 128, 64, 8, 4, 4)          # per-row scales, K <= 2112
CFG_ROWS_LONGK = (128, 128, 64, 8, 3, 8)    # per-row scales, K = 8448
CFG_GROUP64 = (128, 128, 64, 8, 4, 4)       # group scales of 64 (BLOCK_K = the group)
CFG_FC1_INT8 = (128, HIDDEN_GROUP, 64, 8, 4, 4)     # fc1 + GELU -> int8 tiles of HIDDEN_GROUP columns
CFG_GROUP128 = (128, 128, 128, 8, 3, 8)     # fc2 over the hidden layer's 128-wide groups

_state: dict = {"ok": None, "why": ""}


def install(kernels: Any) -> None:
    """The kernels every converted layer runs (an engine's int8mm module), or None."""
    global KERNELS
    KERNELS = kernels
    _state["ok"], _state["why"] = None, ""


def _group_of(k: int) -> int:
    """The widest power-of-two group of 128, 64 or 32 channels dividing K."""
    for group in (128, 64, 32):
        if k % group == 0:
            return group
    raise ValueError(f"no int8 group of 32, 64 or 128 channels divides K = {k}")


def _cfg(group: int, k: int) -> tuple:
    if group:
        return CFG_GROUP128 if group == 128 else CFG_GROUP64
    return CFG_ROWS_LONGK if k >= 4096 else CFG_ROWS


def _ready(device: torch.device) -> bool:
    if _state["ok"] is None:
        try:
            _state["ok"], _state["why"] = KERNELS.ready(device)
        except Exception as exc:  # noqa: BLE001 - whatever the kernels raise: the fp16 fallback serves
            _state["ok"], _state["why"] = False, f"{type(exc).__name__}: {str(exc)[:300]}"
        if not _state["ok"]:
            print(f"[INT8] Hi3D's int8 GEMMs are off ({_state['why']}); the fp16 linears serve", flush=True)
    return bool(_state["ok"])


def _usable(x: torch.Tensor, k: int) -> bool:
    return (KERNELS is not None and x.is_cuda and x.dtype == torch.float16 and x.shape[-1] == k and x.numel() > 0
            and not torch.is_grad_enabled() and _ready(x.device))


def _rows(x: torch.Tensor, k: int) -> torch.Tensor:
    flat = x.reshape(-1, k)
    return flat if flat.stride(-1) == 1 else flat.contiguous()


PREQUANT = "_int8_rows"
"""The attribute a caller sets on an fp16 input it has quantised already: (int8 [M, K], fp32 scales [M] or
[M, K // group], group); the layer then reads neither the fp16 values nor quantises again (the fused norm of a
block writes its rows this way, and the fp16 table it hands over is unwritten)."""


def quant_group(layer: nn.Module, x: torch.Tensor) -> int | None:
    """The group a caller must quantise ``x`` with for ``layer`` to take it pre-quantised (0: one scale per row),
    or None: not an int8 layer, or one that would run the fp16 fallback on this input."""
    if isinstance(layer, (Int8Linear, Int8FeedForward)) and _usable(x, layer.in_features):
        return layer.group
    return None


def _prequantized(x: torch.Tensor, k: int, group: int) -> tuple[torch.Tensor, torch.Tensor] | None:
    pre = getattr(x, PREQUANT, None)
    if pre is None:
        return None
    xq, xs, g = pre
    if g != group or xq.shape != (x.numel() // k, k):
        raise ValueError(f"pre-quantised rows for group {g} and shape {tuple(xq.shape)} given to an int8 layer of "
                         f"group {group} and K = {k}")
    return xq, xs


def _quantized_weight(source: nn.Linear) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    w = source.weight.detach()
    n, k = w.shape
    if k % 16 or n % 16:
        raise ValueError(f"int8 GEMMs need K and N in multiples of 16, not {k} x {n}")
    wq, ws = KERNELS.quantize_weight(w)
    bias = source.bias.detach().float().contiguous() if source.bias is not None else None
    return wq, ws, bias


class Int8Linear(nn.Module):
    """An nn.Linear's work as an int8 GEMM over fp16 rows: scales per row (``how`` "rows") or per row and group of
    input channels ("group"); the weight per output channel."""

    def __init__(self, source: nn.Linear, how: str = "rows"):
        super().__init__()
        if how not in ("rows", "group"):
            raise ValueError(f"how is 'rows' or 'group', not {how!r}")
        wq, ws, bias = _quantized_weight(source)
        self.register_buffer("weight_q", wq)
        self.register_buffer("scale", ws)
        self.register_buffer("bias", bias)
        self.out_features, self.in_features = wq.shape
        self.how, self.dtype = how, source.weight.dtype
        self.group = _group_of(self.in_features) if how == "group" else 0

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}, "
                f"int8 {'per-row' if not self.group else f'group {self.group}'}")

    def dequantized(self) -> torch.Tensor:
        return KERNELS.dequantize_rows(self.weight_q, self.scale).to(self.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = self.in_features
        pre = _prequantized(x, k, self.group)
        if not _usable(x, k):
            if pre is not None:
                raise RuntimeError("pre-quantised rows given to an int8 layer whose kernels cannot run here")
            return F.linear(x, self.dequantized(), self.bias.to(x.dtype) if self.bias is not None else None)
        xq, xs = pre if pre is not None else KERNELS.quantize_rows(_rows(x, k), self.group)
        y = KERNELS.gemm(xq, xs, self.weight_q, self.scale, self.bias, out="fp16", group=self.group,
                         cfg=_cfg(self.group, k))
        return y.view(*x.shape[:-1], self.out_features)


class Int8FeedForward(nn.Module):
    """SparseFeedForwardNet's (fc1, GELU tanh, fc2) over a SparseTensor (or rows) as two int8 GEMMs: fc1 with its
    GELU in the epilogue; with ``how`` "group" its epilogue writes fc2's input as int8 tiles with one scale per row
    and HIDDEN_GROUP columns (the 8448-wide hidden layer never in fp16), with "rows" fc2's input is quantised from
    the fp16 hidden layer with one scale per row."""

    def __init__(self, fc1: nn.Linear, fc2: nn.Linear, how: str = "rows"):
        super().__init__()
        if how not in ("rows", "group"):
            raise ValueError(f"how is 'rows' or 'group', not {how!r}")
        w1q, w1s, b1 = _quantized_weight(fc1)
        w2q, w2s, b2 = _quantized_weight(fc2)
        if how == "group" and (w1q.shape[0] % HIDDEN_GROUP or w2q.shape[1] % HIDDEN_GROUP):
            raise ValueError(f"the group path needs a hidden width in multiples of {HIDDEN_GROUP}, not "
                             f"{w1q.shape[0]} -> {w2q.shape[1]}")
        for name, value in (("w1_q", w1q), ("w1_s", w1s), ("b1", b1), ("w2_q", w2q), ("w2_s", w2s), ("b2", b2)):
            self.register_buffer(name, value)
        self.in_features, self.hidden = w1q.shape[1], w1q.shape[0]
        self.out_features = w2q.shape[0]
        self.how, self.dtype = how, fc1.weight.dtype
        self.group = _group_of(self.in_features) if how == "group" else 0

    def extra_repr(self) -> str:
        return f"{self.in_features} -> {self.hidden} -> {self.out_features}, GELU(tanh), int8 {self.how}"

    def forward(self, x: Any) -> Any:
        if hasattr(x, "feats"):
            return x.replace(self._forward(x.feats))
        return self._forward(x)

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        k = self.in_features
        pre = _prequantized(x, k, self.group)
        if not _usable(x, k):
            if pre is not None:
                raise RuntimeError("pre-quantised rows given to an int8 layer whose kernels cannot run here")
            w1 = KERNELS.dequantize_rows(self.w1_q, self.w1_s).to(x.dtype) if KERNELS is not None else None
            if w1 is None:
                raise RuntimeError("the int8 feed-forward has no kernels installed and cannot dequantise")
            w2 = KERNELS.dequantize_rows(self.w2_q, self.w2_s).to(x.dtype)
            h = F.gelu(F.linear(x, w1, self.b1.to(x.dtype) if self.b1 is not None else None), approximate="tanh")
            return F.linear(h, w2, self.b2.to(x.dtype) if self.b2 is not None else None)
        xq, xs = pre if pre is not None else KERNELS.quantize_rows(_rows(x, k), self.group)
        if self.group:
            hq, hs = KERNELS.gemm(xq, xs, self.w1_q, self.w1_s, self.b1, gelu=True, out="int8", group=self.group,
                                  cfg=CFG_FC1_INT8)
            y = KERNELS.gemm(hq, hs, self.w2_q, self.w2_s, self.b2, out="fp16", group=HIDDEN_GROUP, cfg=CFG_GROUP128)
        else:
            h = KERNELS.gemm(xq, xs, self.w1_q, self.w1_s, self.b1, gelu=True, out="fp16", cfg=CFG_ROWS)
            y = KERNELS.gemm(*KERNELS.quantize_rows(h), self.w2_q, self.w2_s, self.b2, out="fp16",
                             cfg=CFG_ROWS_LONGK)
        return y.view(*x.shape[:-1], self.out_features)


def converted(transformer: nn.Module) -> bool:
    return any(isinstance(module, (Int8Linear, Int8FeedForward)) for module in transformer.modules())


@torch.no_grad()
def convert(transformer: nn.Module, policy: str = DEFAULT_POLICY) -> dict[str, int]:
    """The blocks' linears of a Sparc3DTransformer (its weights on the card) replaced by int8 layers as `policy`
    says; each fp16 weight is freed as it is replaced. Returns the counts by layer type; {} when the kernels are
    not installed, do not run on this card, or the model was converted already."""
    if KERNELS is None or converted(transformer):
        return {}
    rules = POLICIES[policy]
    try:
        device = next(transformer.parameters()).device
    except StopIteration:
        return {}
    if device.type != "cuda" or not _ready(device):
        return {}
    counts: dict[str, int] = {}
    for block in transformer.blocks:
        for attention, keys in ((block.self_attn, (("to_qkv", "qkv"), ("to_out", "out"))),
                                (block.cross_attn, (("to_q", "xq"), ("to_out", "xout")))):
            for attr, kind in keys:
                old = getattr(attention, attr)
                setattr(attention, attr, Int8Linear(old, rules[kind]))
                counts[kind] = counts.get(kind, 0) + 1
                del old
        mlp = block.mlp.mlp
        block.mlp = Int8FeedForward(mlp[0], mlp[2], rules["mlp"])
        counts["mlp"] = counts.get("mlp", 0) + 1
        del mlp
    return counts
