"""spconv's implicit-GEMM kernel choices kept between processes.

Spellcast3D addition (not part of Hi3D v1.0). spconv picks the kernel of a sparse convolution by timing every
candidate on the first call of each (input, weight and output dtype, output and input channels, card) in a
process: seconds to tens of seconds of the first prop's time in every process, spent on whatever input that prop
brings, and a choice that can differ between sessions (another kernel sums in another order, so the last bits of
a Hi3D prop differed from one session to the next). Here the choices are measured once on a quiet card
(``calibrate``, at install) and put back into spconv's cache before the first convolution runs (``restore``):

    record = calibrate(device, say=print)        # {"ok", "arch", "entries": [{"key", "algo", "splitk"}], ...}
    restored = restore(record, device)           # the number of choices put back (0: another card or no record)
    shapes()                                     # the (in, out, dtype) of every sparse convolution Hi3D runs

A choice is one of spconv's prebuilt kernels, named by its descriptor's string; a record naming a kernel this
spconv does not ship is skipped for that entry. spconv 2.3 tunes and launches through a C++ tuner by default,
whose choices nothing can read or set from Python: both functions here switch the convolutions to spconv's Python
path (``use_python_tuner``: the same kernels, the choices in ``spconv.algo.CONV``'s cache), so a process that
restores a record runs the path the record was made on. The convolutions whose input exceeds spconv's 2 GB limit
take the chunked-GEMM path (sparse_backend) and are not tuned at all.
"""

from __future__ import annotations

import time
from typing import Any, Callable

import torch

ROWS = 100_000
"""Points the calibration's input holds for every shape: the pass-3 structure grid's order (110k at most); the
decoder's finer levels bring millions, on which spconv's own tuning took tens of seconds."""

# The released transformer's architecture (both transformers share it; the latent statistics do not shape a conv)
TRANSFORMER = {"resolution": 128, "in_channels": 32, "out_channels": 32, "model_channels": 2112, "cond_channels": 2048,
               "num_blocks": 24, "num_heads": 22, "mlp_ratio": 4.0, "patch_size": 2, "num_io_res_blocks": 2,
               "io_block_channels": [256], "use_fp16": True, "latent_mean": [0.0] * 32, "latent_std": [1.0] * 32}
VAE = {"type": "SparconvVAE", "decoder_cfg": {"type": "PTv3MeshDecoder", "z_channels": 32}}


def shapes() -> list[tuple[int, int, torch.dtype]]:
    """(input channels, output channels, weight dtype) of every sparse convolution of the transformer and the mesh
    decoder, built without weights (the meta device), each once."""
    from sparc3d.models.autoencoders.config import build_sparconv_vae
    from sparc3d.models.transformers import Sparc3DTransformer, Sparc3DTransformerConfig
    from sparc3d.ops import sparse_backend

    found: dict[tuple[int, int, torch.dtype], None] = {}
    with torch.device("meta"):
        models = [Sparc3DTransformer(Sparc3DTransformerConfig.from_dict(dict(TRANSFORMER))), build_sparconv_vae(VAE)]
    for model in models:
        for module in model.modules():
            if sparse_backend.is_sparse_conv(module):
                found[(int(module.in_channels), int(module.out_channels), module.weight.dtype)] = None
    return list(found)


def _tuner():
    from spconv.algo import CONV

    return CONV


def use_python_tuner() -> None:
    """spconv's Python convolution path from now on (its implicit_gemm looks the flag up at every call)."""
    from spconv.pytorch import ops

    ops.SPCONV_CPP_GEMM = False


def _arch() -> tuple[int, int]:
    from spconv.pytorch.cppcore import get_arch

    return tuple(int(v) for v in get_arch())


def _entries(cache: dict) -> list[dict]:
    return [{"key": list(key), "algo": str(res.algo_desp), "splitk": int(res.splitk)} for key, res in cache.items()]


def _random_sparse(rows: int, channels: int, dtype: torch.dtype, device: torch.device, seed: int = 0):
    """`rows` distinct voxels of a grid a quarter full, with random features."""
    from sparc3d.ops import sparse_backend

    side = max(8, int(round((rows * 4) ** (1 / 3))))
    g = torch.Generator(device="cpu").manual_seed(seed)
    flat = torch.randperm(side ** 3, generator=g)[:rows]
    coords = torch.stack([torch.zeros_like(flat), flat // (side * side), (flat // side) % side, flat % side], dim=1)
    coords = coords.to(device=device, dtype=torch.int32)
    feats = torch.randn((rows, channels), generator=g).to(device=device, dtype=dtype)
    return sparse_backend.sparse_tensor(feats, coords, (side, side, side))


@torch.no_grad()
def calibrate(device: torch.device | str, say: Callable[[str], None] = print, rows: int = ROWS,
              pause: Callable[[], Any] | None = None) -> dict:
    """Run one convolution of every shape on random points so that spconv tunes each, and return every choice in
    spconv's cache (those made before this call included). `pause` is called before each shape (a check that the
    card is still quiet)."""
    from sparc3d.ops import sparse_backend

    device = torch.device(device)
    tuner = _tuner()
    use_python_tuner()
    began = time.monotonic()
    timings = []
    for cin, cout, dtype in shapes():
        if pause is not None:
            pause()
        before = len(tuner.kc_forward_cache)
        conv = sparse_backend.Conv3d(cin, cout, 3).to(device=device, dtype=dtype)
        x = _random_sparse(rows, cin, dtype, device)
        t0 = time.perf_counter()
        conv(x)
        torch.cuda.synchronize(device)
        seconds = time.perf_counter() - t0
        new = len(tuner.kc_forward_cache) - before
        timings.append({"in": cin, "out": cout, "dtype": str(dtype).replace("torch.", ""), "seconds": round(seconds, 2),
                        "new": new})
        say(f"spconv {cin} -> {cout} {str(dtype).replace('torch.', '')}: {seconds:.1f} s"
            + (" (tuned)" if new else " (known)"))
        del conv, x
    torch.cuda.empty_cache()
    entries = _entries(tuner.kc_forward_cache)
    return {"ok": True, "arch": list(_arch()), "rows": rows, "entries": entries, "shapes": timings,
            "seconds": round(time.monotonic() - began, 1),
            "summary": f"{len(entries)} kernel choices for {len(timings)} convolution shapes"}


def restore(record: dict | None, device: torch.device | str | None = None) -> int:
    """Put a record's choices into spconv's cache (those not there yet): the number put back. Nothing happens
    without a record, with one made for another card architecture, or without spconv."""
    if not record or not record.get("ok") or not record.get("entries"):
        return 0
    try:
        from spconv.algo import BestConvAlgoByProfile

        tuner = _tuner()
        arch = _arch()
    except Exception:  # noqa: BLE001 - no spconv, no card: nothing to restore into
        return 0
    if list(record.get("arch") or []) != list(arch):
        return 0
    use_python_tuner()
    by_name = {str(desp): desp for desp in tuner.all_desps}
    restored = 0
    with tuner.lock:
        for entry in record["entries"]:
            desp = by_name.get(entry.get("algo"))
            key = entry.get("key")
            if desp is None or not isinstance(key, list) or len(key) != 9:
                continue
            key = tuple(bool(v) if i == 8 else int(v) for i, v in enumerate(key))
            if key[5:7] != arch or key in tuner.kc_forward_cache:
                continue
            tuner.kc_forward_cache[key] = BestConvAlgoByProfile(desp, arch, splitk=int(entry.get("splitk", 1)))
            restored += 1
    return restored


def current() -> dict:
    """What spconv's cache holds now, in the record's form (a process's choices, for checks)."""
    return {"ok": True, "arch": list(_arch()), "entries": _entries(_tuner().kc_forward_cache)}
