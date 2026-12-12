# Copyright (c) 2024 NVIDIA CORPORATION.
#   Licensed under the MIT license.

"""Optional cuda.tile macro-fused backend for BigVGAN 3-branch AMPBlock1 MRF stages.

Fuses an entire 3-branch, 6-layer ``AMPBlock1`` Multi-Receptive Field (MRF) stage
for both inference and full training autograd (``d_x``, ``d_alpha``, ``d_beta``,
``d_W``, ``d_b``):

- **3-branch parallel 2-CTA Ozaki FP16 Conv1d** (single FP32 accumulator, 3-MMA
  FP16 Tensor Core split for IEEE-FP32 parity ~1e-5) with balanced ``<=2``-tap
  slot packing across all 3 branches (9 slots for ``k=(3,5,7)``, 12 slots for
  ``k=(3,7,11)``), shared by both forward convs and backward ``dX`` convs.
- **Halo-tiled fused Up2x -> Snake/SnakeBeta -> Down2x + slot reduce + bias +
  residual + dilated FP16 im2col scatter** with zero ``2L`` HBM round-trips and
  exact ``2L`` boundary replication for arbitrary ``L >= 1``.
- **Parallel 2-CTA Ozaki FP16 ``dW``** reusing saved forward FP16 im2col tiles,
  plus a single deterministic non-atomic parameter-gradient reduction kernel.
- **Zero-overhead inference weight cache** keyed by ``(data_ptr, _version)``.

Automatically falls back to the standard per-block loop when outside supported
scope (CPU, ``C < 64`` or ``C % 64 != 0``, ``AMPBlock2``, non-FP32, non-standard
kernel sizes/dilations/filters, or ``cuda.tile`` unavailable).
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from alias_free_activation.cutile.activation1d import (
    HAS_CUTILE,
    _LOG2E,
    _current_cuda_stream,
    _get_sm_count,
)

if HAS_CUTILE:
    import cuda.tile as ct
else:
    ct = None

_SUPPORTED_KERNEL_SETS = {(3, 5, 7), (3, 7, 11)}
_SUPPORTED_DILATIONS = (1, 3, 5)
_ACT_OCC = 6
_MAX_CACHE_ENTRIES = 8

_MRF_SLOT_CACHE: dict[tuple, torch.Tensor] = {}
_MRF_SCRATCH_CACHE: dict[tuple, dict[str, torch.Tensor]] = {}
_MRF_BWD_SCRATCH_CACHE: dict[tuple, dict[str, torch.Tensor]] = {}


def _get_mrf_slot_buf(device: torch.device, stream: int, num_ctas: int, tile_l: int) -> torch.Tensor:
    key = (device.index, stream, tile_l)
    buf = _MRF_SLOT_CACHE.get(key)
    if buf is not None and buf.shape[0] >= num_ctas * 3:
        return buf
    if len(_MRF_SLOT_CACHE) >= _MAX_CACHE_ENTRIES:
        _MRF_SLOT_CACHE.pop(next(iter(_MRF_SLOT_CACHE)))
    cap = max(num_ctas, _get_sm_count(device) * _ACT_OCC)
    buf = torch.empty((cap * 3, tile_l + 16), device=device, dtype=torch.float32)
    _MRF_SLOT_CACHE[key] = buf
    return buf


def _get_infer_scratch(
    device: torch.device, stream: int, n_slots: int, s_taps: int, B: int, C: int, L_pad: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (device.index, stream)
    e = _MRF_SCRATCH_CACHE.get(key)
    N, bc = B * L_pad, B * C
    nx, ny, nr = s_taps * C * N, n_slots * C * N, 3 * bc * L_pad
    if e is None or e["X_hi"].numel() < nx or e["Y"].numel() < ny or e["r1"].numel() < nr:
        if len(_MRF_SCRATCH_CACHE) >= _MAX_CACHE_ENTRIES:
            _MRF_SCRATCH_CACHE.pop(next(iter(_MRF_SCRATCH_CACHE)))
        e = {
            "X_hi": torch.empty((nx,), device=device, dtype=torch.float16),
            "X_lo": torch.empty((nx,), device=device, dtype=torch.float16),
            "Y": torch.empty((ny,), device=device, dtype=torch.float32),
            "r1": torch.empty((nr,), device=device, dtype=torch.float32),
            "r2": torch.empty((nr,), device=device, dtype=torch.float32),
        }
        _MRF_SCRATCH_CACHE[key] = e
    return (
        e["X_hi"].narrow(0, 0, nx).view(s_taps, C, N),
        e["X_lo"].narrow(0, 0, nx).view(s_taps, C, N),
        e["Y"].narrow(0, 0, ny).view(n_slots, C, N),
        e["r1"].narrow(0, 0, nr).view(3, bc, L_pad),
        e["r2"].narrow(0, 0, nr).view(3, bc, L_pad),
    )


def _get_bwd_scratch(
    device: torch.device, stream: int, n_slots: int, s_taps: int, B: int, C: int, L_pad: int, bc_tiles: int
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    key = (device.index, stream)
    e = _MRF_BWD_SCRATCH_CACHE.get(key)
    N, bc = B * L_pad, B * C
    nc, ny, nr, nf, np_ = s_taps * C * N, n_slots * C * N, 3 * bc * L_pad, 3 * C * N, 18 * bc_tiles
    if (
        e is None
        or e["col_hi"].numel() < nc
        or e["slots"].numel() < ny
        or e["res_a"].numel() < nr
        or e["flat_hi"].numel() < nf
        or e["da_p"].numel() < np_
    ):
        if len(_MRF_BWD_SCRATCH_CACHE) >= _MAX_CACHE_ENTRIES:
            _MRF_BWD_SCRATCH_CACHE.pop(next(iter(_MRF_BWD_SCRATCH_CACHE)))
        e = {
            "col_hi": torch.empty((nc,), device=device, dtype=torch.float16),
            "col_lo": torch.empty((nc,), device=device, dtype=torch.float16),
            "slots": torch.empty((ny,), device=device, dtype=torch.float32),
            "res_a": torch.empty((nr,), device=device, dtype=torch.float32),
            "res_b": torch.empty((nr,), device=device, dtype=torch.float32),
            "flat_hi": torch.empty((nf,), device=device, dtype=torch.float16),
            "flat_lo": torch.empty((nf,), device=device, dtype=torch.float16),
            "da_p": torch.empty((np_,), device=device, dtype=torch.float32),
            "dbeta_p": torch.empty((np_,), device=device, dtype=torch.float32),
            "db_p": torch.empty((np_,), device=device, dtype=torch.float32),
        }
        _MRF_BWD_SCRATCH_CACHE[key] = e
    return (
        e["col_hi"].narrow(0, 0, nc).view(s_taps, C, N),
        e["col_lo"].narrow(0, 0, nc).view(s_taps, C, N),
        e["slots"].narrow(0, 0, ny).view(n_slots, C, N),
        e["res_a"].narrow(0, 0, nr).view(3, bc, L_pad),
        e["res_b"].narrow(0, 0, nr).view(3, bc, L_pad),
        e["flat_hi"].narrow(0, 0, nf).view(3, C, N),
        e["flat_lo"].narrow(0, 0, nf).view(3, C, N),
        e["da_p"].narrow(0, 0, np_).view(6, 3, bc_tiles),
        e["dbeta_p"].narrow(0, 0, np_).view(6, 3, bc_tiles),
        e["db_p"].narrow(0, 0, np_).view(6, 3, bc_tiles),
    )


def _select_mrf_tile_l(L: int) -> int:
    return 256 if L <= 256 else 512


def _get_conv_weight(conv: nn.Conv1d) -> torch.Tensor:
    if hasattr(conv, "weight_g") and hasattr(conv, "weight_v"):
        return torch._weight_norm(conv.weight_v, conv.weight_g, dim=0)
    return conv.weight


def _conv_weight_version_key(conv: nn.Conv1d) -> tuple:
    if hasattr(conv, "weight_g") and hasattr(conv, "weight_v"):
        wg, wv = conv.weight_g, conv.weight_v
        return (wg.data_ptr(), wg._version, wv.data_ptr(), wv._version)
    w = conv.weight
    return (w.data_ptr(), w._version)


def is_mrf_fusion_supported(blocks: Sequence[nn.Module], x: torch.Tensor | None = None) -> bool:
    """Return True if ``blocks`` (and optional input ``x``) fit cuTile MRF macro-fusion."""
    if not HAS_CUTILE or len(blocks) != 3:
        return False
    ks: list[int] = []
    channels: int | None = None
    act_sig: tuple[str, bool, float] | None = None

    for blk in blocks:
        convs1 = getattr(blk, "convs1", None)
        convs2 = getattr(blk, "convs2", None)
        acts = getattr(blk, "activations", None)
        if convs1 is None or convs2 is None or acts is None:
            return False
        if len(convs1) != 3 or len(convs2) != 3 or len(acts) != 6:
            return False

        k_br: int | None = None
        for idx, (c1, c2) in enumerate(zip(convs1, convs2)):
            if not (isinstance(c1, nn.Conv1d) and isinstance(c2, nn.Conv1d)):
                return False
            if c1.bias is None or c2.bias is None or c1.stride != (1,) or c2.stride != (1,):
                return False
            if c1.groups != 1 or c2.groups != 1:
                return False
            if not (c1.in_channels == c1.out_channels == c2.in_channels == c2.out_channels):
                return False
            if channels is None:
                channels = c1.in_channels
                if channels < 64 or (channels % 64) != 0:
                    return False
            elif c1.in_channels != channels:
                return False
            d1 = _SUPPORTED_DILATIONS[idx]
            if c1.dilation != (d1,) or c2.dilation != (1,) or c1.kernel_size != c2.kernel_size:
                return False
            k_cur = c1.kernel_size[0]
            if k_br is None:
                k_br = k_cur
            elif k_cur != k_br:
                return False
            if c1.padding != ((k_br * d1 - d1) // 2,) or c2.padding != ((k_br - 1) // 2,):
                return False
        ks.append(k_br)

        for a_mod in acts:
            act = getattr(a_mod, "act", None)
            up = getattr(a_mod, "upsample", None)
            dn = getattr(a_mod, "downsample", None)
            lp = getattr(dn, "lowpass", None) if dn is not None else None
            if act is None or up is None or lp is None:
                return False
            if (
                getattr(up, "ratio", None) != 2
                or getattr(up, "kernel_size", None) != 12
                or getattr(lp, "stride", None) != 2
                or getattr(lp, "kernel_size", None) != 12
                or not (hasattr(up, "filter") and hasattr(lp, "filter"))
                or up.filter.numel() != 12
                or lp.filter.numel() != 12
            ):
                return False
            name = act.__class__.__name__
            if name not in ("Snake", "SnakeBeta") or not (
                hasattr(act, "alpha") and hasattr(act, "alpha_logscale")
            ):
                return False
            if name == "SnakeBeta" and not hasattr(act, "beta"):
                return False
            sig = (name, bool(act.alpha_logscale), float(getattr(act, "no_div_by_zero", 1e-9)))
            if act_sig is None:
                act_sig = sig
            elif sig != act_sig:
                return False

    if tuple(ks) not in _SUPPORTED_KERNEL_SETS:
        return False

    if x is not None:
        if (
            not x.is_cuda
            or x.dtype != torch.float32
            or x.ndim != 3
            or x.shape[0] < 1
            or x.shape[1] != channels
            or x.shape[2] < 1
        ):
            return False
        b0 = blocks[0].convs1[0].bias
        if not b0.is_cuda or b0.dtype != torch.float32:
            return False
    return True


if HAS_CUTILE:

    # ------------------------------------------------------------------
    # 1. Ozaki FP16 Weight Repacking (all 6 layers of 1 branch per launch)
    # ------------------------------------------------------------------

    @ct.kernel(occupancy=4)
    def _repack_weights_ozaki_kernel(
        W0, W1, W2, W3, W4, W5, Wf_hi, Wf_lo, Wb_hi, Wb_lo,
        K: int, tap_off: int, S_TAPS: ct.Constant[int], NEED_BWD: ct.Constant[int],
    ):
        """Split 6 Conv1d weights [C, C, K] into contiguous FP16 (W_hi, W_lo)."""
        k, bm, bn = ct.bid(0), ct.bid(1), ct.bid(2)
        k_rev = K - 1 - k

        w = ct.reshape(ct.load(W0, index=(bm, bn, k), shape=(64, 64, 1), check_bounds=False), (64, 64))
        wh = ct.astype(w, ct.float16)
        wl = ct.astype(w - ct.astype(wh, ct.float32), ct.float16)
        ct.store(Wf_hi, index=(tap_off + k, bm, bn), tile=ct.reshape(wh, (1, 64, 64)), check_bounds=False)
        ct.store(Wf_lo, index=(tap_off + k, bm, bn), tile=ct.reshape(wl, (1, 64, 64)), check_bounds=False)
        if NEED_BWD == 1:
            ct.store(Wb_hi, index=(tap_off + k_rev, bn, bm), tile=ct.reshape(ct.transpose(wh), (1, 64, 64)), check_bounds=False)
            ct.store(Wb_lo, index=(tap_off + k_rev, bn, bm), tile=ct.reshape(ct.transpose(wl), (1, 64, 64)), check_bounds=False)

        w = ct.reshape(ct.load(W1, index=(bm, bn, k), shape=(64, 64, 1), check_bounds=False), (64, 64))
        wh = ct.astype(w, ct.float16)
        wl = ct.astype(w - ct.astype(wh, ct.float32), ct.float16)
        ct.store(Wf_hi, index=(S_TAPS + tap_off + k, bm, bn), tile=ct.reshape(wh, (1, 64, 64)), check_bounds=False)
        ct.store(Wf_lo, index=(S_TAPS + tap_off + k, bm, bn), tile=ct.reshape(wl, (1, 64, 64)), check_bounds=False)
        if NEED_BWD == 1:
            ct.store(Wb_hi, index=(S_TAPS + tap_off + k_rev, bn, bm), tile=ct.reshape(ct.transpose(wh), (1, 64, 64)), check_bounds=False)
            ct.store(Wb_lo, index=(S_TAPS + tap_off + k_rev, bn, bm), tile=ct.reshape(ct.transpose(wl), (1, 64, 64)), check_bounds=False)

        w = ct.reshape(ct.load(W2, index=(bm, bn, k), shape=(64, 64, 1), check_bounds=False), (64, 64))
        wh = ct.astype(w, ct.float16)
        wl = ct.astype(w - ct.astype(wh, ct.float32), ct.float16)
        ct.store(Wf_hi, index=(2 * S_TAPS + tap_off + k, bm, bn), tile=ct.reshape(wh, (1, 64, 64)), check_bounds=False)
        ct.store(Wf_lo, index=(2 * S_TAPS + tap_off + k, bm, bn), tile=ct.reshape(wl, (1, 64, 64)), check_bounds=False)
        if NEED_BWD == 1:
            ct.store(Wb_hi, index=(2 * S_TAPS + tap_off + k_rev, bn, bm), tile=ct.reshape(ct.transpose(wh), (1, 64, 64)), check_bounds=False)
            ct.store(Wb_lo, index=(2 * S_TAPS + tap_off + k_rev, bn, bm), tile=ct.reshape(ct.transpose(wl), (1, 64, 64)), check_bounds=False)

        w = ct.reshape(ct.load(W3, index=(bm, bn, k), shape=(64, 64, 1), check_bounds=False), (64, 64))
        wh = ct.astype(w, ct.float16)
        wl = ct.astype(w - ct.astype(wh, ct.float32), ct.float16)
        ct.store(Wf_hi, index=(3 * S_TAPS + tap_off + k, bm, bn), tile=ct.reshape(wh, (1, 64, 64)), check_bounds=False)
        ct.store(Wf_lo, index=(3 * S_TAPS + tap_off + k, bm, bn), tile=ct.reshape(wl, (1, 64, 64)), check_bounds=False)
        if NEED_BWD == 1:
            ct.store(Wb_hi, index=(3 * S_TAPS + tap_off + k_rev, bn, bm), tile=ct.reshape(ct.transpose(wh), (1, 64, 64)), check_bounds=False)
            ct.store(Wb_lo, index=(3 * S_TAPS + tap_off + k_rev, bn, bm), tile=ct.reshape(ct.transpose(wl), (1, 64, 64)), check_bounds=False)

        w = ct.reshape(ct.load(W4, index=(bm, bn, k), shape=(64, 64, 1), check_bounds=False), (64, 64))
        wh = ct.astype(w, ct.float16)
        wl = ct.astype(w - ct.astype(wh, ct.float32), ct.float16)
        ct.store(Wf_hi, index=(4 * S_TAPS + tap_off + k, bm, bn), tile=ct.reshape(wh, (1, 64, 64)), check_bounds=False)
        ct.store(Wf_lo, index=(4 * S_TAPS + tap_off + k, bm, bn), tile=ct.reshape(wl, (1, 64, 64)), check_bounds=False)
        if NEED_BWD == 1:
            ct.store(Wb_hi, index=(4 * S_TAPS + tap_off + k_rev, bn, bm), tile=ct.reshape(ct.transpose(wh), (1, 64, 64)), check_bounds=False)
            ct.store(Wb_lo, index=(4 * S_TAPS + tap_off + k_rev, bn, bm), tile=ct.reshape(ct.transpose(wl), (1, 64, 64)), check_bounds=False)

        w = ct.reshape(ct.load(W5, index=(bm, bn, k), shape=(64, 64, 1), check_bounds=False), (64, 64))
        wh = ct.astype(w, ct.float16)
        wl = ct.astype(w - ct.astype(wh, ct.float32), ct.float16)
        ct.store(Wf_hi, index=(5 * S_TAPS + tap_off + k, bm, bn), tile=ct.reshape(wh, (1, 64, 64)), check_bounds=False)
        ct.store(Wf_lo, index=(5 * S_TAPS + tap_off + k, bm, bn), tile=ct.reshape(wl, (1, 64, 64)), check_bounds=False)
        if NEED_BWD == 1:
            ct.store(Wb_hi, index=(5 * S_TAPS + tap_off + k_rev, bn, bm), tile=ct.reshape(ct.transpose(wh), (1, 64, 64)), check_bounds=False)
            ct.store(Wb_lo, index=(5 * S_TAPS + tap_off + k_rev, bn, bm), tile=ct.reshape(ct.transpose(wl), (1, 64, 64)), check_bounds=False)

    # ------------------------------------------------------------------
    # 2. 3-Branch Parallel Ozaki FP16 Conv (Fwd + Bwd dX), 2-CTA & 1-CTA
    # ------------------------------------------------------------------

    @ct.kernel(num_ctas=2, occupancy=1)
    def _conv_3branch_ozaki_2cta_kernel(
        X_hi, X_lo, W_hi, W_lo, Y_slots, layer: int,
        K0: ct.Constant[int], K1: ct.Constant[int], K2: ct.Constant[int],
        S_TAPS: ct.Constant[int], K_BLOCKS: ct.Constant[int], BM: ct.Constant[int],
    ):
        """All 3 MRF branches in one single-accumulator 3-MMA Ozaki FP16 2-CTA kernel."""
        slot, bm, bn = ct.bid(0), ct.bid(1), ct.bid(2)
        S0, S1, S2 = (K0 + 1) // 2, (K1 + 1) // 2, (K2 + 1) // 2
        if slot < S0:
            tap_start = slot * 2
            n_taps = 2
            if slot == S0 - 1:
                n_taps = 1
        elif slot < S0 + S1:
            ls = slot - S0
            tap_start = K0 + ls * 2
            n_taps = 2
            if ls == S1 - 1:
                n_taps = 1
        else:
            ls = slot - (S0 + S1)
            tap_start = K0 + K1 + ls * 2
            n_taps = 2
            if ls == S2 - 1:
                n_taps = 1

        w_base = layer * S_TAPS + tap_start
        acc = ct.zeros((BM, 128), dtype=ct.float32)
        for dk in range(n_taps * K_BLOCKS):
            dt = dk // K_BLOCKS
            ki = dk - dt * K_BLOCKS
            wh = ct.reshape(ct.load(W_hi, index=(w_base + dt, bm, ki), shape=(1, BM, 64), latency=6, check_bounds=False), (BM, 64))
            wl = ct.reshape(ct.load(W_lo, index=(w_base + dt, bm, ki), shape=(1, BM, 64), latency=6, check_bounds=False), (BM, 64))
            xh = ct.reshape(ct.load(X_hi, index=(tap_start + dt, ki, bn), shape=(1, 64, 128), latency=6, check_bounds=False), (64, 128))
            xl = ct.reshape(ct.load(X_lo, index=(tap_start + dt, ki, bn), shape=(1, 64, 128), latency=6, check_bounds=False), (64, 128))
            acc = ct.mma(wh, xh, acc)
            acc = ct.mma(wh, xl, acc)
            acc = ct.mma(wl, xh, acc)
        ct.store(Y_slots, index=(slot, bm, bn), tile=ct.reshape(acc, (1, BM, 128)), check_bounds=False)

    @ct.kernel(occupancy=2)
    def _conv_3branch_ozaki_1cta_kernel(
        X_hi, X_lo, W_hi, W_lo, Y_slots, layer: int,
        K0: ct.Constant[int], K1: ct.Constant[int], K2: ct.Constant[int],
        S_TAPS: ct.Constant[int], K_BLOCKS: ct.Constant[int], BM: ct.Constant[int],
    ):
        """1-CTA companion for C == 64 (tile 64x128x64)."""
        slot, bm, bn = ct.bid(0), ct.bid(1), ct.bid(2)
        S0, S1, S2 = (K0 + 1) // 2, (K1 + 1) // 2, (K2 + 1) // 2
        if slot < S0:
            tap_start = slot * 2
            n_taps = 2
            if slot == S0 - 1:
                n_taps = 1
        elif slot < S0 + S1:
            ls = slot - S0
            tap_start = K0 + ls * 2
            n_taps = 2
            if ls == S1 - 1:
                n_taps = 1
        else:
            ls = slot - (S0 + S1)
            tap_start = K0 + K1 + ls * 2
            n_taps = 2
            if ls == S2 - 1:
                n_taps = 1

        w_base = layer * S_TAPS + tap_start
        acc = ct.zeros((BM, 128), dtype=ct.float32)
        for dk in range(n_taps * K_BLOCKS):
            dt = dk // K_BLOCKS
            ki = dk - dt * K_BLOCKS
            wh = ct.reshape(ct.load(W_hi, index=(w_base + dt, bm, ki), shape=(1, BM, 64), latency=6, check_bounds=False), (BM, 64))
            wl = ct.reshape(ct.load(W_lo, index=(w_base + dt, bm, ki), shape=(1, BM, 64), latency=6, check_bounds=False), (BM, 64))
            xh = ct.reshape(ct.load(X_hi, index=(tap_start + dt, ki, bn), shape=(1, 64, 128), latency=6, check_bounds=False), (64, 128))
            xl = ct.reshape(ct.load(X_lo, index=(tap_start + dt, ki, bn), shape=(1, 64, 128), latency=6, check_bounds=False), (64, 128))
            acc = ct.mma(wh, xh, acc)
            acc = ct.mma(wh, xl, acc)
            acc = ct.mma(wl, xh, acc)
        ct.store(Y_slots, index=(slot, bm, bn), tile=ct.reshape(acc, (1, BM, 128)), check_bounds=False)

    # ------------------------------------------------------------------
    # 3. Fused 3-Branch Forward Activation + Slot Reduce + Im2col Scatter
    # ------------------------------------------------------------------

    @ct.kernel(occupancy=_ACT_OCC)
    def _mrf_act_fwd_fused_kernel(
        x_in, Y_slots, bias, res_in, res_out, U_e_out, U_o_out, X_hi, X_lo,
        slot_buf, filters, alpha, beta,
        C: int, L: int, L_pad: int, num_bl: int, bc_tiles: int, total_tiles: int, eps: float,
        K0: ct.Constant[int], K1: ct.Constant[int], K2: ct.Constant[int], DIL: ct.Constant[int],
        TILE_L: ct.Constant[int], M: ct.Constant[int],
        STAGE_IS_INPUT: ct.Constant[int], ADD_RES: ct.Constant[int], RES_IS_SHARED: ct.Constant[int],
        SAVE_RES: ct.Constant[int], SAVE_U: ct.Constant[int],
        LOGSCALE: ct.Constant[int], IS_BETA: ct.Constant[int],
    ):
        """Fused slot-reduce + bias + residual + Up2x->Snake/SnakeBeta->Down2x + FP16 im2col."""
        pid = ct.bid(0)
        num_ctas = ct.num_blocks(0)
        x_row, se_row, so_row = pid * 3, pid * 3 + 1, pid * 3 + 2

        u0 = 2.0 * ct.load(filters, index=(0,), shape=(1,), allow_tma=False, check_bounds=False)
        u1 = 2.0 * ct.load(filters, index=(1,), shape=(1,), allow_tma=False, check_bounds=False)
        u2 = 2.0 * ct.load(filters, index=(2,), shape=(1,), allow_tma=False, check_bounds=False)
        u3 = 2.0 * ct.load(filters, index=(3,), shape=(1,), allow_tma=False, check_bounds=False)
        u4 = 2.0 * ct.load(filters, index=(4,), shape=(1,), allow_tma=False, check_bounds=False)
        u5 = 2.0 * ct.load(filters, index=(5,), shape=(1,), allow_tma=False, check_bounds=False)
        u6 = 2.0 * ct.load(filters, index=(6,), shape=(1,), allow_tma=False, check_bounds=False)
        u7 = 2.0 * ct.load(filters, index=(7,), shape=(1,), allow_tma=False, check_bounds=False)
        u8 = 2.0 * ct.load(filters, index=(8,), shape=(1,), allow_tma=False, check_bounds=False)
        u9 = 2.0 * ct.load(filters, index=(9,), shape=(1,), allow_tma=False, check_bounds=False)
        u10 = 2.0 * ct.load(filters, index=(10,), shape=(1,), allow_tma=False, check_bounds=False)
        u11 = 2.0 * ct.load(filters, index=(11,), shape=(1,), allow_tma=False, check_bounds=False)
        d0 = ct.load(filters, index=(12,), shape=(1,), allow_tma=False, check_bounds=False)
        d1 = ct.load(filters, index=(13,), shape=(1,), allow_tma=False, check_bounds=False)
        d2 = ct.load(filters, index=(14,), shape=(1,), allow_tma=False, check_bounds=False)
        d3 = ct.load(filters, index=(15,), shape=(1,), allow_tma=False, check_bounds=False)
        d4 = ct.load(filters, index=(16,), shape=(1,), allow_tma=False, check_bounds=False)
        d5 = ct.load(filters, index=(17,), shape=(1,), allow_tma=False, check_bounds=False)
        d6 = ct.load(filters, index=(18,), shape=(1,), allow_tma=False, check_bounds=False)
        d7 = ct.load(filters, index=(19,), shape=(1,), allow_tma=False, check_bounds=False)
        d8 = ct.load(filters, index=(20,), shape=(1,), allow_tma=False, check_bounds=False)
        d9 = ct.load(filters, index=(21,), shape=(1,), allow_tma=False, check_bounds=False)
        d10 = ct.load(filters, index=(22,), shape=(1,), allow_tma=False, check_bounds=False)
        d11 = ct.load(filters, index=(23,), shape=(1,), allow_tma=False, check_bounds=False)

        k_main = ct.arange(TILE_L, dtype=ct.int32)
        m_idx = ct.arange(M, dtype=ct.int32)
        m_base = m_idx * 4
        h_idx = ct.arange(8, dtype=ct.int32)
        h_off = ct.where(h_idx < 4, h_idx - 4, h_idx + (TILE_L - 4))
        hx_idx = ct.arange(16, dtype=ct.int32)
        hx_off = ct.where(hx_idx < 8, hx_idx - 8, hx_idx + (TILE_L - 8))
        Lm1 = L - 1
        z16 = ct.zeros((TILE_L,), dtype=ct.float16)

        xm3_i = ct.where(m_idx == 0, TILE_L + 5, m_base - 3)
        xm2_i = ct.where(m_idx == 0, TILE_L + 6, m_base - 2)
        xm1_i = ct.where(m_idx == 0, TILE_L + 7, m_base - 1)
        xp1_i = ct.where(m_idx == M - 1, TILE_L + 8, m_base + 4)
        xp2_i = ct.where(m_idx == M - 1, TILE_L + 9, m_base + 5)
        xp3_i = ct.where(m_idx == M - 1, TILE_L + 10, m_base + 6)
        e_m2_i = ct.where(m_idx == 0, TILE_L + 2, m_base - 2)
        e_m1_i = ct.where(m_idx == 0, TILE_L + 3, m_base - 1)
        e_p1_i = ct.where(m_idx == M - 1, TILE_L + 4, m_base + 4)
        e_p2_i = ct.where(m_idx == M - 1, TILE_L + 5, m_base + 5)
        e_p3_i = ct.where(m_idx == M - 1, TILE_L + 6, m_base + 6)
        o_m3_i = ct.where(m_idx == 0, TILE_L + 1, m_base - 3)
        S0, S1, S2 = (K0 + 1) // 2, (K1 + 1) // 2, (K2 + 1) // 2

        tile_id = pid
        while tile_id < total_tiles:
            br = tile_id // bc_tiles
            rem = tile_id - br * bc_tiles
            n_bc = rem // num_bl
            bl = rem - n_bc * num_bl
            b = n_bc // C
            c = n_bc - b * C
            l0, b_off, tile_col = bl * TILE_L, b * L_pad, b * num_bl + bl
            i = l0 + k_main

            if br == 0:
                slot_start, num_slots, tap_base, K_br = 0, S0, 0, K0
            elif br == 1:
                slot_start, num_slots, tap_base, K_br = S0, S1, K0, K1
            else:
                slot_start, num_slots, tap_base, K_br = S0 + S1, S2, K0 + K1, K2

            # Stage 0: Assemble x_s (main + 16-elem halo) into L1 slot_buf[x_row]
            ihx_c = ct.minimum(ct.maximum(l0 + hx_off, 0), Lm1)
            if STAGE_IS_INPUT == 1:
                if l0 + TILE_L <= L:
                    x_vec = ct.reshape(ct.load(x_in, index=(n_bc, bl), shape=(1, TILE_L), allow_tma=False, check_bounds=False), (TILE_L,))
                else:
                    x_vec = ct.gather(x_in, (n_bc, ct.minimum(i, Lm1)), check_bounds=False)
                xh_vec = ct.gather(x_in, (n_bc, ihx_c), check_bounds=False)
            else:
                bv = ct.reshape(ct.load(bias, index=(br, c), shape=(1, 1), allow_tma=False, check_bounds=False), ())
                x_vec = ct.zeros((TILE_L,), dtype=ct.float32) + bv
                xh_vec = ct.zeros((16,), dtype=ct.float32) + bv
                for sl in range(num_slots):
                    x_vec = x_vec + ct.reshape(ct.load(Y_slots, index=(slot_start + sl, c, tile_col), shape=(1, 1, TILE_L), allow_tma=False, check_bounds=False), (TILE_L,))
                    xh_vec = xh_vec + ct.gather(Y_slots, (slot_start + sl, c, b_off + ihx_c), check_bounds=False)
                if ADD_RES == 1:
                    if RES_IS_SHARED == 1:
                        r_br = 0
                        if l0 + TILE_L <= L:
                            x_vec = x_vec + ct.reshape(ct.load(res_in, index=(0, n_bc, bl), shape=(1, 1, TILE_L), allow_tma=False, check_bounds=False), (TILE_L,))
                        else:
                            x_vec = x_vec + ct.gather(res_in, (0, n_bc, ct.minimum(i, Lm1)), check_bounds=False)
                    else:
                        r_br = br
                        x_vec = x_vec + ct.reshape(ct.load(res_in, index=(r_br, n_bc, bl), shape=(1, 1, TILE_L), allow_tma=False, check_bounds=False), (TILE_L,))
                    xh_vec = xh_vec + ct.gather(res_in, (r_br, n_bc, ihx_c), check_bounds=False)
                if SAVE_RES == 1:
                    ct.store(res_out, index=(br, n_bc, bl), tile=ct.reshape(x_vec, (1, 1, TILE_L)), allow_tma=False, check_bounds=False)

            ct.store(slot_buf, index=(x_row, 0), tile=ct.reshape(x_vec, (1, TILE_L)), allow_tma=False, check_bounds=False)
            ct.scatter(slot_buf, (x_row, TILE_L + hx_idx), xh_vec, check_bounds=False)

            # Stage 1: UpSample2x (main) + optional save (U_e, U_o)
            a = ct.reshape(ct.load(alpha, index=(br, c), shape=(1, 1), allow_tma=False, check_bounds=False), ())
            if LOGSCALE == 1:
                a = ct.exp2(a * _LOG2E, flush_to_zero=True)
            if IS_BETA == 1:
                bt = ct.reshape(ct.load(beta, index=(br, c), shape=(1, 1), allow_tma=False, check_bounds=False), ())
                if LOGSCALE == 1:
                    bt = ct.exp2(bt * _LOG2E, flush_to_zero=True)
            else:
                bt = a
            inv_b = 1.0 / (bt + eps)

            if l0 + TILE_L <= L:
                x2d = ct.reshape(x_vec, (M, 4))
                xm3 = ct.reshape(ct.gather(slot_buf, (x_row, xm3_i), check_bounds=False), (M, 1))
                xm2 = ct.reshape(ct.gather(slot_buf, (x_row, xm2_i), check_bounds=False), (M, 1))
                xm1 = ct.reshape(ct.gather(slot_buf, (x_row, xm1_i), check_bounds=False), (M, 1))
                c0 = ct.extract(x2d, index=(0, 0), shape=(M, 1))
                c1 = ct.extract(x2d, index=(0, 1), shape=(M, 1))
                c2 = ct.extract(x2d, index=(0, 2), shape=(M, 1))
                c3 = ct.extract(x2d, index=(0, 3), shape=(M, 1))
                xp1 = ct.reshape(ct.gather(slot_buf, (x_row, xp1_i), check_bounds=False), (M, 1))
                xp2 = ct.reshape(ct.gather(slot_buf, (x_row, xp2_i), check_bounds=False), (M, 1))
                xp3 = ct.reshape(ct.gather(slot_buf, (x_row, xp3_i), check_bounds=False), (M, 1))
                ze0 = u11 * xm3 + u9 * xm2 + u7 * xm1 + u5 * c0 + u3 * c1 + u1 * c2
                ze1 = u11 * xm2 + u9 * xm1 + u7 * c0 + u5 * c1 + u3 * c2 + u1 * c3
                ze2 = u11 * xm1 + u9 * c0 + u7 * c1 + u5 * c2 + u3 * c3 + u1 * xp1
                ze3 = u11 * c0 + u9 * c1 + u7 * c2 + u5 * c3 + u3 * xp1 + u1 * xp2
                zo0 = u10 * xm2 + u8 * xm1 + u6 * c0 + u4 * c1 + u2 * c2 + u0 * c3
                zo1 = u10 * xm1 + u8 * c0 + u6 * c1 + u4 * c2 + u2 * c3 + u0 * xp1
                zo2 = u10 * c0 + u8 * c1 + u6 * c2 + u4 * c3 + u2 * xp1 + u0 * xp2
                zo3 = u10 * c1 + u8 * c2 + u6 * c3 + u4 * xp1 + u2 * xp2 + u0 * xp3
                ze = ct.reshape(ct.cat((ct.cat((ze0, ze1), axis=1), ct.cat((ze2, ze3), axis=1)), axis=1), (TILE_L,))
                zo = ct.reshape(ct.cat((ct.cat((zo0, zo1), axis=1), ct.cat((zo2, zo3), axis=1)), axis=1), (TILE_L,))
            else:
                ic = ct.minimum(i, Lm1)
                idx = ct.maximum(ic - 3, 0) - l0
                xv = ct.gather(slot_buf, (x_row, ct.where(idx < 0, TILE_L + 8 + idx, idx)), check_bounds=False)
                ze = u11 * xv
                idx = ct.maximum(ic - 2, 0) - l0
                xv = ct.gather(slot_buf, (x_row, ct.where(idx < 0, TILE_L + 8 + idx, idx)), check_bounds=False)
                ze, zo = ze + u9 * xv, u10 * xv
                idx = ct.maximum(ic - 1, 0) - l0
                xv = ct.gather(slot_buf, (x_row, ct.where(idx < 0, TILE_L + 8 + idx, idx)), check_bounds=False)
                ze, zo = ze + u7 * xv, zo + u8 * xv
                xv = ct.gather(slot_buf, (x_row, ic - l0), check_bounds=False)
                ze, zo = ze + u5 * xv, zo + u6 * xv
                xv = ct.gather(slot_buf, (x_row, ct.minimum(ic + 1, Lm1) - l0), check_bounds=False)
                ze, zo = ze + u3 * xv, zo + u4 * xv
                xv = ct.gather(slot_buf, (x_row, ct.minimum(ic + 2, Lm1) - l0), check_bounds=False)
                ze, zo = ze + u1 * xv, zo + u2 * xv
                xv = ct.gather(slot_buf, (x_row, ct.minimum(ic + 3, Lm1) - l0), check_bounds=False)
                zo = zo + u0 * xv

            if SAVE_U == 1:
                ct.store(U_e_out, index=(br, n_bc, bl), tile=ct.reshape(ze, (1, 1, TILE_L)), allow_tma=False, check_bounds=False)
                ct.store(U_o_out, index=(br, n_bc, bl), tile=ct.reshape(zo, (1, 1, TILE_L)), allow_tma=False, check_bounds=False)

            # Stage 2: Snake/SnakeBeta + exact 2L boundary replication (main + 8-elem halo)
            se, so = ct.sin(ze * a), ct.sin(zo * a)
            he, ho = ze + inv_b * (se * se), zo + inv_b * (so * so)
            he_s = ct.where(i >= L, ho, he)
            ct.store(slot_buf, index=(se_row, 0), tile=ct.reshape(he_s, (1, TILE_L)), allow_tma=False, check_bounds=False)
            ct.store(slot_buf, index=(so_row, 0), tile=ct.reshape(ho, (1, TILE_L)), allow_tma=False, check_bounds=False)

            ih = l0 + h_off
            ihc = ct.minimum(ct.maximum(ih, 0), Lm1)
            di = ct.maximum(ihc - 3, 0) - l0
            xh = ct.gather(slot_buf, (x_row, ct.where(di < 0, TILE_L + 8 + di, ct.where(di >= TILE_L, di + 8, di))), check_bounds=False)
            zeh = u11 * xh
            di = ct.maximum(ihc - 2, 0) - l0
            xh = ct.gather(slot_buf, (x_row, ct.where(di < 0, TILE_L + 8 + di, ct.where(di >= TILE_L, di + 8, di))), check_bounds=False)
            zeh, zoh = zeh + u9 * xh, u10 * xh
            di = ct.maximum(ihc - 1, 0) - l0
            xh = ct.gather(slot_buf, (x_row, ct.where(di < 0, TILE_L + 8 + di, ct.where(di >= TILE_L, di + 8, di))), check_bounds=False)
            zeh, zoh = zeh + u7 * xh, zoh + u8 * xh
            di = ihc - l0
            xh = ct.gather(slot_buf, (x_row, ct.where(di < 0, TILE_L + 8 + di, ct.where(di >= TILE_L, di + 8, di))), check_bounds=False)
            zeh, zoh = zeh + u5 * xh, zoh + u6 * xh
            di = ct.minimum(ihc + 1, Lm1) - l0
            xh = ct.gather(slot_buf, (x_row, ct.where(di < 0, TILE_L + 8 + di, ct.where(di >= TILE_L, di + 8, di))), check_bounds=False)
            zeh, zoh = zeh + u3 * xh, zoh + u4 * xh
            di = ct.minimum(ihc + 2, Lm1) - l0
            xh = ct.gather(slot_buf, (x_row, ct.where(di < 0, TILE_L + 8 + di, ct.where(di >= TILE_L, di + 8, di))), check_bounds=False)
            zeh, zoh = zeh + u1 * xh, zoh + u2 * xh
            di = ct.minimum(ihc + 3, Lm1) - l0
            xh = ct.gather(slot_buf, (x_row, ct.where(di < 0, TILE_L + 8 + di, ct.where(di >= TILE_L, di + 8, di))), check_bounds=False)
            zoh = zoh + u0 * xh

            seh, soh = ct.sin(zeh * a), ct.sin(zoh * a)
            heh, hoh = zeh + inv_b * (seh * seh), zoh + inv_b * (soh * soh)
            ct.scatter(slot_buf, (se_row, TILE_L + h_idx), ct.where(ih >= L, hoh, heh), check_bounds=False)
            ct.scatter(slot_buf, (so_row, TILE_L + h_idx), ct.where(ih < 0, heh, hoh), check_bounds=False)

            # Stage 3: DownSample2x
            he2, ho2 = ct.reshape(he_s, (M, 4)), ct.reshape(ho, (M, 4))
            em2 = ct.reshape(ct.gather(slot_buf, (se_row, e_m2_i), check_bounds=False), (M, 1))
            em1 = ct.reshape(ct.gather(slot_buf, (se_row, e_m1_i), check_bounds=False), (M, 1))
            ec0 = ct.extract(he2, index=(0, 0), shape=(M, 1))
            ec1 = ct.extract(he2, index=(0, 1), shape=(M, 1))
            ec2 = ct.extract(he2, index=(0, 2), shape=(M, 1))
            ec3 = ct.extract(he2, index=(0, 3), shape=(M, 1))
            ep1 = ct.reshape(ct.gather(slot_buf, (se_row, e_p1_i), check_bounds=False), (M, 1))
            ep2 = ct.reshape(ct.gather(slot_buf, (se_row, e_p2_i), check_bounds=False), (M, 1))
            ep3 = ct.reshape(ct.gather(slot_buf, (se_row, e_p3_i), check_bounds=False), (M, 1))
            om3 = ct.reshape(ct.gather(slot_buf, (so_row, o_m3_i), check_bounds=False), (M, 1))
            om2 = ct.reshape(ct.gather(slot_buf, (so_row, e_m2_i), check_bounds=False), (M, 1))
            om1 = ct.reshape(ct.gather(slot_buf, (so_row, e_m1_i), check_bounds=False), (M, 1))
            oc0 = ct.extract(ho2, index=(0, 0), shape=(M, 1))
            oc1 = ct.extract(ho2, index=(0, 1), shape=(M, 1))
            oc2 = ct.extract(ho2, index=(0, 2), shape=(M, 1))
            oc3 = ct.extract(ho2, index=(0, 3), shape=(M, 1))
            op1 = ct.reshape(ct.gather(slot_buf, (so_row, e_p1_i), check_bounds=False), (M, 1))
            op2 = ct.reshape(ct.gather(slot_buf, (so_row, e_p2_i), check_bounds=False), (M, 1))

            y0 = d1 * em2 + d3 * em1 + d5 * ec0 + d7 * ec1 + d9 * ec2 + d11 * ec3 + d0 * om3 + d2 * om2 + d4 * om1 + d6 * oc0 + d8 * oc1 + d10 * oc2
            y1 = d1 * em1 + d3 * ec0 + d5 * ec1 + d7 * ec2 + d9 * ec3 + d11 * ep1 + d0 * om2 + d2 * om1 + d4 * oc0 + d6 * oc1 + d8 * oc2 + d10 * oc3
            y2 = d1 * ec0 + d3 * ec1 + d5 * ec2 + d7 * ec3 + d9 * ep1 + d11 * ep2 + d0 * om1 + d2 * oc0 + d4 * oc1 + d6 * oc2 + d8 * oc3 + d10 * op1
            y3 = d1 * ec1 + d3 * ec2 + d5 * ec3 + d7 * ep1 + d9 * ep2 + d11 * ep3 + d0 * oc0 + d2 * oc1 + d4 * oc2 + d6 * oc3 + d8 * op1 + d10 * op2
            y_act = ct.reshape(ct.cat((ct.cat((y0, y1), axis=1), ct.cat((y2, y3), axis=1)), axis=1), (TILE_L,))

            # Stage 4: Ozaki FP16 split & dilated im2col scatter
            y_hi = ct.astype(y_act, ct.float16)
            y_lo = ct.astype(y_act - ct.astype(y_hi, ct.float32), ct.float16)
            half_k = (K_br - 1) // 2
            pad = half_k * DIL
            need_zero = (l0 < pad) or (l0 + TILE_L + pad > L)
            for k in range(K_br):
                tap = tap_base + k
                shift = (k - half_k) * DIL
                if shift == 0:
                    ct.store(X_hi, index=(tap, c, tile_col), tile=ct.reshape(ct.where(i < L, y_hi, z16), (1, 1, TILE_L)), allow_tma=False, check_bounds=False)
                    ct.store(X_lo, index=(tap, c, tile_col), tile=ct.reshape(ct.where(i < L, y_lo, z16), (1, 1, TILE_L)), allow_tma=False, check_bounds=False)
                else:
                    t_out = i - shift
                    idx_p = ct.where((i < L) & (t_out >= 0) & (t_out < L), b_off + t_out, -1)
                    ct.scatter(X_hi, (tap, c, idx_p), y_hi, check_bounds=True)
                    ct.scatter(X_lo, (tap, c, idx_p), y_lo, check_bounds=True)
                    if need_zero:
                        idx_z = ct.where((i >= L) | (i + shift < 0) | (i + shift >= L), b_off + i, -1)
                        ct.scatter(X_hi, (tap, c, idx_z), z16, check_bounds=True)
                        ct.scatter(X_lo, (tap, c, idx_z), z16, check_bounds=True)
            tile_id = tile_id + num_ctas

    @ct.kernel(occupancy=_ACT_OCC)
    def _mrf_final_reduce_kernel(
        Y_slots, bias5, r2_buf, out, C: int, num_bl: int,
        N_SLOTS: ct.Constant[int], TILE_L: ct.Constant[int],
    ):
        """Reduce stage-5 conv slots + bias5 + r2 and average by 1/3."""
        n_bc, bl = ct.bid(0), ct.bid(1)
        b = n_bc // C
        c = n_bc - b * C
        tile_col = b * num_bl + bl
        b_sum = (
            ct.reshape(ct.load(bias5, index=(0, c), shape=(1, 1), allow_tma=False, check_bounds=False), ())
            + ct.reshape(ct.load(bias5, index=(1, c), shape=(1, 1), allow_tma=False, check_bounds=False), ())
            + ct.reshape(ct.load(bias5, index=(2, c), shape=(1, 1), allow_tma=False, check_bounds=False), ())
        )
        acc = (
            ct.reshape(ct.load(r2_buf, index=(0, n_bc, bl), shape=(1, 1, TILE_L), allow_tma=False, check_bounds=False), (TILE_L,))
            + ct.reshape(ct.load(r2_buf, index=(1, n_bc, bl), shape=(1, 1, TILE_L), allow_tma=False, check_bounds=False), (TILE_L,))
            + ct.reshape(ct.load(r2_buf, index=(2, n_bc, bl), shape=(1, 1, TILE_L), allow_tma=False, check_bounds=False), (TILE_L,))
            + b_sum
        )
        for sl in range(N_SLOTS):
            acc = acc + ct.reshape(ct.load(Y_slots, index=(sl, c, tile_col), shape=(1, 1, TILE_L), allow_tma=False, check_bounds=False), (TILE_L,))
        ct.store(out, index=(n_bc, bl), tile=ct.reshape(acc * (1.0 / 3.0), (1, TILE_L)), allow_tma=False)

    # ------------------------------------------------------------------
    # 4. Backward Init + Fused 3-Branch Backward Activation + Param Reduce
    # ------------------------------------------------------------------

    @ct.kernel(occupancy=_ACT_OCC)
    def _mrf_init_bwd_kernel(
        d_out, dY_col_hi, dY_col_lo, dY_flat_hi, dY_flat_lo, d_b_part,
        C: int, L: int, L_pad: int, num_bl: int, bc_tiles: int, total_tiles: int,
        K0: ct.Constant[int], K1: ct.Constant[int], K2: ct.Constant[int],
        TILE_L: ct.Constant[int], NEED_DW: ct.Constant[int], NEED_DB: ct.Constant[int],
    ):
        """Scale d_out by 1/3, record d_b5 partials, and scatter conv_5 backward inputs."""
        pid, num_ctas = ct.bid(0), ct.num_blocks(0)
        k_main = ct.arange(TILE_L, dtype=ct.int32)
        z16 = ct.zeros((TILE_L,), dtype=ct.float16)

        tile_id = pid
        while tile_id < total_tiles:
            br = tile_id // bc_tiles
            rem = tile_id - br * bc_tiles
            n_bc = rem // num_bl
            bl = rem - n_bc * num_bl
            b = n_bc // C
            c = n_bc - b * C
            l0, b_off, tile_col = bl * TILE_L, b * L_pad, b * num_bl + bl
            i = l0 + k_main

            dy = ct.reshape(ct.load(d_out, index=(n_bc, bl), shape=(1, TILE_L), allow_tma=False, padding_mode=ct.PaddingMode.ZERO), (TILE_L,))
            dy = ct.where(i < L, dy * (1.0 / 3.0), 0.0)
            if NEED_DB == 1:
                ct.scatter(d_b_part, (5, br, rem), ct.sum(dy), check_bounds=False)

            dy_hi = ct.astype(dy, ct.float16)
            dy_lo = ct.astype(dy - ct.astype(dy_hi, ct.float32), ct.float16)
            if NEED_DW == 1:
                ct.store(dY_flat_hi, index=(br, c, tile_col), tile=ct.reshape(dy_hi, (1, 1, TILE_L)), allow_tma=False, check_bounds=False)
                ct.store(dY_flat_lo, index=(br, c, tile_col), tile=ct.reshape(dy_lo, (1, 1, TILE_L)), allow_tma=False, check_bounds=False)

            if br == 0:
                tap_base, K_br = 0, K0
            elif br == 1:
                tap_base, K_br = K0, K1
            else:
                tap_base, K_br = K0 + K1, K2

            half_k = (K_br - 1) // 2
            need_zero = (l0 < half_k) or (l0 + TILE_L + half_k > L)
            for k in range(K_br):
                tap, shift = tap_base + k, k - half_k
                if shift == 0:
                    ct.store(dY_col_hi, index=(tap, c, tile_col), tile=ct.reshape(dy_hi, (1, 1, TILE_L)), allow_tma=False, check_bounds=False)
                    ct.store(dY_col_lo, index=(tap, c, tile_col), tile=ct.reshape(dy_lo, (1, 1, TILE_L)), allow_tma=False, check_bounds=False)
                else:
                    t_out = i - shift
                    idx_p = ct.where((i < L) & (t_out >= 0) & (t_out < L), b_off + t_out, -1)
                    ct.scatter(dY_col_hi, (tap, c, idx_p), dy_hi, check_bounds=True)
                    ct.scatter(dY_col_lo, (tap, c, idx_p), dy_lo, check_bounds=True)
                    if need_zero:
                        idx_z = ct.where((i >= L) | (i + shift < 0) | (i + shift >= L), b_off + i, -1)
                        ct.scatter(dY_col_hi, (tap, c, idx_z), z16, check_bounds=True)
                        ct.scatter(dY_col_lo, (tap, c, idx_z), z16, check_bounds=True)
            tile_id = tile_id + num_ctas

    @ct.kernel(occupancy=_ACT_OCC)
    def _mrf_act_bwd_fused_kernel(
        dY_slots, U_e, U_o, d_res_in, d_res_out,
        dY_col_hi, dY_col_lo, dY_flat_hi, dY_flat_lo,
        d_a_part, d_beta_part, d_b_part, slot_buf, filters, alpha, beta,
        stage: int, C: int, L: int, L_pad: int, num_bl: int, bc_tiles: int, total_tiles: int, eps: float,
        K0: ct.Constant[int], K1: ct.Constant[int], K2: ct.Constant[int], PREV_DIL: ct.Constant[int],
        TILE_L: ct.Constant[int], M: ct.Constant[int],
        ADD_RES: ct.Constant[int], RES_IS_DOUT: ct.Constant[int], SAVE_RES: ct.Constant[int],
        HAS_PREV: ct.Constant[int], NEED_DW: ct.Constant[int], NEED_DB: ct.Constant[int],
        NEED_ACT_GRAD: ct.Constant[int], LOGSCALE: ct.Constant[int], IS_BETA: ct.Constant[int],
    ):
        """Fused backward: slot-reduce -> Down2x_bwd -> Snake_bwd -> Up2x_bwd -> res + scatter."""
        pid, num_ctas = ct.bid(0), ct.num_blocks(0)
        dy_row, se_row, so_row = pid * 3, pid * 3 + 1, pid * 3 + 2

        u0 = 2.0 * ct.load(filters, index=(0,), shape=(1,), allow_tma=False, check_bounds=False)
        u1 = 2.0 * ct.load(filters, index=(1,), shape=(1,), allow_tma=False, check_bounds=False)
        u2 = 2.0 * ct.load(filters, index=(2,), shape=(1,), allow_tma=False, check_bounds=False)
        u3 = 2.0 * ct.load(filters, index=(3,), shape=(1,), allow_tma=False, check_bounds=False)
        u4 = 2.0 * ct.load(filters, index=(4,), shape=(1,), allow_tma=False, check_bounds=False)
        u5 = 2.0 * ct.load(filters, index=(5,), shape=(1,), allow_tma=False, check_bounds=False)
        u6 = 2.0 * ct.load(filters, index=(6,), shape=(1,), allow_tma=False, check_bounds=False)
        u7 = 2.0 * ct.load(filters, index=(7,), shape=(1,), allow_tma=False, check_bounds=False)
        u8 = 2.0 * ct.load(filters, index=(8,), shape=(1,), allow_tma=False, check_bounds=False)
        u9 = 2.0 * ct.load(filters, index=(9,), shape=(1,), allow_tma=False, check_bounds=False)
        u10 = 2.0 * ct.load(filters, index=(10,), shape=(1,), allow_tma=False, check_bounds=False)
        u11 = 2.0 * ct.load(filters, index=(11,), shape=(1,), allow_tma=False, check_bounds=False)
        d0 = ct.load(filters, index=(12,), shape=(1,), allow_tma=False, check_bounds=False)
        d1 = ct.load(filters, index=(13,), shape=(1,), allow_tma=False, check_bounds=False)
        d2 = ct.load(filters, index=(14,), shape=(1,), allow_tma=False, check_bounds=False)
        d3 = ct.load(filters, index=(15,), shape=(1,), allow_tma=False, check_bounds=False)
        d4 = ct.load(filters, index=(16,), shape=(1,), allow_tma=False, check_bounds=False)
        d5 = ct.load(filters, index=(17,), shape=(1,), allow_tma=False, check_bounds=False)
        d6 = ct.load(filters, index=(18,), shape=(1,), allow_tma=False, check_bounds=False)
        d7 = ct.load(filters, index=(19,), shape=(1,), allow_tma=False, check_bounds=False)
        d8 = ct.load(filters, index=(20,), shape=(1,), allow_tma=False, check_bounds=False)
        d9 = ct.load(filters, index=(21,), shape=(1,), allow_tma=False, check_bounds=False)
        d10 = ct.load(filters, index=(22,), shape=(1,), allow_tma=False, check_bounds=False)
        d11 = ct.load(filters, index=(23,), shape=(1,), allow_tma=False, check_bounds=False)

        k_main = ct.arange(TILE_L, dtype=ct.int32)
        m_idx = ct.arange(M, dtype=ct.int32)
        m_base = m_idx * 4
        h_idx = ct.arange(8, dtype=ct.int32)
        h_off = ct.where(h_idx < 4, h_idx - 4, h_idx + (TILE_L - 4))
        hx_idx = ct.arange(16, dtype=ct.int32)
        hx_off = ct.where(hx_idx < 8, hx_idx - 8, hx_idx + (TILE_L - 8))
        Lm1 = L - 1
        z16 = ct.zeros((TILE_L,), dtype=ct.float16)

        gm3_i = ct.where(m_idx == 0, TILE_L + 5, m_base - 3)
        gm2_i = ct.where(m_idx == 0, TILE_L + 6, m_base - 2)
        gm1_i = ct.where(m_idx == 0, TILE_L + 7, m_base - 1)
        gp1_i = ct.where(m_idx == M - 1, TILE_L + 8, m_base + 4)
        gp2_i = ct.where(m_idx == M - 1, TILE_L + 9, m_base + 5)
        gp3_i = ct.where(m_idx == M - 1, TILE_L + 10, m_base + 6)
        e_m2_i = ct.where(m_idx == 0, TILE_L + 2, m_base - 2)
        e_m1_i = ct.where(m_idx == 0, TILE_L + 3, m_base - 1)
        e_p1_i = ct.where(m_idx == M - 1, TILE_L + 4, m_base + 4)
        e_p2_i = ct.where(m_idx == M - 1, TILE_L + 5, m_base + 5)
        e_p3_i = ct.where(m_idx == M - 1, TILE_L + 6, m_base + 6)
        o_m3_i = ct.where(m_idx == 0, TILE_L + 1, m_base - 3)
        S0, S1, S2 = (K0 + 1) // 2, (K1 + 1) // 2, (K2 + 1) // 2

        tile_id = pid
        while tile_id < total_tiles:
            br = tile_id // bc_tiles
            rem = tile_id - br * bc_tiles
            n_bc = rem // num_bl
            bl = rem - n_bc * num_bl
            b = n_bc // C
            c = n_bc - b * C
            l0, b_off, tile_col = bl * TILE_L, b * L_pad, b * num_bl + bl
            i = l0 + k_main
            valid = i < L

            if br == 0:
                slot_start, num_slots, tap_base, K_br = 0, S0, 0, K0
            elif br == 1:
                slot_start, num_slots, tap_base, K_br = S0, S1, K0, K1
            else:
                slot_start, num_slots, tap_base, K_br = S0 + S1, S2, K0 + K1, K2

            # Stage 0: Reduce dY_slots into L1 slot_buf[dy_row] (zero-padded outside [0, L))
            ihx = l0 + hx_off
            valid_hx = (ihx >= 0) & (ihx < L)
            ihx_s = ct.where(valid_hx, ihx, 0)
            dy_vec = ct.zeros((TILE_L,), dtype=ct.float32)
            dyh_vec = ct.zeros((16,), dtype=ct.float32)
            for sl in range(num_slots):
                dy_vec = dy_vec + ct.reshape(ct.load(dY_slots, index=(slot_start + sl, c, tile_col), shape=(1, 1, TILE_L), allow_tma=False, check_bounds=False), (TILE_L,))
                dyh_vec = dyh_vec + ct.gather(dY_slots, (slot_start + sl, c, b_off + ihx_s), check_bounds=False)
            dy_vec = ct.where(valid, dy_vec, 0.0)
            dyh_vec = ct.where(valid_hx, dyh_vec, 0.0)
            ct.store(slot_buf, index=(dy_row, 0), tile=ct.reshape(dy_vec, (1, TILE_L)), allow_tma=False, check_bounds=False)
            ct.scatter(slot_buf, (dy_row, TILE_L + hx_idx), dyh_vec, check_bounds=False)

            # Stage 1: DownSample2x_bwd (main) + exact boundary fold-ins
            dy2 = ct.reshape(dy_vec, (M, 4))
            gm3 = ct.reshape(ct.gather(slot_buf, (dy_row, gm3_i), check_bounds=False), (M, 1))
            gm2 = ct.reshape(ct.gather(slot_buf, (dy_row, gm2_i), check_bounds=False), (M, 1))
            gm1 = ct.reshape(ct.gather(slot_buf, (dy_row, gm1_i), check_bounds=False), (M, 1))
            gc0 = ct.extract(dy2, index=(0, 0), shape=(M, 1))
            gc1 = ct.extract(dy2, index=(0, 1), shape=(M, 1))
            gc2 = ct.extract(dy2, index=(0, 2), shape=(M, 1))
            gc3 = ct.extract(dy2, index=(0, 3), shape=(M, 1))
            gp1 = ct.reshape(ct.gather(slot_buf, (dy_row, gp1_i), check_bounds=False), (M, 1))
            gp2 = ct.reshape(ct.gather(slot_buf, (dy_row, gp2_i), check_bounds=False), (M, 1))
            gp3 = ct.reshape(ct.gather(slot_buf, (dy_row, gp3_i), check_bounds=False), (M, 1))
            dhe0 = d11 * gm3 + d9 * gm2 + d7 * gm1 + d5 * gc0 + d3 * gc1 + d1 * gc2
            dhe1 = d11 * gm2 + d9 * gm1 + d7 * gc0 + d5 * gc1 + d3 * gc2 + d1 * gc3
            dhe2 = d11 * gm1 + d9 * gc0 + d7 * gc1 + d5 * gc2 + d3 * gc3 + d1 * gp1
            dhe3 = d11 * gc0 + d9 * gc1 + d7 * gc2 + d5 * gc3 + d3 * gp1 + d1 * gp2
            dho0 = d10 * gm2 + d8 * gm1 + d6 * gc0 + d4 * gc1 + d2 * gc2 + d0 * gc3
            dho1 = d10 * gm1 + d8 * gc0 + d6 * gc1 + d4 * gc2 + d2 * gc3 + d0 * gp1
            dho2 = d10 * gc0 + d8 * gc1 + d6 * gc2 + d4 * gc3 + d2 * gp1 + d0 * gp2
            dho3 = d10 * gc1 + d8 * gc2 + d6 * gc3 + d4 * gp1 + d2 * gp2 + d0 * gp3
            dhe = ct.reshape(ct.cat((ct.cat((dhe0, dhe1), axis=1), ct.cat((dhe2, dhe3), axis=1)), axis=1), (TILE_L,))
            dho = ct.reshape(ct.cat((ct.cat((dho0, dho1), axis=1), ct.cat((dho2, dho3), axis=1)), axis=1), (TILE_L,))

            if bl == 0:
                dy0 = ct.gather(slot_buf, (dy_row, 0), check_bounds=False)
                dy1 = ct.gather(slot_buf, (dy_row, 1), check_bounds=False)
                dy2s = ct.gather(slot_buf, (dy_row, 2), check_bounds=False)
                extra_e0 = (d0 + d1 + d2 + d3 + d4) * dy0 + (d0 + d1 + d2) * dy1 + d0 * dy2s
                dhe = ct.where(i == 0, dhe + extra_e0, dhe)
            if bl == num_bl - 1:
                locL1 = Lm1 - l0
                locL2 = ct.where(locL1 == 0, TILE_L + 7, locL1 - 1)
                locL3 = ct.where(locL1 == 0, TILE_L + 6, ct.where(locL1 == 1, TILE_L + 7, locL1 - 2))
                dyL1 = ct.gather(slot_buf, (dy_row, locL1), check_bounds=False)
                dyL2 = ct.gather(slot_buf, (dy_row, locL2), check_bounds=False)
                dyL3 = ct.gather(slot_buf, (dy_row, locL3), check_bounds=False)
                extra_oL = (d7 + d8 + d9 + d10 + d11) * dyL1 + (d9 + d10 + d11) * dyL2 + d11 * dyL3
                dho = ct.where(i == Lm1, dho + extra_oL, dho)

            # Stage 2: Snake/SnakeBeta_bwd from saved (U_e, U_o)
            a = ct.reshape(ct.load(alpha, index=(br, c), shape=(1, 1), allow_tma=False, check_bounds=False), ())
            if LOGSCALE == 1:
                a = ct.exp2(a * _LOG2E, flush_to_zero=True)
            if IS_BETA == 1:
                bt = ct.reshape(ct.load(beta, index=(br, c), shape=(1, 1), allow_tma=False, check_bounds=False), ())
                if LOGSCALE == 1:
                    bt = ct.exp2(bt * _LOG2E, flush_to_zero=True)
            else:
                bt = a
            inv_b = 1.0 / (bt + eps)
            inv_b2, a_inv_b = inv_b * inv_b, a * inv_b

            ze = ct.reshape(ct.load(U_e, index=(br, n_bc, bl), shape=(1, 1, TILE_L), allow_tma=False, check_bounds=False), (TILE_L,))
            zo = ct.reshape(ct.load(U_o, index=(br, n_bc, bl), shape=(1, 1, TILE_L), allow_tma=False, check_bounds=False), (TILE_L,))
            se, ce = ct.sin(ze * a), ct.cos(ze * a)
            so, co = ct.sin(zo * a), ct.cos(zo * a)
            sin2e, sin2o = 2.0 * se * ce, 2.0 * so * co

            if NEED_ACT_GRAD == 1:
                da_t = ct.where(valid, (dhe * ze * sin2e + dho * zo * sin2o) * inv_b, 0.0)
                db_t = ct.where(valid, -(dhe * (se * se) + dho * (so * so)) * inv_b2, 0.0)
                ct.scatter(d_a_part, (stage, br, rem), ct.sum(da_t), check_bounds=False)
                ct.scatter(d_beta_part, (stage, br, rem), ct.sum(db_t), check_bounds=False)

            # Stage 3: UpSample2x_bwd (main + 8-elem halo)
            dze = ct.where(valid, dhe * (1.0 + a_inv_b * sin2e), 0.0)
            dzo = ct.where(valid, dho * (1.0 + a_inv_b * sin2o), 0.0)
            ct.store(slot_buf, index=(se_row, 0), tile=ct.reshape(dze, (1, TILE_L)), allow_tma=False, check_bounds=False)
            ct.store(slot_buf, index=(so_row, 0), tile=ct.reshape(dzo, (1, TILE_L)), allow_tma=False, check_bounds=False)

            ih = l0 + h_off
            ih_s = ct.minimum(ct.maximum(ih, 0), Lm1)
            zeh = ct.gather(U_e, (br, n_bc, ih_s), check_bounds=False)
            zoh = ct.gather(U_o, (br, n_bc, ih_s), check_bounds=False)

            di = h_off - 3
            gh = ct.gather(slot_buf, (dy_row, ct.where(di < 0, TILE_L + 8 + di, ct.where(di >= TILE_L, di + 8, di))), check_bounds=False)
            dheh = d11 * gh
            di = h_off - 2
            gh = ct.gather(slot_buf, (dy_row, ct.where(di < 0, TILE_L + 8 + di, ct.where(di >= TILE_L, di + 8, di))), check_bounds=False)
            dheh, dhoh = dheh + d9 * gh, d10 * gh
            di = h_off - 1
            gh = ct.gather(slot_buf, (dy_row, ct.where(di < 0, TILE_L + 8 + di, ct.where(di >= TILE_L, di + 8, di))), check_bounds=False)
            dheh, dhoh = dheh + d7 * gh, dhoh + d8 * gh
            di = h_off
            gh = ct.gather(slot_buf, (dy_row, ct.where(di < 0, TILE_L + 8 + di, ct.where(di >= TILE_L, di + 8, di))), check_bounds=False)
            dheh, dhoh = dheh + d5 * gh, dhoh + d6 * gh
            di = h_off + 1
            gh = ct.gather(slot_buf, (dy_row, ct.where(di < 0, TILE_L + 8 + di, ct.where(di >= TILE_L, di + 8, di))), check_bounds=False)
            dheh, dhoh = dheh + d3 * gh, dhoh + d4 * gh
            di = h_off + 2
            gh = ct.gather(slot_buf, (dy_row, ct.where(di < 0, TILE_L + 8 + di, ct.where(di >= TILE_L, di + 8, di))), check_bounds=False)
            dheh, dhoh = dheh + d1 * gh, dhoh + d2 * gh
            di = h_off + 3
            gh = ct.gather(slot_buf, (dy_row, ct.where(di < 0, TILE_L + 8 + di, ct.where(di >= TILE_L, di + 8, di))), check_bounds=False)
            dhoh = dhoh + d0 * gh

            if (bl == num_bl - 2) and (Lm1 < l0 + TILE_L + 4):
                d1_off = Lm1 - l0
                d2_off = d1_off - 1
                d3_off = d1_off - 2
                i2_h = ct.where(d2_off >= TILE_L, d2_off + 8, d2_off)
                i3_h = ct.where(d3_off >= TILE_L, d3_off + 8, d3_off)
                dyL1h = ct.gather(slot_buf, (dy_row, d1_off + 8), check_bounds=False)
                dyL2h = ct.gather(slot_buf, (dy_row, i2_h), check_bounds=False)
                dyL3h = ct.gather(slot_buf, (dy_row, i3_h), check_bounds=False)
                extra_oLh = (d7 + d8 + d9 + d10 + d11) * dyL1h + (d9 + d10 + d11) * dyL2h + d11 * dyL3h
                dhoh = ct.where(ih == Lm1, dhoh + extra_oLh, dhoh)

            seh, ceh = ct.sin(zeh * a), ct.cos(zeh * a)
            soh, coh = ct.sin(zoh * a), ct.cos(zoh * a)
            valid_h = (ih >= 0) & (ih < L)
            ct.scatter(slot_buf, (se_row, TILE_L + h_idx), ct.where(valid_h, dheh * (1.0 + a_inv_b * (2.0 * seh * ceh)), 0.0), check_bounds=False)
            ct.scatter(slot_buf, (so_row, TILE_L + h_idx), ct.where(valid_h, dhoh * (1.0 + a_inv_b * (2.0 * soh * coh)), 0.0), check_bounds=False)

            dze2, dzo2 = ct.reshape(dze, (M, 4)), ct.reshape(dzo, (M, 4))
            em2 = ct.reshape(ct.gather(slot_buf, (se_row, e_m2_i), check_bounds=False), (M, 1))
            em1 = ct.reshape(ct.gather(slot_buf, (se_row, e_m1_i), check_bounds=False), (M, 1))
            ec0 = ct.extract(dze2, index=(0, 0), shape=(M, 1))
            ec1 = ct.extract(dze2, index=(0, 1), shape=(M, 1))
            ec2 = ct.extract(dze2, index=(0, 2), shape=(M, 1))
            ec3 = ct.extract(dze2, index=(0, 3), shape=(M, 1))
            ep1 = ct.reshape(ct.gather(slot_buf, (se_row, e_p1_i), check_bounds=False), (M, 1))
            ep2 = ct.reshape(ct.gather(slot_buf, (se_row, e_p2_i), check_bounds=False), (M, 1))
            ep3 = ct.reshape(ct.gather(slot_buf, (se_row, e_p3_i), check_bounds=False), (M, 1))
            om3 = ct.reshape(ct.gather(slot_buf, (so_row, o_m3_i), check_bounds=False), (M, 1))
            om2 = ct.reshape(ct.gather(slot_buf, (so_row, e_m2_i), check_bounds=False), (M, 1))
            om1 = ct.reshape(ct.gather(slot_buf, (so_row, e_m1_i), check_bounds=False), (M, 1))
            oc0 = ct.extract(dzo2, index=(0, 0), shape=(M, 1))
            oc1 = ct.extract(dzo2, index=(0, 1), shape=(M, 1))
            oc2 = ct.extract(dzo2, index=(0, 2), shape=(M, 1))
            oc3 = ct.extract(dzo2, index=(0, 3), shape=(M, 1))
            op1 = ct.reshape(ct.gather(slot_buf, (so_row, e_p1_i), check_bounds=False), (M, 1))
            op2 = ct.reshape(ct.gather(slot_buf, (so_row, e_p2_i), check_bounds=False), (M, 1))

            dx0 = u1 * em2 + u3 * em1 + u5 * ec0 + u7 * ec1 + u9 * ec2 + u11 * ec3 + u0 * om3 + u2 * om2 + u4 * om1 + u6 * oc0 + u8 * oc1 + u10 * oc2
            dx1 = u1 * em1 + u3 * ec0 + u5 * ec1 + u7 * ec2 + u9 * ec3 + u11 * ep1 + u0 * om2 + u2 * om1 + u4 * oc0 + u6 * oc1 + u8 * oc2 + u10 * oc3
            dx2 = u1 * ec0 + u3 * ec1 + u5 * ec2 + u7 * ec3 + u9 * ep1 + u11 * ep2 + u0 * om1 + u2 * oc0 + u4 * oc1 + u6 * oc2 + u8 * oc3 + u10 * op1
            dx3 = u1 * ec1 + u3 * ec2 + u5 * ec3 + u7 * ep1 + u9 * ep2 + u11 * ep3 + u0 * oc0 + u2 * oc1 + u4 * oc2 + u6 * oc3 + u8 * op1 + u10 * op2
            dx = ct.reshape(ct.cat((ct.cat((dx0, dx1), axis=1), ct.cat((dx2, dx3), axis=1)), axis=1), (TILE_L,))

            if bl == 0:
                e0 = ct.gather(slot_buf, (se_row, 0), check_bounds=False)
                e1 = ct.gather(slot_buf, (se_row, 1), check_bounds=False)
                e2 = ct.gather(slot_buf, (se_row, 2), check_bounds=False)
                o0 = ct.gather(slot_buf, (so_row, 0), check_bounds=False)
                o1 = ct.gather(slot_buf, (so_row, 1), check_bounds=False)
                extra0 = (u11 + u9 + u7) * e0 + (u11 + u9) * e1 + u11 * e2 + (u10 + u8) * o0 + u10 * o1
                dx = ct.where(i == 0, dx + extra0, dx)
            if bl == num_bl - 1:
                loc = Lm1 - l0
                idx_L2 = ct.where(loc == 0, TILE_L + 3, loc - 1)
                idx_L3 = ct.where(loc == 0, TILE_L + 2, ct.where(loc == 1, TILE_L + 3, loc - 2))
                eL1 = ct.gather(slot_buf, (se_row, loc), check_bounds=False)
                eL2 = ct.gather(slot_buf, (se_row, idx_L2), check_bounds=False)
                oL1 = ct.gather(slot_buf, (so_row, loc), check_bounds=False)
                oL2 = ct.gather(slot_buf, (so_row, idx_L2), check_bounds=False)
                oL3 = ct.gather(slot_buf, (so_row, idx_L3), check_bounds=False)
                extraL = (u3 + u1) * eL1 + u1 * eL2 + (u4 + u2 + u0) * oL1 + (u2 + u0) * oL2 + u0 * oL3
                dx = ct.where(i == Lm1, dx + extraL, dx)

            # Stage 4: Residual join, d_b partial, and next conv FP16 scatter
            if ADD_RES == 1:
                if RES_IS_DOUT == 1:
                    r_g = ct.reshape(ct.load(d_res_in, index=(0, n_bc, bl), shape=(1, 1, TILE_L), allow_tma=False, padding_mode=ct.PaddingMode.ZERO), (TILE_L,)) * (1.0 / 3.0)
                else:
                    r_g = ct.reshape(ct.load(d_res_in, index=(br, n_bc, bl), shape=(1, 1, TILE_L), allow_tma=False, check_bounds=False), (TILE_L,))
                dx = dx + r_g
            dx = ct.where(valid, dx, 0.0)
            if SAVE_RES == 1:
                ct.store(d_res_out, index=(br, n_bc, bl), tile=ct.reshape(dx, (1, 1, TILE_L)), allow_tma=False, check_bounds=False)

            if HAS_PREV == 1:
                if NEED_DB == 1:
                    ct.scatter(d_b_part, (stage - 1, br, rem), ct.sum(dx), check_bounds=False)
                dx_hi = ct.astype(dx, ct.float16)
                dx_lo = ct.astype(dx - ct.astype(dx_hi, ct.float32), ct.float16)
                if NEED_DW == 1:
                    ct.store(dY_flat_hi, index=(br, c, tile_col), tile=ct.reshape(dx_hi, (1, 1, TILE_L)), allow_tma=False, check_bounds=False)
                    ct.store(dY_flat_lo, index=(br, c, tile_col), tile=ct.reshape(dx_lo, (1, 1, TILE_L)), allow_tma=False, check_bounds=False)
                half_k = (K_br - 1) // 2
                pad = half_k * PREV_DIL
                need_zero = (l0 < pad) or (l0 + TILE_L + pad > L)
                for k in range(K_br):
                    tap, shift = tap_base + k, (k - half_k) * PREV_DIL
                    if shift == 0:
                        ct.store(dY_col_hi, index=(tap, c, tile_col), tile=ct.reshape(dx_hi, (1, 1, TILE_L)), allow_tma=False, check_bounds=False)
                        ct.store(dY_col_lo, index=(tap, c, tile_col), tile=ct.reshape(dx_lo, (1, 1, TILE_L)), allow_tma=False, check_bounds=False)
                    else:
                        t_out = i - shift
                        idx_p = ct.where(valid & (t_out >= 0) & (t_out < L), b_off + t_out, -1)
                        ct.scatter(dY_col_hi, (tap, c, idx_p), dx_hi, check_bounds=True)
                        ct.scatter(dY_col_lo, (tap, c, idx_p), dx_lo, check_bounds=True)
                        if need_zero:
                            idx_z = ct.where((i >= L) | (i + shift < 0) | (i + shift >= L), b_off + i, -1)
                            ct.scatter(dY_col_hi, (tap, c, idx_z), z16, check_bounds=True)
                            ct.scatter(dY_col_lo, (tap, c, idx_z), z16, check_bounds=True)
            tile_id = tile_id + num_ctas

    @ct.kernel(occupancy=_ACT_OCC)
    def _sum_3branch_dx_kernel(d_r0, d_x, TILE_L: ct.Constant[int]):
        """Sum the 3 branch input gradients d_r0[0..2] into d_x."""
        n_bc, bl = ct.bid(0), ct.bid(1)
        acc = (
            ct.reshape(ct.load(d_r0, index=(0, n_bc, bl), shape=(1, 1, TILE_L), allow_tma=False, check_bounds=False), (TILE_L,))
            + ct.reshape(ct.load(d_r0, index=(1, n_bc, bl), shape=(1, 1, TILE_L), allow_tma=False, check_bounds=False), (TILE_L,))
            + ct.reshape(ct.load(d_r0, index=(2, n_bc, bl), shape=(1, 1, TILE_L), allow_tma=False, check_bounds=False), (TILE_L,))
        )
        ct.store(d_x, index=(n_bc, bl), tile=ct.reshape(acc, (1, TILE_L)), allow_tma=False)

    # ------------------------------------------------------------------
    # 5. Parallel 2-CTA & 1-CTA Ozaki FP16 dW + Deterministic Param Reduce
    # ------------------------------------------------------------------

    @ct.kernel(num_ctas=2, occupancy=1)
    def _conv_dw_ozaki_2cta_kernel(
        dY_hi, dY_lo, X_hi, X_lo, dW_out, layer: int, k_cnt: int,
        K0: ct.Constant[int], K1: ct.Constant[int], S_TAPS: ct.Constant[int],
        BM: ct.Constant[int], BN: ct.Constant[int],
    ):
        """All 3 branches' dW[tap] = dY[br] @ X_col[tap].T in one 2-CTA Ozaki FP16 GEMM."""
        tap, bm, bn = ct.bid(0), ct.bid(1), ct.bid(2)
        if tap < K0:
            br = 0
        elif tap < K0 + K1:
            br = 1
        else:
            br = 2
        acc = ct.zeros((BM, BN), dtype=ct.float32)
        for ki in range(k_cnt):
            dyh = ct.reshape(ct.load(dY_hi, index=(br, bm, ki), shape=(1, BM, 64), latency=6, check_bounds=False), (BM, 64))
            dyl = ct.reshape(ct.load(dY_lo, index=(br, bm, ki), shape=(1, BM, 64), latency=6, check_bounds=False), (BM, 64))
            xh = ct.transpose(ct.reshape(ct.load(X_hi, index=(tap, bn, ki), shape=(1, BN, 64), latency=6, check_bounds=False), (BN, 64)))
            xl = ct.transpose(ct.reshape(ct.load(X_lo, index=(tap, bn, ki), shape=(1, BN, 64), latency=6, check_bounds=False), (BN, 64)))
            acc = ct.mma(dyh, xh, acc)
            acc = ct.mma(dyh, xl, acc)
            acc = ct.mma(dyl, xh, acc)
        ct.store(dW_out, index=(layer * S_TAPS + tap, bm, bn), tile=ct.reshape(acc, (1, BM, BN)), check_bounds=False)

    @ct.kernel(occupancy=2)
    def _conv_dw_ozaki_1cta_kernel(
        dY_hi, dY_lo, X_hi, X_lo, dW_out, layer: int, k_cnt: int,
        K0: ct.Constant[int], K1: ct.Constant[int], S_TAPS: ct.Constant[int],
        BM: ct.Constant[int], BN: ct.Constant[int],
    ):
        """1-CTA dW companion for C == 64 (tile 64x64x64)."""
        tap, bm, bn = ct.bid(0), ct.bid(1), ct.bid(2)
        if tap < K0:
            br = 0
        elif tap < K0 + K1:
            br = 1
        else:
            br = 2
        acc = ct.zeros((BM, BN), dtype=ct.float32)
        for ki in range(k_cnt):
            dyh = ct.reshape(ct.load(dY_hi, index=(br, bm, ki), shape=(1, BM, 64), latency=6, check_bounds=False), (BM, 64))
            dyl = ct.reshape(ct.load(dY_lo, index=(br, bm, ki), shape=(1, BM, 64), latency=6, check_bounds=False), (BM, 64))
            xh = ct.transpose(ct.reshape(ct.load(X_hi, index=(tap, bn, ki), shape=(1, BN, 64), latency=6, check_bounds=False), (BN, 64)))
            xl = ct.transpose(ct.reshape(ct.load(X_lo, index=(tap, bn, ki), shape=(1, BN, 64), latency=6, check_bounds=False), (BN, 64)))
            acc = ct.mma(dyh, xh, acc)
            acc = ct.mma(dyh, xl, acc)
            acc = ct.mma(dyl, xh, acc)
        ct.store(dW_out, index=(layer * S_TAPS + tap, bm, bn), tile=ct.reshape(acc, (1, BM, BN)), check_bounds=False)

    @ct.kernel(occupancy=4)
    def _reduce_param_grads_kernel(
        d_a_part, d_beta_part, d_b_part, alpha_all, beta_all, d_a_out, d_beta_out, d_b_out,
        B: int, C: int, num_bl: int, TILE_R: ct.Constant[int],
        NEED_ACT_GRAD: ct.Constant[int], NEED_DB: ct.Constant[int],
        LOGSCALE: ct.Constant[int], IS_BETA: ct.Constant[int],
    ):
        """Deterministic non-atomic reduction of all 18 (d_alpha, d_beta, d_b) vectors."""
        sb, c = ct.bid(0), ct.bid(1)
        s = sb // 3
        br = sb - s * 3
        acc_a = ct.zeros((), dtype=ct.float32)
        acc_bt = ct.zeros((), dtype=ct.float32)
        acc_b = ct.zeros((), dtype=ct.float32)
        num_chunks = (num_bl + TILE_R - 1) // TILE_R
        r_idx = ct.arange(TILE_R, dtype=ct.int32)

        for bi in range(B):
            row_base = (bi * C + c) * num_bl
            for ck in range(num_chunks):
                offs = ck * TILE_R + r_idx
                in_rng = offs < num_bl
                safe = row_base + ct.where(in_rng, offs, 0)
                if NEED_ACT_GRAD == 1:
                    acc_a = acc_a + ct.sum(ct.where(in_rng, ct.gather(d_a_part, (s, br, safe), check_bounds=False), 0.0))
                    acc_bt = acc_bt + ct.sum(ct.where(in_rng, ct.gather(d_beta_part, (s, br, safe), check_bounds=False), 0.0))
                if NEED_DB == 1:
                    acc_b = acc_b + ct.sum(ct.where(in_rng, ct.gather(d_b_part, (s, br, safe), check_bounds=False), 0.0))

        if NEED_ACT_GRAD == 1:
            if LOGSCALE == 1:
                av = ct.exp2(ct.reshape(ct.load(alpha_all, index=(s, br, c), shape=(1, 1, 1), allow_tma=False, check_bounds=False), ()) * _LOG2E, flush_to_zero=True)
                acc_a = acc_a * av
                if IS_BETA == 1:
                    bv = ct.exp2(ct.reshape(ct.load(beta_all, index=(s, br, c), shape=(1, 1, 1), allow_tma=False, check_bounds=False), ()) * _LOG2E, flush_to_zero=True)
                else:
                    bv = av
                acc_bt = acc_bt * bv
            if IS_BETA == 1:
                ct.scatter(d_a_out, (s, br, c), acc_a, check_bounds=False)
                ct.scatter(d_beta_out, (s, br, c), acc_bt, check_bounds=False)
            else:
                ct.scatter(d_a_out, (s, br, c), acc_a + acc_bt, check_bounds=False)
        if NEED_DB == 1:
            ct.scatter(d_b_out, (s, br, c), acc_b, check_bounds=False)

    @ct.kernel(occupancy=4)
    def _unpack_dw_kernel(
        dW_all, dW0, dW1, dW2, dW3, dW4, dW5,
        tap_off: int, S_TAPS: ct.Constant[int],
    ):
        """Unpack packed dW_all [6*S_TAPS, C, C] into 6 contiguous Conv1d grad tensors [C, C, K]."""
        k, bm, bn = ct.bid(0), ct.bid(1), ct.bid(2)
        t0 = ct.reshape(ct.load(dW_all, index=(tap_off + k, bm, bn), shape=(1, 64, 64), check_bounds=False), (64, 64, 1))
        ct.store(dW0, index=(bm, bn, k), tile=t0, check_bounds=False)
        t1 = ct.reshape(ct.load(dW_all, index=(S_TAPS + tap_off + k, bm, bn), shape=(1, 64, 64), check_bounds=False), (64, 64, 1))
        ct.store(dW1, index=(bm, bn, k), tile=t1, check_bounds=False)
        t2 = ct.reshape(ct.load(dW_all, index=(2 * S_TAPS + tap_off + k, bm, bn), shape=(1, 64, 64), check_bounds=False), (64, 64, 1))
        ct.store(dW2, index=(bm, bn, k), tile=t2, check_bounds=False)
        t3 = ct.reshape(ct.load(dW_all, index=(3 * S_TAPS + tap_off + k, bm, bn), shape=(1, 64, 64), check_bounds=False), (64, 64, 1))
        ct.store(dW3, index=(bm, bn, k), tile=t3, check_bounds=False)
        t4 = ct.reshape(ct.load(dW_all, index=(4 * S_TAPS + tap_off + k, bm, bn), shape=(1, 64, 64), check_bounds=False), (64, 64, 1))
        ct.store(dW4, index=(bm, bn, k), tile=t4, check_bounds=False)
        t5 = ct.reshape(ct.load(dW_all, index=(5 * S_TAPS + tap_off + k, bm, bn), shape=(1, 64, 64), check_bounds=False), (64, 64, 1))
        ct.store(dW5, index=(bm, bn, k), tile=t5, check_bounds=False)


# ----------------------------------------------------------------------
# Host Launch Helpers & Autograd Function
# ----------------------------------------------------------------------


def _repack_all_weights(
    weights: Sequence[torch.Tensor], ks: tuple[int, int, int], need_bwd: bool, stream: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    K0, K1, K2 = ks
    s_taps, C, dev = K0 + K1 + K2, weights[0].shape[0], weights[0].device
    Wf_hi = torch.empty((6 * s_taps, C, C), device=dev, dtype=torch.float16)
    Wf_lo = torch.empty((6 * s_taps, C, C), device=dev, dtype=torch.float16)
    Wb_hi = torch.empty((6 * s_taps, C, C), device=dev, dtype=torch.float16) if need_bwd else Wf_hi
    Wb_lo = torch.empty((6 * s_taps, C, C), device=dev, dtype=torch.float16) if need_bwd else Wf_lo

    nb = C // 64
    for br, (K_br, toff) in enumerate(zip(ks, (0, K0, K0 + K1))):
        ws = [weights[s * 3 + br].contiguous() for s in range(6)]
        ct.launch(
            stream,
            (K_br, nb, nb),
            _repack_weights_ozaki_kernel,
            (*ws, Wf_hi, Wf_lo, Wb_hi, Wb_lo, K_br, toff, s_taps, 1 if need_bwd else 0),
            programmatic_dependent_launch=True,
        )
    return Wf_hi, Wf_lo, (Wb_hi if need_bwd else None), (Wb_lo if need_bwd else None)


def _launch_conv_3branch(
    stream: int, X_hi, X_lo, W_hi, W_lo, Y_slots, layer: int, ks: tuple[int, int, int], C: int, N: int
) -> None:
    K0, K1, K2 = ks
    s_taps = K0 + K1 + K2
    n_slots = (K0 + 1) // 2 + (K1 + 1) // 2 + (K2 + 1) // 2
    bm, kern = (128, _conv_3branch_ozaki_2cta_kernel) if C >= 128 else (64, _conv_3branch_ozaki_1cta_kernel)
    ct.launch(
        stream,
        (n_slots, C // bm, N // 128),
        kern,
        (X_hi, X_lo, W_hi, W_lo, Y_slots, layer, K0, K1, K2, s_taps, C // 64, bm),
        programmatic_dependent_launch=True,
    )


def _launch_conv_dw(
    stream: int, dY_hi, dY_lo, X_hi, X_lo, dW_out, layer: int, ks: tuple[int, int, int], C: int, N: int
) -> None:
    K0, K1, K2 = ks
    s_taps = K0 + K1 + K2
    bm, bn, kern = (128, 128, _conv_dw_ozaki_2cta_kernel) if C >= 128 else (64, 64, _conv_dw_ozaki_1cta_kernel)
    ct.launch(
        stream,
        (s_taps, C // bm, C // bn),
        kern,
        (dY_hi, dY_lo, X_hi, X_lo, dW_out, layer, N // 64, K0, K1, s_taps, bm, bn),
        programmatic_dependent_launch=True,
    )


def _mrf_forward_impl(
    x: torch.Tensor, filters: torch.Tensor, Wf_hi: torch.Tensor, Wf_lo: torch.Tensor,
    bias_all: torch.Tensor, alpha_all: torch.Tensor, beta_all: torch.Tensor,
    ks: tuple[int, int, int], alpha_logscale: bool, is_snake_beta: bool, eps: float,
    save_for_bwd: bool, save_x_for_dw: bool = True,
) -> tuple[torch.Tensor, tuple | None]:
    B, C, L = x.shape
    bc = B * C
    x2d = (x if x.is_contiguous() else x.contiguous()).view(bc, L)
    x3d = x2d.unsqueeze(0)

    K0, K1, K2 = ks
    s_taps = K0 + K1 + K2
    n_slots = (K0 + 1) // 2 + (K1 + 1) // 2 + (K2 + 1) // 2
    tile_l = _select_mrf_tile_l(L)
    num_bl = (L + tile_l - 1) // tile_l
    L_pad = num_bl * tile_l
    N, bc_tiles = B * L_pad, bc * num_bl
    total_tiles = 3 * bc_tiles

    dev = x.device
    stream = _current_cuda_stream(dev)
    num_ctas = min(total_tiles, _get_sm_count(dev) * _ACT_OCC)
    slot_buf = _get_mrf_slot_buf(dev, stream, num_ctas, tile_l)

    X_hi_s, X_lo_s, Y_slots, r1_buf, r2_buf = _get_infer_scratch(dev, stream, n_slots, s_taps, B, C, L_pad)
    save_x = save_for_bwd and save_x_for_dw
    X_hi_all = X_lo_all = None
    if save_x:
        X_hi_all = torch.empty((6, s_taps, C, N), device=dev, dtype=torch.float16)
        X_lo_all = torch.empty((6, s_taps, C, N), device=dev, dtype=torch.float16)
        X_hi_list = X_hi_all.unbind(0)
        X_lo_list = X_lo_all.unbind(0)
    if save_for_bwd:
        U_e_all = torch.empty((6, 3, bc, L_pad), device=dev, dtype=torch.float32)
        U_o_all = torch.empty((6, 3, bc, L_pad), device=dev, dtype=torch.float32)
        U_e_list = U_e_all.unbind(0)
        U_o_list = U_o_all.unbind(0)

    bias_list = bias_all.unbind(0)
    alpha_list = alpha_all.unbind(0)
    beta_list = beta_all.unbind(0) if is_snake_beta else alpha_list

    out2d = torch.empty((bc, L), device=dev, dtype=torch.float32)
    ls_f, bt_f, su_f = int(alpha_logscale), int(is_snake_beta), int(save_for_bwd)

    stage_cfgs = (
        (1, 1, 0, 0, 0, r1_buf, r1_buf),
        (1, 0, 0, 0, 0, r1_buf, r1_buf),
        (3, 0, 1, 1, 1, x3d, r1_buf),
        (1, 0, 0, 0, 0, r1_buf, r1_buf),
        (5, 0, 1, 0, 1, r1_buf, r2_buf),
        (1, 0, 0, 0, 0, r2_buf, r2_buf),
    )
    for s, (dil, st_in, add_r, r_sh, sv_r, r_in, r_out) in enumerate(stage_cfgs):
        Xh = X_hi_list[s] if save_x else X_hi_s
        Xl = X_lo_list[s] if save_x else X_lo_s
        Ue = U_e_list[s] if save_for_bwd else r1_buf
        Uo = U_o_list[s] if save_for_bwd else r2_buf
        ct.launch(
            stream,
            (num_ctas, 1, 1),
            _mrf_act_fwd_fused_kernel,
            (
                x2d, Y_slots, bias_list[s - 1 if s > 0 else 0], r_in, r_out, Ue, Uo, Xh, Xl,
                slot_buf, filters, alpha_list[s], beta_list[s],
                C, L, L_pad, num_bl, bc_tiles, total_tiles, eps,
                K0, K1, K2, dil, tile_l, tile_l >> 2, st_in, add_r, r_sh, sv_r, su_f, ls_f, bt_f,
            ),
            programmatic_dependent_launch=True,
        )
        _launch_conv_3branch(stream, Xh, Xl, Wf_hi, Wf_lo, Y_slots, s, ks, C, N)

    ct.launch(
        stream,
        (bc, num_bl, 1),
        _mrf_final_reduce_kernel,
        (Y_slots, bias_list[5], r2_buf, out2d, C, num_bl, n_slots, tile_l),
        programmatic_dependent_launch=True,
    )
    saved = (X_hi_all, X_lo_all, U_e_all, U_o_all) if save_for_bwd else None
    return out2d.view(B, C, L), saved


def _mrf_backward_impl(
    grad_output: torch.Tensor, filters: torch.Tensor, Wb_hi: torch.Tensor, Wb_lo: torch.Tensor,
    X_hi_all: torch.Tensor | None, X_lo_all: torch.Tensor | None, U_e_all: torch.Tensor, U_o_all: torch.Tensor,
    alpha_all: torch.Tensor, beta_all: torch.Tensor, ks: tuple[int, int, int],
    alpha_logscale: bool, is_snake_beta: bool, eps: float,
    need_dx: bool, need_dw: bool, need_db: bool, need_act_grad: bool,
):
    B, C, L = grad_output.shape
    bc = B * C
    go2d = (grad_output if grad_output.is_contiguous() else grad_output.contiguous()).view(bc, L)
    go3d = go2d.unsqueeze(0)

    K0, K1, K2 = ks
    s_taps = K0 + K1 + K2
    n_slots = (K0 + 1) // 2 + (K1 + 1) // 2 + (K2 + 1) // 2
    tile_l = _select_mrf_tile_l(L)
    num_bl = (L + tile_l - 1) // tile_l
    L_pad = num_bl * tile_l
    N, bc_tiles = B * L_pad, bc * num_bl
    total_tiles = 3 * bc_tiles

    dev = grad_output.device
    stream = _current_cuda_stream(dev)
    num_ctas = min(total_tiles, _get_sm_count(dev) * _ACT_OCC)
    slot_buf = _get_mrf_slot_buf(dev, stream, num_ctas, tile_l)

    (
        dY_col_hi, dY_col_lo, dY_slots, d_res_a, d_res_b,
        dY_flat_hi, dY_flat_lo, d_a_part, d_beta_part, d_b_part,
    ) = _get_bwd_scratch(dev, stream, n_slots, s_taps, B, C, L_pad, bc_tiles)
    dW_all = torch.empty((6 * s_taps, C, C), device=dev, dtype=torch.float32) if need_dw else None

    X_hi_list = X_hi_all.unbind(0) if need_dw else ()
    X_lo_list = X_lo_all.unbind(0) if need_dw else ()
    U_e_list = U_e_all.unbind(0)
    U_o_list = U_o_all.unbind(0)
    alpha_list = alpha_all.unbind(0)
    beta_list = beta_all.unbind(0) if is_snake_beta else alpha_list

    dw_f, db_f, ag_f = int(need_dw), int(need_db), int(need_act_grad)
    ls_f, bt_f = int(alpha_logscale), int(is_snake_beta)

    ct.launch(
        stream,
        (num_ctas, 1, 1),
        _mrf_init_bwd_kernel,
        (go2d, dY_col_hi, dY_col_lo, dY_flat_hi, dY_flat_lo, d_b_part, C, L, L_pad, num_bl, bc_tiles, total_tiles, K0, K1, K2, tile_l, dw_f, db_f),
        programmatic_dependent_launch=True,
    )

    bwd_cfgs = (
        (5, 5, 0, 0, 0, 1, d_res_a, d_res_a),
        (4, 1, 1, 1, 1, 1, go3d, d_res_a),
        (3, 3, 0, 0, 0, 1, d_res_a, d_res_a),
        (2, 1, 1, 0, 1, 1, d_res_a, d_res_b),
        (1, 1, 0, 0, 0, 1, d_res_b, d_res_b),
        (0, 1, 1, 0, 1, 0, d_res_b, d_res_a),
    )
    for s, p_dil, add_r, r_dout, sv_r, has_p, r_in, r_out in bwd_cfgs:
        if need_dw:
            _launch_conv_dw(stream, dY_flat_hi, dY_flat_lo, X_hi_list[s], X_lo_list[s], dW_all, s, ks, C, N)
        _launch_conv_3branch(stream, dY_col_hi, dY_col_lo, Wb_hi, Wb_lo, dY_slots, s, ks, C, N)
        ct.launch(
            stream,
            (num_ctas, 1, 1),
            _mrf_act_bwd_fused_kernel,
            (
                dY_slots, U_e_list[s], U_o_list[s], r_in, r_out,
                dY_col_hi, dY_col_lo, dY_flat_hi, dY_flat_lo,
                d_a_part, d_beta_part, d_b_part, slot_buf, filters, alpha_list[s], beta_list[s],
                s, C, L, L_pad, num_bl, bc_tiles, total_tiles, eps,
                K0, K1, K2, p_dil, tile_l, tile_l >> 2,
                add_r, r_dout, sv_r, has_p, dw_f, db_f, ag_f, ls_f, bt_f,
            ),
            programmatic_dependent_launch=True,
        )

    dx_out = None
    if need_dx:
        dx2d = torch.empty((bc, L), device=dev, dtype=torch.float32)
        ct.launch(stream, (bc, num_bl, 1), _sum_3branch_dx_kernel, (d_res_a, dx2d, tile_l), programmatic_dependent_launch=True)
        dx_out = dx2d.view(B, C, L)

    d_a_out = torch.empty((6, 3, C), device=dev, dtype=torch.float32) if need_act_grad else None
    d_beta_out = torch.empty((6, 3, C), device=dev, dtype=torch.float32) if (need_act_grad and is_snake_beta) else None
    d_b_out = torch.empty((6, 3, C), device=dev, dtype=torch.float32) if need_db else None
    if need_act_grad or need_db:
        ct.launch(
            stream,
            (18, C, 1),
            _reduce_param_grads_kernel,
            (
                d_a_part, d_beta_part, d_b_part, alpha_all, beta_all,
                d_a_out if d_a_out is not None else d_res_a,
                d_beta_out if d_beta_out is not None else d_res_b,
                d_b_out if d_b_out is not None else d_res_a,
                B, C, num_bl, 16, ag_f, db_f, ls_f, bt_f,
            ),
            programmatic_dependent_launch=True,
        )
    return dx_out, dW_all, d_b_out, d_a_out, d_beta_out


def _unpack_dw_grads(
    dW_all: torch.Tensor, ks: tuple[int, int, int], C: int, nig_w: Sequence[bool], stream: int
) -> list[torch.Tensor | None]:
    K0, K1, K2 = ks
    s_taps, nb, dev = K0 + K1 + K2, C // 64, dW_all.device
    grads: list[torch.Tensor | None] = [None] * 18
    for br, (K_br, toff) in enumerate(zip(ks, (0, K0, K0 + K1))):
        if not any(nig_w[s * 3 + br] for s in range(6)):
            continue
        br_bufs = [torch.empty((C, C, K_br), device=dev, dtype=torch.float32) for _ in range(6)]
        ct.launch(
            stream,
            (K_br, nb, nb),
            _unpack_dw_kernel,
            (dW_all, *br_bufs, toff, s_taps),
            programmatic_dependent_launch=True,
        )
        for s in range(6):
            idx = s * 3 + br
            if nig_w[idx]:
                grads[idx] = br_bufs[s]
    return grads


class _FusedMRFStageFunction(torch.autograd.Function):
    """Autograd Function for a fused 3-branch 6-layer AMPBlock1 MRF stage."""

    @staticmethod
    def forward(
        ctx, x: torch.Tensor, filters: torch.Tensor, ks: tuple[int, int, int],
        alpha_logscale: bool, is_snake_beta: bool, eps: float,
        cached_packed_w: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
        *params: torch.Tensor,
    ) -> torch.Tensor:
        weights, biases, alphas = params[0:18], params[18:36], params[36:54]
        betas = params[54:72] if is_snake_beta else alphas
        stream = _current_cuda_stream(x.device)
        if cached_packed_w is not None:
            Wf_hi, Wf_lo, Wb_hi, Wb_lo = cached_packed_w
        else:
            Wf_hi, Wf_lo, Wb_hi, Wb_lo = _repack_all_weights(weights, ks, need_bwd=True, stream=stream)
        bias_all = torch.stack([b.reshape(-1) for b in biases], dim=0).view(6, 3, -1).contiguous()
        alpha_all = torch.stack([a.reshape(-1) for a in alphas], dim=0).view(6, 3, -1).contiguous()
        beta_all = torch.stack([b.reshape(-1) for b in betas], dim=0).view(6, 3, -1).contiguous() if is_snake_beta else alpha_all

        out, saved = _mrf_forward_impl(
            x, filters, Wf_hi, Wf_lo, bias_all, alpha_all, beta_all,
            ks=ks, alpha_logscale=alpha_logscale, is_snake_beta=is_snake_beta, eps=eps,
            save_for_bwd=True, save_x_for_dw=(cached_packed_w is None),
        )
        X_hi_all, X_lo_all, U_e_all, U_o_all = saved
        if X_hi_all is not None:
            ctx.save_for_backward(filters, Wb_hi, Wb_lo, X_hi_all, X_lo_all, U_e_all, U_o_all, alpha_all, beta_all)
            ctx.has_saved_x = True
        else:
            ctx.save_for_backward(filters, Wb_hi, Wb_lo, U_e_all, U_o_all, alpha_all, beta_all)
            ctx.has_saved_x = False
        ctx.ks, ctx.alpha_logscale, ctx.is_snake_beta, ctx.eps = ks, alpha_logscale, is_snake_beta, eps
        ctx.bias_shapes = [b.shape for b in biases]
        ctx.alpha_shapes = [a.shape for a in alphas]
        ctx.beta_shapes = [b.shape for b in betas] if is_snake_beta else None
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if ctx.has_saved_x:
            filters, Wb_hi, Wb_lo, X_hi_all, X_lo_all, U_e_all, U_o_all, alpha_all, beta_all = ctx.saved_tensors
        else:
            filters, Wb_hi, Wb_lo, U_e_all, U_o_all, alpha_all, beta_all = ctx.saved_tensors
            X_hi_all = X_lo_all = None
        nig = ctx.needs_input_grad
        need_dx, need_dw, need_db = nig[0], any(nig[7:25]), any(nig[25:43])
        need_da = any(nig[43:61])
        need_dbeta = ctx.is_snake_beta and any(nig[61:79])

        dx, dW_all, d_b_out, d_a_out, d_beta_out = _mrf_backward_impl(
            grad_output, filters, Wb_hi, Wb_lo, X_hi_all, X_lo_all, U_e_all, U_o_all,
            alpha_all, beta_all, ks=ctx.ks, alpha_logscale=ctx.alpha_logscale,
            is_snake_beta=ctx.is_snake_beta, eps=ctx.eps,
            need_dx=need_dx, need_dw=need_dw, need_db=need_db, need_act_grad=(need_da or need_dbeta),
        )
        C = grad_output.shape[1]
        if need_dw and dW_all is not None:
            dW_grads = _unpack_dw_grads(
                dW_all, ctx.ks, C, nig[7:25], _current_cuda_stream(grad_output.device)
            )
        else:
            dW_grads = [None] * 18

        if need_db and d_b_out is not None:
            db_u = d_b_out.view(18, C).unbind(0)
            db_grads = [db_u[i].view(ctx.bias_shapes[i]) if nig[25 + i] else None for i in range(18)]
        else:
            db_grads = [None] * 18

        if need_da and d_a_out is not None:
            da_u = d_a_out.view(18, C).unbind(0)
            da_grads = [da_u[i].view(ctx.alpha_shapes[i]) if nig[43 + i] else None for i in range(18)]
        else:
            da_grads = [None] * 18

        if ctx.is_snake_beta:
            if need_dbeta and d_beta_out is not None:
                dbeta_u = d_beta_out.view(18, C).unbind(0)
                dbeta_grads = [dbeta_u[i].view(ctx.beta_shapes[i]) if nig[61 + i] else None for i in range(18)]
            else:
                dbeta_grads = [None] * 18
            return (dx, None, None, None, None, None, None, *dW_grads, *db_grads, *da_grads, *dbeta_grads)
        return (dx, None, None, None, None, None, None, *dW_grads, *db_grads, *da_grads)


class FusedMRFStage:
    """Lightweight non-Module wrapper fusing 3 ``AMPBlock1`` branches into one MRF stage.

    Does not inherit from ``nn.Module`` so attaching it to ``BigVGAN`` keeps
    ``state_dict()`` keys and ``parameters()`` 100% unchanged.
    """

    def __init__(self, blocks: Sequence[nn.Module]):
        self.blocks = tuple(blocks)
        self._static_supported = is_mrf_fusion_supported(self.blocks)
        self._infer_cache: tuple | None = None
        self._frozen_w_cache: tuple | None = None
        self._filters_cache: tuple | None = None
        if self._static_supported:
            self._ks = tuple(blk.convs1[0].kernel_size[0] for blk in self.blocks)
            act0 = self.blocks[0].activations[0].act
            self._is_snake_beta = act0.__class__.__name__ == "SnakeBeta"
            self._alpha_logscale = bool(act0.alpha_logscale)
            self._eps = float(getattr(act0, "no_div_by_zero", 1e-9))
            self._convs = tuple(blk.convs1[s // 2] if (s % 2 == 0) else blk.convs2[s // 2] for s in range(6) for blk in self.blocks)
            self._acts = tuple(blk.activations[s].act for s in range(6) for blk in self.blocks)
            self._act_mod0 = self.blocks[0].activations[0]
        else:
            self._ks, self._is_snake_beta, self._alpha_logscale, self._eps = (), False, False, 1e-9
            self._convs, self._acts, self._act_mod0 = (), (), None

    def _fallback_forward(self, x: torch.Tensor) -> torch.Tensor:
        xs = None
        for blk in self.blocks:
            out = blk(x)
            xs = out if xs is None else (xs + out)
        return xs / len(self.blocks)

    def _get_filters_24(self) -> torch.Tensor:
        up_f, dn_f = self._act_mod0.upsample.filter, self._act_mod0.downsample.lowpass.filter
        key = (up_f.data_ptr(), up_f._version, dn_f.data_ptr(), dn_f._version)
        if self._filters_cache is not None and self._filters_cache[0] == key:
            return self._filters_cache[1]
        f24 = torch.cat((up_f.reshape(-1).float(), dn_f.reshape(-1).float()), dim=0).contiguous()
        self._filters_cache = (key, f24)
        return f24

    def _get_frozen_packed_weights(self, weights: Sequence[torch.Tensor], stream: int):
        key = tuple(_conv_weight_version_key(c) for c in self._convs)
        if self._frozen_w_cache is not None and self._frozen_w_cache[0] == key:
            return self._frozen_w_cache[1]
        packed_w = _repack_all_weights(weights, self._ks, need_bwd=True, stream=stream)
        self._frozen_w_cache = (key, packed_w)
        return packed_w

    def _get_infer_packed(self, stream: int):
        up_f, dn_f = self._act_mod0.upsample.filter, self._act_mod0.downsample.lowpass.filter
        key = (
            tuple(_conv_weight_version_key(c) for c in self._convs),
            tuple((c.bias.data_ptr(), c.bias._version) for c in self._convs),
            tuple((a.alpha.data_ptr(), a.alpha._version) for a in self._acts),
            tuple((a.beta.data_ptr(), a.beta._version) for a in self._acts) if self._is_snake_beta else (),
            (up_f.data_ptr(), up_f._version, dn_f.data_ptr(), dn_f._version),
        )
        if self._infer_cache is not None and self._infer_cache[0] == key:
            return self._infer_cache[1]
        weights = [_get_conv_weight(c) for c in self._convs]
        Wf_hi, Wf_lo, _, _ = _repack_all_weights(weights, self._ks, need_bwd=False, stream=stream)
        bias_all = torch.stack([c.bias.reshape(-1) for c in self._convs], dim=0).view(6, 3, -1).contiguous()
        alpha_all = torch.stack([a.alpha.reshape(-1) for a in self._acts], dim=0).view(6, 3, -1).contiguous()
        beta_all = torch.stack([a.beta.reshape(-1) for a in self._acts], dim=0).view(6, 3, -1).contiguous() if self._is_snake_beta else alpha_all
        packed = (self._get_filters_24(), Wf_hi, Wf_lo, bias_all, alpha_all, beta_all)
        self._infer_cache = (key, packed)
        return packed

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            not self._static_supported
            or not HAS_CUTILE
            or not x.is_cuda
            or x.dtype != torch.float32
            or x.ndim != 3
            or x.shape[0] < 1
            or x.shape[2] < 1
            or x.shape[1] != self._convs[0].in_channels
            or not self._convs[0].bias.is_cuda
            or self._convs[0].bias.dtype != torch.float32
        ):
            return self._fallback_forward(x)

        if not torch.is_grad_enabled():
            filters, Wf_hi, Wf_lo, bias_all, alpha_all, beta_all = self._get_infer_packed(_current_cuda_stream(x.device))
            out, _ = _mrf_forward_impl(
                x, filters, Wf_hi, Wf_lo, bias_all, alpha_all, beta_all,
                ks=self._ks, alpha_logscale=self._alpha_logscale, is_snake_beta=self._is_snake_beta, eps=self._eps, save_for_bwd=False,
            )
            return out

        weights = [_get_conv_weight(c) for c in self._convs]
        biases = [c.bias for c in self._convs]
        alphas = [a.alpha for a in self._acts]
        betas = [a.beta for a in self._acts] if self._is_snake_beta else []
        params = (*weights, *biases, *alphas, *betas)
        if not x.requires_grad and not any(p.requires_grad for p in params):
            filters, Wf_hi, Wf_lo, bias_all, alpha_all, beta_all = self._get_infer_packed(_current_cuda_stream(x.device))
            out, _ = _mrf_forward_impl(
                x, filters, Wf_hi, Wf_lo, bias_all, alpha_all, beta_all,
                ks=self._ks, alpha_logscale=self._alpha_logscale, is_snake_beta=self._is_snake_beta, eps=self._eps, save_for_bwd=False,
            )
            return out

        cached_packed_w = None
        if not any(w.requires_grad for w in weights):
            cached_packed_w = self._get_frozen_packed_weights(weights, _current_cuda_stream(x.device))

        return _FusedMRFStageFunction.apply(
            x, self._get_filters_24(), self._ks, self._alpha_logscale, self._is_snake_beta, self._eps,
            cached_packed_w, *params,
        )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)
