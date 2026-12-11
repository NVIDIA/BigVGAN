# Copyright (c) 2024 NVIDIA CORPORATION.
#   Licensed under the MIT license.

"""Optional cuda.tile backend for alias-free Activation1d (Snake / SnakeBeta).

Implements true single-kernel halo-tiled fusion for UpSample1d -> Snake/SnakeBeta
-> DownSample1d with zero ``2L`` HBM round-trip:

- **Forward**: 1 persistent kernel launch using a tiny L1/L2-resident per-CTA
  private slot buffer (``O(num_sms * TILE_L)``, independent of ``B, C, L``).
- **Backward**: 1 kernel launch for single-tile channels (``B == 1`` and
  ``L <= TILE_L``), or 1 fused ``dx``/partial-grad kernel + 1 tiny ``(C,)``
  deterministic reduction kernel otherwise, with zero ``2L`` HBM scratch.

Matches ``alias_free_activation.torch.Activation1d`` to ``~1e-6`` (forward) and
``~1e-5`` (backward) on both interior and boundary edges for arbitrary
``(B, C, L)`` shapes (including ``L = 1`` and non-power-of-2 lengths).

Falls back transparently to the pure PyTorch implementation when ``cuda.tile``
is unavailable, the input is on CPU, or non-default filter/ratio settings are
used.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from alias_free_activation.torch.resample import DownSample1d, UpSample1d

try:
    import cuda.tile as ct

    HAS_CUTILE = True
except ImportError:
    ct = None
    HAS_CUTILE = False


_LOG2E = 1.4426950408889634
_SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)

# Target persistent occupancy per SM
_FWD_OCC = 8
_BWD_OCC = 8

_GET_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)

# Lightweight per-(device, stream, tile_l) slot cache and partial-grad cache
# to avoid per-call allocation overhead on sub-20us GPU kernels.
_SM_COUNT_CACHE: dict[int, int] = {}
_SLOT_CACHE: dict[tuple, torch.Tensor] = {}
_PARTIAL_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
_MAX_CACHE_ENTRIES = 8


def _current_cuda_stream(device: torch.device) -> int:
    if _GET_RAW_STREAM is not None:
        idx = device.index
        return _GET_RAW_STREAM(idx if idx is not None else torch.cuda.current_device())
    return torch.cuda.current_stream(device).cuda_stream


def _get_sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    sms = _SM_COUNT_CACHE.get(idx)
    if sms is None:
        sms = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = sms
    return sms


def _get_slot_buf(
    device: torch.device, stream: int, num_ctas: int, tile_l: int
) -> torch.Tensor:
    key = (device.index, stream, tile_l)
    buf = _SLOT_CACHE.get(key)
    needed_rows = num_ctas * 2
    if buf is not None and buf.shape[0] >= needed_rows:
        return buf
    if len(_SLOT_CACHE) >= _MAX_CACHE_ENTRIES:
        _SLOT_CACHE.pop(next(iter(_SLOT_CACHE)))
    # Allocate up to the persistent cap for this device so we never reallocate
    cap_ctas = max(num_ctas, _get_sm_count(device) * max(_FWD_OCC, _BWD_OCC))
    buf = torch.empty((cap_ctas * 2, tile_l + 16), device=device, dtype=torch.float32)
    _SLOT_CACHE[key] = buf
    return buf


def _get_partial_bufs(
    device: torch.device, stream: int, total_tiles: int
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (device.index, stream)
    entry = _PARTIAL_CACHE.get(key)
    if entry is not None and entry[0].numel() >= total_tiles:
        return entry
    if len(_PARTIAL_CACHE) >= _MAX_CACHE_ENTRIES:
        _PARTIAL_CACHE.pop(next(iter(_PARTIAL_CACHE)))
    cap = max(total_tiles, 4096)
    da = torch.empty((cap,), device=device, dtype=torch.float32)
    db = torch.empty((cap,), device=device, dtype=torch.float32)
    entry = (da, db)
    _PARTIAL_CACHE[key] = entry
    return entry


def _select_tile_l(N: int, L: int) -> int:
    if L <= 256:
        return 256
    if L >= 16384 and N * L >= 4_000_000:
        return 1024
    return 512


if HAS_CUTILE:

    # ------------------------------------------------------------------
    # True Single-Kernel Fused Forward (1 launch, ZERO 2L HBM scratch)
    # ------------------------------------------------------------------

    @ct.kernel(occupancy=_FWD_OCC)
    def _fwd_fused_activation1d_kernel(
        x,
        y,
        slot_buf,
        filters,
        alpha,
        beta,
        C: int,
        L: int,
        num_bl: int,
        total_tiles: int,
        eps: float,
        TILE_L: ct.Constant[int],
        M: ct.Constant[int],
        LOGSCALE: ct.Constant[int],
        IS_BETA: ct.Constant[int],
    ):
        """Single-kernel halo-tiled UpSample2x -> Snake/SnakeBeta -> DownSample2x.

        Each persistent CTA owns a private 2-row slice of ``slot_buf``
        (``2 * (TILE_L + 16)`` floats, L1/L2-resident) used solely as an
        intra-CTA shift buffer so ``2L`` intermediates never round-trip to HBM.
        """
        pid = ct.bid(0)
        num_ctas = ct.num_blocks(0)
        se_row = pid * 2
        so_row = se_row + 1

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
        # 0..3 -> left halo (-4..-1), 4..7 -> right halo (TILE_L..TILE_L+3)
        h_off = ct.where(h_idx < 4, h_idx - 4, h_idx + (TILE_L - 4))
        Lm1 = L - 1

        # Cross-4-lane indices into slot_buf (main at [0..TILE_L-1], halo at [TILE_L..TILE_L+7])
        e_m2_idx = ct.where(m_idx == 0, TILE_L + 2, m_base - 2)
        e_m1_idx = ct.where(m_idx == 0, TILE_L + 3, m_base - 1)
        e_p1_idx = ct.where(m_idx == M - 1, TILE_L + 4, m_base + 4)
        e_p2_idx = ct.where(m_idx == M - 1, TILE_L + 5, m_base + 5)
        e_p3_idx = ct.where(m_idx == M - 1, TILE_L + 6, m_base + 6)
        o_m3_idx = ct.where(m_idx == 0, TILE_L + 1, m_base - 3)

        tile_id = pid
        while tile_id < total_tiles:
            n = tile_id // num_bl
            bl = tile_id - n * num_bl
            c = n % C
            l0 = bl * TILE_L

            a = ct.astype(
                ct.load(alpha, index=(c,), shape=(1,), allow_tma=False, check_bounds=False),
                ct.float32,
            )
            if LOGSCALE == 1:
                a = ct.exp2(a * _LOG2E, flush_to_zero=True)
            if IS_BETA == 1:
                b = ct.astype(
                    ct.load(beta, index=(c,), shape=(1,), allow_tma=False, check_bounds=False),
                    ct.float32,
                )
                if LOGSCALE == 1:
                    b = ct.exp2(b * _LOG2E, flush_to_zero=True)
            else:
                b = a
            inv_b = 1.0 / (b + eps)

            # ---- Stage 1: UpSample1d on main TILE_L elements ----
            i = l0 + k_main
            if l0 + TILE_L <= L:
                x_main = ct.reshape(
                    ct.astype(
                        ct.load(x, index=(n, bl), shape=(1, TILE_L), allow_tma=False, check_bounds=False),
                        ct.float32,
                    ),
                    (M, 4),
                )
                mb = l0 + m_base
                xm3 = ct.reshape(
                    ct.astype(ct.gather(x, (n, ct.maximum(mb - 3, 0)), check_bounds=False), ct.float32),
                    (M, 1),
                )
                xm2 = ct.reshape(
                    ct.astype(ct.gather(x, (n, ct.maximum(mb - 2, 0)), check_bounds=False), ct.float32),
                    (M, 1),
                )
                xm1 = ct.reshape(
                    ct.astype(ct.gather(x, (n, ct.maximum(mb - 1, 0)), check_bounds=False), ct.float32),
                    (M, 1),
                )
                me = mb + 3
                xp1 = ct.reshape(
                    ct.astype(ct.gather(x, (n, ct.minimum(me + 1, Lm1)), check_bounds=False), ct.float32),
                    (M, 1),
                )
                xp2 = ct.reshape(
                    ct.astype(ct.gather(x, (n, ct.minimum(me + 2, Lm1)), check_bounds=False), ct.float32),
                    (M, 1),
                )
                xp3 = ct.reshape(
                    ct.astype(ct.gather(x, (n, ct.minimum(me + 3, Lm1)), check_bounds=False), ct.float32),
                    (M, 1),
                )

                c0 = ct.extract(x_main, index=(0, 0), shape=(M, 1))
                c1 = ct.extract(x_main, index=(0, 1), shape=(M, 1))
                c2 = ct.extract(x_main, index=(0, 2), shape=(M, 1))
                c3 = ct.extract(x_main, index=(0, 3), shape=(M, 1))

                ze0 = u11 * xm3 + u9 * xm2 + u7 * xm1 + u5 * c0 + u3 * c1 + u1 * c2
                ze1 = u11 * xm2 + u9 * xm1 + u7 * c0 + u5 * c1 + u3 * c2 + u1 * c3
                ze2 = u11 * xm1 + u9 * c0 + u7 * c1 + u5 * c2 + u3 * c3 + u1 * xp1
                ze3 = u11 * c0 + u9 * c1 + u7 * c2 + u5 * c3 + u3 * xp1 + u1 * xp2

                zo0 = u10 * xm2 + u8 * xm1 + u6 * c0 + u4 * c1 + u2 * c2 + u0 * c3
                zo1 = u10 * xm1 + u8 * c0 + u6 * c1 + u4 * c2 + u2 * c3 + u0 * xp1
                zo2 = u10 * c0 + u8 * c1 + u6 * c2 + u4 * c3 + u2 * xp1 + u0 * xp2
                zo3 = u10 * c1 + u8 * c2 + u6 * c3 + u4 * xp1 + u2 * xp2 + u0 * xp3

                ze = ct.reshape(
                    ct.cat((ct.cat((ze0, ze1), axis=1), ct.cat((ze2, ze3), axis=1)), axis=1),
                    (TILE_L,),
                )
                zo = ct.reshape(
                    ct.cat((ct.cat((zo0, zo1), axis=1), ct.cat((zo2, zo3), axis=1)), axis=1),
                    (TILE_L,),
                )
            else:
                ic = ct.minimum(i, Lm1)
                xv = ct.astype(ct.gather(x, (n, ct.maximum(ic - 3, 0)), check_bounds=False), ct.float32)
                ze = u11 * xv
                xv = ct.astype(ct.gather(x, (n, ct.maximum(ic - 2, 0)), check_bounds=False), ct.float32)
                ze = ze + u9 * xv
                zo = u10 * xv
                xv = ct.astype(ct.gather(x, (n, ct.maximum(ic - 1, 0)), check_bounds=False), ct.float32)
                ze = ze + u7 * xv
                zo = zo + u8 * xv
                xv = ct.astype(ct.gather(x, (n, ic), check_bounds=False), ct.float32)
                ze = ze + u5 * xv
                zo = zo + u6 * xv
                xv = ct.astype(ct.gather(x, (n, ct.minimum(ic + 1, Lm1)), check_bounds=False), ct.float32)
                ze = ze + u3 * xv
                zo = zo + u4 * xv
                xv = ct.astype(ct.gather(x, (n, ct.minimum(ic + 2, Lm1)), check_bounds=False), ct.float32)
                ze = ze + u1 * xv
                zo = zo + u2 * xv
                xv = ct.astype(ct.gather(x, (n, ct.minimum(ic + 3, Lm1)), check_bounds=False), ct.float32)
                zo = zo + u0 * xv

            # ---- Stage 2: Snake/SnakeBeta + exact 2L-domain boundary clamping ----
            se = ct.sin(ze * a)
            so = ct.sin(zo * a)
            he = ze + inv_b * (se * se)
            ho = zo + inv_b * (so * so)
            # For i >= L, i_c == L - 1 so ho == ho[L - 1] = h[2L - 1]
            he_s = ct.where(i >= L, ho, he)
            ho_s = ho

            ct.store(
                slot_buf,
                index=(se_row, 0),
                tile=ct.reshape(he_s, (1, TILE_L)),
                allow_tma=False,
                check_bounds=False,
            )
            ct.store(
                slot_buf,
                index=(so_row, 0),
                tile=ct.reshape(ho_s, (1, TILE_L)),
                allow_tma=False,
                check_bounds=False,
            )

            # 8-element halo micro-tile (4 left + 4 right)
            ih = l0 + h_off
            ihc = ct.minimum(ct.maximum(ih, 0), Lm1)
            xh = ct.astype(ct.gather(x, (n, ct.maximum(ihc - 3, 0)), check_bounds=False), ct.float32)
            zeh = u11 * xh
            xh = ct.astype(ct.gather(x, (n, ct.maximum(ihc - 2, 0)), check_bounds=False), ct.float32)
            zeh = zeh + u9 * xh
            zoh = u10 * xh
            xh = ct.astype(ct.gather(x, (n, ct.maximum(ihc - 1, 0)), check_bounds=False), ct.float32)
            zeh = zeh + u7 * xh
            zoh = zoh + u8 * xh
            xh = ct.astype(ct.gather(x, (n, ihc), check_bounds=False), ct.float32)
            zeh = zeh + u5 * xh
            zoh = zoh + u6 * xh
            xh = ct.astype(ct.gather(x, (n, ct.minimum(ihc + 1, Lm1)), check_bounds=False), ct.float32)
            zeh = zeh + u3 * xh
            zoh = zoh + u4 * xh
            xh = ct.astype(ct.gather(x, (n, ct.minimum(ihc + 2, Lm1)), check_bounds=False), ct.float32)
            zeh = zeh + u1 * xh
            zoh = zoh + u2 * xh
            xh = ct.astype(ct.gather(x, (n, ct.minimum(ihc + 3, Lm1)), check_bounds=False), ct.float32)
            zoh = zoh + u0 * xh

            seh = ct.sin(zeh * a)
            soh = ct.sin(zoh * a)
            heh = zeh + inv_b * (seh * seh)
            hoh = zoh + inv_b * (soh * soh)
            # Exact 2L-domain replication:
            #   t < 0    -> h[0]      = he[0]
            #   t >= 2*L -> h[2*L-1]  = ho[L-1]
            heh_s = ct.where(ih >= L, hoh, heh)
            hoh_s = ct.where(ih < 0, heh, hoh)

            ct.scatter(slot_buf, (se_row, TILE_L + h_idx), heh_s, check_bounds=False)
            ct.scatter(slot_buf, (so_row, TILE_L + h_idx), hoh_s, check_bounds=False)

            # ---- Stage 3: DownSample1d (4-lane register stencil + 10 M-length L1 gathers) ----
            he_2d = ct.reshape(he_s, (M, 4))
            ho_2d = ct.reshape(ho_s, (M, 4))

            em2 = ct.reshape(ct.gather(slot_buf, (se_row, e_m2_idx), check_bounds=False), (M, 1))
            em1 = ct.reshape(ct.gather(slot_buf, (se_row, e_m1_idx), check_bounds=False), (M, 1))
            ec0 = ct.extract(he_2d, index=(0, 0), shape=(M, 1))
            ec1 = ct.extract(he_2d, index=(0, 1), shape=(M, 1))
            ec2 = ct.extract(he_2d, index=(0, 2), shape=(M, 1))
            ec3 = ct.extract(he_2d, index=(0, 3), shape=(M, 1))
            ep1 = ct.reshape(ct.gather(slot_buf, (se_row, e_p1_idx), check_bounds=False), (M, 1))
            ep2 = ct.reshape(ct.gather(slot_buf, (se_row, e_p2_idx), check_bounds=False), (M, 1))
            ep3 = ct.reshape(ct.gather(slot_buf, (se_row, e_p3_idx), check_bounds=False), (M, 1))

            y0 = d1 * em2 + d3 * em1 + d5 * ec0 + d7 * ec1 + d9 * ec2 + d11 * ec3
            y1 = d1 * em1 + d3 * ec0 + d5 * ec1 + d7 * ec2 + d9 * ec3 + d11 * ep1
            y2 = d1 * ec0 + d3 * ec1 + d5 * ec2 + d7 * ec3 + d9 * ep1 + d11 * ep2
            y3 = d1 * ec1 + d3 * ec2 + d5 * ec3 + d7 * ep1 + d9 * ep2 + d11 * ep3

            om3 = ct.reshape(ct.gather(slot_buf, (so_row, o_m3_idx), check_bounds=False), (M, 1))
            om2 = ct.reshape(ct.gather(slot_buf, (so_row, e_m2_idx), check_bounds=False), (M, 1))
            om1 = ct.reshape(ct.gather(slot_buf, (so_row, e_m1_idx), check_bounds=False), (M, 1))
            oc0 = ct.extract(ho_2d, index=(0, 0), shape=(M, 1))
            oc1 = ct.extract(ho_2d, index=(0, 1), shape=(M, 1))
            oc2 = ct.extract(ho_2d, index=(0, 2), shape=(M, 1))
            oc3 = ct.extract(ho_2d, index=(0, 3), shape=(M, 1))
            op1 = ct.reshape(ct.gather(slot_buf, (so_row, e_p1_idx), check_bounds=False), (M, 1))
            op2 = ct.reshape(ct.gather(slot_buf, (so_row, e_p2_idx), check_bounds=False), (M, 1))

            y0 = y0 + d0 * om3 + d2 * om2 + d4 * om1 + d6 * oc0 + d8 * oc1 + d10 * oc2
            y1 = y1 + d0 * om2 + d2 * om1 + d4 * oc0 + d6 * oc1 + d8 * oc2 + d10 * oc3
            y2 = y2 + d0 * om1 + d2 * oc0 + d4 * oc1 + d6 * oc2 + d8 * oc3 + d10 * op1
            y3 = y3 + d0 * oc0 + d2 * oc1 + d4 * oc2 + d6 * oc3 + d8 * op1 + d10 * op2

            y4 = ct.cat((ct.cat((y0, y1), axis=1), ct.cat((y2, y3), axis=1)), axis=1)
            ct.store(
                y,
                index=(n, bl),
                tile=ct.astype(ct.reshape(y4, (1, TILE_L)), y.dtype),
                allow_tma=False,
            )
            tile_id = tile_id + num_ctas

    # ------------------------------------------------------------------
    # True Fused Backward (1 launch for B==1 & L<=TILE_L; 2 otherwise)
    # ------------------------------------------------------------------

    @ct.kernel(occupancy=_BWD_OCC)
    def _bwd_fused_activation1d_kernel(
        x,
        dy,
        dx,
        slot_buf,
        out_da,
        out_db,
        filters,
        alpha,
        beta,
        C: int,
        L: int,
        num_bl: int,
        total_tiles: int,
        eps: float,
        TILE_L: ct.Constant[int],
        M: ct.Constant[int],
        LOGSCALE: ct.Constant[int],
        IS_BETA: ct.Constant[int],
        NEED_DX: ct.Constant[int],
        COMPUTE_PARAM_GRAD: ct.Constant[int],
        DIRECT_PARAM_OUT: ct.Constant[int],
    ):
        """Fused halo-tiled backward: DownSample_bwd + Snake_bwd + UpSample_bwd.

        Computes ``dx`` and per-tile (or direct channel) ``d_alpha``/``d_beta``
        in a single kernel launch with zero ``2L`` HBM intermediates.
        """
        pid = ct.bid(0)
        num_ctas = ct.num_blocks(0)
        se_row = pid * 2
        so_row = se_row + 1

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
        Lm1 = L - 1

        e_m2_idx = ct.where(m_idx == 0, TILE_L + 2, m_base - 2)
        e_m1_idx = ct.where(m_idx == 0, TILE_L + 3, m_base - 1)
        e_p1_idx = ct.where(m_idx == M - 1, TILE_L + 4, m_base + 4)
        e_p2_idx = ct.where(m_idx == M - 1, TILE_L + 5, m_base + 5)
        e_p3_idx = ct.where(m_idx == M - 1, TILE_L + 6, m_base + 6)
        o_m3_idx = ct.where(m_idx == 0, TILE_L + 1, m_base - 3)

        tile_id = pid
        while tile_id < total_tiles:
            n = tile_id // num_bl
            bl = tile_id - n * num_bl
            c = n % C
            l0 = bl * TILE_L

            a = ct.reshape(
                ct.astype(
                    ct.load(alpha, index=(c,), shape=(1,), allow_tma=False, check_bounds=False),
                    ct.float32,
                ),
                (),
            )
            if LOGSCALE == 1:
                a = ct.exp2(a * _LOG2E, flush_to_zero=True)
            if IS_BETA == 1:
                b = ct.reshape(
                    ct.astype(
                        ct.load(beta, index=(c,), shape=(1,), allow_tma=False, check_bounds=False),
                        ct.float32,
                    ),
                    (),
                )
                if LOGSCALE == 1:
                    b = ct.exp2(b * _LOG2E, flush_to_zero=True)
            else:
                b = a
            inv_b = 1.0 / (b + eps)
            inv_b2 = inv_b * inv_b
            a_inv_b = a * inv_b

            # ---- Stage 1: Recompute (ze, zo) & compute (dhe, dho) on main tile ----
            i = l0 + k_main
            if l0 + TILE_L <= L:
                x_main = ct.reshape(
                    ct.astype(
                        ct.load(x, index=(n, bl), shape=(1, TILE_L), allow_tma=False, check_bounds=False),
                        ct.float32,
                    ),
                    (M, 4),
                )
                mb = l0 + m_base
                me = mb + 3

                xm3 = ct.reshape(
                    ct.astype(ct.gather(x, (n, ct.maximum(mb - 3, 0)), check_bounds=False), ct.float32),
                    (M, 1),
                )
                xm2 = ct.reshape(
                    ct.astype(ct.gather(x, (n, ct.maximum(mb - 2, 0)), check_bounds=False), ct.float32),
                    (M, 1),
                )
                xm1 = ct.reshape(
                    ct.astype(ct.gather(x, (n, ct.maximum(mb - 1, 0)), check_bounds=False), ct.float32),
                    (M, 1),
                )
                xp1 = ct.reshape(
                    ct.astype(ct.gather(x, (n, ct.minimum(me + 1, Lm1)), check_bounds=False), ct.float32),
                    (M, 1),
                )
                xp2 = ct.reshape(
                    ct.astype(ct.gather(x, (n, ct.minimum(me + 2, Lm1)), check_bounds=False), ct.float32),
                    (M, 1),
                )
                xp3 = ct.reshape(
                    ct.astype(ct.gather(x, (n, ct.minimum(me + 3, Lm1)), check_bounds=False), ct.float32),
                    (M, 1),
                )

                c0 = ct.extract(x_main, index=(0, 0), shape=(M, 1))
                c1 = ct.extract(x_main, index=(0, 1), shape=(M, 1))
                c2 = ct.extract(x_main, index=(0, 2), shape=(M, 1))
                c3 = ct.extract(x_main, index=(0, 3), shape=(M, 1))

                ze0 = u11 * xm3 + u9 * xm2 + u7 * xm1 + u5 * c0 + u3 * c1 + u1 * c2
                ze1 = u11 * xm2 + u9 * xm1 + u7 * c0 + u5 * c1 + u3 * c2 + u1 * c3
                ze2 = u11 * xm1 + u9 * c0 + u7 * c1 + u5 * c2 + u3 * c3 + u1 * xp1
                ze3 = u11 * c0 + u9 * c1 + u7 * c2 + u5 * c3 + u3 * xp1 + u1 * xp2

                zo0 = u10 * xm2 + u8 * xm1 + u6 * c0 + u4 * c1 + u2 * c2 + u0 * c3
                zo1 = u10 * xm1 + u8 * c0 + u6 * c1 + u4 * c2 + u2 * c3 + u0 * xp1
                zo2 = u10 * c0 + u8 * c1 + u6 * c2 + u4 * c3 + u2 * xp1 + u0 * xp2
                zo3 = u10 * c1 + u8 * c2 + u6 * c3 + u4 * xp1 + u2 * xp2 + u0 * xp3

                ze = ct.reshape(
                    ct.cat((ct.cat((ze0, ze1), axis=1), ct.cat((ze2, ze3), axis=1)), axis=1),
                    (TILE_L,),
                )
                zo = ct.reshape(
                    ct.cat((ct.cat((zo0, zo1), axis=1), ct.cat((zo2, zo3), axis=1)), axis=1),
                    (TILE_L,),
                )

                dy_main = ct.reshape(
                    ct.astype(
                        ct.load(dy, index=(n, bl), shape=(1, TILE_L), allow_tma=False, check_bounds=False),
                        ct.float32,
                    ),
                    (M, 4),
                )
                gm3 = ct.reshape(
                    ct.astype(ct.gather(dy, (n, mb - 3), padding_value=0.0), ct.float32),
                    (M, 1),
                )
                gm2 = ct.reshape(
                    ct.astype(ct.gather(dy, (n, mb - 2), padding_value=0.0), ct.float32),
                    (M, 1),
                )
                gm1 = ct.reshape(
                    ct.astype(ct.gather(dy, (n, mb - 1), padding_value=0.0), ct.float32),
                    (M, 1),
                )
                gp1 = ct.reshape(
                    ct.astype(ct.gather(dy, (n, me + 1), padding_value=0.0), ct.float32),
                    (M, 1),
                )
                gp2 = ct.reshape(
                    ct.astype(ct.gather(dy, (n, me + 2), padding_value=0.0), ct.float32),
                    (M, 1),
                )
                gp3 = ct.reshape(
                    ct.astype(ct.gather(dy, (n, me + 3), padding_value=0.0), ct.float32),
                    (M, 1),
                )

                gc0 = ct.extract(dy_main, index=(0, 0), shape=(M, 1))
                gc1 = ct.extract(dy_main, index=(0, 1), shape=(M, 1))
                gc2 = ct.extract(dy_main, index=(0, 2), shape=(M, 1))
                gc3 = ct.extract(dy_main, index=(0, 3), shape=(M, 1))

                dhe0 = d11 * gm3 + d9 * gm2 + d7 * gm1 + d5 * gc0 + d3 * gc1 + d1 * gc2
                dhe1 = d11 * gm2 + d9 * gm1 + d7 * gc0 + d5 * gc1 + d3 * gc2 + d1 * gc3
                dhe2 = d11 * gm1 + d9 * gc0 + d7 * gc1 + d5 * gc2 + d3 * gc3 + d1 * gp1
                dhe3 = d11 * gc0 + d9 * gc1 + d7 * gc2 + d5 * gc3 + d3 * gp1 + d1 * gp2

                dho0 = d10 * gm2 + d8 * gm1 + d6 * gc0 + d4 * gc1 + d2 * gc2 + d0 * gc3
                dho1 = d10 * gm1 + d8 * gc0 + d6 * gc1 + d4 * gc2 + d2 * gc3 + d0 * gp1
                dho2 = d10 * gc0 + d8 * gc1 + d6 * gc2 + d4 * gc3 + d2 * gp1 + d0 * gp2
                dho3 = d10 * gc1 + d8 * gc2 + d6 * gc3 + d4 * gp1 + d2 * gp2 + d0 * gp3

                dhe = ct.reshape(
                    ct.cat((ct.cat((dhe0, dhe1), axis=1), ct.cat((dhe2, dhe3), axis=1)), axis=1),
                    (TILE_L,),
                )
                dho = ct.reshape(
                    ct.cat((ct.cat((dho0, dho1), axis=1), ct.cat((dho2, dho3), axis=1)), axis=1),
                    (TILE_L,),
                )
            else:
                ic = ct.minimum(i, Lm1)
                xv = ct.astype(ct.gather(x, (n, ct.maximum(ic - 3, 0)), check_bounds=False), ct.float32)
                ze = u11 * xv
                xv = ct.astype(ct.gather(x, (n, ct.maximum(ic - 2, 0)), check_bounds=False), ct.float32)
                ze = ze + u9 * xv
                zo = u10 * xv
                xv = ct.astype(ct.gather(x, (n, ct.maximum(ic - 1, 0)), check_bounds=False), ct.float32)
                ze = ze + u7 * xv
                zo = zo + u8 * xv
                xv = ct.astype(ct.gather(x, (n, ic), check_bounds=False), ct.float32)
                ze = ze + u5 * xv
                zo = zo + u6 * xv
                xv = ct.astype(ct.gather(x, (n, ct.minimum(ic + 1, Lm1)), check_bounds=False), ct.float32)
                ze = ze + u3 * xv
                zo = zo + u4 * xv
                xv = ct.astype(ct.gather(x, (n, ct.minimum(ic + 2, Lm1)), check_bounds=False), ct.float32)
                ze = ze + u1 * xv
                zo = zo + u2 * xv
                xv = ct.astype(ct.gather(x, (n, ct.minimum(ic + 3, Lm1)), check_bounds=False), ct.float32)
                zo = zo + u0 * xv

                gv = ct.astype(ct.gather(dy, (n, i - 3), padding_value=0.0), ct.float32)
                dhe = d11 * gv
                gv = ct.astype(ct.gather(dy, (n, i - 2), padding_value=0.0), ct.float32)
                dhe = dhe + d9 * gv
                dho = d10 * gv
                gv = ct.astype(ct.gather(dy, (n, i - 1), padding_value=0.0), ct.float32)
                dhe = dhe + d7 * gv
                dho = dho + d8 * gv
                gv = ct.astype(ct.gather(dy, (n, i), padding_value=0.0), ct.float32)
                dhe = dhe + d5 * gv
                dho = dho + d6 * gv
                gv = ct.astype(ct.gather(dy, (n, i + 1), padding_value=0.0), ct.float32)
                dhe = dhe + d3 * gv
                dho = dho + d4 * gv
                gv = ct.astype(ct.gather(dy, (n, i + 2), padding_value=0.0), ct.float32)
                dhe = dhe + d1 * gv
                dho = dho + d2 * gv
                gv = ct.astype(ct.gather(dy, (n, i + 3), padding_value=0.0), ct.float32)
                dho = dho + d0 * gv

            # Exact DownSample1d replication-boundary fold-in at i == 0 and i == L - 1
            if bl == 0:
                dy0 = ct.astype(ct.gather(dy, (n, 0), padding_value=0.0), ct.float32)
                dy1 = ct.astype(ct.gather(dy, (n, 1), padding_value=0.0), ct.float32)
                dy2 = ct.astype(ct.gather(dy, (n, 2), padding_value=0.0), ct.float32)
                extra_e0 = (d0 + d1 + d2 + d3 + d4) * dy0 + (d0 + d1 + d2) * dy1 + d0 * dy2
                dhe = ct.where(i == 0, dhe + extra_e0, dhe)

            if bl == num_bl - 1:
                dyL1 = ct.astype(ct.gather(dy, (n, Lm1), padding_value=0.0), ct.float32)
                dyL2 = ct.astype(ct.gather(dy, (n, L - 2), padding_value=0.0), ct.float32)
                dyL3 = ct.astype(ct.gather(dy, (n, L - 3), padding_value=0.0), ct.float32)
                extra_oL = (
                    (d7 + d8 + d9 + d10 + d11) * dyL1
                    + (d9 + d10 + d11) * dyL2
                    + d11 * dyL3
                )
                dho = ct.where(i == Lm1, dho + extra_oL, dho)

            # ---- Stage 2: Snake/SnakeBeta backward & owned-tile param grads ----
            se = ct.sin(ze * a)
            ce = ct.cos(ze * a)
            sin2e = 2.0 * se * ce

            so = ct.sin(zo * a)
            co = ct.cos(zo * a)
            sin2o = 2.0 * so * co

            valid = i < L

            if COMPUTE_PARAM_GRAD == 1:
                da_terms = ct.where(valid, (dhe * ze * sin2e + dho * zo * sin2o) * inv_b, 0.0)
                db_terms = ct.where(valid, -(dhe * (se * se) + dho * (so * so)) * inv_b2, 0.0)
                da_sum = ct.sum(da_terms)
                db_sum = ct.sum(db_terms)
                if DIRECT_PARAM_OUT == 1:
                    if LOGSCALE == 1:
                        da_sum = da_sum * a
                        db_sum = db_sum * b
                    if IS_BETA == 1:
                        ct.scatter(
                            out_da, (c,), ct.astype(da_sum, out_da.dtype), check_bounds=False
                        )
                        ct.scatter(
                            out_db, (c,), ct.astype(db_sum, out_db.dtype), check_bounds=False
                        )
                    else:
                        ct.scatter(
                            out_da,
                            (c,),
                            ct.astype(da_sum + db_sum, out_da.dtype),
                            check_bounds=False,
                        )
                else:
                    ct.scatter(out_da, (tile_id,), da_sum, check_bounds=False)
                    ct.scatter(out_db, (tile_id,), db_sum, check_bounds=False)

            # ---- Stage 3: UpSample1d adjoint -> dx (in same CTA via L1 slot_buf) ----
            if NEED_DX == 1:
                dze = ct.where(valid, dhe * (1.0 + a_inv_b * sin2e), 0.0)
                dzo = ct.where(valid, dho * (1.0 + a_inv_b * sin2o), 0.0)

                ct.store(
                    slot_buf,
                    index=(se_row, 0),
                    tile=ct.reshape(dze, (1, TILE_L)),
                    allow_tma=False,
                    check_bounds=False,
                )
                ct.store(
                    slot_buf,
                    index=(so_row, 0),
                    tile=ct.reshape(dzo, (1, TILE_L)),
                    allow_tma=False,
                    check_bounds=False,
                )

                # 8-element halo micro-tile for (dze, dzo)
                ih = l0 + h_off
                ihc = ct.minimum(ct.maximum(ih, 0), Lm1)
                xh = ct.astype(ct.gather(x, (n, ct.maximum(ihc - 3, 0)), check_bounds=False), ct.float32)
                zeh = u11 * xh
                xh = ct.astype(ct.gather(x, (n, ct.maximum(ihc - 2, 0)), check_bounds=False), ct.float32)
                zeh = zeh + u9 * xh
                zoh = u10 * xh
                xh = ct.astype(ct.gather(x, (n, ct.maximum(ihc - 1, 0)), check_bounds=False), ct.float32)
                zeh = zeh + u7 * xh
                zoh = zoh + u8 * xh
                xh = ct.astype(ct.gather(x, (n, ihc), check_bounds=False), ct.float32)
                zeh = zeh + u5 * xh
                zoh = zoh + u6 * xh
                xh = ct.astype(ct.gather(x, (n, ct.minimum(ihc + 1, Lm1)), check_bounds=False), ct.float32)
                zeh = zeh + u3 * xh
                zoh = zoh + u4 * xh
                xh = ct.astype(ct.gather(x, (n, ct.minimum(ihc + 2, Lm1)), check_bounds=False), ct.float32)
                zeh = zeh + u1 * xh
                zoh = zoh + u2 * xh
                xh = ct.astype(ct.gather(x, (n, ct.minimum(ihc + 3, Lm1)), check_bounds=False), ct.float32)
                zoh = zoh + u0 * xh

                gh = ct.astype(ct.gather(dy, (n, ih - 3), padding_value=0.0), ct.float32)
                dheh = d11 * gh
                gh = ct.astype(ct.gather(dy, (n, ih - 2), padding_value=0.0), ct.float32)
                dheh = dheh + d9 * gh
                dhoh = d10 * gh
                gh = ct.astype(ct.gather(dy, (n, ih - 1), padding_value=0.0), ct.float32)
                dheh = dheh + d7 * gh
                dhoh = dhoh + d8 * gh
                gh = ct.astype(ct.gather(dy, (n, ih), padding_value=0.0), ct.float32)
                dheh = dheh + d5 * gh
                dhoh = dhoh + d6 * gh
                gh = ct.astype(ct.gather(dy, (n, ih + 1), padding_value=0.0), ct.float32)
                dheh = dheh + d3 * gh
                dhoh = dhoh + d4 * gh
                gh = ct.astype(ct.gather(dy, (n, ih + 2), padding_value=0.0), ct.float32)
                dheh = dheh + d1 * gh
                dhoh = dhoh + d2 * gh
                gh = ct.astype(ct.gather(dy, (n, ih + 3), padding_value=0.0), ct.float32)
                dhoh = dhoh + d0 * gh

                # When L - 1 falls in the right halo of block num_bl - 2 (e.g. L = 513..516),
                # include DownSample1d right-edge fold-in on dho[L - 1].
                if bl == num_bl - 2:
                    dyL1h = ct.astype(ct.gather(dy, (n, Lm1), padding_value=0.0), ct.float32)
                    dyL2h = ct.astype(ct.gather(dy, (n, L - 2), padding_value=0.0), ct.float32)
                    dyL3h = ct.astype(ct.gather(dy, (n, L - 3), padding_value=0.0), ct.float32)
                    extra_oLh = (
                        (d7 + d8 + d9 + d10 + d11) * dyL1h
                        + (d9 + d10 + d11) * dyL2h
                        + d11 * dyL3h
                    )
                    dhoh = ct.where(ih == Lm1, dhoh + extra_oLh, dhoh)

                seh = ct.sin(zeh * a)
                ceh = ct.cos(zeh * a)
                soh = ct.sin(zoh * a)
                coh = ct.cos(zoh * a)
                valid_h = (ih >= 0) & (ih < L)
                dzeh = ct.where(valid_h, dheh * (1.0 + a_inv_b * (2.0 * seh * ceh)), 0.0)
                dzoh = ct.where(valid_h, dhoh * (1.0 + a_inv_b * (2.0 * soh * coh)), 0.0)

                ct.scatter(slot_buf, (se_row, TILE_L + h_idx), dzeh, check_bounds=False)
                ct.scatter(slot_buf, (so_row, TILE_L + h_idx), dzoh, check_bounds=False)

                # 4-lane UpSample1d adjoint stencil from L1-resident slot_buf
                dze_2d = ct.reshape(dze, (M, 4))
                dzo_2d = ct.reshape(dzo, (M, 4))

                em2 = ct.reshape(ct.gather(slot_buf, (se_row, e_m2_idx), check_bounds=False), (M, 1))
                em1 = ct.reshape(ct.gather(slot_buf, (se_row, e_m1_idx), check_bounds=False), (M, 1))
                ec0 = ct.extract(dze_2d, index=(0, 0), shape=(M, 1))
                ec1 = ct.extract(dze_2d, index=(0, 1), shape=(M, 1))
                ec2 = ct.extract(dze_2d, index=(0, 2), shape=(M, 1))
                ec3 = ct.extract(dze_2d, index=(0, 3), shape=(M, 1))
                ep1 = ct.reshape(ct.gather(slot_buf, (se_row, e_p1_idx), check_bounds=False), (M, 1))
                ep2 = ct.reshape(ct.gather(slot_buf, (se_row, e_p2_idx), check_bounds=False), (M, 1))
                ep3 = ct.reshape(ct.gather(slot_buf, (se_row, e_p3_idx), check_bounds=False), (M, 1))

                dx0 = u1 * em2 + u3 * em1 + u5 * ec0 + u7 * ec1 + u9 * ec2 + u11 * ec3
                dx1 = u1 * em1 + u3 * ec0 + u5 * ec1 + u7 * ec2 + u9 * ec3 + u11 * ep1
                dx2 = u1 * ec0 + u3 * ec1 + u5 * ec2 + u7 * ec3 + u9 * ep1 + u11 * ep2
                dx3 = u1 * ec1 + u3 * ec2 + u5 * ec3 + u7 * ep1 + u9 * ep2 + u11 * ep3

                om3 = ct.reshape(ct.gather(slot_buf, (so_row, o_m3_idx), check_bounds=False), (M, 1))
                om2 = ct.reshape(ct.gather(slot_buf, (so_row, e_m2_idx), check_bounds=False), (M, 1))
                om1 = ct.reshape(ct.gather(slot_buf, (so_row, e_m1_idx), check_bounds=False), (M, 1))
                oc0 = ct.extract(dzo_2d, index=(0, 0), shape=(M, 1))
                oc1 = ct.extract(dzo_2d, index=(0, 1), shape=(M, 1))
                oc2 = ct.extract(dzo_2d, index=(0, 2), shape=(M, 1))
                oc3 = ct.extract(dzo_2d, index=(0, 3), shape=(M, 1))
                op1 = ct.reshape(ct.gather(slot_buf, (so_row, e_p1_idx), check_bounds=False), (M, 1))
                op2 = ct.reshape(ct.gather(slot_buf, (so_row, e_p2_idx), check_bounds=False), (M, 1))

                dx0 = dx0 + u0 * om3 + u2 * om2 + u4 * om1 + u6 * oc0 + u8 * oc1 + u10 * oc2
                dx1 = dx1 + u0 * om2 + u2 * om1 + u4 * oc0 + u6 * oc1 + u8 * oc2 + u10 * oc3
                dx2 = dx2 + u0 * om1 + u2 * oc0 + u4 * oc1 + u6 * oc2 + u8 * oc3 + u10 * op1
                dx3 = dx3 + u0 * oc0 + u2 * oc1 + u4 * oc2 + u6 * oc3 + u8 * op1 + u10 * op2

                dx_1d = ct.reshape(
                    ct.cat((ct.cat((dx0, dx1), axis=1), ct.cat((dx2, dx3), axis=1)), axis=1),
                    (TILE_L,),
                )

                # Exact UpSample1d replication-boundary folding at i == 0 and i == L - 1
                if bl == 0:
                    e0 = ct.gather(slot_buf, (se_row, 0), check_bounds=False)
                    e1 = ct.gather(slot_buf, (se_row, 1), check_bounds=False)
                    e2 = ct.gather(slot_buf, (se_row, 2), check_bounds=False)
                    o0 = ct.gather(slot_buf, (so_row, 0), check_bounds=False)
                    o1 = ct.gather(slot_buf, (so_row, 1), check_bounds=False)
                    extra0 = (
                        (u11 + u9 + u7) * e0
                        + (u11 + u9) * e1
                        + u11 * e2
                        + (u10 + u8) * o0
                        + u10 * o1
                    )
                    dx_1d = ct.where(i == 0, dx_1d + extra0, dx_1d)

                if bl == num_bl - 1:
                    loc = Lm1 - l0
                    idx_L2 = ct.where(loc == 0, TILE_L + 3, loc - 1)
                    idx_L3 = ct.where(loc == 0, TILE_L + 2, ct.where(loc == 1, TILE_L + 3, loc - 2))
                    eL1 = ct.gather(slot_buf, (se_row, loc), check_bounds=False)
                    eL2 = ct.gather(slot_buf, (se_row, idx_L2), check_bounds=False)
                    oL1 = ct.gather(slot_buf, (so_row, loc), check_bounds=False)
                    oL2 = ct.gather(slot_buf, (so_row, idx_L2), check_bounds=False)
                    oL3 = ct.gather(slot_buf, (so_row, idx_L3), check_bounds=False)
                    extraL = (
                        (u3 + u1) * eL1
                        + u1 * eL2
                        + (u4 + u2 + u0) * oL1
                        + (u2 + u0) * oL2
                        + u0 * oL3
                    )
                    dx_1d = ct.where(i == Lm1, dx_1d + extraL, dx_1d)

                ct.store(
                    dx,
                    index=(n, bl),
                    tile=ct.astype(ct.reshape(dx_1d, (1, TILE_L)), dx.dtype),
                    allow_tma=False,
                )

            tile_id = tile_id + num_ctas

    @ct.kernel(occupancy=4)
    def _bwd_reduce_params_kernel(
        partial_da,
        partial_db,
        alpha,
        beta,
        d_alpha_out,
        d_beta_out,
        B: int,
        C: int,
        num_bl: int,
        TILE_R: ct.Constant[int],
        LOGSCALE: ct.Constant[int],
        IS_BETA: ct.Constant[int],
    ):
        """Deterministic per-channel reduction over (B, num_bl) partial sums."""
        c = ct.bid(0)
        acc_a = ct.zeros((), dtype=ct.float32)
        acc_b = ct.zeros((), dtype=ct.float32)

        num_chunks = (num_bl + TILE_R - 1) // TILE_R
        r_idx = ct.arange(TILE_R, dtype=ct.int32)
        for bi in range(B):
            row_base = (bi * C + c) * num_bl
            for ck in range(num_chunks):
                offs = ck * TILE_R + r_idx
                in_rng = offs < num_bl
                safe_idx = row_base + ct.where(in_rng, offs, 0)
                va = ct.where(in_rng, ct.gather(partial_da, (safe_idx,), check_bounds=False), 0.0)
                vb = ct.where(in_rng, ct.gather(partial_db, (safe_idx,), check_bounds=False), 0.0)
                acc_a = acc_a + ct.sum(va)
                acc_b = acc_b + ct.sum(vb)

        if LOGSCALE == 1:
            a_val = ct.exp2(
                ct.reshape(
                    ct.astype(
                        ct.load(alpha, index=(c,), shape=(1,), allow_tma=False, check_bounds=False),
                        ct.float32,
                    ),
                    (),
                )
                * _LOG2E,
                flush_to_zero=True,
            )
            acc_a = acc_a * a_val
            if IS_BETA == 1:
                b_val = ct.exp2(
                    ct.reshape(
                        ct.astype(
                            ct.load(beta, index=(c,), shape=(1,), allow_tma=False, check_bounds=False),
                            ct.float32,
                        ),
                        (),
                    )
                    * _LOG2E,
                    flush_to_zero=True,
                )
            else:
                b_val = a_val
            acc_b = acc_b * b_val

        if IS_BETA == 1:
            ct.scatter(d_alpha_out, (c,), ct.astype(acc_a, d_alpha_out.dtype), check_bounds=False)
            ct.scatter(d_beta_out, (c,), ct.astype(acc_b, d_beta_out.dtype), check_bounds=False)
        else:
            ct.scatter(
                d_alpha_out,
                (c,),
                ct.astype(acc_a + acc_b, d_alpha_out.dtype),
                check_bounds=False,
            )


def _cutile_forward_impl(
    x: torch.Tensor,
    filters: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    alpha_logscale: bool,
    is_snake_beta: bool,
    eps: float,
) -> torch.Tensor:
    B, C, L = x.shape
    N = B * C
    x_c = x if x.is_contiguous() else x.contiguous()
    x2d = x_c.view(N, L)
    y2d = torch.empty_like(x2d)

    alpha_1d = (
        alpha
        if (alpha.ndim == 1 and alpha.is_contiguous())
        else alpha.reshape(-1).contiguous()
    )
    beta_1d = (
        (
            beta
            if (beta.ndim == 1 and beta.is_contiguous())
            else beta.reshape(-1).contiguous()
        )
        if is_snake_beta
        else alpha_1d
    )

    tile_l = _select_tile_l(N, L)
    num_bl = (L + tile_l - 1) // tile_l
    total_tiles = N * num_bl
    num_ctas = min(total_tiles, _get_sm_count(x.device) * _FWD_OCC)

    stream = _current_cuda_stream(x.device)
    slot_buf = _get_slot_buf(x.device, stream, num_ctas, tile_l)

    ct.launch(
        stream,
        (num_ctas, 1, 1),
        _fwd_fused_activation1d_kernel,
        (
            x2d,
            y2d,
            slot_buf,
            filters,
            alpha_1d,
            beta_1d,
            C,
            L,
            num_bl,
            total_tiles,
            eps,
            tile_l,
            tile_l >> 2,
            1 if alpha_logscale else 0,
            1 if is_snake_beta else 0,
        ),
    )
    return y2d.view(B, C, L)


def _cutile_backward_impl(
    dy: torch.Tensor,
    x: torch.Tensor,
    filters: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    alpha_logscale: bool,
    is_snake_beta: bool,
    eps: float,
    need_dx: bool,
    need_dalpha: bool,
    need_dbeta: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    B, C, L = x.shape
    N = B * C
    x_c = x if x.is_contiguous() else x.contiguous()
    dy_c = dy if dy.is_contiguous() else dy.contiguous()
    x2d = x_c.view(N, L)
    dy2d = dy_c.view(N, L)

    alpha_1d = (
        alpha
        if (alpha.ndim == 1 and alpha.is_contiguous())
        else alpha.reshape(-1).contiguous()
    )
    beta_1d = (
        (
            beta
            if (beta.ndim == 1 and beta.is_contiguous())
            else beta.reshape(-1).contiguous()
        )
        if is_snake_beta
        else alpha_1d
    )

    tile_l = _select_tile_l(N, L)
    num_bl = (L + tile_l - 1) // tile_l
    total_tiles = N * num_bl
    num_ctas = min(total_tiles, _get_sm_count(x.device) * _BWD_OCC)

    stream = _current_cuda_stream(x.device)
    slot_buf = _get_slot_buf(x.device, stream, num_ctas, tile_l)

    dx2d = torch.empty_like(x2d) if need_dx else None
    need_param_grad = need_dalpha or (is_snake_beta and need_dbeta)
    direct_param_out = need_param_grad and (B == 1) and (num_bl == 1)

    d_alpha_buf = None
    d_beta_buf = None
    if direct_param_out:
        d_alpha_buf = torch.empty_like(alpha_1d)
        d_beta_buf = torch.empty_like(beta_1d) if is_snake_beta else d_alpha_buf
        out_da = d_alpha_buf
        out_db = d_beta_buf
    elif need_param_grad:
        out_da, out_db = _get_partial_bufs(x.device, stream, total_tiles)
    else:
        out_da = alpha_1d
        out_db = beta_1d

    logscale_flag = 1 if alpha_logscale else 0
    beta_flag = 1 if is_snake_beta else 0

    ct.launch(
        stream,
        (num_ctas, 1, 1),
        _bwd_fused_activation1d_kernel,
        (
            x2d,
            dy2d,
            dx2d if dx2d is not None else x2d,
            slot_buf,
            out_da,
            out_db,
            filters,
            alpha_1d,
            beta_1d,
            C,
            L,
            num_bl,
            total_tiles,
            eps,
            tile_l,
            tile_l >> 2,
            logscale_flag,
            beta_flag,
            1 if need_dx else 0,
            1 if need_param_grad else 0,
            1 if direct_param_out else 0,
        ),
    )

    d_alpha = None
    d_beta = None
    if need_param_grad:
        if not direct_param_out:
            d_alpha_buf = torch.empty_like(alpha_1d)
            d_beta_buf = torch.empty_like(beta_1d) if is_snake_beta else d_alpha_buf
            ct.launch(
                stream,
                (C, 1, 1),
                _bwd_reduce_params_kernel,
                (
                    out_da,
                    out_db,
                    alpha_1d,
                    beta_1d,
                    d_alpha_buf,
                    d_beta_buf,
                    B,
                    C,
                    num_bl,
                    64,
                    logscale_flag,
                    beta_flag,
                ),
                programmatic_dependent_launch=True,
            )
        if need_dalpha:
            d_alpha = d_alpha_buf.view_as(alpha)
        if is_snake_beta and need_dbeta:
            d_beta = d_beta_buf.view_as(beta)

    dx = dx2d.view(B, C, L) if dx2d is not None else None
    return dx, d_alpha, d_beta


class FusedCuTileAntiAliasActivation(torch.autograd.Function):
    """Autograd Function for fused cuTile Activation1d (UpSample -> Snake/SnakeBeta -> DownSample)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        filters: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor | None,
        alpha_logscale: bool,
        is_snake_beta: bool,
        eps: float,
    ) -> torch.Tensor:
        beta_tensor = beta if is_snake_beta else alpha
        ctx.save_for_backward(x, filters, alpha, beta_tensor)
        ctx.alpha_logscale = alpha_logscale
        ctx.is_snake_beta = is_snake_beta
        ctx.eps = eps
        return _cutile_forward_impl(
            x,
            filters,
            alpha,
            beta_tensor,
            alpha_logscale=alpha_logscale,
            is_snake_beta=is_snake_beta,
            eps=eps,
        )

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, filters, alpha, beta_tensor = ctx.saved_tensors
        need_dx = ctx.needs_input_grad[0]
        need_dalpha = ctx.needs_input_grad[2]
        need_dbeta = ctx.is_snake_beta and ctx.needs_input_grad[3]

        dx, d_alpha, d_beta = _cutile_backward_impl(
            grad_output,
            x,
            filters,
            alpha,
            beta_tensor,
            alpha_logscale=ctx.alpha_logscale,
            is_snake_beta=ctx.is_snake_beta,
            eps=ctx.eps,
            need_dx=need_dx,
            need_dalpha=need_dalpha,
            need_dbeta=need_dbeta,
        )
        return dx, None, d_alpha, d_beta, None, None, None


class Activation1d(nn.Module):
    """Drop-in replacement for ``alias_free_activation.torch.Activation1d`` backed by ``cuda.tile``.

    Supports both inference and training (full autograd backward) on CUDA GPUs
    for ``Snake`` and ``SnakeBeta`` activations with ``up_ratio=2``,
    ``down_ratio=2``, ``up_kernel_size=12``, and ``down_kernel_size=12``.
    Automatically falls back to pure PyTorch otherwise.
    """

    def __init__(
        self,
        activation: nn.Module,
        up_ratio: int = 2,
        down_ratio: int = 2,
        up_kernel_size: int = 12,
        down_kernel_size: int = 12,
        fused: bool = True,
    ):
        super().__init__()
        self.up_ratio = up_ratio
        self.down_ratio = down_ratio
        self.up_kernel_size = up_kernel_size
        self.down_kernel_size = down_kernel_size
        self.act = activation
        self.upsample = UpSample1d(up_ratio, up_kernel_size)
        self.downsample = DownSample1d(down_ratio, down_kernel_size)
        self.fused = fused

        act_name = activation.__class__.__name__
        self._is_snake_beta = act_name == "SnakeBeta"
        self._eps = float(getattr(activation, "no_div_by_zero", 1e-9))
        self._config_supported = (
            up_ratio == 2
            and down_ratio == 2
            and up_kernel_size == 12
            and down_kernel_size == 12
            and act_name in ("Snake", "SnakeBeta")
            and hasattr(activation, "alpha")
            and hasattr(activation, "alpha_logscale")
            and (not self._is_snake_beta or hasattr(activation, "beta"))
        )
        # Cached 24-element contiguous FP32 [up_filter(12), down_filter(12)]
        self._filters_cache: tuple[int, int, int, int, torch.Tensor] | None = None

    def _get_filters_24(self) -> torch.Tensor:
        up_f = self.upsample.filter
        dn_f = self.downsample.lowpass.filter
        up_ptr = up_f.data_ptr()
        up_ver = up_f._version
        dn_ptr = dn_f.data_ptr()
        dn_ver = dn_f._version
        cache = self._filters_cache
        if (
            cache is not None
            and cache[0] == up_ptr
            and cache[1] == up_ver
            and cache[2] == dn_ptr
            and cache[3] == dn_ver
        ):
            return cache[4]
        f24 = torch.cat(
            (up_f.reshape(-1).float(), dn_f.reshape(-1).float()), dim=0
        ).contiguous()
        self._filters_cache = (up_ptr, up_ver, dn_ptr, dn_ver, f24)
        return f24

    def _can_use_cutile(self, x: torch.Tensor) -> bool:
        return (
            self.fused
            and HAS_CUTILE
            and self._config_supported
            and x.is_cuda
            and x.ndim == 3
            and x.numel() > 0
            and x.dtype in _SUPPORTED_DTYPES
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self._can_use_cutile(x):
            x = self.upsample(x)
            x = self.act(x)
            x = self.downsample(x)
            return x

        is_snake_beta = self._is_snake_beta
        alpha = self.act.alpha
        beta = self.act.beta if is_snake_beta else None
        alpha_logscale = bool(self.act.alpha_logscale)
        filters = self._get_filters_24()

        if not torch.is_grad_enabled() or not (
            x.requires_grad
            or alpha.requires_grad
            or (is_snake_beta and beta.requires_grad)
        ):
            return _cutile_forward_impl(
                x,
                filters,
                alpha,
                beta if is_snake_beta else alpha,
                alpha_logscale=alpha_logscale,
                is_snake_beta=is_snake_beta,
                eps=self._eps,
            )

        return FusedCuTileAntiAliasActivation.apply(
            x,
            filters,
            alpha,
            beta,
            alpha_logscale,
            is_snake_beta,
            self._eps,
        )
