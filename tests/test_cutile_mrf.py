# Copyright (c) 2024 NVIDIA CORPORATION.
#   Licensed under the MIT license.

"""Unit tests for the optional cuda.tile macro-fused 3-branch AMPBlock1 MRF backend."""

import os
import sys
import types
import unittest
from unittest import mock

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Allow importing bigvgan.py in minimal environments without optional audio I/O deps
try:
    import meldataset  # noqa: F401
except ImportError:
    sys.modules["meldataset"] = types.SimpleNamespace(MAX_WAV_VALUE=32768.0)

import torch
import torch.nn as nn

from env import AttrDict
from bigvgan import AMPBlock1, AMPBlock2, BigVGAN
from alias_free_activation.cutile import HAS_CUTILE, FusedMRFStage, is_mrf_fusion_supported
from alias_free_activation.cutile import mrf_fused as mrf_mod


def _make_mrf_pair(
    channels: int,
    ks: tuple[int, int, int],
    activation: str = "snakebeta",
    alpha_logscale: bool = True,
    remove_wn: bool = False,
    device: str = "cuda",
    seed: int = 42,
):
    torch.manual_seed(seed)
    h = AttrDict(
        use_cuda_kernel=False,
        use_cutile_kernel=False,
        snake_logscale=alpha_logscale,
    )
    blocks_ref = nn.ModuleList(
        [AMPBlock1(h, channels, k, (1, 3, 5), activation=activation).to(device) for k in ks]
    )
    with torch.no_grad():
        for blk in blocks_ref:
            for am in blk.activations:
                if alpha_logscale:
                    am.act.alpha.uniform_(-0.5, 0.5)
                    if hasattr(am.act, "beta"):
                        am.act.beta.uniform_(-0.5, 0.5)
                else:
                    am.act.alpha.uniform_(0.5, 2.0)
                    if hasattr(am.act, "beta"):
                        am.act.beta.uniform_(0.5, 2.0)

    blocks_cut = nn.ModuleList(
        [AMPBlock1(h, channels, k, (1, 3, 5), activation=activation).to(device) for k in ks]
    )
    blocks_cut.load_state_dict(blocks_ref.state_dict())

    if remove_wn:
        for blk in blocks_ref:
            blk.remove_weight_norm()
        for blk in blocks_cut:
            blk.remove_weight_norm()

    stage = FusedMRFStage(blocks_cut)
    return blocks_ref, blocks_cut, stage


def _ref_mrf_forward(blocks: nn.ModuleList, x: torch.Tensor) -> torch.Tensor:
    xs = None
    for blk in blocks:
        out = blk(x)
        xs = out if xs is None else (xs + out)
    return xs / len(blocks)


class TestCuTileMRFFallback(unittest.TestCase):
    """Fallback and capability checks that run on both CPU and CUDA machines."""

    def test_cpu_fallback(self):
        blocks_ref, blocks_cut, stage = _make_mrf_pair(
            64, (3, 7, 11), activation="snakebeta", alpha_logscale=True, device="cpu"
        )
        x_ref = torch.randn(1, 64, 128, requires_grad=True)
        x_cut = x_ref.detach().clone().requires_grad_(True)
        y_ref = _ref_mrf_forward(blocks_ref, x_ref)
        y_cut = stage(x_cut)
        self.assertTrue(torch.allclose(y_cut, y_ref, atol=1e-6, rtol=1e-6))

        dy = torch.randn_like(y_ref)
        y_ref.backward(dy)
        y_cut.backward(dy)
        self.assertTrue(torch.allclose(x_cut.grad, x_ref.grad, atol=1e-6, rtol=1e-6))
        for p_r, p_c in zip(blocks_ref.parameters(), blocks_cut.parameters()):
            self.assertTrue(torch.allclose(p_c.grad, p_r.grad, atol=1e-6, rtol=1e-6))

    def test_unsupported_channels_c32_fallback(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        blocks_ref, blocks_cut, stage = _make_mrf_pair(
            32, (3, 7, 11), activation="snakebeta", alpha_logscale=True, device=device
        )
        self.assertFalse(is_mrf_fusion_supported(blocks_cut))
        x_ref = torch.randn(1, 32, 128, device=device, requires_grad=True)
        x_cut = x_ref.detach().clone().requires_grad_(True)
        y_ref = _ref_mrf_forward(blocks_ref, x_ref)
        y_cut = stage(x_cut)
        self.assertTrue(torch.allclose(y_cut, y_ref, atol=1e-6, rtol=1e-6))
        dy = torch.randn_like(y_ref)
        y_ref.backward(dy)
        y_cut.backward(dy)
        self.assertTrue(torch.allclose(x_cut.grad, x_ref.grad, atol=1e-6, rtol=1e-6))

    def test_unsupported_ampblock2_fallback(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        h = AttrDict(use_cuda_kernel=False, use_cutile_kernel=False, snake_logscale=True)
        blocks_ref = nn.ModuleList(
            [AMPBlock2(h, 64, k, (1, 3), activation="snakebeta").to(device) for k in (3, 7, 11)]
        )
        blocks_cut = nn.ModuleList(
            [AMPBlock2(h, 64, k, (1, 3), activation="snakebeta").to(device) for k in (3, 7, 11)]
        )
        blocks_cut.load_state_dict(blocks_ref.state_dict())
        self.assertFalse(is_mrf_fusion_supported(blocks_cut))
        stage = FusedMRFStage(blocks_cut)
        x = torch.randn(1, 64, 128, device=device)
        self.assertTrue(torch.allclose(stage(x), _ref_mrf_forward(blocks_ref, x), atol=1e-6))

    def test_missing_cutile_fallback(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        blocks_ref, blocks_cut, stage = _make_mrf_pair(
            64, (3, 5, 7), activation="snake", alpha_logscale=False, device=device
        )
        x = torch.randn(1, 64, 128, device=device)
        with mock.patch.object(mrf_mod, "HAS_CUTILE", False):
            self.assertFalse(is_mrf_fusion_supported(blocks_cut, x))
            self.assertTrue(torch.allclose(stage(x), _ref_mrf_forward(blocks_ref, x), atol=1e-6))


@unittest.skipUnless(
    torch.cuda.is_available() and HAS_CUTILE,
    "Requires CUDA GPU and cuda.tile installed",
)
class TestCuTileMRFCUDA(unittest.TestCase):
    """Forward, full training backward, VJP, and BigVGAN integration tests on CUDA."""

    def setUp(self):
        self._prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        self._prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    def tearDown(self):
        torch.backends.cuda.matmul.allow_tf32 = self._prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = self._prev_cudnn_tf32

    def _assert_fwd_bwd_parity(
        self,
        shape: tuple[int, int, int],
        ks: tuple[int, int, int],
        activation: str = "snakebeta",
        alpha_logscale: bool = True,
        remove_wn: bool = False,
        seed: int = 42,
    ):
        B, C, L = shape
        blocks_ref, blocks_cut, stage = _make_mrf_pair(
            C,
            ks,
            activation=activation,
            alpha_logscale=alpha_logscale,
            remove_wn=remove_wn,
            device="cuda",
            seed=seed,
        )
        self.assertTrue(is_mrf_fusion_supported(blocks_cut))

        torch.manual_seed(seed + 1)
        x_ref = torch.randn(B, C, L, device="cuda", dtype=torch.float32, requires_grad=True)
        x_cut = x_ref.detach().clone().requires_grad_(True)
        dy = torch.randn(B, C, L, device="cuda", dtype=torch.float32)

        y_ref = _ref_mrf_forward(blocks_ref, x_ref)
        y_cut = stage(x_cut)
        fwd_err = (y_cut - y_ref).abs().max().item()
        self.assertTrue(
            torch.allclose(y_cut, y_ref, rtol=1e-4, atol=5e-5),
            f"Forward mismatch shape={shape} ks={ks} act={activation} ls={alpha_logscale} "
            f"rm_wn={remove_wn}: max_abs={fwd_err:.3e}",
        )

        # Inference path parity
        with torch.no_grad():
            y_infer = stage(x_cut.detach())
        infer_err = (y_infer - y_ref.detach()).abs().max().item()
        self.assertTrue(
            torch.allclose(y_infer, y_ref.detach(), rtol=1e-4, atol=5e-5),
            f"Infer mismatch shape={shape} ks={ks}: max_abs={infer_err:.3e}",
        )

        # Full training backward parity
        y_ref.backward(dy)
        y_cut.backward(dy)
        dx_err = (x_cut.grad - x_ref.grad).abs().max().item()
        self.assertTrue(
            torch.allclose(x_cut.grad, x_ref.grad, rtol=2e-4, atol=1e-4),
            f"d_x mismatch shape={shape} ks={ks}: max_abs={dx_err:.3e}",
        )

        for (n_r, p_r), (n_c, p_c) in zip(
            blocks_ref.named_parameters(), blocks_cut.named_parameters()
        ):
            self.assertEqual(n_r, n_c)
            self.assertIsNotNone(p_c.grad, f"Missing grad for {n_c}")
            err = (p_c.grad - p_r.grad).abs().max().item()
            self.assertTrue(
                torch.allclose(p_c.grad, p_r.grad, rtol=5e-4, atol=1e-3),
                f"Param grad mismatch {n_r} shape={shape} ks={ks} act={activation} "
                f"ls={alpha_logscale} rm_wn={remove_wn}: max_abs={err:.3e}",
            )

    def test_shapes_and_kernel_sets(self):
        cases = [
            ((1, 256, 512), (3, 5, 7)),
            ((1, 256, 512), (3, 7, 11)),
            ((1, 512, 256), (3, 7, 11)),
            ((1, 128, 2048), (3, 7, 11)),
            ((2, 64, 1024), (3, 7, 11)),
            ((1, 128, 333), (3, 7, 11)),
        ]
        for idx, (shape, ks) in enumerate(cases):
            with self.subTest(shape=shape, ks=ks):
                self._assert_fwd_bwd_parity(
                    shape, ks, activation="snakebeta", alpha_logscale=True, seed=100 + idx
                )

    def test_activations_and_logscale_modes(self):
        for idx, (act, ls) in enumerate(
            [
                ("snake", True),
                ("snake", False),
                ("snakebeta", True),
                ("snakebeta", False),
            ]
        ):
            with self.subTest(activation=act, alpha_logscale=ls):
                self._assert_fwd_bwd_parity(
                    (1, 128, 333),
                    (3, 5, 7),
                    activation=act,
                    alpha_logscale=ls,
                    seed=200 + idx,
                )

    def test_weight_norm_active_and_removed(self):
        for remove_wn in (False, True):
            with self.subTest(remove_weight_norm=remove_wn):
                self._assert_fwd_bwd_parity(
                    (1, 256, 512),
                    (3, 7, 11),
                    activation="snakebeta",
                    alpha_logscale=True,
                    remove_wn=remove_wn,
                    seed=300 + int(remove_wn),
                )

    def test_frozen_weights_vjp_mode(self):
        for act in ("snakebeta", "snake"):
            with self.subTest(activation=act):
                blocks_ref, blocks_cut, stage = _make_mrf_pair(
                    256, (3, 7, 11), activation=act, alpha_logscale=True, remove_wn=True, seed=400
                )
                for blks in (blocks_ref, blocks_cut):
                    for blk in blks:
                        for conv in list(blk.convs1) + list(blk.convs2):
                            conv.weight.requires_grad_(False)
                            conv.bias.requires_grad_(False)

                x_ref = torch.randn(1, 256, 512, device="cuda", requires_grad=True)
                x_cut = x_ref.detach().clone().requires_grad_(True)
                dy = torch.randn_like(x_ref)

                y_ref = _ref_mrf_forward(blocks_ref, x_ref)
                y_cut = stage(x_cut)
                self.assertTrue(torch.allclose(y_cut, y_ref, rtol=1e-4, atol=5e-5))

                y_ref.backward(dy)
                y_cut.backward(dy)

                self.assertTrue(
                    torch.allclose(x_cut.grad, x_ref.grad, rtol=2e-4, atol=1e-4),
                    f"Frozen VJP d_x err={(x_cut.grad - x_ref.grad).abs().max().item():.3e}",
                )
                for (n_r, p_r), (n_c, p_c) in zip(
                    blocks_ref.named_parameters(), blocks_cut.named_parameters()
                ):
                    if "weight" in n_c or "bias" in n_c:
                        self.assertIsNone(p_c.grad, f"Expected None grad for frozen {n_c}")
                    else:
                        self.assertIsNotNone(p_c.grad, f"Missing grad for {n_c}")
                        self.assertTrue(
                            torch.allclose(p_c.grad, p_r.grad, rtol=5e-4, atol=1e-3),
                            f"Frozen VJP {n_c} err={(p_c.grad - p_r.grad).abs().max().item():.3e}",
                        )

    def test_inference_weight_cache_invalidation(self):
        blocks_ref, blocks_cut, stage = _make_mrf_pair(
            128, (3, 5, 7), activation="snakebeta", alpha_logscale=True, remove_wn=False, seed=500
        )
        x = torch.randn(1, 128, 256, device="cuda")
        with torch.no_grad():
            y1_ref = _ref_mrf_forward(blocks_ref, x)
            y1_cut = stage(x)
            self.assertTrue(torch.allclose(y1_cut, y1_ref, rtol=1e-4, atol=5e-5))

            # Mutate weight_v, bias, and alpha in-place -> cache must invalidate
            for blks in (blocks_ref, blocks_cut):
                blks[0].convs1[0].weight_v.add_(0.05)
                blks[1].convs2[1].bias.add_(0.1)
                blks[2].activations[3].act.alpha.add_(0.2)

            y2_ref = _ref_mrf_forward(blocks_ref, x)
            y2_cut = stage(x)
            self.assertFalse(torch.allclose(y2_cut, y1_cut, atol=1e-3))
            self.assertTrue(torch.allclose(y2_cut, y2_ref, rtol=1e-4, atol=5e-5))

    def test_bigvgan_end_to_end_integration_and_state_dict(self):
        # Mix supported stages (C=128, C=64) and fallback stage (C=32) in one BigVGAN model
        h = AttrDict(
            num_mels=32,
            upsample_rates=[2, 2, 2],
            upsample_kernel_sizes=[4, 4, 4],
            upsample_initial_channel=256,
            resblock="1",
            resblock_kernel_sizes=[3, 7, 11],
            resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5], [1, 3, 5]],
            activation="snakebeta",
            snake_logscale=True,
        )
        torch.manual_seed(600)
        m_ref = BigVGAN(h, use_cuda_kernel=False, use_cutile_kernel=False, use_cutile_mrf=False).cuda()
        m_mrf = BigVGAN(h, use_cuda_kernel=False, use_cutile_kernel=False, use_cutile_mrf=True).cuda()

        # Verify identical state_dict keys and load cleanly
        self.assertEqual(list(m_ref.state_dict().keys()), list(m_mrf.state_dict().keys()))
        m_mrf.load_state_dict(m_ref.state_dict())

        # Stage 0 (C=128) & Stage 1 (C=64) use cuTile MRF; Stage 2 (C=32) auto-falls back
        self.assertTrue(m_mrf._mrf_stages[0]._static_supported)
        self.assertTrue(m_mrf._mrf_stages[1]._static_supported)
        self.assertFalse(m_mrf._mrf_stages[2]._static_supported)

        # Training fwd + bwd parity
        mel_ref = torch.randn(1, 32, 64, device="cuda", requires_grad=True)
        mel_mrf = mel_ref.detach().clone().requires_grad_(True)
        out_ref = m_ref(mel_ref)
        out_mrf = m_mrf(mel_mrf)
        self.assertTrue(
            torch.allclose(out_mrf, out_ref, rtol=2e-4, atol=1e-4),
            f"BigVGAN fwd err={(out_mrf - out_ref).abs().max().item():.3e}",
        )

        dy = torch.randn_like(out_ref)
        out_ref.backward(dy)
        out_mrf.backward(dy)
        self.assertTrue(
            torch.allclose(mel_mrf.grad, mel_ref.grad, rtol=5e-4, atol=5e-4),
            f"BigVGAN mel grad err={(mel_mrf.grad - mel_ref.grad).abs().max().item():.3e}",
        )

        # Inference parity after remove_weight_norm()
        m_ref.eval()
        m_mrf.eval()
        m_ref.remove_weight_norm()
        m_mrf.remove_weight_norm()
        with torch.no_grad():
            mel_eval = torch.randn(1, 32, 64, device="cuda")
            y_ref = m_ref(mel_eval)
            y_mrf = m_mrf(mel_eval)
            self.assertTrue(
                torch.allclose(y_mrf, y_ref, rtol=2e-4, atol=1e-4),
                f"BigVGAN eval+rm_wn err={(y_mrf - y_ref).abs().max().item():.3e}",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
