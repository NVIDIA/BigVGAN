# Copyright (c) 2024 NVIDIA CORPORATION.
#   Licensed under the MIT license.

"""Unit tests for the optional cuda.tile Activation1d backend (forward & backward)."""

import os
import sys
import unittest
from unittest import mock

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

import torch
import torch.nn as nn

from activations import Snake, SnakeBeta
from alias_free_activation.cutile import HAS_CUTILE
from alias_free_activation.cutile import activation1d as cutile_mod
from alias_free_activation.cutile.activation1d import Activation1d as CuTileActivation1d
from alias_free_activation.torch.act import Activation1d as TorchActivation1d


def _build_pair(act_cls, channels: int, alpha_logscale: bool, device: str, dtype=torch.float32):
    torch.manual_seed(42)
    ref_act = act_cls(channels, alpha_logscale=alpha_logscale)
    ct_act = act_cls(channels, alpha_logscale=alpha_logscale)
    with torch.no_grad():
        if alpha_logscale:
            ref_act.alpha.uniform_(-1.0, 1.0)
            if hasattr(ref_act, "beta"):
                ref_act.beta.uniform_(-1.0, 1.0)
        else:
            ref_act.alpha.uniform_(0.3, 2.5)
            if hasattr(ref_act, "beta"):
                ref_act.beta.uniform_(0.3, 2.5)
        ct_act.load_state_dict(ref_act.state_dict())

    ref_mod = TorchActivation1d(ref_act).to(device=device, dtype=dtype)
    ct_mod = CuTileActivation1d(ct_act, fused=True).to(device=device, dtype=dtype)
    return ref_mod, ct_mod


class TestCuTileActivation1dFallback(unittest.TestCase):
    """Fallback tests that run on both CPU-only and CUDA machines."""

    def test_cpu_fallback(self):
        ref_mod, ct_mod = _build_pair(SnakeBeta, 16, True, device="cpu")
        x = torch.randn(2, 16, 128, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_(True)
        y_ref = ref_mod(x_ref)
        y_ct = ct_mod(x)
        self.assertTrue(torch.allclose(y_ct, y_ref, atol=1e-6, rtol=1e-6))
        dy = torch.randn_like(y_ref)
        y_ref.backward(dy)
        y_ct.backward(dy)
        self.assertTrue(torch.allclose(x.grad, x_ref.grad, atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.allclose(ct_mod.act.alpha.grad, ref_mod.act.alpha.grad, atol=1e-6))
        self.assertTrue(torch.allclose(ct_mod.act.beta.grad, ref_mod.act.beta.grad, atol=1e-6))

    def test_non_default_hyperparams_fallback(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        act_ref = SnakeBeta(8, alpha_logscale=True)
        act_ct = SnakeBeta(8, alpha_logscale=True)
        act_ct.load_state_dict(act_ref.state_dict())
        ref_mod = TorchActivation1d(
            act_ref, up_ratio=4, down_ratio=2, up_kernel_size=24, down_kernel_size=12
        ).to(device)
        ct_mod = CuTileActivation1d(
            act_ct, up_ratio=4, down_ratio=2, up_kernel_size=24, down_kernel_size=12
        ).to(device)
        x = torch.randn(2, 8, 64, device=device)
        self.assertFalse(ct_mod._can_use_cutile(x))
        self.assertTrue(torch.allclose(ct_mod(x), ref_mod(x), atol=1e-6))

    def test_unsupported_activation_fallback(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        ref_mod = TorchActivation1d(nn.SiLU()).to(device)
        ct_mod = CuTileActivation1d(nn.SiLU()).to(device)
        x = torch.randn(2, 8, 64, device=device)
        self.assertFalse(ct_mod._can_use_cutile(x))
        self.assertTrue(torch.allclose(ct_mod(x), ref_mod(x), atol=1e-6))

    def test_fused_false_fallback(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        ref_mod, ct_mod = _build_pair(Snake, 8, False, device=device)
        ct_mod.fused = False
        x = torch.randn(2, 8, 64, device=device)
        self.assertFalse(ct_mod._can_use_cutile(x))
        self.assertTrue(torch.allclose(ct_mod(x), ref_mod(x), atol=1e-6))

    def test_missing_cutile_fallback(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        ref_mod, ct_mod = _build_pair(SnakeBeta, 8, True, device=device)
        x = torch.randn(2, 8, 64, device=device)
        with mock.patch.object(cutile_mod, "HAS_CUTILE", False):
            self.assertFalse(ct_mod._can_use_cutile(x))
            self.assertTrue(torch.allclose(ct_mod(x), ref_mod(x), atol=1e-6))


@unittest.skipUnless(
    torch.cuda.is_available() and HAS_CUTILE,
    "Requires CUDA GPU and cuda.tile installed",
)
class TestCuTileActivation1dCUDA(unittest.TestCase):
    """Forward and autograd backward parity tests on CUDA with cuda.tile."""

    SHAPES = [
        (1, 8, 1),
        (1, 16, 7),
        (1, 256, 512),
        (2, 128, 333),
        (1, 512, 256),
        (4, 64, 1000),
        (1, 32, 3000),
        (1, 32, 16384),
        (1, 256, 65536),
    ]

    def _check_fwd_bwd(self, shape, act_cls, alpha_logscale: bool):
        B, C, L = shape
        ref_mod, ct_mod = _build_pair(act_cls, C, alpha_logscale, device="cuda")

        torch.manual_seed(123 + L)
        x_base = torch.randn(B, C, L, device="cuda", dtype=torch.float32)
        dy = torch.randn(B, C, L, device="cuda", dtype=torch.float32)

        x_ref = x_base.clone().requires_grad_(True)
        x_ct = x_base.clone().requires_grad_(True)

        self.assertTrue(ct_mod._can_use_cutile(x_ct))

        y_ref = ref_mod(x_ref)
        y_ct = ct_mod(x_ct)

        fwd_diff = (y_ct - y_ref).abs()
        max_fwd = fwd_diff.max().item()
        edge_w = min(8, L)
        max_edge_fwd = max(
            fwd_diff[:, :, :edge_w].max().item(),
            fwd_diff[:, :, -edge_w:].max().item(),
        )
        self.assertLess(
            max_fwd,
            2e-5,
            f"Forward mismatch for {shape} {act_cls.__name__} logscale={alpha_logscale}: max={max_fwd}",
        )
        self.assertLess(
            max_edge_fwd,
            2e-5,
            f"Boundary forward mismatch for {shape} {act_cls.__name__}: max_edge={max_edge_fwd}",
        )

        y_ref.backward(dy)
        y_ct.backward(dy)

        dx_diff = (x_ct.grad - x_ref.grad).abs()
        max_dx = dx_diff.max().item()
        max_edge_dx = max(
            dx_diff[:, :, :edge_w].max().item(),
            dx_diff[:, :, -edge_w:].max().item(),
        )
        self.assertLess(
            max_dx,
            5e-5,
            f"d_x mismatch for {shape} {act_cls.__name__} logscale={alpha_logscale}: max={max_dx}",
        )
        self.assertLess(
            max_edge_dx,
            5e-5,
            f"Boundary d_x mismatch for {shape} {act_cls.__name__}: max_edge={max_edge_dx}",
        )

        # Parameter gradients scale with B * L; check relative + absolute tolerance
        da_ref = ref_mod.act.alpha.grad
        da_ct = ct_mod.act.alpha.grad
        self.assertTrue(
            torch.allclose(da_ct, da_ref, rtol=1e-4, atol=1e-4),
            f"d_alpha mismatch for {shape} {act_cls.__name__} logscale={alpha_logscale}: "
            f"max_abs={(da_ct - da_ref).abs().max().item():.3e}, "
            f"max_rel={((da_ct - da_ref).abs() / (da_ref.abs() + 1e-6)).max().item():.3e}",
        )

        if act_cls is SnakeBeta:
            db_ref = ref_mod.act.beta.grad
            db_ct = ct_mod.act.beta.grad
            self.assertTrue(
                torch.allclose(db_ct, db_ref, rtol=1e-4, atol=1e-4),
                f"d_beta mismatch for {shape} {act_cls.__name__} logscale={alpha_logscale}: "
                f"max_abs={(db_ct - db_ref).abs().max().item():.3e}, "
                f"max_rel={((db_ct - db_ref).abs() / (db_ref.abs() + 1e-6)).max().item():.3e}",
            )

    def test_snake_logscale_true_all_shapes(self):
        for shape in self.SHAPES:
            with self.subTest(shape=shape):
                self._check_fwd_bwd(shape, Snake, alpha_logscale=True)

    def test_snake_logscale_false_all_shapes(self):
        for shape in self.SHAPES:
            with self.subTest(shape=shape):
                self._check_fwd_bwd(shape, Snake, alpha_logscale=False)

    def test_snakebeta_logscale_true_all_shapes(self):
        for shape in self.SHAPES:
            with self.subTest(shape=shape):
                self._check_fwd_bwd(shape, SnakeBeta, alpha_logscale=True)

    def test_snakebeta_logscale_false_all_shapes(self):
        for shape in self.SHAPES:
            with self.subTest(shape=shape):
                self._check_fwd_bwd(shape, SnakeBeta, alpha_logscale=False)

    def test_tile_boundary_edge_lengths(self):
        """Verify exact parity when L-1 sits at or right past a tile boundary (e.g. 257, 513, 514)."""
        for shape in [(1, 16, 2), (1, 16, 257), (1, 16, 513), (2, 16, 514)]:
            with self.subTest(shape=shape):
                self._check_fwd_bwd(shape, SnakeBeta, alpha_logscale=True)

    def test_non_contiguous_inputs(self):
        ref_mod, ct_mod = _build_pair(SnakeBeta, 64, True, device="cuda")
        # Create non-contiguous (B, C, L) via transpose of (B, L, C)
        raw = torch.randn(2, 333, 64, device="cuda", dtype=torch.float32)
        x_nc = raw.transpose(1, 2)
        self.assertFalse(x_nc.is_contiguous())
        x_ref = x_nc.detach().clone().requires_grad_(True)
        x_ct = x_nc.detach().requires_grad_(True)

        y_ref = ref_mod(x_ref)
        y_ct = ct_mod(x_ct)
        self.assertLess((y_ct - y_ref).abs().max().item(), 2e-5)

        dy_nc = torch.randn(2, 333, 64, device="cuda").transpose(1, 2)
        self.assertFalse(dy_nc.is_contiguous())
        y_ref.backward(dy_nc)
        y_ct.backward(dy_nc)
        self.assertLess((x_ct.grad - x_ref.grad).abs().max().item(), 5e-5)
        self.assertTrue(torch.allclose(ct_mod.act.alpha.grad, ref_mod.act.alpha.grad, rtol=1e-4, atol=1e-4))
        self.assertTrue(torch.allclose(ct_mod.act.beta.grad, ref_mod.act.beta.grad, rtol=1e-4, atol=1e-4))

    def test_partial_requires_grad(self):
        # Case 1: frozen alpha/beta, trainable x
        ref_mod, ct_mod = _build_pair(SnakeBeta, 32, True, device="cuda")
        for p in list(ref_mod.parameters()) + list(ct_mod.parameters()):
            p.requires_grad_(False)
        x_ref = torch.randn(2, 32, 300, device="cuda", requires_grad=True)
        x_ct = x_ref.detach().clone().requires_grad_(True)
        dy = torch.randn_like(x_ref)
        ref_mod(x_ref).backward(dy)
        ct_mod(x_ct).backward(dy)
        self.assertLess((x_ct.grad - x_ref.grad).abs().max().item(), 5e-5)
        self.assertIsNone(ct_mod.act.alpha.grad)
        self.assertIsNone(ct_mod.act.beta.grad)

        # Case 2: frozen x, trainable alpha/beta
        ref_mod, ct_mod = _build_pair(SnakeBeta, 32, True, device="cuda")
        x = torch.randn(2, 32, 300, device="cuda", requires_grad=False)
        dy = torch.randn_like(x)
        ref_mod(x).backward(dy)
        ct_mod(x).backward(dy)
        self.assertTrue(torch.allclose(ct_mod.act.alpha.grad, ref_mod.act.alpha.grad, rtol=1e-4, atol=1e-4))
        self.assertTrue(torch.allclose(ct_mod.act.beta.grad, ref_mod.act.beta.grad, rtol=1e-4, atol=1e-4))

    def test_finite_difference_gradcheck(self):
        """Central finite-difference numerical verification for x, alpha, beta."""
        for act_cls in (Snake, SnakeBeta):
            for logscale in (True, False):
                with self.subTest(act=act_cls.__name__, logscale=logscale):
                    _, ct_mod = _build_pair(act_cls, 4, logscale, device="cuda")
                    torch.manual_seed(99)
                    x = torch.randn(2, 4, 15, device="cuda", dtype=torch.float32, requires_grad=True)
                    w = torch.randn(2, 4, 15, device="cuda", dtype=torch.float32)

                    y = ct_mod(x)
                    loss = (y * w).sum()
                    loss.backward()

                    dx_analytic = x.grad.detach().clone()
                    da_analytic = ct_mod.act.alpha.grad.detach().clone()
                    db_analytic = (
                        ct_mod.act.beta.grad.detach().clone() if act_cls is SnakeBeta else None
                    )

                    eps = 1e-3
                    # Spot-check boundary & interior indices of x
                    with torch.no_grad():
                        for idx in [(0, 0, 0), (0, 1, 1), (0, 2, 7), (1, 3, 13), (1, 0, 14)]:
                            xp = x.detach().clone()
                            xm = x.detach().clone()
                            xp[idx] += eps
                            xm[idx] -= eps
                            num_g = ((ct_mod(xp) - ct_mod(xm)) * w).sum().item() / (2 * eps)
                            ana_g = dx_analytic[idx].item()
                            self.assertAlmostEqual(
                                ana_g, num_g, delta=max(2e-2, 2e-2 * abs(num_g))
                            )

                        # Check all alpha entries
                        for c in range(4):
                            orig = ct_mod.act.alpha[c].item()
                            ct_mod.act.alpha[c] = orig + eps
                            lp = (ct_mod(x.detach()) * w).sum().item()
                            ct_mod.act.alpha[c] = orig - eps
                            lm = (ct_mod(x.detach()) * w).sum().item()
                            ct_mod.act.alpha[c] = orig
                            num_g = (lp - lm) / (2 * eps)
                            ana_g = da_analytic[c].item()
                            self.assertAlmostEqual(
                                ana_g, num_g, delta=max(2e-2, 2e-2 * abs(num_g))
                            )

                        if act_cls is SnakeBeta:
                            for c in range(4):
                                orig = ct_mod.act.beta[c].item()
                                ct_mod.act.beta[c] = orig + eps
                                lp = (ct_mod(x.detach()) * w).sum().item()
                                ct_mod.act.beta[c] = orig - eps
                                lm = (ct_mod(x.detach()) * w).sum().item()
                                ct_mod.act.beta[c] = orig
                                num_g = (lp - lm) / (2 * eps)
                                ana_g = db_analytic[c].item()
                                self.assertAlmostEqual(
                                    ana_g, num_g, delta=max(2e-2, 2e-2 * abs(num_g))
                                )

    def test_fp16_bf16_support(self):
        """Compare cuTile FP16/BF16 against FP32 ground truth on the same low-precision inputs."""
        for dtype, rtol, atol in [
            (torch.float16, 5e-3, 1e-2),
            (torch.bfloat16, 2e-2, 4e-2),
        ]:
            with self.subTest(dtype=dtype):
                ref_fp32, ct_mod = _build_pair(SnakeBeta, 32, True, device="cuda", dtype=torch.float32)
                ct_mod = ct_mod.to(dtype=dtype)
                # Copy quantized parameters into FP32 reference so both see identical weights
                with torch.no_grad():
                    ref_fp32.act.alpha.copy_(ct_mod.act.alpha.float())
                    ref_fp32.act.beta.copy_(ct_mod.act.beta.float())
                    ref_fp32.upsample.filter.copy_(ct_mod.upsample.filter.float())
                    ref_fp32.downsample.lowpass.filter.copy_(ct_mod.downsample.lowpass.filter.float())

                x_lp = torch.randn(2, 32, 333, device="cuda", dtype=dtype, requires_grad=True)
                x_ref = x_lp.detach().float().requires_grad_(True)
                dy_lp = torch.randn_like(x_lp)

                y_ref = ref_fp32(x_ref)
                y_ct = ct_mod(x_lp)
                self.assertEqual(y_ct.dtype, dtype)
                self.assertTrue(
                    torch.allclose(y_ct.float(), y_ref, rtol=rtol, atol=atol),
                    f"Forward {dtype} max_abs={(y_ct.float() - y_ref).abs().max().item():.4e}",
                )

                y_ref.backward(dy_lp.float())
                y_ct.backward(dy_lp)
                self.assertEqual(x_lp.grad.dtype, dtype)
                self.assertTrue(
                    torch.allclose(x_lp.grad.float(), x_ref.grad, rtol=rtol, atol=atol),
                    f"Backward {dtype} max_abs={(x_lp.grad.float() - x_ref.grad).abs().max().item():.4e}",
                )

    def test_residual_block_fwd_bwd_parity(self):
        """Multi-layer Conv1d + Activation1d residual block (AMPBlock-style) parity."""
        prev_tf32 = torch.backends.cudnn.allow_tf32
        torch.backends.cudnn.allow_tf32 = False
        try:
            torch.manual_seed(7)
            C = 64

            def make_block(act1d_cls):
                return nn.Sequential(
                    act1d_cls(SnakeBeta(C, alpha_logscale=True)),
                    nn.Conv1d(C, C, kernel_size=3, padding=1),
                    act1d_cls(SnakeBeta(C, alpha_logscale=True)),
                    nn.Conv1d(C, C, kernel_size=3, padding=1),
                )

            blk_ref = make_block(TorchActivation1d).cuda()
            blk_ct = make_block(CuTileActivation1d).cuda()
            with torch.no_grad():
                for m in blk_ref.modules():
                    if isinstance(m, SnakeBeta):
                        m.alpha.uniform_(-0.5, 0.5)
                        m.beta.uniform_(-0.5, 0.5)
            blk_ct.load_state_dict(blk_ref.state_dict())

            x_ref = torch.randn(2, C, 256, device="cuda", requires_grad=True)
            x_ct = x_ref.detach().clone().requires_grad_(True)
            y_ref = blk_ref(x_ref) + x_ref
            y_ct = blk_ct(x_ct) + x_ct
            self.assertLess((y_ct - y_ref).abs().max().item(), 5e-5)

            dy = torch.randn_like(y_ref)
            y_ref.backward(dy)
            y_ct.backward(dy)
            self.assertLess((x_ct.grad - x_ref.grad).abs().max().item(), 1e-4)
            for (n_r, p_r), (n_c, p_c) in zip(blk_ref.named_parameters(), blk_ct.named_parameters()):
                self.assertEqual(n_r, n_c)
                self.assertTrue(
                    torch.allclose(p_c.grad, p_r.grad, rtol=2e-4, atol=2e-4),
                    f"Param grad mismatch for {n_r}: max_abs={(p_c.grad - p_r.grad).abs().max().item():.3e}",
                )
        finally:
            torch.backends.cudnn.allow_tf32 = prev_tf32

    def test_bigvgan_model_integration_fwd_bwd(self):
        try:
            from bigvgan import BigVGAN
            from env import AttrDict
        except ImportError as exc:
            self.skipTest(f"Optional BigVGAN model dependency not installed: {exc}")

        h = AttrDict(
            num_mels=16,
            upsample_rates=[2, 2],
            upsample_kernel_sizes=[4, 4],
            upsample_initial_channel=32,
            resblock="1",
            resblock_kernel_sizes=[3],
            resblock_dilation_sizes=[[1, 3]],
            activation="snakebeta",
            snake_logscale=True,
        )
        torch.manual_seed(7)
        m_ref = BigVGAN(h, use_cuda_kernel=False, use_cutile_kernel=False).cuda()
        m_ct = BigVGAN(h, use_cuda_kernel=False, use_cutile_kernel=True).cuda()
        m_ct.load_state_dict(m_ref.state_dict())

        mel_ref = torch.randn(2, 16, 32, device="cuda", requires_grad=True)
        mel_ct = mel_ref.detach().clone().requires_grad_(True)
        out_ref = m_ref(mel_ref)
        out_ct = m_ct(mel_ct)
        self.assertLess((out_ct - out_ref).abs().max().item(), 1e-4)

        grad_out = torch.randn_like(out_ref)
        out_ref.backward(grad_out)
        out_ct.backward(grad_out)
        self.assertLess((mel_ct.grad - mel_ref.grad).abs().max().item(), 2e-4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
