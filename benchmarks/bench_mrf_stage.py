# Copyright (c) 2024 NVIDIA CORPORATION.
#   Licensed under the MIT license.

"""Comprehensive benchmark for BigVGAN 3-branch AMPBlock1 MRF stages.

Compares strict IEEE FP32 latency (both Warm and 256 MiB L2-Flushed p50 in us)
and numerical parity across representative BigVGAN v2 stages, reporting both:

  1. Module-level / autograd latency (including Python & autograd dispatch)
  2. Pure GPU kernel latency via CUDA Graph replay (zero host launch overhead)

Regimes & Backends compared:
  - Forward-Only (Inference): PyTorch Eager vs torch.compile(inductor) vs
    Official CUDA (use_cuda_kernel=True) vs PR 2 (use_cutile_kernel=True) vs
    PR 3 (use_cutile_mrf=True)
  - Full Training (Fwd + Full Bwd: d_x + all 18 d_W/d_b + d_alpha/d_beta):
    PyTorch Eager vs torch.compile(inductor) vs PR 2 vs PR 3
  - Frozen-Weight VJP (Fwd + Bwd: d_x + d_alpha + d_beta):
    PyTorch Eager vs torch.compile(inductor) vs PR 2 vs PR 3
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import types

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

try:
    import meldataset  # noqa: F401
except ImportError:
    sys.modules["meldataset"] = types.SimpleNamespace(MAX_WAV_VALUE=32768.0)

import torch
import torch.nn as nn

from env import AttrDict
from bigvgan import AMPBlock1
from alias_free_activation.cutile import HAS_CUTILE, FusedMRFStage


DEFAULT_STAGES = [
    ((1, 512, 256), (3, 7, 11)),
    ((1, 256, 512), (3, 5, 7)),
    ((1, 256, 512), (3, 7, 11)),
    ((1, 128, 2048), (3, 7, 11)),
    ((1, 64, 4096), (3, 7, 11)),
]


class _MRFStageModule(nn.Module):
    """Thin 3-branch AMPBlock1 MRF stage wrapper matching BigVGAN.forward()."""

    def __init__(self, blocks: nn.ModuleList):
        super().__init__()
        self.blocks = blocks

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xs = self.blocks[0](x)
        xs = xs + self.blocks[1](x)
        xs = xs + self.blocks[2](x)
        return xs / 3.0


def _setup_official_cuda(cuda_ext_path: str | None) -> bool:
    """Optionally bind a pre-compiled anti_alias_activation_cuda .so or JIT-load via PR 1."""
    if cuda_ext_path:
        try:
            mod_name = os.path.splitext(os.path.basename(cuda_ext_path))[0]
            spec = importlib.util.spec_from_file_location(mod_name, cuda_ext_path)
            ext = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(ext)
            import alias_free_activation.cuda.load as cuda_load

            cuda_load.load = lambda: ext
            from alias_free_activation.cuda import activation1d as cuda_act1d

            cuda_act1d.anti_alias_activation_cuda = ext
            return True
        except Exception as exc:
            print(f"[INFO] Could not load prebuilt CUDA extension {cuda_ext_path}: {exc}")
            return False

    try:
        from alias_free_activation.cuda.activation1d import Activation1d as _  # noqa: F401

        return True
    except Exception as exc:
        print(f"[INFO] Official CUDA extension unavailable ({exc}); skipping CUDA column.")
        return False


def _make_stage(
    channels: int,
    ks: tuple[int, int, int],
    *,
    use_cuda_kernel: bool = False,
    use_cutile_kernel: bool = False,
    activation: str = "snakebeta",
    alpha_logscale: bool = True,
    remove_wn: bool = True,
    ref_state: dict | None = None,
) -> _MRFStageModule:
    h = AttrDict(
        use_cuda_kernel=use_cuda_kernel,
        use_cutile_kernel=use_cutile_kernel,
        snake_logscale=alpha_logscale,
    )
    blks = nn.ModuleList(
        [AMPBlock1(h, channels, k, (1, 3, 5), activation=activation).cuda() for k in ks]
    )
    if ref_state is not None:
        blks.load_state_dict(ref_state)
    else:
        with torch.no_grad():
            for blk in blks:
                for am in blk.activations:
                    am.act.alpha.uniform_(-0.5, 0.5)
                    if hasattr(am.act, "beta"):
                        am.act.beta.uniform_(-0.5, 0.5)
    if remove_wn:
        for blk in blks:
            blk.remove_weight_norm()
    return _MRFStageModule(blks).cuda()


def _time_p50_us(
    fn,
    warmup: int = 12,
    iters: int = 40,
    flush_buf: torch.Tensor | None = None,
) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times_ms: list[float] = []
    for _ in range(iters):
        if flush_buf is not None:
            flush_buf.zero_()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times_ms.append(s.elapsed_time(e))

    times_ms.sort()
    return times_ms[len(times_ms) // 2] * 1000.0


def _time_graph_p50_us(
    fn,
    warmup: int = 8,
    iters: int = 40,
    flush_buf: torch.Tensor | None = None,
) -> float | None:
    try:
        if hasattr(torch.autograd.graph, "set_override_stale_capture_stream"):
            torch.autograd.graph.set_override_stale_capture_stream(True)
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(warmup):
                fn()
        torch.cuda.current_stream().wait_stream(st)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=st):
            fn()
        torch.cuda.synchronize()

        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize()

        times_ms: list[float] = []
        for _ in range(iters):
            if flush_buf is not None:
                flush_buf.zero_()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            graph.replay()
            e.record()
            torch.cuda.synchronize()
            times_ms.append(s.elapsed_time(e))

        times_ms.sort()
        return times_ms[len(times_ms) // 2] * 1000.0
    except Exception as exc:
        print(f"  [WARN] CUDA Graph capture skipped: {exc}")
        return None


def _measure_both(fn, flush_buf: torch.Tensor, warmup: int, iters: int) -> dict[str, float | None]:
    return {
        "mod_warm_us": _time_p50_us(fn, warmup=warmup, iters=iters, flush_buf=None),
        "mod_flush_us": _time_p50_us(fn, warmup=3, iters=iters, flush_buf=flush_buf),
        "grp_warm_us": _time_graph_p50_us(fn, warmup=max(4, warmup // 2), iters=iters, flush_buf=None),
        "grp_flush_us": _time_graph_p50_us(fn, warmup=4, iters=iters, flush_buf=flush_buf),
    }


def _zero_grads(mod: nn.Module, x: torch.Tensor) -> None:
    x.grad = None
    for p in mod.parameters():
        p.grad = None


def _freeze_convs(mod: _MRFStageModule) -> None:
    for blk in mod.blocks:
        for conv in list(blk.convs1) + list(blk.convs2):
            for p in conv.parameters():
                p.requires_grad_(False)


def _bench_one_stage(
    shape: tuple[int, int, int],
    ks: tuple[int, int, int],
    *,
    has_official_cuda: bool,
    flush_buf: torch.Tensor,
    warmup: int,
    iters: int,
    remove_wn: bool,
    skip_compile: bool,
) -> dict:
    B, C, L = shape
    torch.manual_seed(42)

    # Create reference weights before remove_weight_norm so all backends share identical params
    h_ref = AttrDict(use_cuda_kernel=False, use_cutile_kernel=False, snake_logscale=True)
    tmp_blks = nn.ModuleList(
        [AMPBlock1(h_ref, C, k, (1, 3, 5), activation="snakebeta").cuda() for k in ks]
    )
    with torch.no_grad():
        for blk in tmp_blks:
            for am in blk.activations:
                am.act.alpha.uniform_(-0.5, 0.5)
                am.act.beta.uniform_(-0.5, 0.5)
    ref_state = {k: v.detach().clone() for k, v in tmp_blks.state_dict().items()}
    del tmp_blks

    mod_eager = _make_stage(C, ks, remove_wn=remove_wn, ref_state=ref_state)
    mod_pr2 = _make_stage(C, ks, use_cutile_kernel=True, remove_wn=remove_wn, ref_state=ref_state)
    mod_pr3_blks = _make_stage(C, ks, remove_wn=remove_wn, ref_state=ref_state)
    stage_pr3 = FusedMRFStage(mod_pr3_blks.blocks)
    mod_cuda = (
        _make_stage(C, ks, use_cuda_kernel=True, remove_wn=remove_wn, ref_state=ref_state)
        if has_official_cuda
        else None
    )

    x = torch.randn(B, C, L, device="cuda", dtype=torch.float32)
    dy = torch.randn(B, C, L, device="cuda", dtype=torch.float32)

    # Parity check (PR 3 vs Eager strict FP32)
    x_e = x.detach().clone().requires_grad_(True)
    x_p = x.detach().clone().requires_grad_(True)
    y_e = mod_eager(x_e)
    y_p = stage_pr3(x_p)
    fwd_err = (y_p - y_e).abs().max().item()
    y_e.backward(dy)
    y_p.backward(dy)
    dx_err = (x_p.grad - x_e.grad).abs().max().item()
    dw_err = max(
        (p2.grad - p1.grad).abs().max().item()
        for (n1, p1), (_, p2) in zip(mod_eager.named_parameters(), mod_pr3_blks.named_parameters())
        if "weight" in n1
    )
    dact_err = max(
        (p2.grad - p1.grad).abs().max().item()
        for (n1, p1), (_, p2) in zip(mod_eager.named_parameters(), mod_pr3_blks.named_parameters())
        if "alpha" in n1 or "beta" in n1
    )
    _zero_grads(mod_eager, x_e)
    _zero_grads(mod_pr3_blks, x_p)

    res: dict = {
        "shape": list(shape),
        "ks": list(ks),
        "parity": {
            "fwd_max_abs": fwd_err,
            "dx_max_abs": dx_err,
            "dw_max_abs": dw_err,
            "dact_max_abs": dact_err,
        },
        "infer": {},
        "train": {},
        "vjp": {},
    }

    # --- 1. Forward-Only (Inference) ---
    with torch.no_grad():
        res["infer"]["eager"] = _measure_both(lambda: mod_eager(x), flush_buf, warmup, iters)
        if not skip_compile:
            torch._dynamo.reset()
            mod_comp_inf = torch.compile(
                _make_stage(C, ks, remove_wn=remove_wn, ref_state=ref_state), mode="default"
            )
            res["infer"]["compile"] = _measure_both(
                lambda: mod_comp_inf(x), flush_buf, warmup, iters
            )
            del mod_comp_inf
        if mod_cuda is not None:
            res["infer"]["cuda"] = _measure_both(lambda: mod_cuda(x), flush_buf, warmup, iters)
        res["infer"]["pr2"] = _measure_both(lambda: mod_pr2(x), flush_buf, warmup, iters)
        res["infer"]["pr3"] = _measure_both(lambda: stage_pr3(x), flush_buf, warmup, iters)

    # --- 2. Full Training (Fwd + Full Bwd) ---
    def _run_bwd(fn, mod, x_in):
        _zero_grads(mod, x_in)
        y = fn(x_in)
        y.backward(dy)

    x_tr = x.detach().clone().requires_grad_(True)
    res["train"]["eager"] = _measure_both(
        lambda: _run_bwd(mod_eager, mod_eager, x_tr), flush_buf, warmup, iters
    )
    if not skip_compile:
        torch._dynamo.reset()
        mod_comp_tr_raw = _make_stage(C, ks, remove_wn=remove_wn, ref_state=ref_state)
        mod_comp_tr = torch.compile(mod_comp_tr_raw, mode="default")
        res["train"]["compile"] = _measure_both(
            lambda: _run_bwd(mod_comp_tr, mod_comp_tr_raw, x_tr), flush_buf, warmup, iters
        )
        del mod_comp_tr, mod_comp_tr_raw
    res["train"]["pr2"] = _measure_both(
        lambda: _run_bwd(mod_pr2, mod_pr2, x_tr), flush_buf, warmup, iters
    )
    res["train"]["pr3"] = _measure_both(
        lambda: _run_bwd(stage_pr3, mod_pr3_blks, x_tr), flush_buf, warmup, iters
    )

    # --- 3. Frozen-Weight VJP (d_x + d_alpha + d_beta) ---
    _freeze_convs(mod_eager)
    _freeze_convs(mod_pr2)
    _freeze_convs(mod_pr3_blks)
    res["vjp"]["eager"] = _measure_both(
        lambda: _run_bwd(mod_eager, mod_eager, x_tr), flush_buf, warmup, iters
    )
    if not skip_compile:
        torch._dynamo.reset()
        mod_comp_vjp_raw = _make_stage(C, ks, remove_wn=remove_wn, ref_state=ref_state)
        _freeze_convs(mod_comp_vjp_raw)
        mod_comp_vjp = torch.compile(mod_comp_vjp_raw, mode="default")
        res["vjp"]["compile"] = _measure_both(
            lambda: _run_bwd(mod_comp_vjp, mod_comp_vjp_raw, x_tr), flush_buf, warmup, iters
        )
        del mod_comp_vjp, mod_comp_vjp_raw
    res["vjp"]["pr2"] = _measure_both(
        lambda: _run_bwd(mod_pr2, mod_pr2, x_tr), flush_buf, warmup, iters
    )
    res["vjp"]["pr3"] = _measure_both(
        lambda: _run_bwd(stage_pr3, mod_pr3_blks, x_tr), flush_buf, warmup, iters
    )

    return res


def _fmt(v: float | None) -> str:
    return f"{v:7.1f}" if v is not None else "    N/A"


def _fmt_sp(base: float | None, tgt: float | None) -> str:
    if base is None or tgt is None or tgt <= 0:
        return "    N/A"
    return f"{base / tgt:6.2f}x"


def _print_table(title: str, results: list[dict], regime: str, metric: str, backends: list[str]):
    print(f"\n=== {title} ({metric}, p50 us) ===")
    hdr = f"{'Stage (B,C,L) k':<24}"
    for b in backends:
        hdr += f" | {b:>7}"
    hdr += " | PR3/Eag | PR3/Cmp | PR3/PR2"
    if "cuda" in backends:
        hdr += " | PR3/CUD"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        tag = f"{tuple(r['shape'])} {tuple(r['ks'])}"
        row = f"{tag:<24}"
        vals = {b: r[regime].get(b, {}).get(metric) for b in backends}
        for b in backends:
            row += f" | {_fmt(vals[b])}"
        row += f" | {_fmt_sp(vals.get('eager'), vals.get('pr3'))}"
        row += f" | {_fmt_sp(vals.get('compile'), vals.get('pr3'))}"
        row += f" | {_fmt_sp(vals.get('pr2'), vals.get('pr3'))}"
        if "cuda" in backends:
            row += f" | {_fmt_sp(vals.get('cuda'), vals.get('pr3'))}"
        print(row)


def main():
    parser = argparse.ArgumentParser(description="Benchmark BigVGAN 3-branch AMPBlock1 MRF stages.")
    parser.add_argument("--cuda-ext", type=str, default=None, help="Path to prebuilt CUDA .so")
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--iters", type=int, default=40)
    parser.add_argument("--keep-weight-norm", action="store_true")
    parser.add_argument("--skip-compile", action="store_true")
    parser.add_argument("--json", type=str, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    if not torch.cuda.is_available() or not HAS_CUTILE:
        raise RuntimeError("This benchmark requires a CUDA GPU and cuda.tile installed.")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    has_cuda_ext = _setup_official_cuda(args.cuda_ext)
    dev_name = torch.cuda.get_device_name(0)
    print(f"Device: {dev_name} | PyTorch: {torch.__version__} | Strict IEEE FP32 (TF32=False)")
    print(f"Weight norm removed: {not args.keep_weight_norm} | Official CUDA ext: {has_cuda_ext}")

    # 256 MiB L2 flush buffer
    flush_buf = torch.empty((256 * 1024 * 1024 // 4,), device="cuda", dtype=torch.float32)

    all_results = []
    for shape, ks in DEFAULT_STAGES:
        print(f"\nBenchmarking stage shape={shape} ks={ks} ...", flush=True)
        r = _bench_one_stage(
            shape,
            ks,
            has_official_cuda=has_cuda_ext,
            flush_buf=flush_buf,
            warmup=args.warmup,
            iters=args.iters,
            remove_wn=not args.keep_weight_norm,
            skip_compile=args.skip_compile,
        )
        p = r["parity"]
        print(
            f"  Parity (PR3 vs Eager FP32): fwd={p['fwd_max_abs']:.2e}, "
            f"dx={p['dx_max_abs']:.2e}, dw={p['dw_max_abs']:.2e}, dact={p['dact_max_abs']:.2e}",
            flush=True,
        )
        all_results.append(r)

    inf_backends = ["eager"] + ([] if args.skip_compile else ["compile"]) + (["cuda"] if has_cuda_ext else []) + ["pr2", "pr3"]
    bwd_backends = ["eager"] + ([] if args.skip_compile else ["compile"]) + ["pr2", "pr3"]

    for metric, label in [
        ("mod_warm_us", "Module-Level Warm"),
        ("mod_flush_us", "Module-Level 256MiB Flushed"),
        ("grp_warm_us", "CUDA Graph Pure GPU Warm"),
        ("grp_flush_us", "CUDA Graph Pure GPU 256MiB Flushed"),
    ]:
        _print_table(f"1. Forward-Only Inference - {label}", all_results, "infer", metric, inf_backends)

    for metric, label in [
        ("mod_warm_us", "Module-Level Warm"),
        ("mod_flush_us", "Module-Level 256MiB Flushed"),
        ("grp_warm_us", "CUDA Graph Pure GPU Warm"),
        ("grp_flush_us", "CUDA Graph Pure GPU 256MiB Flushed"),
    ]:
        _print_table(f"2. Full Training (Fwd+Full Bwd) - {label}", all_results, "train", metric, bwd_backends)

    for metric, label in [
        ("mod_warm_us", "Module-Level Warm"),
        ("mod_flush_us", "Module-Level 256MiB Flushed"),
        ("grp_warm_us", "CUDA Graph Pure GPU Warm"),
        ("grp_flush_us", "CUDA Graph Pure GPU 256MiB Flushed"),
    ]:
        _print_table(f"3. Frozen-Weight VJP (dX+dAlpha+dBeta) - {label}", all_results, "vjp", metric, bwd_backends)

    if args.json:
        payload = {
            "device": dev_name,
            "torch_version": torch.__version__,
            "strict_fp32": True,
            "remove_weight_norm": not args.keep_weight_norm,
            "results": all_results,
        }
        with open(args.json, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"\nSaved JSON results to {args.json}")


if __name__ == "__main__":
    main()
