# Copyright (c) 2024 NVIDIA CORPORATION.
#   Licensed under the MIT license.

"""Standalone benchmark for BigVGAN Activation1d (SnakeBeta, alpha_logscale=True).

Compares IEEE FP32 latency (both warm and 256 MiB L2-cache-flushed p50 in us)
and numerical accuracy across representative BigVGAN inference and training shapes,
reporting both:

  1. Module-level / autograd latency (including Python & autograd dispatch)
  2. Pure GPU kernel latency via CUDA Graph replay (zero host launch overhead)

Backends compared:
  - Forward: PyTorch Eager vs torch.compile vs Official CUDA vs cuTile Activation1d
  - Forward + Backward: PyTorch Eager vs torch.compile vs cuTile Activation1d
    (Official CUDA raises NotImplementedError on backward)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

import torch

from activations import Snake, SnakeBeta
from alias_free_activation.cutile import HAS_CUTILE
from alias_free_activation.cutile.activation1d import Activation1d as CuTileActivation1d
from alias_free_activation.torch.act import Activation1d as TorchActivation1d


DEFAULT_SHAPES = [
    (1, 512, 256),
    (1, 256, 512),
    (1, 128, 2048),
    (1, 64, 8192),
    (1, 32, 32768),
    (1, 256, 65536),
    (8, 256, 512),
]


def _load_official_cuda_fn(cuda_so_path: str | None = None):
    """Return a callable (x, mod_ref) -> y for Official CUDA Activation1d, or None."""
    if cuda_so_path:
        try:
            mod_name = os.path.splitext(os.path.basename(cuda_so_path))[0]
            spec = importlib.util.spec_from_file_location(mod_name, cuda_so_path)
            ext = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(ext)

            def _run_ext(x, ref_mod):
                alpha = ref_mod.act.alpha.data
                beta = (
                    ref_mod.act.beta.data
                    if ref_mod.act.__class__.__name__ == "SnakeBeta"
                    else alpha
                )
                if not ref_mod.act.alpha_logscale:
                    alpha = torch.log(alpha)
                    beta = torch.log(beta)
                return ext.forward(
                    x, ref_mod.upsample.filter, ref_mod.downsample.lowpass.filter, alpha, beta
                )

            return _run_ext
        except Exception as exc:
            print(f"[INFO] Could not load CUDA extension from {cuda_so_path}: {exc}")
            return None

    try:
        from alias_free_activation.cuda.activation1d import Activation1d as CudaActivation1d

        def _make_cuda(ref_mod):
            act_cls = ref_mod.act.__class__
            act = act_cls(
                ref_mod.act.in_features, alpha_logscale=ref_mod.act.alpha_logscale
            )
            act.load_state_dict(ref_mod.act.state_dict())
            m = CudaActivation1d(act, fused=True).cuda()
            return m

        return _make_cuda
    except Exception as exc:
        print(f"[INFO] Official CUDA extension unavailable ({exc}); skipping CUDA column.")
        return None


def _time_p50_us(
    fn,
    warmup: int = 20,
    iters: int = 60,
    flush_buf: torch.Tensor | None = None,
) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times_ms: list[float] = []
    for _ in range(iters):
        if flush_buf is not None:
            flush_buf.zero_()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(start.elapsed_time(end))

    times_ms.sort()
    return times_ms[len(times_ms) // 2] * 1000.0


def _time_graph_p50_us(
    fn,
    warmup: int = 10,
    iters: int = 60,
    flush_buf: torch.Tensor | None = None,
) -> float:
    """Measure pure GPU kernel latency by capturing ``fn`` into a CUDA Graph."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=s):
        fn()
    torch.cuda.synchronize()

    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()

    times_ms: list[float] = []
    for _ in range(iters):
        if flush_buf is not None:
            flush_buf.zero_()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(start.elapsed_time(end))

    times_ms.sort()
    return times_ms[len(times_ms) // 2] * 1000.0


def _make_ref_and_cutile(act_name: str, channels: int, logscale: bool):
    act_cls = SnakeBeta if act_name == "snakebeta" else Snake
    torch.manual_seed(0)
    a_ref = act_cls(channels, alpha_logscale=logscale)
    a_ct = act_cls(channels, alpha_logscale=logscale)
    with torch.no_grad():
        if logscale:
            a_ref.alpha.uniform_(-1.0, 1.0)
            if hasattr(a_ref, "beta"):
                a_ref.beta.uniform_(-1.0, 1.0)
        else:
            a_ref.alpha.uniform_(0.5, 2.0)
            if hasattr(a_ref, "beta"):
                a_ref.beta.uniform_(0.5, 2.0)
        a_ct.load_state_dict(a_ref.state_dict())

    ref_mod = TorchActivation1d(a_ref).cuda()
    ct_mod = CuTileActivation1d(a_ct, fused=True).cuda()
    return ref_mod, ct_mod


def _bench_shape(
    shape: tuple[int, int, int],
    act_name: str,
    logscale: bool,
    cuda_helper,
    cuda_so_mode: bool,
    flush_buf: torch.Tensor,
    warmup: int,
    iters_warm: int,
    iters_flushed: int,
) -> dict:
    B, C, L = shape
    ref_mod, ct_mod = _make_ref_and_cutile(act_name, C, logscale)
    comp_mod = torch.compile(ref_mod)

    torch.manual_seed(123 + L)
    x_inf = torch.randn(B, C, L, device="cuda", dtype=torch.float32)

    # --- Forward (Inference) ---
    with torch.no_grad():
        y_ref = ref_mod(x_inf)
        y_comp = comp_mod(x_inf)
        y_ct = ct_mod(x_inf)
        err_ct = (y_ct - y_ref).abs().max().item()
        err_comp = (y_comp - y_ref).abs().max().item()

        if cuda_helper is not None:
            if cuda_so_mode:
                cuda_fn = lambda: cuda_helper(x_inf, ref_mod)
            else:
                cuda_mod = cuda_helper(ref_mod)
                cuda_fn = lambda: cuda_mod(x_inf)
            y_cuda = cuda_fn()
            err_cuda = (y_cuda - y_ref).abs().max().item()
        else:
            cuda_fn = None
            err_cuda = None

        fwd_eager_w = _time_p50_us(lambda: ref_mod(x_inf), warmup, iters_warm, None)
        fwd_eager_f = _time_p50_us(lambda: ref_mod(x_inf), warmup, iters_flushed, flush_buf)

        fwd_comp_w = _time_p50_us(lambda: comp_mod(x_inf), warmup, iters_warm, None)
        fwd_comp_f = _time_p50_us(lambda: comp_mod(x_inf), warmup, iters_flushed, flush_buf)

        if cuda_fn is not None:
            fwd_cuda_w = _time_p50_us(cuda_fn, warmup, iters_warm, None)
            fwd_cuda_f = _time_p50_us(cuda_fn, warmup, iters_flushed, flush_buf)
        else:
            fwd_cuda_w = None
            fwd_cuda_f = None

        fwd_ct_w = _time_p50_us(lambda: ct_mod(x_inf), warmup, iters_warm, None)
        fwd_ct_f = _time_p50_us(lambda: ct_mod(x_inf), warmup, iters_flushed, flush_buf)

        # Pure GPU kernel latency (CUDA Graph replay)
        fwd_g_eager_w = _time_graph_p50_us(lambda: ref_mod(x_inf), 10, iters_warm, None)
        fwd_g_eager_f = _time_graph_p50_us(lambda: ref_mod(x_inf), 10, iters_flushed, flush_buf)
        fwd_g_comp_w = _time_graph_p50_us(lambda: comp_mod(x_inf), 10, iters_warm, None)
        fwd_g_comp_f = _time_graph_p50_us(lambda: comp_mod(x_inf), 10, iters_flushed, flush_buf)
        if cuda_fn is not None:
            fwd_g_cuda_w = _time_graph_p50_us(cuda_fn, 10, iters_warm, None)
            fwd_g_cuda_f = _time_graph_p50_us(cuda_fn, 10, iters_flushed, flush_buf)
        else:
            fwd_g_cuda_w = None
            fwd_g_cuda_f = None
        fwd_g_ct_w = _time_graph_p50_us(lambda: ct_mod(x_inf), 10, iters_warm, None)
        fwd_g_ct_f = _time_graph_p50_us(lambda: ct_mod(x_inf), 10, iters_flushed, flush_buf)

    # --- Forward + Backward (Training) ---
    ref_tr, ct_tr = _make_ref_and_cutile(act_name, C, logscale)
    comp_tr = torch.compile(ref_tr)

    x_tr = torch.randn(B, C, L, device="cuda", dtype=torch.float32, requires_grad=True)
    dy = torch.randn(B, C, L, device="cuda", dtype=torch.float32)

    def _step(mod):
        x_tr.grad = None
        for p in mod.parameters():
            p.grad = None
        out = mod(x_tr)
        out.backward(dy)

    # Parity check on backward
    _step(ref_tr)
    dx_ref = x_tr.grad.detach().clone()
    da_ref = ref_tr.act.alpha.grad.detach().clone()

    _step(ct_tr)
    dx_err_ct = (x_tr.grad - dx_ref).abs().max().item()
    da_rel_ct = (
        (ct_tr.act.alpha.grad - da_ref).abs() / (da_ref.abs() + 1e-6)
    ).max().item()

    fb_eager_w = _time_p50_us(lambda: _step(ref_tr), warmup, iters_warm, None)
    fb_eager_f = _time_p50_us(lambda: _step(ref_tr), warmup, iters_flushed, flush_buf)

    fb_comp_w = _time_p50_us(lambda: _step(comp_tr), warmup, iters_warm, None)
    fb_comp_f = _time_p50_us(lambda: _step(comp_tr), warmup, iters_flushed, flush_buf)

    fb_ct_w = _time_p50_us(lambda: _step(ct_tr), warmup, iters_warm, None)
    fb_ct_f = _time_p50_us(lambda: _step(ct_tr), warmup, iters_flushed, flush_buf)

    # Pure GPU kernel latency (CUDA Graph replay)
    fb_g_eager_w = _time_graph_p50_us(lambda: _step(ref_tr), 10, iters_warm, None)
    fb_g_eager_f = _time_graph_p50_us(lambda: _step(ref_tr), 10, iters_flushed, flush_buf)
    fb_g_comp_w = _time_graph_p50_us(lambda: _step(comp_tr), 10, iters_warm, None)
    fb_g_comp_f = _time_graph_p50_us(lambda: _step(comp_tr), 10, iters_flushed, flush_buf)
    fb_g_ct_w = _time_graph_p50_us(lambda: _step(ct_tr), 10, iters_warm, None)
    fb_g_ct_f = _time_graph_p50_us(lambda: _step(ct_tr), 10, iters_flushed, flush_buf)

    return {
        "shape": list(shape),
        "fwd": {
            "eager_warm_us": fwd_eager_w,
            "eager_flushed_us": fwd_eager_f,
            "compile_warm_us": fwd_comp_w,
            "compile_flushed_us": fwd_comp_f,
            "cuda_warm_us": fwd_cuda_w,
            "cuda_flushed_us": fwd_cuda_f,
            "cutile_warm_us": fwd_ct_w,
            "cutile_flushed_us": fwd_ct_f,
            "max_err_compile": err_comp,
            "max_err_cuda": err_cuda,
            "max_err_cutile": err_ct,
        },
        "fwd_gpu": {
            "eager_warm_us": fwd_g_eager_w,
            "eager_flushed_us": fwd_g_eager_f,
            "compile_warm_us": fwd_g_comp_w,
            "compile_flushed_us": fwd_g_comp_f,
            "cuda_warm_us": fwd_g_cuda_w,
            "cuda_flushed_us": fwd_g_cuda_f,
            "cutile_warm_us": fwd_g_ct_w,
            "cutile_flushed_us": fwd_g_ct_f,
        },
        "fwd_bwd": {
            "eager_warm_us": fb_eager_w,
            "eager_flushed_us": fb_eager_f,
            "compile_warm_us": fb_comp_w,
            "compile_flushed_us": fb_comp_f,
            "cutile_warm_us": fb_ct_w,
            "cutile_flushed_us": fb_ct_f,
            "dx_max_err_cutile": dx_err_ct,
            "dalpha_max_rel_cutile": da_rel_ct,
        },
        "fwd_bwd_gpu": {
            "eager_warm_us": fb_g_eager_w,
            "eager_flushed_us": fb_g_eager_f,
            "compile_warm_us": fb_g_comp_w,
            "compile_flushed_us": fb_g_comp_f,
            "cutile_warm_us": fb_g_ct_w,
            "cutile_flushed_us": fb_g_ct_f,
        },
    }


def _fmt_opt(val: float | None, fmt: str = "{:.1f}") -> str:
    return fmt.format(val) if val is not None else "N/A"


def _print_markdown(results: list[dict], gpu_name: str, cuda_ver: str, torch_ver: str):
    print(f"\n### Environment")
    print(f"- GPU: {gpu_name}")
    print(f"- PyTorch: {torch_ver} (CUDA {cuda_ver}), IEEE FP32 (TF32 disabled)")
    print(f"- L2 cache flush: 256 MiB (`int32` zero fill before each timed iteration)\n")

    print("### Forward Pass (Inference) — Module-Level Latency in us (p50: Warm / 256 MiB Cache-Flushed)")
    print(
        "| Shape (B, C, L) | PyTorch Eager | `torch.compile` | Official CUDA | **cuTile (ours)** "
        "| Speedup vs Eager (Flushed) | Speedup vs Compile (Flushed) | Speedup vs CUDA (Flushed) "
        "| Max Err CUDA | Max Err cuTile |"
    )
    print(
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    for r in results:
        s = tuple(r["shape"])
        f = r["fwd"]
        sp_e = f["eager_flushed_us"] / f["cutile_flushed_us"]
        sp_c = f["compile_flushed_us"] / f["cutile_flushed_us"]
        sp_cu = (
            f"{f['cuda_flushed_us'] / f['cutile_flushed_us']:.2f}x"
            if f["cuda_flushed_us"] is not None
            else "N/A"
        )
        cuda_str = (
            f"{f['cuda_warm_us']:.1f} / {f['cuda_flushed_us']:.1f}"
            if f["cuda_flushed_us"] is not None
            else "N/A"
        )
        print(
            f"| `{s}` | {f['eager_warm_us']:.1f} / {f['eager_flushed_us']:.1f} "
            f"| {f['compile_warm_us']:.1f} / {f['compile_flushed_us']:.1f} "
            f"| {cuda_str} "
            f"| **{f['cutile_warm_us']:.1f} / {f['cutile_flushed_us']:.1f}** "
            f"| **{sp_e:.2f}x** | **{sp_c:.2f}x** | **{sp_cu}** "
            f"| {_fmt_opt(f['max_err_cuda'], '{:.2e}')} | {f['max_err_cutile']:.2e} |"
        )

    print(
        "\n### Forward Pass (Inference) — Pure GPU Kernel Latency via CUDA Graph Replay in us (p50: Warm / 256 MiB Cache-Flushed)"
    )
    print(
        "| Shape (B, C, L) | PyTorch Eager | `torch.compile` | Official CUDA | **cuTile (ours)** "
        "| Speedup vs Eager (Flushed) | Speedup vs Compile (Flushed) | Speedup vs CUDA (Flushed) |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        s = tuple(r["shape"])
        fg = r["fwd_gpu"]
        sp_e = fg["eager_flushed_us"] / fg["cutile_flushed_us"]
        sp_c = fg["compile_flushed_us"] / fg["cutile_flushed_us"]
        sp_cu = (
            f"{fg['cuda_flushed_us'] / fg['cutile_flushed_us']:.2f}x"
            if fg["cuda_flushed_us"] is not None
            else "N/A"
        )
        cuda_str = (
            f"{fg['cuda_warm_us']:.1f} / {fg['cuda_flushed_us']:.1f}"
            if fg["cuda_flushed_us"] is not None
            else "N/A"
        )
        print(
            f"| `{s}` | {fg['eager_warm_us']:.1f} / {fg['eager_flushed_us']:.1f} "
            f"| {fg['compile_warm_us']:.1f} / {fg['compile_flushed_us']:.1f} "
            f"| {cuda_str} "
            f"| **{fg['cutile_warm_us']:.1f} / {fg['cutile_flushed_us']:.1f}** "
            f"| **{sp_e:.2f}x** | **{sp_c:.2f}x** | **{sp_cu}** |"
        )

    print(
        "\n### Forward + Backward Pass (Training) — Module-Level Autograd Latency in us (p50: Warm / 256 MiB Cache-Flushed)"
    )
    print(
        "*(Note: Official CUDA `FusedAntiAliasActivation.backward` raises `NotImplementedError`.)*"
    )
    print(
        "| Shape (B, C, L) | PyTorch Eager | `torch.compile` | Official CUDA | **cuTile (ours)** "
        "| Speedup vs Eager (Flushed) | Speedup vs Compile (Flushed) | `d_x` Max Err | `d_alpha` Max Rel Err |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        s = tuple(r["shape"])
        b = r["fwd_bwd"]
        sp_e = b["eager_flushed_us"] / b["cutile_flushed_us"]
        sp_c = b["compile_flushed_us"] / b["cutile_flushed_us"]
        print(
            f"| `{s}` | {b['eager_warm_us']:.1f} / {b['eager_flushed_us']:.1f} "
            f"| {b['compile_warm_us']:.1f} / {b['compile_flushed_us']:.1f} "
            f"| NotImplemented "
            f"| **{b['cutile_warm_us']:.1f} / {b['cutile_flushed_us']:.1f}** "
            f"| **{sp_e:.2f}x** | **{sp_c:.2f}x** "
            f"| {b['dx_max_err_cutile']:.2e} | {b['dalpha_max_rel_cutile']:.2e} |"
        )

    print(
        "\n### Forward + Backward Pass (Training) — Pure GPU Kernel Latency via CUDA Graph Replay in us (p50: Warm / 256 MiB Cache-Flushed)"
    )
    print(
        "| Shape (B, C, L) | PyTorch Eager | `torch.compile` | Official CUDA | **cuTile (ours)** "
        "| Speedup vs Eager (Flushed) | Speedup vs Compile (Flushed) |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    for r in results:
        s = tuple(r["shape"])
        bg = r["fwd_bwd_gpu"]
        sp_e = bg["eager_flushed_us"] / bg["cutile_flushed_us"]
        sp_c = bg["compile_flushed_us"] / bg["cutile_flushed_us"]
        print(
            f"| `{s}` | {bg['eager_warm_us']:.1f} / {bg['eager_flushed_us']:.1f} "
            f"| {bg['compile_warm_us']:.1f} / {bg['compile_flushed_us']:.1f} "
            f"| NotImplemented "
            f"| **{bg['cutile_warm_us']:.1f} / {bg['cutile_flushed_us']:.1f}** "
            f"| **{sp_e:.2f}x** | **{sp_c:.2f}x** |"
        )


def main():
    parser = argparse.ArgumentParser(description="Benchmark BigVGAN Activation1d backends.")
    parser.add_argument(
        "--activation",
        choices=["snakebeta", "snake"],
        default="snakebeta",
        help="Activation type (default: snakebeta).",
    )
    parser.add_argument(
        "--no-logscale",
        action="store_true",
        help="Use linear-scale alpha/beta instead of logscale.",
    )
    parser.add_argument(
        "--warmup", type=int, default=20, help="Warmup iterations per benchmark."
    )
    parser.add_argument(
        "--iters-warm", type=int, default=80, help="Timed warm iterations."
    )
    parser.add_argument(
        "--iters-flushed", type=int, default=40, help="Timed 256 MiB cache-flushed iterations."
    )
    parser.add_argument(
        "--cuda-so",
        type=str,
        default=None,
        help="Optional path to prebuilt anti_alias_activation_cuda .so.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path to save raw benchmark JSON.",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to run this benchmark.")
    if not HAS_CUTILE:
        raise RuntimeError("cuda.tile is required to benchmark the cuTile backend.")

    # Enforce strict IEEE FP32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    cuda_helper = _load_official_cuda_fn(args.cuda_so)
    flush_buf = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device="cuda")  # 256 MiB

    results = []
    for shape in DEFAULT_SHAPES:
        torch._dynamo.reset()
        print(f"Benchmarking shape {shape}...", flush=True)
        res = _bench_shape(
            shape=shape,
            act_name=args.activation,
            logscale=not args.no_logscale,
            cuda_helper=cuda_helper,
            cuda_so_mode=args.cuda_so is not None,
            flush_buf=flush_buf,
            warmup=args.warmup,
            iters_warm=args.iters_warm,
            iters_flushed=args.iters_flushed,
        )
        results.append(res)

    gpu_name = torch.cuda.get_device_name(0)
    _print_markdown(results, gpu_name, torch.version.cuda, torch.__version__)

    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "gpu": gpu_name,
                    "cuda": torch.version.cuda,
                    "torch": torch.__version__,
                    "activation": args.activation,
                    "alpha_logscale": not args.no_logscale,
                    "results": results,
                },
                f,
                indent=2,
            )


if __name__ == "__main__":
    main()
