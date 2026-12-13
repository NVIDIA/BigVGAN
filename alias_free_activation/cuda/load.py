# Copyright (c) 2024 NVIDIA CORPORATION.
#   Licensed under the MIT license.

import os
import pathlib
import subprocess

import torch
from torch.utils import cpp_extension


def _format_gencode_flags(capabilities):
    """Build deterministic nvcc -gencode flags from sorted (major, minor) tuples."""
    caps = sorted(set(capabilities))
    flags = []
    for maj, min_ in caps:
        arch = f"{maj}{min_}"
        flags.extend(["-gencode", f"arch=compute_{arch},code=sm_{arch}"])
    if caps:
        max_maj, max_min = caps[-1]
        max_arch = f"{max_maj}{max_min}"
        flags.extend(["-gencode", f"arch=compute_{max_arch},code=compute_{max_arch}"])
    return flags


def _get_cuda_arch_gencode_flags():
    """Return nvcc -gencode flags compatible with the active CUDA toolkit and GPU(s).

    - If ``TORCH_CUDA_ARCH_LIST`` is set by the user, return an empty list so
      ``torch.utils.cpp_extension`` resolves it directly without duplication.
    - Otherwise, query all visible CUDA devices and emit exact ``sm_XY``
      targets plus a PTX fallback for the highest compute capability.
    - When building without a visible GPU (e.g. inside a CPU container), select
      a safe architecture list based on the installed ``nvcc`` version so that
      deprecated architectures (such as ``compute_70`` on CUDA 13+) are avoided.
    """
    if os.environ.get("TORCH_CUDA_ARCH_LIST", "").strip():
        return []

    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        caps = [
            torch.cuda.get_device_capability(i)
            for i in range(torch.cuda.device_count())
        ]
        return _format_gencode_flags(caps)

    _, major_str, minor_str = _get_cuda_bare_metal_version(cpp_extension.CUDA_HOME)
    cuda_ver = (int(major_str), int(minor_str))
    if cuda_ver >= (13, 0):
        caps = [(8, 0), (9, 0), (10, 0)]
    elif cuda_ver >= (12, 8):
        caps = [(7, 5), (8, 0), (8, 9), (9, 0), (10, 0)]
    elif cuda_ver >= (12, 0):
        caps = [(7, 5), (8, 0), (8, 9), (9, 0)]
    elif cuda_ver >= (11, 0):
        caps = [(7, 0), (8, 0)]
    else:
        caps = [(7, 0)]
    return _format_gencode_flags(caps)


def load():
    cc_flag = _get_cuda_arch_gencode_flags()

    # Build path
    srcpath = pathlib.Path(__file__).parent.absolute()
    buildpath = srcpath / "build"
    _create_build_dir(buildpath)

    # Helper function to build the kernels.
    def _cpp_extention_load_helper(name, sources, extra_cuda_flags):
        return cpp_extension.load(
            name=name,
            sources=sources,
            build_directory=buildpath,
            extra_cflags=[
                "-O3",
            ],
            extra_cuda_cflags=[
                "-O3",
                "--use_fast_math",
            ]
            + extra_cuda_flags
            + cc_flag,
            verbose=True,
        )

    extra_cuda_flags = [
        "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
    ]

    sources = [
        srcpath / "anti_alias_activation.cpp",
        srcpath / "anti_alias_activation_cuda.cu",
    ]
    anti_alias_activation_cuda = _cpp_extention_load_helper(
        "anti_alias_activation_cuda", sources, extra_cuda_flags
    )

    return anti_alias_activation_cuda


def _get_cuda_bare_metal_version(cuda_dir):
    nvcc_bin = os.path.join(cuda_dir, "bin", "nvcc") if cuda_dir else "nvcc"
    raw_output = subprocess.check_output(
        [nvcc_bin, "-V"], universal_newlines=True
    )
    output = raw_output.split()
    release_idx = output.index("release") + 1
    release = output[release_idx].rstrip(",").split(".")
    bare_metal_major = release[0]
    bare_metal_minor = release[1]

    return raw_output, bare_metal_major, bare_metal_minor


def _create_build_dir(buildpath):
    try:
        os.makedirs(buildpath, exist_ok=True)
    except OSError:
        if not os.path.isdir(buildpath):
            print(f"Creation of the build directory {buildpath} failed")
