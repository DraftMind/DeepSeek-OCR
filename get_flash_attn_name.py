#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate flash-attn wheel filename for current environment.

Example output:
flash_attn-2.6.3+cu124torch2.5-cp312-cp312-linux_x86_64.whl
"""

from __future__ import annotations

import argparse
import platform
import re
import sys


def _py_tag() -> str:
    # CPython only (flash-attn wheels are typically cpXX)
    v = sys.version_info
    return f"cp{v.major}{v.minor}"


def _platform_tag() -> str:
    sys_plat = sys.platform.lower()
    mach = platform.machine().lower()

    # Normalize machine
    if mach in ("x86_64", "amd64"):
        mach_tag = "x86_64"
    elif mach in ("aarch64", "arm64"):
        # Manylinux uses aarch64; macOS uses arm64 (but flash-attn wheel example is linux)
        mach_tag = "aarch64" if "linux" in sys_plat else "arm64"
    else:
        mach_tag = mach

    if sys_plat.startswith("linux"):
        return f"linux_{mach_tag}"
    elif sys_plat.startswith("win"):
        # Wheels on Windows typically use win_amd64 etc.
        # flash-attn official wheels are often linux-only; still provide a best-effort tag.
        return f"win_{mach_tag}"
    elif sys_plat == "darwin":
        # macOS tag format differs in real wheels (macosx_...); provide best-effort.
        mac_ver = platform.mac_ver()[0] or "11_0"
        major, minor, *_ = (mac_ver.split(".") + ["0", "0"])
        return f"macosx_{major}_{minor}_{mach_tag}"
    else:
        return f"{sys_plat}_{mach_tag}"


def _torch_info() -> tuple[str, str]:
    """
    Returns (torch_version_short, cuda_short)
    torch_version_short: e.g. '2.5' from '2.5.1+cu124'
    cuda_short: e.g. '124' from torch.version.cuda '12.4' (or from torch build tag)
    """
    try:
        import torch  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "PyTorch is not importable in this environment. "
            "Please install/activate the target env first."
        ) from e

    # Torch version: keep major.minor
    tv = torch.__version__
    m = re.match(r"^(\d+)\.(\d+)", tv)
    if not m:
        raise RuntimeError(f"Unrecognized torch.__version__: {tv}")
    torch_short = f"{m.group(1)}.{m.group(2)}"

    # CUDA version used to build torch (preferred)
    cuda = getattr(torch.version, "cuda", None)
    cuda_short = None
    if cuda:
        # '12.4' -> '124', '11.8' -> '118'
        mm = re.match(r"^(\d+)\.(\d+)", str(cuda))
        if mm:
            cuda_short = f"{mm.group(1)}{mm.group(2)}"

    # Fallback: parse '+cu124' from torch.__version__ if present
    if not cuda_short:
        mm = re.search(r"\+cu(\d+)", tv)
        if mm:
            cuda_short = mm.group(1)

    # Last resort: CPU-only torch
    if not cuda_short:
        cuda_short = "cpu"

    return torch_short, cuda_short


def build_wheel_name(flash_attn_version: str) -> str:
    py = _py_tag()
    plat = _platform_tag()
    torch_short, cuda_short = _torch_info()

    if cuda_short == "cpu":
        # flash-attn generally requires CUDA; still generate a name to show mismatch.
        suffix = f"flash_attn-{flash_attn_version}+cucputorch{torch_short}-{py}-{py}-{plat}.whl"
    else:
        suffix = f"flash_attn-{flash_attn_version}+cu{cuda_short}torch{torch_short}-{py}-{py}-{plat}.whl"
    return suffix


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "flash_attn_version",
        help="Desired flash-attn version, e.g. 2.6.3",
    )
    args = ap.parse_args()

    print(build_wheel_name(args.flash_attn_version))


if __name__ == "__main__":
    main()
