#!/usr/bin/env python3
"""Install a signed app bundle after the process using the destination exits."""

import argparse
import ctypes
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import mkdtemp


def ensure_app_is_closed(destination: Path) -> None:
    executable = destination / "Contents/MacOS/Eidory"
    pattern = "^" + re.escape(str(executable)) + r"([[:space:]]|$)"
    result = subprocess.run(["/usr/bin/pgrep", "-f", pattern], capture_output=True, text=True)
    if result.returncode == 0:
        raise RuntimeError(f"{destination} 正在运行。请正常退出 Eidory 后再安装。")
    if result.returncode != 1:
        raise RuntimeError(result.stderr.strip() or "无法检查 Eidory 是否正在运行")


def exchange_bundles(first: Path, second: Path) -> None:
    rename = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True).renamex_np
    rename.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    rename_swap = 0x00000002
    if rename(bytes(first), bytes(second), rename_swap) != 0:
        raise OSError(ctypes.get_errno(), "无法原子替换应用包")


def verify(bundle: Path) -> None:
    subprocess.run(["/usr/bin/codesign", "--verify", "--deep", "--strict", bundle], check=True)


def install(source: Path, destination: Path) -> None:
    if source.is_relative_to(destination) or destination.is_relative_to(source):
        raise ValueError("请选择位于安装位置之外的应用包")
    ensure_app_is_closed(destination)
    directory = Path(mkdtemp(prefix=".eidory-install-", dir=destination.parent))
    staged = directory / "Eidory.app"
    keep_staged = False
    try:
        subprocess.run(["/usr/bin/ditto", source, staged], check=True)
        verify(staged)
        ensure_app_is_closed(destination)
        if destination.exists():
            exchange_bundles(staged, destination)
            try:
                verify(destination)
            except Exception:
                try:
                    exchange_bundles(staged, destination)
                except OSError as exc:
                    keep_staged = True
                    raise RuntimeError(f"安装校验失败，旧应用包保存在 {staged}") from exc
                raise
        else:
            staged.rename(destination)
    finally:
        if not keep_staged:
            shutil.rmtree(directory)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=Path("dist/Eidory.app"))
    parser.add_argument("--destination", type=Path, default=Path("/Applications/Eidory.app"))
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.error("This installer requires macOS")
    try:
        install(args.source.resolve(strict=True), args.destination.resolve())
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Eidory installed at {args.destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
