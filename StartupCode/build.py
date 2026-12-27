# Copyright (c) 2026 88923. All rights reserved.
# Proprietary license - see LICENSE-PROPRIETARY. Do not redistribute.
"""Automatic build of llama-server (MSVC + CMake + Ninja, CUDA when available)."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

from .spec import ROOT

def find_server() -> Path | None:
    for rel in ("build/bin/llama-server.exe", "build/bin/llama-server",
                "build/bin/Release/llama-server.exe"):
        p = ROOT / rel
        if p.exists():
            return p
    return None


def find_cvector_generator() -> Path | None:
    # needed for the probe direction vectors (scripts/build_directions.py)
    for rel in ("build/bin/llama-cvector-generator.exe", "build/bin/llama-cvector-generator"):
        p = ROOT / rel
        if p.exists():
            return p
    return None


def find_vcvars() -> Path | None:
    if os.name != "nt":
        return None
    roots: list[Path] = []
    vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
    if vswhere.exists():
        try:
            out = subprocess.run(
                [str(vswhere), "-latest", "-products", "*",
                 "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                 "-property", "installationPath", "-nologo"],
                capture_output=True, text=True, timeout=30)
            for line in out.stdout.splitlines():
                line = line.strip()
                if line:
                    roots.append(Path(line))
        except Exception:
            pass
    for base in (r"C:\Program Files\Microsoft Visual Studio\2022",
                 r"C:\Program Files (x86)\Microsoft Visual Studio\2022"):
        p = Path(base)
        if p.is_dir():
            for sub in ("BuildTools", "Community", "Professional", "Enterprise"):
                roots.append(p / sub)
    for r in roots:
        cand = r / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
        if cand.exists():
            return cand
    return None


def find_cmake() -> Path | None:
    exe = shutil.which("cmake")
    if exe:
        return Path(exe)
    vcv = find_vcvars()
    if vcv is not None:
        # <install>/VC/Auxiliary/Build/vcvars64.bat -> <install>
        root = vcv.parents[3]
        cand = root / "Common7" / "IDE" / "CommonExtensions" / "Microsoft" / "CMake" / "CMake" / "bin" / "cmake.exe"
        if cand.exists():
            return cand
    for cand in (Path(r"C:\Program Files\CMake\bin\cmake.exe"),
                 Path(r"C:\Program Files (x86)\CMake\bin\cmake.exe")):
        if cand.exists():
            return cand
    return None


def find_ninja() -> Path | None:
    exe = shutil.which("ninja")
    if exe:
        return Path(exe)
    vcv = find_vcvars()
    if vcv is not None:
        root = vcv.parents[3]
        cand = root / "Common7" / "IDE" / "CommonExtensions" / "Microsoft" / "CMake" / "Ninja" / "ninja.exe"
        if cand.exists():
            return cand
    return None


_SRC_EXT = {".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".cu", ".cuh", ".cmake"}
_SRC_DIRS = ("src", "include", "common", "tools", "ggml")


def newest_source_mtime() -> float:
    newest = 0.0
    for d in _SRC_DIRS:
        root = ROOT / d
        if not root.is_dir():
            continue
        for p in root.rglob("*"):
            if p.suffix.lower() in _SRC_EXT:
                try:
                    newest = max(newest, p.stat().st_mtime)
                except OSError:
                    pass
    for p in (ROOT / "CMakeLists.txt", ROOT / "ggml" / "CMakeLists.txt"):
        if p.exists():
            newest = max(newest, p.stat().st_mtime)
    return newest


def server_is_stale(srv: Path) -> bool:
    # the binary is up to date as long as nothing it was built from is newer
    try:
        built = srv.stat().st_mtime
    except OSError:
        return True
    return newest_source_mtime() > built


def ensure_server(args) -> Path:
    srv = find_server()
    if srv is not None:
        if args.rebuild:
            print("[build] --rebuild: rebuilding llama-server")
        elif args.no_build:
            return srv
        elif not server_is_stale(srv) and find_cvector_generator() is not None:
            return srv
        elif server_is_stale(srv):
            print("[build] sources changed since %s - incremental rebuild" % srv.name)
        else:
            print("[build] llama-cvector-generator missing - incremental build")
    if args.no_build:
        raise SystemExit("llama-server not built and --no-build was given (run without it or build manually)")

    cmake = find_cmake()
    if cmake is None:
        raise SystemExit("cmake not found - install CMake or Visual Studio Build Tools")

    build_dir = ROOT / "build"
    configured = (build_dir / "CMakeCache.txt").exists()

    use_cuda = (not args.no_cuda) and (
        shutil.which("nvcc") is not None or bool(os.environ.get("CUDA_PATH")))

    cfg = [str(cmake), "-S", str(ROOT), "-B", str(build_dir),
           "-DCMAKE_BUILD_TYPE=Release",
           "-DGGML_CUDA=" + ("ON" if use_cuda else "OFF"),
           "-DLLAMA_BUILD_SERVER=ON", "-DLLAMA_BUILD_TOOLS=ON", "-DLLAMA_BUILD_COMMON=ON"]

    if configured:
        # incremental: ninja re-runs cmake itself when a CMakeLists changed
        print("[build] incremental build ...")
        cmdline = '"%s" --build "%s" --target llama-server llama-cvector-generator' % (cmake, build_dir)
    else:
        print("[build] configuring (cuda=%s)..." % ("ON" if use_cuda else "OFF"))
        cmdline = '"%s" && "%s" --build "%s" --target llama-server llama-cvector-generator' % (
            subprocess.list2cmdline(cfg), cmake, build_dir)

    if os.name == "nt":
        vcv = find_vcvars()
        if vcv is None:
            raise SystemExit("no MSVC toolchain found (need Visual Studio Build Tools with C++ tools)")
        if not configured and find_ninja() is not None:
            cfg += ["-G", "Ninja"]
            cmdline = '"%s" && "%s" --build "%s" --target llama-server llama-cvector-generator' % (
                subprocess.list2cmdline(cfg), cmake, build_dir)
        r = subprocess.run(["cmd", "/c", 'call "%s" >nul && %s' % (vcv, cmdline)])
    else:
        if not configured:
            if shutil.which("ninja"):
                cfg += ["-G", "Ninja"]
            r = subprocess.run(cfg)
            cmdline = None
        if cmdline is not None:
            r = subprocess.run([str(cmake), "--build", str(build_dir), "--target", "llama-server", "llama-cvector-generator"])
    if r.returncode != 0:
        raise SystemExit("build of llama-server failed")
    srv = find_server()
    if srv is None:
        raise SystemExit("build finished but llama-server was not found under build/bin")
    print("[build] llama-server ready:", srv)
    return srv


# ----------------------------------------------------------------------------- model download
