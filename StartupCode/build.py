# Copyright (c) 2026 88923. All rights reserved.
# Proprietary license - see LICENSE-PROPRIETARY. Do not redistribute.
"""Automatic build of llama-server (MSVC + CMake + Ninja, CUDA when available)."""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from .spec import ROOT
from .proc import popen as spawn_proc, run as run_proc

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


def _vs_install_roots() -> list[Path]:
    roots: list[Path] = []
    vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
    if vswhere.exists():
        try:
            out = subprocess.run(
                [str(vswhere), "-all", "-products", "*", "-prerelease",
                 "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                 "-property", "installationPath", "-nologo"],
                capture_output=True, text=True, timeout=30)
            for line in out.stdout.splitlines():
                line = line.strip()
                if line:
                    roots.append(Path(line))
        except Exception:
            pass
    for base in (Path(r"C:\Program Files\Microsoft Visual Studio"),
                 Path(r"C:\Program Files (x86)\Microsoft Visual Studio")):
        if base.is_dir():
            for year in base.iterdir():
                if year.is_dir():
                    for sub in ("BuildTools", "Community", "Professional", "Enterprise", "Preview"):
                        roots.append(year / sub)
    return roots


def _msvc_ver(vcvars: Path) -> int | None:
    """_MSC_VER of the toolchain behind a vcvars64.bat (14.50.35717 -> 1950)."""
    # <install>/VC/Auxiliary/Build/vcvars64.bat -> <install>
    root = vcvars.parents[3]
    ver = ""
    try:
        ver = (root / "VC" / "Auxiliary" / "Build" /
               "Microsoft.VCToolsVersion.default.txt").read_text(encoding="utf-8").strip()
    except OSError:
        pass
    if not ver:
        tools = root / "VC" / "Tools" / "MSVC"
        try:
            dirs = sorted((d.name for d in tools.iterdir() if d.is_dir()), reverse=True)
            ver = dirs[0] if dirs else ""
        except OSError:
            ver = ""
    parts = ver.split(".")
    try:
        return 1900 + int(parts[1])
    except (IndexError, ValueError):
        return None


def find_all_vcvars() -> list[tuple[Path, int | None]]:
    """every installed x64 MSVC toolchain, newest first: (vcvars64.bat, _MSC_VER)"""
    found: list[tuple[Path, int | None]] = []
    seen: set[Path] = set()
    for root in _vs_install_roots():
        vcv = root / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
        if vcv.exists() and vcv not in seen:
            seen.add(vcv)
            found.append((vcv, _msvc_ver(vcv)))
    found.sort(key=lambda t: t[1] or 0, reverse=True)
    return found


def find_vcvars() -> Path | None:
    if os.name != "nt":
        return None
    all_vc = find_all_vcvars()
    return all_vc[0][0] if all_vc else None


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


def find_nvcc() -> Path | None:
    exe = shutil.which("nvcc")
    if exe:
        return Path(exe)
    for env in ("CUDA_PATH", "CUDA_HOME"):
        p = os.environ.get(env)
        if p:
            cand = Path(p) / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")
            if cand.exists():
                return cand
    return None


def find_ccache() -> Path | None:
    exe = shutil.which("ccache")
    return Path(exe) if exe else None


def _nvcc_release(nvcc: Path) -> str:
    # .../CUDA/v11.8/bin/nvcc.exe -> 11.8
    for part in reversed(nvcc.parts):
        m = re.match(r"v?(\d+\.\d+)", part)
        if m:
            return m.group(1)
    return "?"


def _nvcc_msvc_limits(nvcc: Path) -> tuple[int, int] | None:
    """the _MSC_VER range nvcc accepts (read from its own host_config.h)"""
    hdr = nvcc.parent.parent / "include" / "crt" / "host_config.h"
    try:
        text = hdr.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"_MSC_VER\s*<\s*(\d{4})\s*\|\|\s*_MSC_VER\s*>=\s*(\d{4})", text)
        if m:
            return int(m.group(1)), int(m.group(2)) - 1
    except OSError:
        pass
    rel = _nvcc_release(nvcc)
    major = int(rel.split(".")[0]) if rel != "?" else 0
    if major >= 13:
        return 1910, 1960
    if major >= 12:
        return 1910, 1944
    if major:
        return 1910, 1939
    return None


def _vs_name(msvc: int | None) -> str:
    if msvc is None:
        return "an unknown MSVC toolchain"
    if msvc >= 1950:
        return "Visual Studio 2026 (MSVC %d)" % msvc
    if msvc >= 1930:
        return "Visual Studio 2022 (MSVC %d)" % msvc
    if msvc >= 1920:
        return "Visual Studio 2019 (MSVC %d)" % msvc
    return "Visual Studio 2017 (MSVC %d)" % msvc


def print_cuda_help(nvcc: Path, msvc: int | None, limits: tuple[int, int] | None) -> None:
    rel = _nvcc_release(nvcc)
    print("[build] CUDA %s could not build with %s" % (rel, _vs_name(msvc)))
    if limits and msvc is not None and not (limits[0] <= msvc <= limits[1]):
        print("[build] nvcc %s only accepts MSVC %d-%d" % (rel, limits[0], limits[1]))
    print("[build] to get GPU acceleration, pick one:")
    print("[build]   - install a newer CUDA that supports this compiler (the newest CUDA always supports the newest Visual Studio):")
    print("[build]       winget install Nvidia.CUDA")
    print("[build]       https://developer.nvidia.com/cuda-downloads")
    print("[build]   - install an older MSVC toolset (Visual Studio 2019/2022 Build Tools) - the newest one nvcc supports is picked automatically")
    print("[build]   - or stay on the CPU build (GuiStart.py --no-cuda)")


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


def _is_configured(build_dir: Path) -> bool:
    # a configure that died halfway leaves CMakeCache.txt behind without any build files
    return (build_dir / "CMakeCache.txt").exists() and (
        (build_dir / "build.ninja").exists() or (build_dir / "Makefile").exists())


def _cache_cuda(build_dir: Path) -> bool | None:
    try:
        text = (build_dir / "CMakeCache.txt").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    m = re.search(r"^GGML_CUDA:BOOL=(\w+)", text, re.M)
    return m.group(1).upper() == "ON" if m else None


def _cache_ccache(build_dir: Path) -> bool | None:
    try:
        text = (build_dir / "CMakeCache.txt").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    m = re.search(r"^GGML_CCACHE:BOOL=(\w+)", text, re.M)
    return m.group(1).upper() == "ON" if m else None


def _toolchain_key(vcvars: Path | None) -> str:
    return str(vcvars) if vcvars is not None else "native"


def _toolchain_marker(build_dir: Path) -> Path:
    return build_dir / ".affine_toolchain"


def _build_jobs() -> int:
    for env in ("AIENGINE_BUILD_JOBS", "CMAKE_BUILD_PARALLEL_LEVEL"):
        raw = os.environ.get(env)
        if raw:
            try:
                return max(1, int(raw))
            except ValueError:
                pass
    cpus = os.cpu_count() or 2
    # Keep the machine responsive: use about a third of the cores, capped at 8.
    return max(1, min(24, cpus // 3))


def _run_cmake_build(cmake: Path, build_dir: Path, use_cuda: bool, configured: bool,
                     vcvars: Path | None = None, cuda_flags: str | None = None,
                     use_ccache: bool = False) -> int:
    build_dir.mkdir(parents=True, exist_ok=True)
    has_cache = (build_dir / "CMakeCache.txt").exists()
    cfg = [str(cmake), "-S", str(ROOT), "-B", str(build_dir),
           "-DCMAKE_BUILD_TYPE=Release",
           "-DGGML_CUDA=" + ("ON" if use_cuda else "OFF"),
           "-DGGML_CCACHE=" + ("ON" if use_ccache else "OFF"),
           "-DLLAMA_BUILD_SERVER=ON", "-DLLAMA_BUILD_TOOLS=ON", "-DLLAMA_BUILD_COMMON=ON"]
    if cuda_flags:
        cfg.append("-DCMAKE_CUDA_FLAGS=" + cuda_flags)
    elif has_cache and use_cuda:
        # clear a stale fallback flag when reconfiguring in place
        cfg.append("-DCMAKE_CUDA_FLAGS=")
    # Limited parallelism so the build does not starve the desktop.
    jobs = _build_jobs()
    if not configured:
        print("[build] compile jobs: %d" % jobs)
    targets = [str(cmake), "--build", str(build_dir), "--parallel", str(jobs),
               "--target", "llama-server", "llama-cvector-generator"]

    if configured:
        # incremental: ninja re-runs cmake itself when a CMakeLists changed
        print("[build] incremental build (changed files only) ...")
    elif has_cache:
        print("[build] reconfiguring in place (cuda=%s), keeping existing objects..."
              % ("ON" if use_cuda else "OFF"))
    else:
        print("[build] configuring (cuda=%s)..." % ("ON" if use_cuda else "OFF"))

    if os.name == "nt":
        if vcvars is None:
            vcvars = find_vcvars()
        if vcvars is None:
            raise SystemExit("no MSVC toolchain found (need Visual Studio Build Tools with C++ tools)")
        # one .bat, so the quoting of the paths through cmd.exe stays sane
        steps = ["@echo off", 'call "%s" >nul' % vcvars]
        if not configured:
            if not has_cache and find_ninja() is not None:
                cfg += ["-G", "Ninja"]
            steps.append(subprocess.list2cmdline(cfg))
            steps.append("if errorlevel 1 exit /b 1")
        steps.append(subprocess.list2cmdline(targets))
        bat = build_dir / "_affine_build.bat"
        bat.parent.mkdir(parents=True, exist_ok=True)
        bat.write_text("\r\n".join(steps) + "\r\n", encoding="utf-8")
        return run_proc([str(bat)])
    if not configured:
        if not has_cache and shutil.which("ninja"):
            cfg += ["-G", "Ninja"]
        rc = run_proc(cfg)
        if rc != 0:
            return rc
    return run_proc(targets)


def _build_plan(use_cuda: bool) -> list[tuple[bool, Path | None, str | None]]:
    """(cuda, vcvars, cuda flags) attempts, best first."""
    newest_vc = find_vcvars()
    nvcc = find_nvcc() if use_cuda else None
    if nvcc is None:
        return [(False, newest_vc, None)]
    limits = _nvcc_msvc_limits(nvcc)
    installed = find_all_vcvars() if os.name == "nt" else []
    if not installed:
        return [(True, None, None), (False, None, None)]

    newest_vc, newest_msc = installed[0]
    if limits is None or newest_msc is None or limits[0] <= newest_msc <= limits[1]:
        return [(True, newest_vc, None), (False, newest_vc, None)]

    print("[build] nvcc %s does not support %s (accepts MSVC %d-%d)"
          % (_nvcc_release(nvcc), _vs_name(newest_msc), limits[0], limits[1]))
    plan: list[tuple[bool, Path | None, str | None]] = []
    older = [(vc, m) for vc, m in installed if m is not None and limits[0] <= m <= limits[1]]
    if older:
        print("[build] using %s instead for the CUDA build" % _vs_name(older[0][1]))
        plan.append((True, older[0][0], None))
    plan.append((True, newest_vc, "-allow-unsupported-compiler"))
    plan.append((False, newest_vc, None))
    return plan


def _gpu_failure_marker(build_dir: Path) -> Path:
    return build_dir / ".affine_cuda_failed"


def ensure_server(args) -> Path:
    build_dir = ROOT / "build"
    nvcc = find_nvcc()
    want_cuda = (not args.no_cuda) and nvcc is not None

    srv = find_server()
    if srv is not None:
        if args.rebuild:
            print("[build] --rebuild: rebuilding llama-server")
        elif args.no_build:
            return srv
        elif not server_is_stale(srv) and find_cvector_generator() is not None:
            cpu_build = _cache_cuda(build_dir) is False
            if want_cuda and cpu_build:
                marker = _gpu_failure_marker(build_dir)
                failed_before = False
                try:
                    failed_before = marker.read_text(encoding="utf-8").strip() == repr(newest_source_mtime())
                except OSError:
                    pass
                if failed_before:
                    print("[build] WARNING: running the CPU-only llama-server - the CUDA build failed earlier")
                    print("[build] WARNING: GPU acceleration is DISABLED; pass --rebuild to retry the CUDA build")
                    return srv
                print("[build] llama-server is CPU-only but CUDA is available - rebuilding with GPU support")
            else:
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

    build_dir.mkdir(parents=True, exist_ok=True)
    configured = _is_configured(build_dir)

    if not args.no_cuda and nvcc is None:
        print("[build] WARNING: CUDA toolkit (nvcc) not found - building CPU-only, no GPU acceleration")
    use_cuda = want_cuda
    use_ccache = find_ccache() is not None
    cached_cuda = _cache_cuda(build_dir) if configured else None
    if cached_cuda is not None and cached_cuda != use_cuda:
        print("[build] build cache was configured with cuda=%s - reconfiguring for cuda=%s (objects kept)"
              % ("ON" if cached_cuda else "OFF", "ON" if use_cuda else "OFF"))
        configured = False
    cached_ccache = _cache_ccache(build_dir) if configured else None
    if (cached_ccache is not None and cached_ccache != use_ccache) or (
            configured and cached_ccache is None and not use_ccache):
        print("[build] ccache is %s - setting GGML_CCACHE=%s (objects kept)"
              % ("available" if use_ccache else "not installed", "ON" if use_ccache else "OFF"))
        configured = False

    plan = _build_plan(use_cuda)
    limits = _nvcc_msvc_limits(nvcc) if nvcc is not None else None

    last_rc = 0
    built_cuda = False
    cuda_failed = False
    marker = _toolchain_marker(build_dir)
    for i, (cuda, vc, flags) in enumerate(plan):
        if i > 0:
            print("[build] retrying with cuda=%s%s"
                  % ("ON" if cuda else "OFF", (" (%s)" % flags) if flags else ""))
        key = _toolchain_key(vc)
        try:
            previous = marker.read_text(encoding="utf-8").strip()
        except OSError:
            previous = ""
        if (build_dir / "CMakeCache.txt").exists() and previous != key:
            if previous:
                print("[build] toolchain changed - cleaning build dir for a consistent cache")
            shutil.rmtree(build_dir, ignore_errors=True)
            build_dir.mkdir(parents=True, exist_ok=True)
            configured = False
        try:
            marker.write_text(key, encoding="utf-8")
        except OSError:
            pass
        last_rc = _run_cmake_build(cmake, build_dir, cuda, configured if i == 0 else False,
                                   vcvars=vc, cuda_flags=flags, use_ccache=use_ccache)
        if last_rc == 0:
            built_cuda = cuda
            break
        cuda_failed = cuda_failed or cuda

    if last_rc != 0:
        raise SystemExit("build of llama-server failed (delete the build folder only if the cache is corrupted)")
    if cuda_failed and nvcc is not None:
        print_cuda_help(nvcc, _msvc_ver(plan[-1][1]) if plan[-1][1] else None, limits)
        if not built_cuda:
            print("[build] WARNING: falling back to the CPU-only build - GPU acceleration is DISABLED")
            print("[build] WARNING: this build will be much slower; fix CUDA then pass --rebuild to retry")
            try:
                _gpu_failure_marker(build_dir).write_text(repr(newest_source_mtime()), encoding="utf-8")
            except OSError:
                pass
    elif not built_cuda and want_cuda:
        print("[build] WARNING: build finished WITHOUT CUDA - GPU acceleration is DISABLED")

    srv = find_server()
    if srv is None:
        raise SystemExit("build finished but llama-server was not found under build/bin")
    print("[build] llama-server ready:", srv)
    return srv


# ----------------------------------------------------------------------------- model download
