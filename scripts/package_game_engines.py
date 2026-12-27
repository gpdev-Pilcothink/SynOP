#!/usr/bin/env python3
"""Package self-contained Unreal Engine 5 plugin (.zip) and Unity UPM (.tgz) releases.

Zero external dependencies — uses only the Python 3 standard library.

Outputs (written into `--out-dir`, default `target/release-artifacts`):
  1. `SynOP-UE5-Plugin-v<version>.zip`
     Drop-in UE 5.3+ plugin rooted at `SynOP/`, bundling `unreal/Plugins/SynOP/`,
     all C99/C++20 headers from `cpp/include/synop/`, `generated/include/synop_abi.h`
     under `SynOP/Source/ThirdParty/SynOPFFI/Include/` (and `GeneratedInclude/`),
     `unreal/README.md`, `LICENSE`, and optional `--native-lib` binaries.
  2. `com.synop.runtime-<version>.tgz`
     Standard Unity Package Manager (UPM) tarball rooted at `package/`, bundling
     `unity/Packages/com.synop.runtime/**` (including `Samples~/`), `unity/README.md`,
     `LICENSE`, optional `--managed-dll` / `--native-lib` binaries, with
     `package/package.json` version synced to `<version>`.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import posixpath
import re
import sys
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

FIXED_ZIP_DATE = (2026, 1, 1, 0, 0, 0)
FIXED_TAR_MTIME = 1767225600  # 2026-01-01T00:00:00Z

IGNORED_DIR_NAMES = frozenset(
    {
        ".git",
        "__pycache__",
        "Binaries",
        "Intermediate",
        "Saved",
        ".vs",
        ".idea",
    }
)
IGNORED_FILE_NAMES = frozenset({".DS_Store", "Thumbs.db"})
IGNORED_SUFFIXES = (".pyc", ".pyo")

KNOWN_NATIVE_LIB_NAMES = frozenset(
    {
        "libsynop_ffi.so",
        "libsynop_ffi.a",
        "libsynop_ffi.dylib",
        "synop_ffi.dll",
        "synop_ffi.dll.lib",
        "synop_ffi.lib",
    }
)

VALID_UE_PLATFORMS = frozenset({"Win64", "Linux", "Mac", "Android", "IOS"})

PLATFORM_ALIASES = {
    "win64": "Win64",
    "windows": "Win64",
    "windows-x64": "Win64",
    "win": "Win64",
    "linux": "Linux",
    "linux-x86_64": "Linux",
    "linux-x64": "Linux",
    "mac": "Mac",
    "macos": "Mac",
    "macos-arm64": "Mac",
    "macos-x64": "Mac",
    "darwin": "Mac",
    "android": "Android",
    "android-arm64": "Android",
    "ios": "IOS",
}


@dataclass(frozen=True)
class ArchiveEntry:
    """Single file payload to write into a release archive."""

    arcname: str
    data: bytes
    mode: int = 0o644
    source_desc: str = ""


@dataclass(frozen=True)
class NativeLibSpec:
    """Resolved native library artifact with inferred or explicit UE5/Unity platform."""

    path: Path
    ue_platform: str
    unity_subdir: Optional[str]


@dataclass(frozen=True)
class BuiltArtifact:
    """Summary of a created (or dry-run planned) release artifact."""

    name: str
    path: Path
    member_count: int
    size_bytes: int
    sha256: str


def normalize_version(raw: str) -> str:
    """Strip leading git tag prefixes (`refs/tags/v`, `v`) and validate SemVer format."""
    ver = raw.strip()
    if ver.startswith("refs/tags/"):
        ver = ver[len("refs/tags/") :]
    if ver.startswith("v") and len(ver) > 1 and ver[1].isdigit():
        ver = ver[1:]
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?", ver):
        raise ValueError(f"Invalid semantic version: {raw!r} (normalized: {ver!r})")
    return ver


def detect_workspace_version(repo_root: Path) -> str:
    """Read `[workspace.package] version` from Cargo.toml without external TOML parsers."""
    cargo_toml = repo_root / "Cargo.toml"
    if not cargo_toml.is_file():
        raise FileNotFoundError(f"Cargo.toml not found at {cargo_toml}")
    in_workspace_pkg = False
    for line in cargo_toml.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            in_workspace_pkg = stripped == "[workspace.package]"
            continue
        if in_workspace_pkg:
            match = re.match(r'^version\s*=\s*"([^"]+)"', stripped)
            if match:
                return normalize_version(match.group(1))
    raise RuntimeError(f"Could not locate [workspace.package] version in {cargo_toml}")


def should_skip_path(rel_path: Path) -> bool:
    """Return True if a relative path should be omitted from release archives."""
    for part in rel_path.parts[:-1]:
        if part in IGNORED_DIR_NAMES:
            return True
    name = rel_path.name
    if name in IGNORED_FILE_NAMES or name in IGNORED_DIR_NAMES:
        return True
    if name.endswith(IGNORED_SUFFIXES):
        return True
    return False


def file_mode_for_archive(path: Path) -> int:
    """Preserve executable bit on regular files while normalizing permissions."""
    try:
        st_mode = path.stat().st_mode
        if st_mode & 0o111:
            return 0o755
    except OSError:
        pass
    return 0o644


def infer_native_platform(path: Path, explicit_platform: Optional[str]) -> Tuple[str, Optional[str]]:
    """Map a native library file to its UE5 Lib/<Platform> and Unity Plugins/<Subdir>."""
    name = path.name
    lower_full = str(path).lower()

    if explicit_platform is not None:
        key = explicit_platform.strip().lower()
        if key not in PLATFORM_ALIASES:
            valid = ", ".join(sorted(VALID_UE_PLATFORMS))
            raise ValueError(
                f"Unknown platform {explicit_platform!r} for {path}; expected one of: {valid}"
            )
        ue_platform = PLATFORM_ALIASES[key]
    else:
        if name.endswith((".dll", ".dll.lib", ".lib")):
            ue_platform = "Win64"
        elif name.endswith(".dylib"):
            ue_platform = "Mac"
        elif name.endswith(".so"):
            if "android" in lower_full or "arm64-v8a" in lower_full:
                ue_platform = "Android"
            else:
                ue_platform = "Linux"
        elif name.endswith(".a"):
            if "ios" in lower_full:
                ue_platform = "IOS"
            else:
                ue_platform = "Linux"
        else:
            raise ValueError(
                f"Cannot infer target platform from filename {name!r}; "
                "specify PLATFORM=PATH (e.g., Linux=/path/to/libsynop_ffi.so)."
            )

    unity_subdir: Optional[str] = None
    if ue_platform == "Win64" and name.endswith(".dll"):
        unity_subdir = "Windows/x86_64"
    elif ue_platform == "Linux" and name.endswith(".so"):
        unity_subdir = "Linux/x86_64"
    elif ue_platform == "Mac" and name.endswith(".dylib"):
        unity_subdir = "macOS/arm64" if ("arm64" in lower_full or "aarch64" in lower_full) else "macOS"
    elif ue_platform == "Android" and name.endswith(".so"):
        unity_subdir = "Android/arm64-v8a"
    elif ue_platform == "IOS" and name.endswith(".a"):
        unity_subdir = "iOS"

    return ue_platform, unity_subdir


def resolve_native_libs(raw_specs: Sequence[str]) -> List[NativeLibSpec]:
    """Expand `--native-lib` CLI arguments (files, `PLATFORM=PATH`, or directories)."""
    resolved: List[NativeLibSpec] = []
    for raw in raw_specs:
        explicit_platform: Optional[str] = None
        path_str = raw
        if "=" in raw:
            maybe_plat, maybe_path = raw.split("=", 1)
            if maybe_plat.strip().lower() in PLATFORM_ALIASES:
                explicit_platform = maybe_plat.strip()
                path_str = maybe_path
        target = Path(path_str).expanduser().resolve()
        if not target.exists():
            raise FileNotFoundError(f"--native-lib path does not exist: {target}")
        if target.is_dir():
            candidates = sorted(
                p for p in target.rglob("*") if p.is_file() and p.name in KNOWN_NATIVE_LIB_NAMES
            )
            if not candidates:
                raise FileNotFoundError(
                    f"--native-lib directory contains no known synop_ffi libraries: {target}"
                )
            for candidate in candidates:
                ue_plat, unity_sub = infer_native_platform(candidate, explicit_platform)
                resolved.append(
                    NativeLibSpec(path=candidate, ue_platform=ue_plat, unity_subdir=unity_sub)
                )
        else:
            ue_plat, unity_sub = infer_native_platform(target, explicit_platform)
            resolved.append(
                NativeLibSpec(path=target, ue_platform=ue_plat, unity_subdir=unity_sub)
            )
    return resolved


def collect_directory_entries(
    src_dir: Path,
    arc_prefix: str,
    *,
    extensions: Optional[Tuple[str, ...]] = None,
) -> Dict[str, ArchiveEntry]:
    """Walk `src_dir` recursively and collect regular files under `arc_prefix`."""
    entries: Dict[str, ArchiveEntry] = {}
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Required directory not found: {src_dir}")
    for root, dirs, files in os.walk(src_dir):
        dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIR_NAMES)
        root_path = Path(root)
        for fname in sorted(files):
            fpath = root_path / fname
            rel = fpath.relative_to(src_dir)
            if should_skip_path(rel):
                continue
            if extensions is not None and not fname.endswith(extensions):
                continue
            arcname = posixpath.join(arc_prefix, rel.as_posix())
            entries[arcname] = ArchiveEntry(
                arcname=arcname,
                data=fpath.read_bytes(),
                mode=file_mode_for_archive(fpath),
                source_desc=str(fpath),
            )
    return entries


def build_ue5_entries(
    repo_root: Path,
    version: str,
    native_libs: Sequence[NativeLibSpec],
) -> List[ArchiveEntry]:
    """Assemble the complete file map for `SynOP-UE5-Plugin-v<version>.zip`."""
    plugin_src = repo_root / "unreal" / "Plugins" / "SynOP"
    cpp_headers_src = repo_root / "cpp" / "include" / "synop"
    gen_headers_src = repo_root / "generated" / "include"
    readme_src = repo_root / "unreal" / "README.md"
    license_src = repo_root / "LICENSE"

    for required_file in (plugin_src / "SynOP.uplugin", readme_src, license_src):
        if not required_file.is_file():
            raise FileNotFoundError(f"Required UE5 packaging input missing: {required_file}")

    entries: Dict[str, ArchiveEntry] = {}

    # 1. Core plugin tree (`unreal/Plugins/SynOP/` -> `SynOP/`)
    entries.update(collect_directory_entries(plugin_src, "SynOP"))

    # Sync `VersionName` in packaged `SynOP/SynOP.uplugin` without touching working tree
    uplugin_key = "SynOP/SynOP.uplugin"
    uplugin_obj = json.loads(entries[uplugin_key].data.decode("utf-8"))
    uplugin_obj["VersionName"] = version
    entries[uplugin_key] = ArchiveEntry(
        arcname=uplugin_key,
        data=(json.dumps(uplugin_obj, indent=4) + "\n").encode("utf-8"),
        mode=0o644,
        source_desc=f"{plugin_src / 'SynOP.uplugin'} (VersionName synced to {version})",
    )

    # 2. C99 / C++20 headers (`cpp/include/synop/` -> `SynOP/Source/ThirdParty/SynOPFFI/Include/synop/`)
    cpp_entries = collect_directory_entries(
        cpp_headers_src,
        "SynOP/Source/ThirdParty/SynOPFFI/Include/synop",
        extensions=(".h", ".hpp"),
    )
    if not cpp_entries:
        raise FileNotFoundError(f"No .h/.hpp headers found in {cpp_headers_src}")
    entries.update(cpp_entries)

    # 3. Generated SSOT ABI headers (`generated/include/` -> `Include/` + `GeneratedInclude/`)
    gen_include_entries = collect_directory_entries(
        gen_headers_src,
        "SynOP/Source/ThirdParty/SynOPFFI/Include",
        extensions=(".h", ".hpp"),
    )
    if not gen_include_entries:
        raise FileNotFoundError(f"No generated headers found in {gen_headers_src}")
    entries.update(gen_include_entries)
    entries.update(
        collect_directory_entries(
            gen_headers_src,
            "SynOP/Source/ThirdParty/SynOPFFI/GeneratedInclude",
            extensions=(".h", ".hpp"),
        )
    )

    # 4. Documentation and LICENSE at plugin root
    entries["SynOP/README.md"] = ArchiveEntry(
        arcname="SynOP/README.md",
        data=readme_src.read_bytes(),
        mode=0o644,
        source_desc=str(readme_src),
    )
    entries["SynOP/LICENSE"] = ArchiveEntry(
        arcname="SynOP/LICENSE",
        data=license_src.read_bytes(),
        mode=0o644,
        source_desc=str(license_src),
    )

    # 5. Optional native libraries staged under `SynOP/Source/ThirdParty/SynOPFFI/Lib/<Platform>/`
    for spec in native_libs:
        arcname = posixpath.join(
            "SynOP/Source/ThirdParty/SynOPFFI/Lib", spec.ue_platform, spec.path.name
        )
        entries[arcname] = ArchiveEntry(
            arcname=arcname,
            data=spec.path.read_bytes(),
            mode=file_mode_for_archive(spec.path),
            source_desc=str(spec.path),
        )

    return [entries[k] for k in sorted(entries)]


def build_unity_entries(
    repo_root: Path,
    version: str,
    native_libs: Sequence[NativeLibSpec],
    managed_dll: Optional[Path],
) -> List[ArchiveEntry]:
    """Assemble the complete file map for `com.synop.runtime-<version>.tgz`."""
    upm_src = repo_root / "unity" / "Packages" / "com.synop.runtime"
    pkg_json_src = upm_src / "package.json"
    readme_src = repo_root / "unity" / "README.md"
    license_src = repo_root / "LICENSE"

    for required_file in (pkg_json_src, readme_src, license_src):
        if not required_file.is_file():
            raise FileNotFoundError(f"Required Unity UPM packaging input missing: {required_file}")

    entries: Dict[str, ArchiveEntry] = {}

    # 1. Complete UPM tree including `Runtime/`, `Samples~/`, `Plugins/` (if staged)
    entries.update(collect_directory_entries(upm_src, "package"))

    # 2. Verify & sync `package/package.json` version (and license pointer) in memory
    pkg_key = "package/package.json"
    pkg_obj = json.loads(entries[pkg_key].data.decode("utf-8"))
    if pkg_obj.get("name") != "com.synop.runtime":
        raise ValueError(
            f"Unexpected UPM package name in {pkg_json_src}: {pkg_obj.get('name')!r}"
        )
    pkg_obj["version"] = version
    if pkg_obj.get("license") in (None, "", "MIT OR Apache-2.0"):
        pkg_obj["license"] = "SEE LICENSE IN LICENSE"
    entries[pkg_key] = ArchiveEntry(
        arcname=pkg_key,
        data=(json.dumps(pkg_obj, indent=2) + "\n").encode("utf-8"),
        mode=0o644,
        source_desc=f"{pkg_json_src} (version synced to {version})",
    )

    # 3. Unity README and root LICENSE
    entries["package/README.md"] = ArchiveEntry(
        arcname="package/README.md",
        data=readme_src.read_bytes(),
        mode=0o644,
        source_desc=str(readme_src),
    )
    entries["package/LICENSE"] = ArchiveEntry(
        arcname="package/LICENSE",
        data=license_src.read_bytes(),
        mode=0o644,
        source_desc=str(license_src),
    )

    # 4. Optional managed netstandard2.1 DLL (`SynOP.dll`)
    if managed_dll is not None:
        resolved_dll = managed_dll.expanduser().resolve()
        if not resolved_dll.is_file():
            raise FileNotFoundError(f"--managed-dll file not found: {resolved_dll}")
        arcname = posixpath.join("package/Plugins/Managed", resolved_dll.name)
        entries[arcname] = ArchiveEntry(
            arcname=arcname,
            data=resolved_dll.read_bytes(),
            mode=0o644,
            source_desc=str(resolved_dll),
        )

    # 5. Optional native libraries applicable to Unity runtime platforms
    for spec in native_libs:
        if spec.unity_subdir is None:
            continue
        arcname = posixpath.join("package/Plugins", spec.unity_subdir, spec.path.name)
        entries[arcname] = ArchiveEntry(
            arcname=arcname,
            data=spec.path.read_bytes(),
            mode=file_mode_for_archive(spec.path),
            source_desc=str(spec.path),
        )

    return [entries[k] for k in sorted(entries)]


def check_unity_asmdef_layout(arcnames: Iterable[str]) -> None:
    """Enforce Unity's hard rule: at most one `.asmdef` per directory under `package/Runtime/`."""
    seen_dirs: Dict[str, str] = {}
    asmdef_count = 0
    for name in arcnames:
        if name.startswith("package/Runtime/") and name.endswith(".asmdef"):
            asmdef_count += 1
            parent = posixpath.dirname(name)
            if parent in seen_dirs:
                raise AssertionError(
                    f"Unity .asmdef collision in {parent}: {seen_dirs[parent]} vs {name}"
                )
            seen_dirs[parent] = name
    if asmdef_count == 0:
        raise AssertionError("No .asmdef file found under package/Runtime/")


def sha256_file(path: Path) -> str:
    """Compute hex SHA256 digest of a file on disk."""
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_deterministic_zip(dest: Path, entries: Sequence[ArchiveEntry]) -> BuiltArtifact:
    """Write a reproducible ZIP archive and return its digest summary."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for entry in entries:
            info = zipfile.ZipInfo(filename=entry.arcname, date_time=FIXED_ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (0o100000 | entry.mode) << 16
            zf.writestr(info, entry.data)
    return BuiltArtifact(
        name=dest.name,
        path=dest,
        member_count=len(entries),
        size_bytes=dest.stat().st_size,
        sha256=sha256_file(dest),
    )


def write_deterministic_tgz(dest: Path, entries: Sequence[ArchiveEntry]) -> BuiltArtifact:
    """Write a reproducible UPM `.tgz` archive and return its digest summary."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as raw_fp:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fp, compresslevel=9, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tf:
                for entry in entries:
                    ti = tarfile.TarInfo(name=entry.arcname)
                    ti.size = len(entry.data)
                    ti.mode = entry.mode
                    ti.mtime = FIXED_TAR_MTIME
                    ti.uid = 0
                    ti.gid = 0
                    ti.uname = ""
                    ti.gname = ""
                    tf.addfile(ti, io.BytesIO(entry.data))
    return BuiltArtifact(
        name=dest.name,
        path=dest,
        member_count=len(entries),
        size_bytes=dest.stat().st_size,
        sha256=sha256_file(dest),
    )


def verify_ue5_zip(
    zip_path: Path,
    version: str,
    native_libs: Sequence[NativeLibSpec],
) -> None:
    """Self-check a generated UE5 plugin ZIP for layout, headers, metadata, and integrity."""
    if not zip_path.is_file():
        raise FileNotFoundError(f"UE5 zip archive not found: {zip_path}")
    with zipfile.ZipFile(zip_path, mode="r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise AssertionError(f"Corrupt ZIP entry in {zip_path}: {bad}")
        names = zf.namelist()
        if len(names) != len(set(names)):
            raise AssertionError(f"Duplicate entries detected in {zip_path}")
        name_set = set(names)

        required = [
            "SynOP/SynOP.uplugin",
            "SynOP/README.md",
            "SynOP/LICENSE",
            "SynOP/Source/SynOPRuntime/SynOPRuntime.Build.cs",
            "SynOP/Source/ThirdParty/SynOPFFI/SynOPFFI.Build.cs",
            "SynOP/Source/ThirdParty/SynOPFFI/Include/synop/synop.hpp",
            "SynOP/Source/ThirdParty/SynOPFFI/Include/synop/synop_c.h",
            "SynOP/Source/ThirdParty/SynOPFFI/Include/synop_abi.h",
            "SynOP/Source/ThirdParty/SynOPFFI/GeneratedInclude/synop_abi.h",
        ]
        for req in required:
            if req not in name_set:
                raise AssertionError(f"Missing required UE5 archive entry: {req}")

        for spec in native_libs:
            expected_lib = posixpath.join(
                "SynOP/Source/ThirdParty/SynOPFFI/Lib", spec.ue_platform, spec.path.name
            )
            if expected_lib not in name_set:
                raise AssertionError(f"Missing requested UE5 native lib: {expected_lib}")

        uplugin = json.loads(zf.read("SynOP/SynOP.uplugin").decode("utf-8"))
        if uplugin.get("VersionName") != version:
            raise AssertionError(
                f"SynOP.uplugin VersionName mismatch: {uplugin.get('VersionName')!r} != {version!r}"
            )


def verify_unity_tgz(
    tgz_path: Path,
    version: str,
    repo_root: Path,
    native_libs: Sequence[NativeLibSpec],
    managed_dll: Optional[Path],
) -> None:
    """Self-check a generated Unity UPM `.tgz` for UPM structure, version sync, and `.asmdef` rules."""
    if not tgz_path.is_file():
        raise FileNotFoundError(f"Unity UPM tarball not found: {tgz_path}")
    with tarfile.open(tgz_path, mode="r:gz") as tf:
        members = tf.getmembers()
        names = [m.name for m in members]
        if len(names) != len(set(names)):
            raise AssertionError(f"Duplicate entries detected in {tgz_path}")
        if not names or any(not n.startswith("package/") for n in names):
            raise AssertionError(f"All Unity UPM tarball members must start with 'package/': {tgz_path}")

        name_set = set(names)
        for req in ("package/package.json", "package/README.md", "package/LICENSE"):
            if req not in name_set:
                raise AssertionError(f"Missing required Unity UPM entry: {req}")

        check_unity_asmdef_layout(names)

        pkg_member = tf.extractfile("package/package.json")
        if pkg_member is None:
            raise AssertionError("Failed to read package/package.json from tarball")
        pkg_obj = json.loads(pkg_member.read().decode("utf-8"))
        if pkg_obj.get("name") != "com.synop.runtime":
            raise AssertionError(f"Unexpected package name: {pkg_obj.get('name')!r}")
        if pkg_obj.get("version") != version:
            raise AssertionError(
                f"package.json version mismatch: {pkg_obj.get('version')!r} != {version!r}"
            )

        samples_src = repo_root / "unity" / "Packages" / "com.synop.runtime" / "Samples~"
        if samples_src.is_dir():
            if not any(n.startswith("package/Samples~/") for n in names):
                raise AssertionError("Source Samples~/ exists but package/Samples~/ is missing in tarball")

        if managed_dll is not None:
            expected_dll = posixpath.join("package/Plugins/Managed", managed_dll.name)
            if expected_dll not in name_set:
                raise AssertionError(f"Missing requested Unity managed DLL: {expected_dll}")

        for spec in native_libs:
            if spec.unity_subdir is None:
                continue
            expected_lib = posixpath.join("package/Plugins", spec.unity_subdir, spec.path.name)
            if expected_lib not in name_set:
                raise AssertionError(f"Missing requested Unity native lib: {expected_lib}")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Package self-contained SynOP Unreal Engine 5 plugin (.zip) and "
            "Unity UPM (.tgz) release archives."
        )
    )
    parser.add_argument(
        "--version",
        default=None,
        help="Release SemVer (e.g. 0.1.0 or v0.1.0). Defaults to Cargo.toml workspace version.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for release archives (default: <repo>/target/release-artifacts).",
    )
    parser.add_argument(
        "--native-lib",
        action="append",
        default=[],
        metavar="[PLATFORM=]PATH",
        help=(
            "Optional prebuilt synop_ffi shared/static library or directory to bundle "
            "(repeatable; optional PLATFORM prefix: Win64, Linux, Mac, Android, IOS)."
        ),
    )
    parser.add_argument(
        "--managed-dll",
        type=Path,
        default=None,
        help="Optional prebuilt netstandard2.1 SynOP.dll to bundle into Unity Plugins/Managed/.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print planned archives, member counts, and layout without writing files.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run post-packaging integrity checks on generated archives (or pre-flight checks with --dry-run).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify already-built archives in --out-dir without rebuilding them.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="List every archive member path.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parent.parent
    version = normalize_version(args.version) if args.version else detect_workspace_version(repo_root)
    out_dir = (
        args.out_dir.expanduser().resolve()
        if args.out_dir is not None
        else (repo_root / "target" / "release-artifacts")
    )

    native_libs = resolve_native_libs(args.native_lib)
    managed_dll: Optional[Path] = args.managed_dll

    ue5_zip_path = out_dir / f"SynOP-UE5-Plugin-v{version}.zip"
    unity_tgz_path = out_dir / f"com.synop.runtime-{version}.tgz"

    if args.verify_only:
        verify_ue5_zip(ue5_zip_path, version, native_libs)
        verify_unity_tgz(unity_tgz_path, version, repo_root, native_libs, managed_dll)
        for p in (ue5_zip_path, unity_tgz_path):
            print(f"[VERIFY OK] {p.name}  sha256={sha256_file(p)}  size={p.stat().st_size} bytes")
        return 0

    ue5_entries = build_ue5_entries(repo_root, version, native_libs)
    unity_entries = build_unity_entries(repo_root, version, native_libs, managed_dll)

    # Always enforce Unity .asmdef layout invariants before writing or during dry-run
    check_unity_asmdef_layout(e.arcname for e in unity_entries)

    if args.dry_run:
        print(f"[DRY-RUN] SynOP game engine packaging plan (version={version})")
        print(f"  Output directory: {out_dir}")
        print(f"  1) {ue5_zip_path.name}: {len(ue5_entries)} members")
        if args.verbose:
            for e in ue5_entries:
                print(f"       {e.arcname} ({len(e.data)} bytes)")
        print(f"  2) {unity_tgz_path.name}: {len(unity_entries)} members")
        if args.verbose:
            for e in unity_entries:
                print(f"       {e.arcname} ({len(e.data)} bytes)")
        if args.verify:
            # Verify required entries exist in the planned dry-run payload
            ue5_names = {e.arcname for e in ue5_entries}
            for req in (
                "SynOP/SynOP.uplugin",
                "SynOP/README.md",
                "SynOP/LICENSE",
                "SynOP/Source/ThirdParty/SynOPFFI/Include/synop/synop.hpp",
                "SynOP/Source/ThirdParty/SynOPFFI/Include/synop_abi.h",
            ):
                if req not in ue5_names:
                    raise AssertionError(f"Dry-run missing UE5 entry: {req}")
            unity_names = {e.arcname for e in unity_entries}
            for req in ("package/package.json", "package/README.md", "package/LICENSE"):
                if req not in unity_names:
                    raise AssertionError(f"Dry-run missing Unity entry: {req}")
            print("[DRY-RUN VERIFY OK] All pre-flight packaging invariants satisfied.")
        return 0

    ue5_art = write_deterministic_zip(ue5_zip_path, ue5_entries)
    unity_art = write_deterministic_tgz(unity_tgz_path, unity_entries)

    if args.verify:
        verify_ue5_zip(ue5_art.path, version, native_libs)
        verify_unity_tgz(unity_art.path, version, repo_root, native_libs, managed_dll)

    print(f"[PACKAGED] SynOP Game Engine Release Artifacts (version={version})")
    for art in (ue5_art, unity_art):
        print(
            f"  - {art.name}\n"
            f"      path:    {art.path}\n"
            f"      members: {art.member_count}\n"
            f"      size:    {art.size_bytes} bytes\n"
            f"      sha256:  {art.sha256}"
        )
    if args.verify:
        print("[VERIFY OK] Both UE5 plugin ZIP and Unity UPM TGZ passed integrity checks.")

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
