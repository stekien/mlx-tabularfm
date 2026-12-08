"""Export official upstream checkpoints into ready-to-upload Hugging Face MLX bundles.

Supports:
- `--family kumo`: exports `nvidia/Kumo-Tabular` (`v1.0.0`, OpenMDW-1.1) -> `Kumo-Tabular-mlx`
- `--family tabicl`: exports `jingang/TabICL` (`v2`, BSD-3-Clause) -> `TabICLv2-mlx`

Usage:
    python scripts/export_hf_bundle.py --family kumo --out-dir /tmp/hf_kumo_bundle --dtype float16
    hf upload <your-username>/Kumo-Tabular-mlx /tmp/hf_kumo_bundle . --repo-type model --private

    python scripts/export_hf_bundle.py --family tabicl --out-dir /tmp/hf_tabicl_bundle --dtype float16
    hf upload <your-username>/TabICLv2-mlx /tmp/hf_tabicl_bundle . --repo-type model --private
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import struct
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from mlx_tabularfm.models.kumo.model import KUMO_CONFIGS
from mlx_tabularfm.models.kumo.weights import NVIDIA_REPO, NVIDIA_REVISION, convert_pt_to_safetensors
from mlx_tabularfm.models.tabicl.model import TABICL_CONFIGS
from mlx_tabularfm.models.tabicl.weights import (
    TABICL_CKPT_FILES,
    TABICL_UPSTREAM_REPO,
    convert_tabicl_ckpt_to_safetensors,
)

BSD3_TABICL_LICENSE = """BSD 3-Clause License

Copyright (c) 2025, Soda team @ Inria

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""


_ALLOWED_EXTENSIONS = {".safetensors", ".json", ".md", ".txt", ".png", ".svg"}
_SECRET_PATTERNS = (
    (re.compile(r"\bhf_[A-Za-z0-9]{10,}\b"), "Hugging Face access token"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"), "GitHub access token"),
    (re.compile(r"/Users/[^\s\"'`]+"), "local macOS home path"),
    (re.compile(r"/home/[^\s\"'`]+"), "local Linux home path"),
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_safetensors_header(path: Path) -> None:
    """Confirm file has a valid safetensors JSON header (never a disguised pickle/ZIP)."""
    size = path.stat().st_size
    with path.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) < 8:
            raise RuntimeError(f"Security audit failed: {path.name!r} is truncated.")
        header_len = struct.unpack("<Q", prefix)[0]
        if header_len == 0 or header_len > 100 * 1024 * 1024 or 8 + header_len > size:
            raise RuntimeError(f"Security audit failed: {path.name!r} has an invalid safetensors header length.")
        header = json.loads(f.read(header_len).decode("utf-8"))
        if not isinstance(header, dict) or not header:
            raise RuntimeError(f"Security audit failed: {path.name!r} header is not a valid JSON tensor map.")


def _write_sha256sums(out_dir: Path) -> Path:
    lines = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_dir() or p.name == "SHA256SUMS.txt":
            continue
        rel = p.relative_to(out_dir).as_posix()
        digest = _sha256_file(p)
        lines.append(f"{digest}  {rel}")
    sums_path = out_dir / "SHA256SUMS.txt"
    sums_path.write_text("\n".join(lines) + "\n")
    return sums_path


def _audit_bundle(out_dir: Path) -> None:
    """Verify bundle contains required metadata/license, zero executable/pickle files, zero secrets, and zero local paths."""
    for req in ("LICENSE", "README.md", "config.json", "SHA256SUMS.txt"):
        if not (out_dir / req).is_file():
            raise RuntimeError(f"Security/compliance audit failed: required file {req!r} is missing from bundle.")
    checked = 0
    for p in sorted(out_dir.rglob("*")):
        if p.is_dir():
            continue
        rel = p.relative_to(out_dir).as_posix()
        if p.name.startswith("."):
            raise RuntimeError(f"Security audit failed: hidden file {rel!r} is not allowed in HF bundle.")
        if p.suffix == "" and p.name != "LICENSE":
            raise RuntimeError(f"Security audit failed: unexpected extensionless file {rel!r}.")
        if p.suffix != "" and p.suffix.lower() not in _ALLOWED_EXTENSIONS:
            raise RuntimeError(
                f"Security audit failed: disallowed file type {rel!r} (only safetensors/docs/manifests allowed)."
            )
        if p.suffix.lower() == ".safetensors":
            _verify_safetensors_header(p)
        if p.suffix.lower() in {".md", ".json", ".txt"} or p.name == "LICENSE":
            text = p.read_text(encoding="utf-8")
            for pat, desc in _SECRET_PATTERNS:
                if pat.search(text):
                    raise RuntimeError(f"Security audit failed: detected {desc} in {rel!r}.")
        checked += 1
    print(f"Security audit PASSED ({checked} files: verified safetensors headers, 0 pickle/code files, 0 secrets/paths).")


def _copy_readme(src: Path, dst: Path, hf_user: str | None) -> None:
    text = src.read_text(encoding="utf-8")
    if hf_user:
        text = text.replace("<your-username>", hf_user)
    dst.write_text(text, encoding="utf-8")


def _export_kumo(args: argparse.Namespace, out_dir: Path) -> None:
    try:
        upstream_license = Path(
            hf_hub_download(NVIDIA_REPO, "LICENSE", revision=NVIDIA_REVISION, local_files_only=args.local_files_only)
        )
        shutil.copyfile(upstream_license, out_dir / "LICENSE")
        print(f"Copied official OpenMDW-1.1 LICENSE -> {out_dir / 'LICENSE'}")
    except Exception as exc:
        print(f"Warning: could not download upstream LICENSE automatically ({exc}); copy OpenMDW-1.1 manually.")

    hf_readme = _ROOT / "mlx_tabularfm" / "models" / "kumo" / "HF_README.md"
    if hf_readme.exists():
        _copy_readme(hf_readme, out_dir / "README.md", args.hf_user)
        print(f"Copied model card -> {out_dir / 'README.md'}")

    pareto_png = _ROOT / "assets" / "tabarena_pareto.png"
    if pareto_png.exists():
        shutil.copyfile(pareto_png, out_dir / "tabarena_pareto.png")
        print(f"Copied Pareto chart -> {out_dir / 'tabarena_pareto.png'}")

    files_map: dict[str, dict[str, object]] = {}
    for size in args.sizes:
        for task in args.tasks:
            stem = "classifier" if task == "classification" else "regressor"
            src_rel = f"{size}/{stem}.pt"
            dst_rel = f"{size}/{stem}.safetensors"
            print(f"Resolving {NVIDIA_REPO}@{NVIDIA_REVISION}:{src_rel} ...")
            pt_path = Path(
                hf_hub_download(NVIDIA_REPO, src_rel, revision=NVIDIA_REVISION, local_files_only=args.local_files_only)
            )
            source_digest = _sha256_file(pt_path)
            out_path = convert_pt_to_safetensors(
                pt_path,
                out_dir / dst_rel,
                dtype=args.dtype,
                remap_for_mlx=True,
                metadata={"size": size, "task": task, "source_sha256": source_digest},
            )
            mb = out_path.stat().st_size / (1024 ** 2)
            digest = _sha256_file(out_path)
            files_map[dst_rel] = {
                "size": size,
                "task": task,
                "dtype": args.dtype,
                "size_mib": round(mb, 2),
                "sha256": digest,
                "source_file": src_rel,
                "source_sha256": source_digest,
            }
            print(f"  -> {dst_rel} ({mb:.1f} MiB, sha256={digest[:12]}...)")

    manifest = {
        "format": "mlx-safetensors",
        "package": "mlx-tabularfm",
        "model_family": "kumo-tabular",
        "source_repo": NVIDIA_REPO,
        "source_revision": NVIDIA_REVISION,
        "license": "OpenMDW-1.1",
        "dtype": args.dtype,
        "configs": {s: KUMO_CONFIGS[s] for s in args.sizes},
        "files": files_map,
    }
    (out_dir / "config.json").write_text(json.dumps(manifest, indent=2) + "\n")
    _write_sha256sums(out_dir)
    _audit_bundle(out_dir)
    owner = args.hf_user or "<your-username>"
    print(f"\nExport complete -> {out_dir.resolve()}")
    print(f"Next step: hf upload {owner}/Kumo-Tabular-mlx {out_dir} . --repo-type model --private")


def _export_tabicl(args: argparse.Namespace, out_dir: Path) -> None:
    (out_dir / "LICENSE").write_text(BSD3_TABICL_LICENSE)
    print(f"Wrote BSD-3-Clause LICENSE -> {out_dir / 'LICENSE'}")

    hf_readme = _ROOT / "mlx_tabularfm" / "models" / "tabicl" / "HF_README.md"
    if hf_readme.exists():
        _copy_readme(hf_readme, out_dir / "README.md", args.hf_user)
        print(f"Copied model card -> {out_dir / 'README.md'}")

    files_map: dict[str, dict[str, object]] = {}
    for task in args.tasks:
        stem = "classifier" if task == "classification" else "regressor"
        src_file = TABICL_CKPT_FILES[task]
        dst_rel = f"{stem}.safetensors"
        print(f"Resolving {TABICL_UPSTREAM_REPO}:{src_file} ...")
        ckpt_path = Path(
            hf_hub_download(TABICL_UPSTREAM_REPO, src_file, local_files_only=args.local_files_only)
        )
        source_digest = _sha256_file(ckpt_path)
        out_path = convert_tabicl_ckpt_to_safetensors(
            ckpt_path,
            out_dir / dst_rel,
            dtype=args.dtype,
            remap_for_mlx=True,
            metadata={"task": task, "source_file": src_file, "source_sha256": source_digest},
        )
        mb = out_path.stat().st_size / (1024 ** 2)
        digest = _sha256_file(out_path)
        files_map[dst_rel] = {
            "task": task,
            "dtype": args.dtype,
            "size_mib": round(mb, 2),
            "sha256": digest,
            "source_file": src_file,
            "source_sha256": source_digest,
        }
        print(f"  -> {dst_rel} ({mb:.1f} MiB, sha256={digest[:12]}...)")

    manifest = {
        "format": "mlx-safetensors",
        "package": "mlx-tabularfm",
        "model_family": "tabicl-v2",
        "source_repo": TABICL_UPSTREAM_REPO,
        "license": "BSD-3-Clause",
        "dtype": args.dtype,
        "configs": {t: TABICL_CONFIGS[t] for t in args.tasks},
        "files": files_map,
    }
    (out_dir / "config.json").write_text(json.dumps(manifest, indent=2) + "\n")
    _write_sha256sums(out_dir)
    _audit_bundle(out_dir)
    owner = args.hf_user or "<your-username>"
    print(f"\nExport complete -> {out_dir.resolve()}")
    print(f"Next step: hf upload {owner}/TabICLv2-mlx {out_dir} . --repo-type model --private")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", choices=["kumo", "tabicl"], default="kumo")
    p.add_argument("--out-dir", default="hf_bundle", help="Output directory ready for `hf upload`")
    p.add_argument("--sizes", nargs="+", choices=["small", "medium", "large"], default=["small", "medium", "large"])
    p.add_argument("--tasks", nargs="+", choices=["regression", "classification"], default=["regression", "classification"])
    p.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    p.add_argument("--hf-user", default=None, help="Optional HF username/org to substitute in README.md")
    p.add_argument(
        "--local-files-only",
        action="store_true",
        help="Require upstream checkpoints to already exist in the local HF cache (zero network).",
    )
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.family == "kumo":
        _export_kumo(args, out_dir)
    else:
        _export_tabicl(args, out_dir)


if __name__ == "__main__":
    main()
