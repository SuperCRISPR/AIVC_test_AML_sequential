"""Runtime validation utility for Phase 1 deployment.

Usage:
    python check_runtime.py --output-dir <dir> --require-gpu false

Inputs:
    --output-dir: Directory where the runtime report files are written.
    --require-gpu: Whether CUDA availability is mandatory.

Outputs:
    - runtime_report.json: machine-readable runtime summary.
    - runtime_report.txt: human-readable runtime summary.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(description="Validate Phase 1 runtime state.")
    parser.add_argument("--output-dir", required=True, help="Directory for runtime reports.")
    parser.add_argument(
        "--require-gpu",
        default="false",
        choices=("true", "false"),
        help="Whether CUDA must be available.",
    )
    return parser.parse_args()


def safe_version(module_name: str) -> str:
    """Return a package version string when the module can be imported.

    Args:
        module_name: Importable module name.

    Returns:
        str: Detected version string or an error description.
    """
    try:
        module = __import__(module_name)
        return getattr(module, "__version__", "unknown")
    except Exception as exc:  # pragma: no cover - defensive reporting
        return f"import_failed: {exc}"


def build_report() -> dict:
    """Collect runtime metadata for the active Python environment.

    Returns:
        dict: Runtime summary.
    """
    import torch

    cuda_available = bool(torch.cuda.is_available())
    device_count = int(torch.cuda.device_count()) if cuda_available else 0
    device_name = torch.cuda.get_device_name(0) if cuda_available and device_count > 0 else None

    return {
        "python_version": sys.version,
        "platform": platform.platform(),
        "packages": {
            "torch": safe_version("torch"),
            "scgpt": safe_version("scgpt"),
            "scanpy": safe_version("scanpy"),
            "anndata": safe_version("anndata"),
            "numpy": safe_version("numpy"),
            "pandas": safe_version("pandas"),
            "scipy": safe_version("scipy"),
            "sklearn": safe_version("sklearn"),
        },
        "cuda": {
            "available": cuda_available,
            "device_count": device_count,
            "device_name": device_name,
            "torch_cuda_version": getattr(torch.version, "cuda", None),
        },
    }


def write_reports(report: dict, output_dir: Path) -> None:
    """Write runtime reports to disk.

    Args:
        report: Runtime report content.
        output_dir: Target directory for the report files.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "runtime_report.json"
    text_path = output_dir / "runtime_report.txt"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    summary_lines = [
        f"Python: {report['python_version'].split()[0]}",
        f"Platform: {report['platform']}",
        f"CUDA available: {report['cuda']['available']}",
        f"CUDA device count: {report['cuda']['device_count']}",
        f"CUDA device name: {report['cuda']['device_name']}",
    ]
    for package_name, package_version in report["packages"].items():
        summary_lines.append(f"{package_name}: {package_version}")

    text_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")


def main() -> int:
    """Run runtime validation and write reports.

    Returns:
        int: Process exit code.
    """
    args = parse_args()
    require_gpu = args.require_gpu == "true"
    output_dir = Path(args.output_dir)

    report = build_report()
    write_reports(report, output_dir)

    if require_gpu and not report["cuda"]["available"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
