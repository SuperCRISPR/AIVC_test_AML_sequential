"""Inspect and extract Phase 2 GEO archives.

Inputs:
    Dataset archives from `Phase_2/artifacts/raw/`.

Outputs:
    Archive member manifests in `Phase_2/artifacts/manifests/` and extracted
    contents in `Phase_2/artifacts/extracted/`.
"""

from __future__ import annotations

import argparse
import tarfile

from phase2_common import DATASET_SPECS, MANIFEST_ROOT, append_log, ensure_phase_directories, write_csv, write_json


def inspect_archive(spec, extract: bool = False) -> dict:
    """Inspect one raw GEO archive and optionally extract it.

    Inputs:
        spec: Dataset specification.
        extract: Whether to extract archive contents.

    Outputs:
        dict: Inspection summary for the archive.
    """
    member_rows: list[dict] = []
    format_counts = {
        "mtx": 0,
        "h5": 0,
        "h5ad": 0,
        "tsv": 0,
        "csv": 0,
        "other": 0,
    }

    with tarfile.open(spec.archive_path, "r") as handle:
        members = handle.getmembers()
        for member in members:
            lower_name = member.name.lower()
            if lower_name.endswith((".mtx", ".mtx.gz")):
                format_counts["mtx"] += 1
            elif lower_name.endswith(".h5"):
                format_counts["h5"] += 1
            elif lower_name.endswith(".h5ad"):
                format_counts["h5ad"] += 1
            elif lower_name.endswith((".tsv", ".tsv.gz", ".txt", ".txt.gz")):
                format_counts["tsv"] += 1
            elif lower_name.endswith((".csv", ".csv.gz")):
                format_counts["csv"] += 1
            else:
                format_counts["other"] += 1
            member_rows.append(
                {
                    "dataset_id": spec.dataset_id,
                    "member_name": member.name,
                    "size": member.size,
                    "is_file": member.isfile(),
                }
            )

        if extract:
            spec.extracted_dir.mkdir(parents=True, exist_ok=True)
            handle.extractall(spec.extracted_dir)

    write_csv(MANIFEST_ROOT / f"{spec.dataset_id}_archive_members.csv", member_rows)
    summary = {
        "dataset_id": spec.dataset_id,
        "archive_path": str(spec.archive_path),
        "member_count": len(member_rows),
        "format_counts": format_counts,
        "extracted": extract,
        "extracted_dir": str(spec.extracted_dir),
    }
    write_json(MANIFEST_ROOT / f"{spec.dataset_id}_archive_summary.json", summary)
    return summary


def inspect_all(extract: bool = False) -> list[dict]:
    """Inspect all Phase 2 archives.

    Inputs:
        extract: Whether to extract all archives.

    Outputs:
        list[dict]: Archive inspection summaries.
    """
    ensure_phase_directories()
    summaries = [inspect_archive(spec, extract=extract) for spec in DATASET_SPECS]
    append_log("Tested&Ran", f"Inspected all Phase 2 archives with extract={extract}.")
    return summaries


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Outputs:
        argparse.Namespace: Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(description="Inspect and optionally extract GEO archives.")
    parser.add_argument("--extract", action="store_true", help="Extract all archives.")
    return parser.parse_args()


def main() -> int:
    """Entry point for archive inspection.

    Outputs:
        int: Process exit code.
    """
    args = parse_args()
    inspect_all(extract=args.extract)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
