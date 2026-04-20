"""Download Phase 2 GEO archives and write download manifests.

Inputs:
    Dataset specifications from `phase2_common.DATASET_SPECS`.

Outputs:
    GEO raw archives in `Phase_2/artifacts/raw/` and download manifests in
    `Phase_2/artifacts/manifests/`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import requests

from phase2_common import DATASET_SPECS, MANIFEST_ROOT, append_log, ensure_phase_directories, sha256sum, write_csv, write_json


def fetch_content_length(url: str, timeout: int = 30) -> int:
    """Fetch the expected content length from the remote endpoint.

    Inputs:
        url: Remote archive URL.
        timeout: Request timeout in seconds.

    Outputs:
        int: Remote content length in bytes, or `-1` if unavailable.
    """
    response = requests.head(url, allow_redirects=True, timeout=timeout)
    response.raise_for_status()
    header_value = response.headers.get("Content-Length")
    return int(header_value) if header_value is not None else -1


def stream_download(url: str, destination: Path, timeout: int = 60) -> None:
    """Download a file with resume support.

    Inputs:
        url: Remote file URL.
        destination: Output path.
        timeout: Request timeout in seconds.

    Outputs:
        None. Writes the downloaded file to disk.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    existing_size = destination.stat().st_size if destination.exists() else 0
    headers = {}
    mode = "wb"
    if existing_size > 0:
        headers["Range"] = f"bytes={existing_size}-"
        mode = "ab"

    with requests.get(url, stream=True, timeout=timeout, headers=headers) as response:
        if response.status_code == 416:
            return
        if response.status_code == 200 and existing_size > 0:
            mode = "wb"
        response.raise_for_status()
        with destination.open(mode, buffering=1024 * 1024) as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)


def download_all(force: bool = False) -> list[dict]:
    """Download all Phase 2 dataset archives.

    Inputs:
        force: Whether to redownload even if the local file matches the expected size.

    Outputs:
        list[dict]: Download manifest rows.
    """
    ensure_phase_directories()
    manifest_rows: list[dict] = []

    for spec in DATASET_SPECS:
        remote_bytes = fetch_content_length(spec.url)
        local_exists = spec.archive_path.exists()
        local_bytes = spec.archive_path.stat().st_size if local_exists else 0
        should_download = force or (not local_exists) or (local_bytes != remote_bytes)

        if should_download:
            append_log("Tested&Ran", f"Downloading archive for {spec.dataset_id} from {spec.url}.")
            stream_download(spec.url, spec.archive_path)

        actual_bytes = spec.archive_path.stat().st_size if spec.archive_path.exists() else 0
        sha256 = sha256sum(spec.archive_path) if spec.archive_path.exists() else "missing"
        status = "downloaded" if actual_bytes == remote_bytes else "size_mismatch"
        manifest_rows.append(
            {
                "dataset_id": spec.dataset_id,
                "url": spec.url,
                "expected_bytes": remote_bytes,
                "configured_expected_bytes": spec.expected_bytes,
                "actual_bytes": actual_bytes,
                "sha256": sha256,
                "status": status,
                "archive_path": str(spec.archive_path),
            }
        )

    write_csv(MANIFEST_ROOT / "download_manifest.csv", manifest_rows)
    write_json(MANIFEST_ROOT / "download_manifest.json", manifest_rows)
    append_log("Tested&Ran", "Completed Phase 2 archive download pass and wrote download manifests.")
    return manifest_rows


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Outputs:
        argparse.Namespace: Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(description="Download Phase 2 GEO archives.")
    parser.add_argument("--force", action="store_true", help="Redownload all archives.")
    return parser.parse_args()


def main() -> int:
    """Entry point for Phase 2 downloads.

    Outputs:
        int: Process exit code.
    """
    args = parse_args()
    rows = download_all(force=args.force)
    return 0 if all(row["status"] != "size_mismatch" for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
