"""Fast multi-threaded HTTP Range downloader for the official Netflix Prize archive.

Resumes from any existing partial prefix and fetches remaining byte ranges in
parallel across worker threads, then verifies exact Content-Length.
"""

from __future__ import annotations

import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from src.utils.tracking import PROJECT_ROOT, get_logger

DEFAULT_URL = "https://archive.org/download/nf_prize_dataset.tar/nf_prize_dataset.tar.gz"
EXPECTED_BYTES = 697_552_028


def _resolve_final_url(url: str) -> tuple[str, int]:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "netflix-rmse-research/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        final_url = resp.geturl()
        size = int(resp.headers.get("Content-Length", EXPECTED_BYTES))
    return final_url, size


def _download_chunk(url: str, start: int, end: int, part_path: Path, retries: int = 6) -> int:
    expected = end - start + 1
    if part_path.exists() and part_path.stat().st_size == expected:
        return expected

    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "Range": f"bytes={start}-{end}",
                    "User-Agent": "netflix-rmse-research/1.0",
                },
            )
            with urllib.request.urlopen(req, timeout=60) as resp, part_path.open("wb") as out:
                got = 0
                while True:
                    buf = resp.read(262_144)
                    if not buf:
                        break
                    out.write(buf)
                    got += len(buf)
            if got == expected:
                return got
        except Exception:
            if attempt == retries:
                raise
            time.sleep(min(2 * attempt, 10))
    raise RuntimeError(f"Failed chunk {start}-{end}")


def download_netflix_archive(
    dest: Path | None = None,
    url: str = DEFAULT_URL,
    n_workers: int = 10,
    chunk_mb: int = 16,
) -> Path:
    dest = dest or (PROJECT_ROOT / "data/raw/nf_prize_dataset.tar.gz")
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger = get_logger("downloader", PROJECT_ROOT / "logs/download.log")

    final_url, total_size = _resolve_final_url(url)
    if dest.exists() and dest.stat().st_size == total_size:
        logger.info("Archive already complete: %s (%d bytes)", dest, total_size)
        return dest

    existing_size = dest.stat().st_size if dest.exists() else 0
    if existing_size > total_size:
        dest.unlink()
        existing_size = 0

    logger.info(
        "Parallel download (%d workers) -> %s | existing=%.1f MB / %.1f MB",
        n_workers,
        dest,
        existing_size / 1e6,
        total_size / 1e6,
    )

    parts_dir = dest.parent / ".parts"
    parts_dir.mkdir(exist_ok=True)
    chunk_bytes = chunk_mb * 1024 * 1024

    ranges: list[tuple[int, int, Path]] = []
    cur = existing_size
    idx = 0
    while cur < total_size:
        end = min(cur + chunk_bytes - 1, total_size - 1)
        ranges.append((cur, end, parts_dir / f"part_{idx:04d}.bin"))
        cur = end + 1
        idx += 1

    t0 = time.perf_counter()
    done_bytes = existing_size
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = {
            pool.submit(_download_chunk, final_url, s, e, p): (s, e, p)
            for s, e, p in ranges
        }
        for fut in as_completed(futs):
            got = fut.result()
            done_bytes += got
            dt = max(time.perf_counter() - t0, 1e-3)
            speed_mb = (done_bytes - existing_size) / 1e6 / dt
            logger.info(
                "  Progress: %.1f / %.1f MB (%.1f%%) | %.2f MB/s",
                done_bytes / 1e6,
                total_size / 1e6,
                100.0 * done_bytes / total_size,
                speed_mb,
            )

    logger.info("Concatenating %d parts onto %s ...", len(ranges), dest)
    mode = "ab" if existing_size > 0 else "wb"
    with dest.open(mode) as out:
        for _, _, p in ranges:
            with p.open("rb") as inp:
                while True:
                    buf = inp.read(4 * 1024 * 1024)
                    if not buf:
                        break
                    out.write(buf)
            p.unlink()
    try:
        parts_dir.rmdir()
    except OSError:
        pass

    final_sz = dest.stat().st_size
    assert final_sz == total_size, f"Size mismatch: {final_sz} != {total_size}"
    logger.info("Download verified: %s (%d bytes) in %.1fs", dest, final_sz, time.perf_counter() - t0)
    return dest


if __name__ == "__main__":
    download_netflix_archive()
