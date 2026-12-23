#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Sequential-read throughput of a large file with 1..N threads of positioned reads.

Decides whether the streaming extractor should read its plane blocks in parallel. Each thread
count reads its own disjoint, previously unread span of the file (so the page cache cannot serve
it), in ``--block`` MiB preads, and drops that span's cache afterwards (POSIX_FADV_DONTNEED).

    python benchmarks/io/pread_threads.py <big file> [--threads 1,4,8,16] [--gib 4] [--block 64]
"""
import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor


def read_span(fd, start, nbytes, block):
    buf = bytearray(block)
    mv = memoryview(buf)
    pos, end = start, start + nbytes
    while pos < end:
        n = os.preadv(fd, [mv[:min(block, end - pos)]], pos)
        if n <= 0:
            break
        pos += n
    if hasattr(os, "posix_fadvise"):
        os.posix_fadvise(fd, start, nbytes, os.POSIX_FADV_DONTNEED)
    return pos - start


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path")
    ap.add_argument("--threads", default="1,4,8,16")
    ap.add_argument("--gib", type=float, default=4.0, help="bytes read per thread count")
    ap.add_argument("--block", type=int, default=64, help="MiB per pread")
    a = ap.parse_args()
    size = os.path.getsize(a.path)
    per = int(a.gib * 2**30)
    block = a.block * 2**20
    counts = [int(x) for x in a.threads.split(",")]
    if per * len(counts) > size:
        raise SystemExit(f"file too small: {size} B for {len(counts)} x {per} B")
    fd = os.open(a.path, os.O_RDONLY)
    print(f"| threads | GiB | s | MB/s |  ({os.path.basename(a.path)}, {a.block} MiB preads)")
    print("|---|---|---|---|")
    try:
        for k, nt in enumerate(counts):
            base = k * per
            chunk = per // nt
            t = time.perf_counter()
            with ThreadPoolExecutor(nt) as ex:
                got = sum(ex.map(lambda j: read_span(fd, base + j * chunk, chunk, block), range(nt)))
            dt = time.perf_counter() - t
            print(f"| {nt} | {got / 2**30:.2f} | {dt:.1f} | {got / 1e6 / dt:.0f} |", flush=True)
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
