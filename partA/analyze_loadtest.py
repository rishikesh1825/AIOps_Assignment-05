"""analyze_loadtest.py -- turn load_test.py JSON output into report tables (Module 4, Part A3).

    python partA/analyze_loadtest.py partA/loadtest_results.json --slo 80
    python partA/analyze_loadtest.py partA/loadtest_results.json partA/loadtest_workers2.json --slo 80
    python partA/analyze_loadtest.py --batch partA/batch1.json partA/batch100.json

Little's Law (closed loop, no think time): N = X * W  ->  predicted W = N / X.
If the measured mean latency tracks N/X while X stays flat, the server is saturated:
extra concurrency only adds queueing time, not throughput.
"""
import argparse
import json
import re


def table(path, slo):
    rows = json.load(open(path))
    print(f"\n### {path}\n")
    print("| concurrency N | requests | throughput X (rps) | p50 ms | p95 ms | p99 ms | errors "
          "| Little W=N/X (ms) | X gain vs prev | p95 <= SLO? |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    prev, best = None, None
    for r in rows:
        n, x = r["concurrency"], r["rps"]
        w = 1000 * n / x if x else float("nan")
        gain = f"{x / prev:.2f}x" if prev else "-"
        ok = r["p95_ms"] <= slo and r["errors"] == 0
        if ok and (best is None or x > best["rps"]):
            best = r
        print(f"| {n} | {r['requests']} | {x} | {r['p50_ms']} | {r['p95_ms']} | {r['p99_ms']} | "
              f"{r['errors']} | {w:.1f} | {gain} | {'yes' if ok else 'NO'} |")
        prev = x
    if best:
        print(f"\nCapacity under SLO p95 <= {slo} ms: {best['rps']} rps "
              f"(at concurrency {best['concurrency']}, p95 {best['p95_ms']} ms)")
    else:
        print(f"\nNo level meets p95 <= {slo} ms")
    return rows


def batch(paths):
    """Batch size is read from the file name, e.g. batch1.json / batch100.json."""
    print("\n| batch | requests/s | rows/s | p50 ms/request | p50 ms/row | mean ms/row = 1000/(rows/s) |")
    print("|---|---|---|---|---|---|")
    for p in paths:
        r = json.load(open(p))[0]
        b = int(re.search(r"batch(\d+)", p).group(1))
        rows_s = r["rps"] * b
        print(f"| {b} | {r['rps']} | {rows_s:.0f} | {r['p50_ms']} | {r['p50_ms'] / b:.3f} | {1000 / rows_s:.3f} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--slo", type=float, default=80.0)
    ap.add_argument("--batch", action="store_true", help="files are batch-size runs (batch1 first)")
    a = ap.parse_args()
    if a.batch:
        batch(a.files)
    else:
        for f in a.files:
            table(f, a.slo)
