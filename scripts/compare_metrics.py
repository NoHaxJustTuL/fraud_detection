"""Compare two reports/metrics directories (original vs regenerated), numeric leaf by numeric leaf.

Usage: python scripts/compare_metrics.py ORIGINAL_DIR REGENERATED_DIR [--top N]

Used by scripts/clean_check.sh after `make all` in a copied tree. Wall-clock fields (timestamps, seconds,
latencies, throughput) are skipped. Run reports (run_*.json) also differ by design: audit selection hashes the
run id and latencies are measurements. Informational only: the exit status is 0 unless a directory is missing.
Standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

VOLATILE = re.compile(
    r"(^|\.)(generated_at|created_at|evaluated_at|decided_at|opened_at|closed_at|started_at|finished_at|at|"
    r"seconds|runtime_s|compute_s|grid_seconds|wall_s|elapsed_s|latency|throughput|lag|environment|server|sse|"
    r"hub|writer|timings?|[a-z_]*_ms|[a-z_]*_tps|tps|run_id|boot_id)(\.|$|\[)"
)
RUN_SPECIFIC = re.compile(r"^run_.*\.json$|^audit_sampling.*\.json$|^loadtest.*\.json$")


def leaves(obj: object, prefix: str = "") -> dict[str, float]:
    """Numeric (and boolean) leaves of a JSON value, keyed by dotted path."""
    out: dict[str, float] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(leaves(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(leaves(v, f"{prefix}[{i}]"))
    elif isinstance(obj, bool):
        out[prefix] = float(obj)
    elif isinstance(obj, (int, float)):
        out[prefix] = float(obj)
    return out


def rel_diff(a: float, b: float) -> float:
    if a == b or (math.isnan(a) and math.isnan(b)):
        return 0.0
    return abs(a - b) / max(abs(a), abs(b), 1e-12)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("original", type=Path)
    ap.add_argument("regenerated", type=Path)
    ap.add_argument("--top", type=int, default=3, help="largest differences to show per file (default 3)")
    args = ap.parse_args(argv)
    if not args.original.is_dir() or not args.regenerated.is_dir():
        print(f"missing directory: {args.original} or {args.regenerated}")
        return 2
    names = sorted({p.name for p in args.original.glob("*.json")} | {p.name for p in args.regenerated.glob("*.json")})
    print(f"  {'file':<26} {'compared':>9} {'identical':>9} {'|rel diff| <= 1e-9':>18} {'max rel diff':>13}")
    for name in names:
        a_path, b_path = args.original / name, args.regenerated / name
        if not a_path.is_file() or not b_path.is_file():
            print(f"  {name:<26} only in {'the regenerated' if b_path.is_file() else 'the original'} directory")
            continue
        a = {k: v for k, v in leaves(json.loads(a_path.read_text())).items() if not VOLATILE.search(k)}
        b = {k: v for k, v in leaves(json.loads(b_path.read_text())).items() if not VOLATILE.search(k)}
        common = sorted(set(a) & set(b))
        diffs = sorted(((rel_diff(a[k], b[k]), k) for k in common), reverse=True)
        same = sum(1 for d, _ in diffs if d == 0.0)
        close = sum(1 for d, _ in diffs if d <= 1e-9)
        worst = diffs[0][0] if diffs else 0.0
        tag = "  (run-specific: differences expected)" if RUN_SPECIFIC.match(name) else ""
        only = len(set(a) ^ set(b))
        extra = f", {only} keys in one file only" if only else ""
        print(f"  {name:<26} {len(common):>9} {same:>9} {close:>18} {worst:>13.3g}{tag}{extra}")
        for d, k in diffs[: args.top]:
            if d > 1e-9:
                print(f"      {k}: {a[k]:.6g} -> {b[k]:.6g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
