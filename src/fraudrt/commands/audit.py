"""``fraudrt audit``: README claims vs observed data -> ``reports/metrics/audit.json`` + ``reports/figures/audit_*.png``."""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

from fraudrt.config import Config


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "audit",
        help="audit the Zenodo data against its READMEs and ULB (claims table + supporting checks)",
        description=(
            "Read data/raw (Zenodo v5 + v7 with their READMEs, ULB), judge 19 README claims against the data, "
            "and write reports/metrics/audit.json plus reports/figures/audit_*.png. IP addresses are only counted."
        ),
    )
    p.add_argument("--out", default=None, help="output JSON (default: <reports>/metrics/audit.json)")
    p.add_argument("--figures-dir", default=None, help="figure directory (default: <reports>/figures)")
    p.add_argument("--no-figures", action="store_true", help="skip the PNG figures")
    p.add_argument(
        "--nn-sample",
        type=int,
        default=5000,
        help="Zenodo rows sampled for the nearest-ULB-row distance (0 = all 56,962 rows, ~30 s more)",
    )
    p.add_argument("--seed", type=int, default=42, help="seed for samples and learning-curve draws")
    p.add_argument("--json", action="store_true", help="print the claims as JSON instead of a table")
    p.set_defaults(func=cmd_audit)


def cmd_audit(args: argparse.Namespace, cfg: Config) -> int:
    from fraudrt.data.audit import run_audit
    from fraudrt.data.sources import VerificationError

    try:
        report = run_audit(
            cfg,
            out=args.out,
            figures_dir=args.figures_dir,
            figures=not args.no_figures,
            nn_sample=args.nn_sample,
            seed=args.seed,
        )
    except (FileNotFoundError, VerificationError) as exc:
        print(f"audit: {exc}")
        return 1
    if args.json:
        keys = ("id", "claim", "source", "verdict", "observed")
        print(json.dumps([{k: r[k] for k in keys} for r in report["claims"]], indent=2))
        return 0
    for r in report["claims"]:
        src = "+".join(r["source"]) or "-"
        print(f"{r['id']}  {r['verdict']:<12}  [{src}]  {r['claim']}")
        print(textwrap.indent(textwrap.fill(r["observed"], width=110), " " * 20))
    counts = report["summary"]["verdicts"]
    print(
        f"\n{report['summary']['n_claims']} claims: "
        + ", ".join(f"{n} {v}" for v, n in counts.items())
        + f"  (INCONSISTENT: {', '.join(report['summary']['inconsistent']) or '-'})"
    )
    out = Path(args.out) if args.out else Path(cfg.paths.metrics) / "audit.json"
    print(f"wrote {cfg.rel(out)}")
    for f in report.get("figures", []):
        print(f"wrote {f}")
    print(f"runtime {report['meta']['runtime_s']:.1f} s")
    return 0
