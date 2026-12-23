"""``fraudrt data download|prepare|info``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fraudrt.config import Config


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("data", help="download, prepare and inspect the datasets")
    dsub = p.add_subparsers(dest="data_command", metavar="ACTION", required=True)

    d = dsub.add_parser("download", help="download the 5 source files sequentially (md5-verified)")
    d.add_argument("--force", action="store_true", help="re-download even if a verified file exists")
    d.add_argument("--only", nargs="*", default=None, help="only these local filenames")
    d.set_defaults(func=cmd_download)

    pr = dsub.add_parser("prepare", help="write data/processed/*.parquet, the fixture and the examples")
    pr.add_argument("--dataset", action="append", default=None, help="ulb and/or zenodo_v7 (default both)")
    pr.set_defaults(func=cmd_prepare)

    i = dsub.add_parser("info", help="md5 status of raw files and split counts of processed files")
    i.add_argument("--json", action="store_true", help="print JSON")
    i.set_defaults(func=cmd_info)


def cmd_download(args: argparse.Namespace, cfg: Config) -> int:
    from fraudrt.data import sources

    status = sources.download_all(cfg.paths.raw, force=args.force, names=args.only)
    ok = sources.verify_all(cfg.paths.raw)
    for name, (good, msg) in ok.items():
        if args.only and name not in args.only:
            continue
        print(f"{'OK ' if good else 'BAD'}  {name:24s} {msg}  [{status.get(name, '-')}]")
    return 0 if all(g for n, (g, _) in ok.items() if not args.only or n in args.only) else 1


def cmd_prepare(args: argparse.Namespace, cfg: Config) -> int:
    from fraudrt.config import canonical_dataset
    from fraudrt.data import fixtures, loaders
    from fraudrt.data.sources import VerificationError

    datasets = tuple(canonical_dataset(d) for d in (args.dataset or ["ulb", "zenodo_v7"]))
    try:
        manifest = loaders.prepare(cfg, datasets)
    except (FileNotFoundError, VerificationError) as exc:
        print(f"data prepare: {exc}")
        return 1
    for ds, m in manifest.items():
        parts = ", ".join(f"{k} {v['rows']:,}/{v['frauds']}" for k, v in m["splits"].items())
        print(f"{ds:10s} {m['rows']:,} rows / {m['frauds']} frauds  ({parts})  -> {m['file']}")
    written = fixtures.write_fixture_and_examples(cfg)
    for path in written:
        print(f"wrote {Path(path).relative_to(cfg.root) if Path(path).is_relative_to(cfg.root) else path}")
    return 0


def cmd_info(args: argparse.Namespace, cfg: Config) -> int:
    from fraudrt.data import sources
    from fraudrt.data.splits import EXPECTED_COUNTS

    info: dict = {"raw": {}, "processed": {}}
    for name, (good, msg) in sources.verify_all(cfg.paths.raw).items():
        info["raw"][name] = {"ok": good, "status": msg}
    mpath = Path(cfg.paths.processed) / "manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.is_file() else {}
    for ds, want in EXPECTED_COUNTS.items():
        m = manifest.get(ds)
        if not m:
            info["processed"][ds] = {"present": False}
            continue
        got = {k: (v["rows"], v["frauds"]) for k, v in m["splits"].items()}
        path = Path(cfg.paths.processed) / m["file"]
        present = path.is_file()
        info["processed"][ds] = {
            "present": present,
            "md5_ok": present and sources.md5_file(path) == m["md5"],
            "splits": m["splits"],
            "matches_expected": all(tuple(got.get(k, ())) == tuple(v) for k, v in want.items()),
        }
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        print("raw files:")
        for name, r in info["raw"].items():
            print(f"  {'OK ' if r['ok'] else 'BAD'}  {name:24s} {r['status']}")
        print("processed:")
        for ds, r in info["processed"].items():
            if not r.get("present"):
                print(f"  --   {ds:10s} not prepared")
                continue
            parts = "  ".join(f"{k}: {v['rows']:,} / {v['frauds']}" for k, v in r["splits"].items())
            bad = "" if r["md5_ok"] else "  (md5 differs from manifest.json; run `fraudrt data prepare`)"
            print(f"  {'OK ' if r['matches_expected'] and r['md5_ok'] else 'BAD'}  {ds:10s} {parts}{bad}")
    raw_ok = all(r["ok"] for r in info["raw"].values())
    proc_ok = all(r.get("present") and r.get("md5_ok") and r.get("matches_expected")
                  for r in info["processed"].values())
    return 0 if raw_ok and proc_ok else 1
