"""``fraudrt`` command-line interface (argparse).

Subcommands are registered by the modules in :mod:`fraudrt.commands`; each exposes
``register(subparsers)`` and sets ``func(args, cfg) -> int`` as the parser default. Command modules
import heavy dependencies (lightgbm, fastapi, ...) lazily inside their handlers so ``fraudrt --help``
and ``fraudrt --version`` stay fast.
"""

from __future__ import annotations

import argparse
import importlib
import logging
import sys
from typing import Sequence

from fraudrt import __version__

COMMAND_MODULES: tuple[str, ...] = (
    "fraudrt.commands.data",  # data download|prepare|info
    "fraudrt.commands.audit",  # audit
    "fraudrt.commands.modeling",  # train, evaluate, transfer, ablate
    "fraudrt.commands.serve",  # serve, feedback export
    "fraudrt.commands.replay",  # replay, record-run, report-run, loadtest
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fraudrt",
        description="Realtime fraud alerting: data, audit, training, serving and replay.",
    )
    parser.add_argument("--version", action="version", version=f"fraudrt {__version__}")
    parser.add_argument("--config", default=None, help="path to a TOML config (default: configs/default.toml)")
    parser.add_argument("-v", "--verbose", action="count", default=0, help="more logging (-v info, -vv debug)")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")
    for name in COMMAND_MODULES:
        importlib.import_module(name).register(sub)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    level = logging.WARNING - 10 * min(args.verbose, 2)
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not getattr(args, "func", None):
        parser.print_help()
        return 2
    from fraudrt.config import load_config

    # A subparser may set_defaults(overrides=fn) where fn(args) -> {"server.port": ..., ...}.
    overrides_fn = getattr(args, "overrides", None)
    cfg = load_config(args.config, overrides=overrides_fn(args) if callable(overrides_fn) else None)
    try:
        rc = args.func(args, cfg)
    except KeyboardInterrupt:
        return 130
    return int(rc or 0)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
