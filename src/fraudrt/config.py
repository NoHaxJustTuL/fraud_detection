"""Configuration: ``configs/default.toml`` loaded with stdlib ``tomllib`` into frozen dataclasses.

CLI flags override values via :func:`load_config` ``overrides`` (dotted keys, e.g. ``{"server.port": 8001}``).
Relative paths are resolved against the project root, which is the parent of the ``configs/`` directory
holding the config file (or ``$FRAUDRT_ROOT``, or the current directory when no file is found).
"""

from __future__ import annotations

import dataclasses
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

DATASETS: tuple[str, ...] = ("ulb", "zenodo_v7")
DATASET_ALIASES: Mapping[str, str] = MappingProxyType(
    {"ulb": "ulb", "zenodo": "zenodo_v7", "zenodo_v7": "zenodo_v7", "zenodo-v7": "zenodo_v7"}
)


def canonical_dataset(name: str) -> str:
    """Map a user-supplied dataset name (``ulb``, ``zenodo``, ``zenodo_v7``) to its canonical form."""
    try:
        return DATASET_ALIASES[name.strip().lower()]
    except KeyError:
        raise ValueError(f"unknown dataset {name!r}; expected one of {sorted(DATASET_ALIASES)}") from None


def _frozen_map(d: Mapping[str, Any] | None) -> Mapping[str, Any]:
    return MappingProxyType(dict(d or {}))


@dataclass(frozen=True)
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    model: str = "zenodo_v7-latest"
    timeout_graceful_shutdown: int = 3


@dataclass(frozen=True)
class PathsConfig:
    raw: Path = Path("data/raw")
    processed: Path = Path("data/processed")
    models: Path = Path("models")
    db: Path = Path("var/fraudrt.sqlite")
    reports: Path = Path("reports")

    @property
    def metrics(self) -> Path:
        return self.reports / "metrics"

    @property
    def figures(self) -> Path:
        return self.reports / "figures"


@dataclass(frozen=True)
class AuditConfig:
    base_rate: Mapping[str, float] = field(
        default_factory=lambda: _frozen_map({"ulb": 0.0001, "zenodo_v7": 0.002})
    )
    near_miss_rate: float = 0.05
    near_miss_frac: float = 0.25

    def base_rate_for(self, dataset: str) -> float:
        return float(self.base_rate[canonical_dataset(dataset)])


@dataclass(frozen=True)
class ReplayConfig:
    speed: Mapping[str, float] = field(default_factory=lambda: _frozen_map({"zenodo_v7": 720, "ulb": 60}))
    batch_max: int = 200
    batch_interval_ms: int = 100
    oracle_delay_event_s: float = 1800

    def speed_for(self, dataset: str) -> float:
        return float(self.speed[canonical_dataset(dataset)])


@dataclass(frozen=True)
class MonitorConfig:
    window_n: int = 1000
    min_n_alarm: int = 200
    psi_warn: float = 0.10
    psi_alarm: float = 0.25
    poisson_p: float = 1e-3
    snapshot_s: float = 5
    latency_samples: int = 10_000


@dataclass(frozen=True)
class WriterConfig:
    max_batch: int = 1000
    flush_ms: int = 20
    queue_max: int = 100_000
    fail_closed_frac: float = 0.8


@dataclass(frozen=True)
class SseConfig:
    ring: int = 2000
    client_queue: int = 1000
    tx_rate: float = 10


@dataclass(frozen=True)
class Config:
    root: Path = field(default_factory=Path.cwd)
    server: ServerConfig = field(default_factory=ServerConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    audit: AuditConfig = field(default_factory=AuditConfig)
    replay: ReplayConfig = field(default_factory=ReplayConfig)
    monitor: MonitorConfig = field(default_factory=MonitorConfig)
    writer: WriterConfig = field(default_factory=WriterConfig)
    sse: SseConfig = field(default_factory=SseConfig)
    source: Path | None = None

    def replace(self, **sections: Any) -> "Config":
        return dataclasses.replace(self, **sections)

    def rel(self, path: str | Path) -> str:
        """``path`` as stored in committed reports: relative to the project root when it lies inside it."""
        p, root = Path(path).resolve(), Path(self.root).resolve()
        return p.relative_to(root).as_posix() if p.is_relative_to(root) else str(p)

    def resolve(self, path: str | Path) -> Path:
        """Inverse of :meth:`rel`: a stored path as an absolute one."""
        p = Path(path).expanduser()
        return p if p.is_absolute() else Path(self.root) / p


_SECTIONS: dict[str, type] = {
    "server": ServerConfig,
    "paths": PathsConfig,
    "audit": AuditConfig,
    "replay": ReplayConfig,
    "monitor": MonitorConfig,
    "writer": WriterConfig,
    "sse": SseConfig,
}


def find_project_root(start: Path | None = None) -> Path:
    """Project root: ``$FRAUDRT_ROOT``; else the nearest ancestor of ``start`` (default cwd) holding
    ``configs/default.toml``; else the source checkout this package was installed from (editable install);
    else ``start`` itself."""
    env = os.environ.get("FRAUDRT_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    here = (start or Path.cwd()).resolve()
    for p in (here, *here.parents):
        if (p / "configs" / "default.toml").is_file():
            return p
    checkout = Path(__file__).resolve().parents[2]  # <root>/src/fraudrt/config.py
    if (checkout / "configs" / "default.toml").is_file():
        return checkout
    return here


def _coerce_section(cls: type, raw: Mapping[str, Any], root: Path) -> Any:
    names = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(raw) - set(names)
    if unknown:
        raise ValueError(f"unknown keys in [{cls.__name__}]: {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for key, value in raw.items():
        default = getattr(cls(), key)
        if isinstance(default, Path):
            p = Path(value).expanduser()
            kwargs[key] = p if p.is_absolute() else (root / p)
        elif isinstance(default, Mapping):
            merged = dict(default)
            merged.update({canonical_dataset(k) if k in DATASET_ALIASES else k: v for k, v in dict(value).items()})
            kwargs[key] = _frozen_map(merged)
        elif isinstance(default, bool):
            kwargs[key] = bool(value)
        elif isinstance(default, int) and not isinstance(value, bool):
            kwargs[key] = int(value)
        elif isinstance(default, float):
            kwargs[key] = float(value)
        else:
            kwargs[key] = value
    obj = cls(**kwargs)
    # Resolve default (non-overridden) relative paths against the root as well.
    fixes = {
        f.name: root / getattr(obj, f.name)
        for f in dataclasses.fields(cls)
        if isinstance(getattr(obj, f.name), Path) and not getattr(obj, f.name).is_absolute()
    }
    return dataclasses.replace(obj, **fixes) if fixes else obj


def load_config(path: str | Path | None = None, overrides: Mapping[str, Any] | None = None) -> Config:
    """Load the TOML config (default ``<root>/configs/default.toml``) and apply dotted-key overrides.

    ``overrides`` keys look like ``"server.port"`` or ``"replay.speed.ulb"``; ``None`` values are ignored,
    so argparse defaults of ``None`` can be passed straight through.
    """
    if path is None:
        root = find_project_root()
        path = root / "configs" / "default.toml"
    else:
        path = Path(path).expanduser().resolve()
        root = path.parent.parent if path.parent.name == "configs" else path.parent
    data: dict[str, Any] = {}
    if Path(path).is_file():
        with open(path, "rb") as fh:
            data = tomllib.load(fh)
    unknown = set(data) - set(_SECTIONS)
    if unknown:
        raise ValueError(f"unknown config sections: {sorted(unknown)}")
    for dotted, value in (overrides or {}).items():
        if value is None:
            continue
        parts = dotted.split(".")
        if parts[0] not in _SECTIONS or len(parts) < 2:
            raise ValueError(f"bad override key {dotted!r}")
        node = data.setdefault(parts[0], {})
        for p in parts[1:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    sections = {name: _coerce_section(cls, data.get(name, {}), root) for name, cls in _SECTIONS.items()}
    return Config(root=root, source=Path(path) if Path(path).is_file() else None, **sections)
