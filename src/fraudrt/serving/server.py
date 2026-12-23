"""Running the app under uvicorn: ``fraudrt serve`` (:func:`serve`) and a thread helper for tests.

* One worker, no reload, ``timeout_graceful_shutdown`` from the config (3 s).
* :class:`FraudServer` is the ``uvicorn.Server`` subclass both use. Open SSE connections block uvicorn's
  graceful shutdown (it waits for every connection to finish its response, then for
  ``timeout_graceful_shutdown``, and only then runs the lifespan shutdown that would end the streams), so
  ``handle_exit`` (Ctrl-C / SIGTERM) schedules ``hub.close_all()`` on the server's event loop, and
  ``shutdown`` closes them once more right before uvicorn stops listening (a client may have reconnected in
  between; the closed hub ends such late streams at once). The DbWriter drains in the lifespan shutdown. A
  second Ctrl-C makes uvicorn skip that graceful step (``force_exit``); the cleanup then runs when asyncio
  cancels the lifespan task, and ``atexit`` hooks (close the run, drain the writer) back it up.
* ``uvicorn.Server.run()`` re-raises a captured SIGINT after the graceful shutdown, so :func:`serve`
  swallows KeyboardInterrupt and returns 0.
* Signals are only captured on the main thread; a server started in a thread
  (:func:`run_server_in_thread`) is stopped by setting ``should_exit`` (:meth:`ServerHandle.stop`). With
  ``port=0`` the bound port is read from ``server.servers[0].sockets``.
"""

from __future__ import annotations

import logging
import socket
import threading
import time
from dataclasses import dataclass
from types import FrameType
from typing import Any

import uvicorn

from fraudrt.config import Config
from fraudrt.serving.app import create_app

log = logging.getLogger(__name__)


def _service_context(app: Any) -> Any:
    """``app.state.ctx`` (the ServiceContext), or None for an app not built by ``create_app``."""
    return getattr(getattr(app, "state", None), "ctx", None)


def close_streams(app: Any) -> None:
    """End all SSE subscriptions of ``app`` from any thread or a signal handler (no-op before startup and after
    the loop stopped): ``hub.close_all`` is scheduled on the app's event loop. Never raises."""
    ctx = _service_context(app)
    loop = getattr(ctx, "loop", None)
    if loop is not None and loop.is_running():
        try:
            loop.call_soon_threadsafe(ctx.hub.close_all)
        except RuntimeError:  # the loop closed in between: nothing left to close
            pass


def bound_port(server: uvicorn.Server) -> int:
    """The TCP port a started server listens on (resolves ``port=0``)."""
    return int(server.servers[0].sockets[0].getsockname()[1])


class FraudServer(uvicorn.Server):
    """uvicorn server that ends the dashboard's SSE streams on exit, so Ctrl-C returns in well under
    ``timeout_graceful_shutdown`` even with the dashboard open (see the module docstring).

    ``announce=True`` prints the dashboard URL (with the real port) once the socket is bound.
    """

    def __init__(self, config: uvicorn.Config, *, announce: bool = False) -> None:
        super().__init__(config)
        self.announce = announce

    @property
    def fastapi_app(self) -> Any:
        """The application passed to ``uvicorn.Config`` (``config.loaded_app`` may wrap it in middleware)."""
        return self.config.app

    def handle_exit(self, sig: int, frame: FrameType | None) -> None:
        """Signal handler (main thread): let uvicorn start its shutdown, then end every SSE stream."""
        super().handle_exit(sig, frame)
        close_streams(self.fastapi_app)

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        """uvicorn startup (lifespan, bind); then print the dashboard URL when ``announce`` is set."""
        await super().startup(sockets=sockets)
        if self.started and self.announce:
            host = self.config.host or "127.0.0.1"
            url_host = f"[{host}]" if ":" in host else host
            print(f"fraudrt dashboard: http://{url_host}:{bound_port(self)}/dashboard/  (Ctrl-C to stop)", flush=True)

    async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
        """End SSE streams (and refuse new ones) on the loop, then uvicorn's graceful shutdown."""
        ctx = _service_context(self.fastapi_app)
        if ctx is not None:
            ctx.hub.close_all()
        await super().shutdown(sockets=sockets)


def build_server(
    app: Any,
    cfg: Config,
    *,
    host: str,
    port: int,
    server_cls: type[uvicorn.Server] = FraudServer,
    announce: bool = False,
    **config_kwargs: Any,
) -> uvicorn.Server:
    """A uvicorn server for ``app`` with the project's fixed settings (workers=1, no reload)."""
    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        workers=1,
        reload=False,
        lifespan="on",
        timeout_graceful_shutdown=cfg.server.timeout_graceful_shutdown,
        **config_kwargs,
    )
    if issubclass(server_cls, FraudServer):
        return server_cls(config, announce=announce)
    return server_cls(config)


@dataclass
class ServerHandle:
    """A uvicorn server running in a background thread."""

    server: uvicorn.Server
    thread: threading.Thread
    app: Any
    host: str
    port: int

    @property
    def url(self) -> str:
        """Base URL, e.g. ``http://127.0.0.1:54321``."""
        return f"http://{self.host}:{self.port}"

    def stop(self, timeout: float = 5.0) -> None:
        """Close SSE streams, ask uvicorn to exit (``should_exit``; no signals off the main thread), and join
        the thread (forcing exit after ``timeout``)."""
        if not self.thread.is_alive():
            return
        close_streams(self.app)
        self.server.should_exit = True
        self.thread.join(timeout)
        if self.thread.is_alive():
            log.warning("uvicorn did not stop within %.1f s; forcing exit", timeout)
            self.server.force_exit = True
            self.thread.join(timeout)


def run_server_in_thread(
    cfg: Config,
    *,
    port: int = 0,
    host: str | None = None,
    startup_timeout: float = 30.0,
    server_cls: type[uvicorn.Server] = FraudServer,
    **create_app_kwargs: Any,
) -> ServerHandle:
    """Start ``create_app(cfg, **create_app_kwargs)`` under uvicorn in a daemon thread; wait until it listens."""
    app = create_app(cfg, **create_app_kwargs)
    bind = host or cfg.server.host
    server = build_server(app, cfg, host=bind, port=port, server_cls=server_cls,
                          log_config=None, log_level="warning", access_log=False)
    thread = threading.Thread(target=server.run, name="fraudrt-uvicorn", daemon=True)
    thread.start()
    deadline = time.monotonic() + startup_timeout
    while not server.started:
        if not thread.is_alive():
            raise RuntimeError("uvicorn exited during startup (see the log for the lifespan error)")
        if time.monotonic() > deadline:
            server.should_exit = True
            raise TimeoutError(f"uvicorn did not start within {startup_timeout} s")
        time.sleep(0.01)
    return ServerHandle(server=server, thread=thread, app=app, host=bind, port=bound_port(server))


def serve(cfg: Config, *, access_log: bool = False, server_cls: type[uvicorn.Server] = FraudServer) -> int:
    """Run the server in the foreground until Ctrl-C (``fraudrt serve``); returns the exit code (0)."""
    app = create_app(cfg)
    server = build_server(app, cfg, host=cfg.server.host, port=cfg.server.port, server_cls=server_cls,
                          announce=True, log_level="info", access_log=access_log)
    if not isinstance(server, FraudServer):
        print(f"fraudrt dashboard: http://{cfg.server.host}:{cfg.server.port}/dashboard/  (Ctrl-C to stop)", flush=True)
    try:
        server.run()
    except KeyboardInterrupt:  # uvicorn re-raises the SIGINT it captured, after shutting down cleanly
        pass
    return 0
