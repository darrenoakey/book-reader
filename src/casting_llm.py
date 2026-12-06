"""Content-addressed record/replay cache for casting LLM requests.

Doctrine ("real but fast"): every cached byte came from the real model. A miss
performs a live bounded call through src.llm and records the answer; a hit
replays the recorded real answer with zero network. Recordings are
human-readable JSON, one file per request key.

Cache activation is explicit: callers pass ``cache_root`` (tests point it at a
committed recordings directory). Production pipeline paths never pass it, so
prod is always live — a cache-layer failure can never break the live call.

Key = sha256 over the canonical serialization of the FULL router backend
configuration (endpoint URLs, models, styles, ctx, think — everything that
changes which model answers and how) plus prompt, temperature, max_tokens.
The recorded entry also stores the route model that actually answered, so a
recorded run is inspectable. A corrupt/partial entry is a miss that self-heals
on rewrite.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import uuid
from contextvars import ContextVar
from pathlib import Path

from src import llm

ENTRY_VERSION = 2

# Per-call override for the casting router, set by a production's cast-plan entry
# around its casting calls so every nested ask (sections, age repairs) uses the
# same scoped route without threading a config through every call site.
_ACTIVE_CAST_ROUTER: ContextVar[llm.RouterConfig | None] = ContextVar("book_reader_cast_router", default=None)


def cast_router_scope(config: llm.RouterConfig | None):
    """Context manager that pins the active casting router for nested asks."""
    from contextlib import contextmanager

    @contextmanager
    def _scope():
        token = _ACTIVE_CAST_ROUTER.set(config)
        try:
            yield
        finally:
            _ACTIVE_CAST_ROUTER.reset(token)

    return _scope()

# Optional per-project casting route. ``cast_route.txt`` (beside the production,
# the same durable pattern as narrator_voice.txt/tts_engine.txt) names one of
# the built-in approved routes: "native" (local native Ollama at the configured
# scriptor primary host) or "shim" (the configured [llm] structured-output
# primary). When absent, casting uses the global [llm] router exactly as before.
# This is how a single production's casting can run on a working approved route
# while the shared 35b shim is down, without touching shared routing.
PROJECT_CAST_ROUTE_FILE = "cast_route.txt"


def project_cast_router(project: Path | None) -> llm.RouterConfig | None:
    """The per-project casting router, or None to keep the global one."""
    if project is None:
        return None
    path = Path(project) / PROJECT_CAST_ROUTE_FILE
    if not path.is_file():
        return None
    route = path.read_text(encoding="utf-8").strip().lower()
    if route not in ("native", "shim"):
        raise ValueError(f"{path} pins unsupported casting route {route!r} (use 'native' or 'shim')")
    if route == "shim":
        return None  # the global [llm] router IS the shim route
    # native: the approved local Ollama host that already serves the same
    # qwen3.6:35b-a3b model. ping_host is local scope, so no BoringStack ICMP probe.
    import tomllib

    config_path = Path(__file__).resolve().parent.parent / "local" / "config.toml"
    native_model = "qwen3.6:35b-a3b"
    if config_path.is_file():
        native_model = str(tomllib.loads(config_path.read_text(encoding="utf-8")).get("llm", {}).get("model", native_model))
    from src.scriptor_attribution import PRIMARY_URL as NATIVE_URL

    backend = llm.Backend(
        url=NATIVE_URL,
        ping_host="127.0.0.1",
        model=native_model,
        style="ollama",
        num_ctx=32768,
        think=False,
        expected_identity=None,
    )
    return llm.RouterConfig(primary=backend, backup=backend, concurrency=1)


# ##################################################################
# cache identity
def router_identity() -> dict:
    """Full routing identity: both backends' complete configuration."""
    return {
        "primary": dataclasses.asdict(llm.ROUTER_CONFIG.primary),
        "backup": dataclasses.asdict(llm.ROUTER_CONFIG.backup),
    }


def _key(prompt: str, temperature: float, max_tokens: int) -> str:
    identity = {
        "router": router_identity(),
        "prompt": prompt,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
    }
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _read_entry(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if data.get("version") != ENTRY_VERSION or not isinstance(data.get("response"), str):
        return None
    return data


def _write_entry(path: Path, entry: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # unique temp name: parallel writers of the same key never collide
    tmp = path.with_name(f"{path.stem}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(entry, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


# ##################################################################
# cached sync ask
# bounded live attempts; record on miss (with the route that answered),
# replay on hit
def ask_cached(
    prompt: str,
    *,
    temperature: float = 0.2,
    max_tokens: int = 4096,
    root: Path | str | None = None,
    max_attempts: int | None = None,
    response_schema: dict | None = None,
    timeout: float = 300.0,
    config: llm.RouterConfig | None = None,
) -> str:
    router = config if config is not None else (_ACTIVE_CAST_ROUTER.get() or llm.ROUTER_CONFIG)
    if root is None:
        return llm.ask_sync(
            prompt, temperature=temperature, max_tokens=max_tokens, max_attempts=max_attempts,
            response_schema=response_schema, timeout=timeout, config=router,
        )
    path = Path(root) / f"{_key(prompt, temperature, max_tokens)}.json"
    entry = _read_entry(path)
    if entry is not None:
        return entry["response"]
    routing_events: list[str] = []
    response = llm.ask_sync(
        prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        max_attempts=max_attempts,
        response_schema=response_schema,
        routing_events=routing_events,
        timeout=timeout,
        config=router,
    )
    _write_entry(
        path,
        {
            "version": ENTRY_VERSION,
            "router": router_identity(),
            "routes_used": routing_events,
            "request": {"prompt": prompt, "temperature": temperature, "max_tokens": max_tokens},
            "response": response,
        },
    )
    return response


# ##################################################################
# cached async ask
# same cache, executor delegation mirrors src.llm.ask_async
async def ask_cached_async(
    prompt: str,
    *,
    temperature: float = 0.2,
    max_tokens: int = 4096,
    root: Path | str | None = None,
    max_attempts: int | None = None,
    response_schema: dict | None = None,
    timeout: float = 300.0,
    config: llm.RouterConfig | None = None,
) -> str:
    # ContextVars do not cross loop.run_in_executor into the worker thread;
    # capture the active scoped casting router on the event-loop thread first.
    resolved_config = config if config is not None else _ACTIVE_CAST_ROUTER.get()
    loop = asyncio.get_running_loop()
    async with llm._semaphore():
        return await loop.run_in_executor(
            None,
            lambda: ask_cached(
                prompt, temperature=temperature, max_tokens=max_tokens, root=root, max_attempts=max_attempts,
                response_schema=response_schema, timeout=timeout, config=resolved_config,
            ),
        )
