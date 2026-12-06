import ast
import asyncio
import inspect
import json
import textwrap
from pathlib import Path

from src import llm
from src.casting_llm import _key, _read_entry, ask_cached, ask_cached_async

RECORDINGS = Path(__file__).parent / "testdata" / "casting-recordings"
PROMPT = "For an audiobook casting connectivity check, reply only with the word ready."


# ##################################################################
# real content-addressed transport
# A recording is created by the configured real backend, then copied into an
# isolated cache. Corruption causes a real re-query, never a fabricated reply.
def test_real_cache_replay_and_corruption(tmp_path: Path) -> None:
    response = ask_cached(PROMPT, root=RECORDINGS, max_tokens=32)
    key = _key(PROMPT, 0.2, 32)
    recorded = RECORDINGS / f"{key}.json"
    entry = json.loads(recorded.read_text())
    assert response and entry["routes_used"]
    local = tmp_path / recorded.name
    local.write_bytes(recorded.read_bytes())
    modified = local.stat().st_mtime_ns
    assert ask_cached(PROMPT, root=tmp_path, max_tokens=32) == response
    assert local.stat().st_mtime_ns == modified
    local.write_text("truncated")
    assert _read_entry(local) is None
    assert ask_cached(PROMPT, root=tmp_path, max_tokens=32)
    assert _read_entry(local)["routes_used"]


def test_async_cache_uses_real_recording() -> None:
    result = asyncio.run(ask_cached_async(PROMPT, root=RECORDINGS, max_tokens=32))
    assert result
    assert _key(PROMPT, 0.2, 32) != _key(PROMPT, 0.2, 33)


def test_live_casting_uses_the_router_until_a_real_answer(monkeypatch) -> None:
    calls = []

    def answer(prompt, **kwargs):
        calls.append(kwargs)
        return "real response"

    monkeypatch.setattr(llm, "ask_sync", answer)
    assert ask_cached("live voice description") == "real response"
    assert len(calls) == 1
    assert calls[0]["max_attempts"] is None


def test_timeout_api_and_recording_identity() -> None:
    assert inspect.signature(ask_cached).parameters["timeout"].default == 300.0
    assert inspect.signature(ask_cached_async).parameters["timeout"].default == 300.0
    normal = ask_cached(PROMPT, root=RECORDINGS, max_tokens=32)
    assert ask_cached(PROMPT, root=RECORDINGS, max_tokens=32, timeout=1800) == normal
    assert asyncio.run(ask_cached_async(PROMPT, root=RECORDINGS, max_tokens=32, timeout=1800)) == normal


def test_timeout_is_forwarded_at_each_transport_boundary() -> None:
    for function, target, expected in (
        (ask_cached, "ask_sync", 2),
        (ask_cached_async, "ask_cached", 1),
    ):
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and (
            (isinstance(node.func, ast.Attribute) and node.func.attr == target)
            or (isinstance(node.func, ast.Name) and node.func.id == target)
        )]
        assert len(calls) == expected
        for call in calls:
            assert any(kw.arg == "timeout" and isinstance(kw.value, ast.Name)
                       and kw.value.id == "timeout" for kw in call.keywords)


def test_ask_cached_async_propagates_cast_router_scope_across_executor() -> None:
    import http.server
    import threading

    from src.casting_llm import cast_router_scope

    seen_paths: list[str] = []

    class _OllamaLoopback(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            seen_paths.append(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = json.dumps({"message": {"content": "scoped-ok"}, "done": True}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _OllamaLoopback)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        backend = llm.Backend(
            url=f"http://127.0.0.1:{port}",
            ping_host="127.0.0.1",
            model="test-scoped",
            style="ollama",
            num_ctx=4096,
            think=False,
            expected_identity=None,
        )
        scoped = llm.RouterConfig(primary=backend, backup=backend, concurrency=1)
        with cast_router_scope(scoped):
            reply = asyncio.run(ask_cached_async("ping", max_attempts=1, timeout=10.0))
        assert reply == "scoped-ok"
        assert seen_paths == ["/api/chat"]
    finally:
        server.shutdown()
        server.server_close()
