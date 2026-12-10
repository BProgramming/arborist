#!/usr/bin/env python3
"""A small synchronous MCP client, for servers that talk over stdio.

MCP over stdio is newline-delimited JSON-RPC 2.0 on the server process's
stdin and stdout (https://modelcontextprotocol.io). Arborist needs only a
little of it: the initialize handshake, tools/list and tools/call. Writing
that by hand keeps arborist synchronous and free of the async `mcp` SDK and
its dependencies.

One background thread reads the server's stdout and hands each response to
the request waiting for it; everything else happens on the caller's thread.
The server's stderr goes to a log file, never the terminal.
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path

PROTOCOL_VERSION = "2025-06-18"
CLIENT_INFO = {"name": "arborist", "version": "1"}


class McpError(Exception):
    """The server couldn't be started, answered with an error, died or timed out."""


@dataclass
class McpTool:
    name: str
    description: str
    input_schema: dict
    # Tool annotations are hints from the server. The spec's defaults are the
    # cautious ones: a tool that doesn't say is assumed to change things
    # (readOnlyHint false) and to reach outside this machine (openWorldHint true).
    read_only: bool = False
    open_world: bool = True

    @classmethod
    def from_json(cls, t: dict) -> "McpTool":
        ann = t.get("annotations") or {}
        schema = t.get("inputSchema") if isinstance(t.get("inputSchema"), dict) else {}
        return cls(name=str(t["name"]), description=str(t.get("description") or ""),
                   input_schema=schema or {"type": "object", "properties": {}},
                   read_only=ann.get("readOnlyHint") is True,
                   open_world=ann.get("openWorldHint") is not False)


@dataclass
class _Pending:
    done: threading.Event = field(default_factory=threading.Event)
    message: dict | None = None


class McpClient:
    def __init__(self, name: str, command: list[str], env: dict[str, str] | None = None,
                 cwd: str | None = None, timeout: float = 60, log_path: str | os.PathLike | None = None):
        self.name = name
        self.command = command
        self.env = env or {}
        self.cwd = cwd
        self.timeout = timeout
        self.log_path = Path(log_path) if log_path else None
        self.proc: subprocess.Popen | None = None
        self.server_info: dict = {}
        self.instructions = ""
        self.protocol_version = ""
        self._next_id = 0
        self._pending: dict[int, _Pending] = {}
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._reader: threading.Thread | None = None
        self._log = None

    # -- lifecycle -----------------------------------------------------------

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self) -> None:
        """Start the server and do the initialize handshake."""
        if self.alive:
            return
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log = open(self.log_path, "ab")
        try:
            self.proc = subprocess.Popen(
                self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=self._log or subprocess.DEVNULL, cwd=self.cwd,
                env={**os.environ, **self.env},
                # Its own session: Ctrl-C in the chat interrupts arborist's
                # turn, not the server.
                start_new_session=True)
        except OSError as e:
            self._close_log()
            raise McpError(f"couldn't start {self.name} ({' '.join(self.command)}): {e.strerror or e}") from e
        self._pending.clear()
        self._reader = threading.Thread(target=self._read_loop, args=(self.proc,), daemon=True,
                                        name=f"mcp-{self.name}")
        self._reader.start()
        try:
            result = self.request("initialize", {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                                                 "clientInfo": CLIENT_INFO})
        except McpError:
            self.close()
            raise
        self.protocol_version = str(result.get("protocolVersion") or "")
        self.server_info = result.get("serverInfo") or {}
        self.instructions = str(result.get("instructions") or "")
        if "tools" not in (result.get("capabilities") or {}):
            self.close()
            raise McpError(f"{self.name} offers no tools")
        self.notify("notifications/initialized")

    def close(self) -> None:
        proc, self.proc = self.proc, None
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()  # the spec's polite way to ask a stdio server to exit
                proc.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        self._fail_pending("the server was stopped")
        self._close_log()

    def _close_log(self) -> None:
        if self._log:
            self._log.close()
            self._log = None

    # -- JSON-RPC ------------------------------------------------------------

    def _send(self, message: dict) -> None:
        if not self.alive or self.proc.stdin is None:
            raise McpError(f"{self.name} isn't running{self._exit_note()}")
        data = (json.dumps(message, ensure_ascii=False) + "\n").encode("utf-8")
        try:
            with self._write_lock:
                self.proc.stdin.write(data)
                self.proc.stdin.flush()
        except (OSError, ValueError) as e:
            raise McpError(f"{self.name} stopped reading its input{self._exit_note()}") from e

    def notify(self, method: str, params: dict | None = None) -> None:
        msg = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self._send(msg)

    def request(self, method: str, params: dict | None = None, timeout: float | None = None) -> dict:
        with self._lock:
            self._next_id += 1
            rid = self._next_id
            pending = self._pending[rid] = _Pending()
        msg = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            msg["params"] = params
        try:
            self._send(msg)
            wait = self.timeout if timeout is None else timeout
            if not pending.done.wait(wait):
                # Tell the server to stop working on it; the late answer is dropped.
                try:
                    self.notify("notifications/cancelled", {"requestId": rid, "reason": "timed out"})
                except McpError:
                    pass
                raise McpError(f"{self.name} didn't answer {method} within {wait:g}s")
        finally:
            with self._lock:
                self._pending.pop(rid, None)
        reply = pending.message or {}
        if "_failure" in reply:
            raise McpError(reply["_failure"])
        if "error" in reply:
            err = reply["error"] or {}
            raise McpError(f"{self.name}: {err.get('message', 'error')} (code {err.get('code', '?')})")
        result = reply.get("result")
        return result if isinstance(result, dict) else {}

    def _read_loop(self, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                continue  # not JSON-RPC (a stray print); stdout should carry only messages
            if not isinstance(msg, dict):
                continue
            if "method" in msg:
                if "id" in msg:
                    self._answer_server_request(msg)
                continue  # notifications (logging, progress, list_changed): nothing to do
            rid = msg.get("id")
            with self._lock:
                pending = self._pending.get(rid) if isinstance(rid, int) else None
            if pending is not None:
                pending.message = msg
                pending.done.set()
        if self.proc is proc:  # not a process already replaced by a restart
            self._fail_pending(f"{self.name} exited{self._exit_note(proc)}")

    def _answer_server_request(self, msg: dict) -> None:
        """Requests from the server. Arborist offers no client features
        (sampling, roots, elicitation), so only ping gets a real answer."""
        if msg.get("method") == "ping":
            reply = {"jsonrpc": "2.0", "id": msg["id"], "result": {}}
        else:
            reply = {"jsonrpc": "2.0", "id": msg["id"],
                     "error": {"code": -32601, "message": f"arborist doesn't support {msg.get('method')}"}}
        try:
            self._send(reply)
        except McpError:
            pass

    def _fail_pending(self, why: str) -> None:
        with self._lock:
            waiting = list(self._pending.values())
        for p in waiting:
            if not p.done.is_set():
                p.message = {"_failure": why}
                p.done.set()

    def _exit_note(self, proc: subprocess.Popen | None = None) -> str:
        proc = proc or self.proc
        code = None
        if proc is not None:
            try:  # a process that just closed its pipes may not be reaped yet
                code = proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                code = None
        note = f" (exit status {code})" if code is not None else ""
        if self.log_path:
            note += f"; its messages are in {self.log_path}"
        return note

    # -- tools ---------------------------------------------------------------

    def list_tools(self) -> list[McpTool]:
        tools: list[McpTool] = []
        cursor = None
        for _ in range(100):  # a server that pages forever is a broken server
            result = self.request("tools/list", {"cursor": cursor} if cursor else {})
            for t in result.get("tools") or []:
                if isinstance(t, dict) and t.get("name"):
                    tools.append(McpTool.from_json(t))
            cursor = result.get("nextCursor")
            if not cursor:
                break
        return tools

    def call_tool(self, name: str, arguments: dict) -> tuple[str, bool]:
        """Run a tool: (its output as text, whether the tool reported an error)."""
        result = self.request("tools/call", {"name": name, "arguments": arguments})
        return content_text(result), bool(result.get("isError"))


def content_text(result: dict) -> str:
    """A tools/call result as text for the model. Text items as they are;
    embedded text resources by their text; anything else named, not inlined."""
    parts = []
    for item in result.get("content") or []:
        if not isinstance(item, dict):
            continue
        kind = item.get("type")
        if kind == "text":
            parts.append(str(item.get("text", "")))
        elif kind == "resource" and isinstance(item.get("resource"), dict) and "text" in item["resource"]:
            parts.append(str(item["resource"]["text"]))
        elif kind == "resource_link":
            parts.append(f"[resource: {item.get('uri', '?')}]")
        else:
            parts.append(f"[{kind or 'unknown'} content not shown]")
    if not parts and result.get("structuredContent") is not None:
        parts.append(json.dumps(result["structuredContent"], ensure_ascii=False, indent=1))
    return "\n".join(parts) if parts else "(the tool returned nothing)"


# ----------------------------------------------------------------- session ---

def model_name(server: str, tool: str) -> str:
    """The name the model sees: SERVER__TOOL, fitted to function-name rules
    (letters, digits, _ and -, at most 64 characters)."""
    clean = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in tool)
    return f"{server.lower()}__{clean}"[:64]


class McpSession:
    """A running server and its tools, as one /mcp NAME turned them on."""

    def __init__(self, client: McpClient, tools: list[McpTool], offline: bool = False):
        self.client = client
        self.name = client.name.lower()
        # Sandboxed with no network: nothing it does can leave this machine,
        # whatever its tools claim.
        self.offline = offline
        self.tools: dict[str, McpTool] = {}
        self.skipped: list[str] = []  # tool names that clash once fitted to the rules
        for t in tools:
            n = model_name(self.name, t.name)
            if n in self.tools:
                self.skipped.append(t.name)
            else:
                self.tools[n] = t
        # Model-facing names the user answered [a]lways for, this session.
        self.always: set[str] = set()

    @classmethod
    def start(cls, client: McpClient, offline: bool = False) -> "McpSession":
        client.start()
        try:
            return cls(client, client.list_tools(), offline=offline)
        except McpError:
            client.close()
            raise

    def reaches_out(self, tool: McpTool) -> bool:
        """May this tool's call or answer cross the machine's edge?"""
        return tool.open_world and not self.offline

    def runs_freely(self, tool: McpTool) -> bool:
        """Read-only, and can't reach outside: runs without asking."""
        return tool.read_only and not self.reaches_out(tool)

    def schemas(self) -> list[dict]:
        out = []
        for n, t in self.tools.items():
            note = ("read-only" if self.runs_freely(t) else
                    "changes things; the user approves each call" if not t.read_only else
                    "goes online; the user approves each call")
            out.append({"type": "function", "function": {
                "name": n,
                "description": f"[MCP server {self.name}, {note}] {t.description}".strip(),
                "parameters": t.input_schema,
            }})
        return out

    def call(self, model_facing: str, arguments: dict) -> tuple[str, bool, bool]:
        """Run a tool, restarting the server once if it has died.
        Returns (text, is_error, restarted)."""
        tool = self.tools[model_facing]
        restarted = False
        if not self.client.alive:
            self.client.start()
            restarted = True
        text, is_error = self.client.call_tool(tool.name, arguments)
        return text, is_error, restarted

    def close(self) -> None:
        self.client.close()
