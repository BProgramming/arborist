"""A tiny MCP server over stdio for the tests: newline-delimited JSON-RPC.

Tools:
  lookup  read-only and local          -> echoes its query
  save    no annotations (so: may change things, may go online)
  fetch   read-only, but goes online
  fail    the tool reports an error (isError)
  crash   the server exits without answering
  slow    answers after `seconds`
  pinger  asks the client for a ping before answering
Writes one line per tool call to $FAKE_MCP_LOG, if set, so tests can count calls.
"""
import json
import os
import sys
import time

TOOLS = [
    {"name": "lookup", "description": "Look something up.",
     "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}},
     "annotations": {"readOnlyHint": True, "openWorldHint": False}},
    {"name": "save", "description": "Save something.",
     "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}}},
    {"name": "fetch", "description": "Fetch from the internet.",
     "inputSchema": {"type": "object", "properties": {"url": {"type": "string"}}},
     "annotations": {"readOnlyHint": True}},
    {"name": "fail", "description": "Always fails.", "inputSchema": {"type": "object"},
     "annotations": {"readOnlyHint": True, "openWorldHint": False}},
    {"name": "crash", "description": "Exits.", "inputSchema": {"type": "object"},
     "annotations": {"readOnlyHint": True, "openWorldHint": False}},
    {"name": "slow", "description": "Takes a while.",
     "inputSchema": {"type": "object", "properties": {"seconds": {"type": "number"}}},
     "annotations": {"readOnlyHint": True, "openWorldHint": False}},
    {"name": "pinger", "description": "Pings the client first.", "inputSchema": {"type": "object"},
     "annotations": {"readOnlyHint": True, "openWorldHint": False}},
]
# Two pages, to exercise nextCursor.
PAGES = {None: (TOOLS[:3], "page2"), "page2": (TOOLS[3:], None)}


def send(msg):
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def result(rid, res):
    send({"jsonrpc": "2.0", "id": rid, "result": res})


def text(rid, t, is_error=False):
    result(rid, {"content": [{"type": "text", "text": t}], "isError": is_error})


def main():
    print("this stray line is not JSON-RPC", flush=True)  # a client must skip it
    log = os.environ.get("FAKE_MCP_LOG")
    for line in sys.stdin:
        msg = json.loads(line)
        method, rid = msg.get("method"), msg.get("id")
        if method is None:
            continue  # a response from the client (the ping answer)
        if method == "initialize":
            result(rid, {"protocolVersion": msg["params"]["protocolVersion"],
                         "capabilities": {"tools": {}},
                         "serverInfo": {"name": "fake", "version": "9.9"},
                         "instructions": os.environ.get("FAKE_MCP_INSTRUCTIONS", "Use lookup for facts.")})
        elif method == "tools/list":
            tools, cursor = PAGES[(msg.get("params") or {}).get("cursor")]
            res = {"tools": tools}
            if cursor:
                res["nextCursor"] = cursor
            result(rid, res)
        elif method == "tools/call":
            name = msg["params"]["name"]
            args = msg["params"].get("arguments") or {}
            if log:
                with open(log, "a") as f:
                    f.write(name + "\n")
            if name == "lookup":
                text(rid, f"found: {args.get('query')}")
            elif name in ("save", "fetch"):
                text(rid, f"{name} ok: {json.dumps(args, sort_keys=True)}")
            elif name == "fail":
                text(rid, "no such thing", is_error=True)
            elif name == "crash":
                sys.exit(3)
            elif name == "slow":
                time.sleep(float(args.get("seconds", 5)))
                text(rid, "finally")
            elif name == "pinger":
                send({"jsonrpc": "2.0", "id": "srv-1", "method": "ping"})
                send({"jsonrpc": "2.0", "id": "srv-2", "method": "sampling/createMessage", "params": {}})
                text(rid, "pinged")
        elif rid is not None:
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"no {method}"}})


if __name__ == "__main__":
    main()
