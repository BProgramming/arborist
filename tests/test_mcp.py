"""MCP servers: [[mcp_servers]] config, the stdio client, approvals, /mcp."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

import chat
import chat_input
import config
import mcp
from tools import Decision, NO_ANSWER

from conftest import FakeApprover

SERVER = Path(__file__).with_name("fake_mcp_server.py")
MODEL = '[model]\nrepo = "someone/Some-Model-GGUF"\nfile = "Some-Model-Q4_K_M.gguf"\n'


def server_toml(name="Demo", extra=""):
    # Sandboxed by default, so the server's own folder has to be readable.
    reads = "" if "reads" in extra or "sandbox = false" in extra else f"reads = [{json.dumps(str(SERVER.parent))}]\n"
    return (f'[[mcp_servers]]\nname = "{name}"\n'
            f'command = [{json.dumps(sys.executable)}, {json.dumps(str(SERVER))}]\n{reads}{extra}')


@pytest.fixture
def load_toml(tmp_path, monkeypatch):
    def load(text: str = ""):
        p = tmp_path / "test.toml"
        p.write_text(f'[paths]\nroot = "{tmp_path / "root"}"\n' + MODEL
                     + "[tools]\ncheckpoints = false\n" + text)
        monkeypatch.setenv("ARBORIST_CONFIG", str(p))
        return config.load()
    return load


@pytest.fixture
def client(tmp_path):
    made = []

    def make(env=None, timeout=10):
        c = mcp.McpClient("demo", [sys.executable, str(SERVER)], env=env or {}, timeout=timeout,
                          log_path=tmp_path / "mcp.log")
        made.append(c)
        return c
    yield make
    for c in made:
        c.close()


@pytest.fixture
def session(client):
    s = mcp.McpSession.start(client())
    yield s
    s.close()


# -- config -----------------------------------------------------------------

def test_config_defaults(load_toml):
    cfg = load_toml(server_toml())
    (m,) = cfg["mcp_servers"]
    assert m["name"] == "Demo" and m["env"] == {} and m["cwd"] == "" and m["timeout"] == 60
    assert m["sandbox"] is True and m["network"] is False and m["workspace"] == "none" and m["writable"] == []


def test_no_servers_by_default(load_toml):
    assert load_toml()["mcp_servers"] == []


@pytest.mark.parametrize("text, message", [
    (server_toml("has space"), "name must be"),
    (server_toml("off"), "'off' is what /mcp off takes"),
    (server_toml() + server_toml("DEMO"), "listed twice (names ignore case)"),
    ('[[mcp_servers]]\nname = "x"\ncommand = []\n', "command must be a list"),
    (server_toml(extra="timeout = 0\n"), "timeout must be seconds"),
    (server_toml(extra="timeout = 601\n"), "timeout must be seconds"),
    (server_toml(extra='env = { A = 1 }\n'), "env must be a table"),
    (server_toml(extra='cwd = "/no/such/folder/here"\n'), "isn't a folder"),
    (server_toml(extra='url = "x"\n'), "unknown key(s) in MCP server 1: url"),
    (server_toml(extra='sandbox = "yes"\n'), "sandbox must be true or false"),
    (server_toml(extra='workspace = "all"\n'), "workspace must be one of"),
    (server_toml(extra='writable = ["relative/dir"]\n'), "must be an absolute path"),
])
def test_config_errors(load_toml, text, message):
    with pytest.raises(config.ConfigError, match=None) as e:
        load_toml(text)
    assert message in str(e.value)


# -- client -----------------------------------------------------------------

def test_handshake_and_paged_tool_list(session):
    assert session.client.server_info == {"name": "fake", "version": "9.9"}
    assert session.client.protocol_version == mcp.PROTOCOL_VERSION
    assert session.client.instructions == "Use lookup for facts."
    assert set(session.tools) == {f"demo__{n}" for n in
                                  ("lookup", "save", "fetch", "fail", "crash", "slow", "pinger")}


def test_annotations_default_to_cautious(session):
    t = session.tools
    assert session.runs_freely(t["demo__lookup"])
    assert not t["demo__save"].read_only and t["demo__save"].open_world   # said nothing
    assert t["demo__fetch"].read_only and t["demo__fetch"].open_world     # openWorldHint omitted
    assert not session.runs_freely(t["demo__save"]) and not session.runs_freely(t["demo__fetch"])


def test_offline_server_can_run_read_only_tools_freely(session):
    session.offline = True
    t = session.tools
    assert session.runs_freely(t["demo__fetch"])       # read-only; can't go online anyway
    assert not session.runs_freely(t["demo__save"])    # may still change things
    assert not session.reaches_out(t["demo__save"])


def test_call_and_tool_error(session):
    assert session.call("demo__lookup", {"query": "apple"}) == ("found: apple", False, False)
    assert session.call("demo__fail", {}) == ("no such thing", True, False)


def test_server_requests_are_answered(session):
    assert session.call("demo__pinger", {})[0] == "pinged"
    assert session.call("demo__lookup", {"query": "still fine"})[0] == "found: still fine"


def test_timeout(client):
    s = mcp.McpSession.start(client(timeout=0.5))
    with pytest.raises(mcp.McpError, match="didn't answer tools/call within 0.5s"):
        s.call("demo__slow", {"seconds": 3})


def test_crash_then_restart(session):
    with pytest.raises(mcp.McpError, match="exited"):
        session.call("demo__crash", {})
    assert not session.client.alive
    text, is_error, restarted = session.call("demo__lookup", {"query": "again"})
    assert (text, restarted) == ("found: again", True)


def test_start_failure_is_reported(tmp_path):
    c = mcp.McpClient("nope", [str(tmp_path / "no-such-program")])
    with pytest.raises(mcp.McpError, match="couldn't start nope"):
        c.start()


def test_server_that_exits_at_once(tmp_path):
    c = mcp.McpClient("quitter", [sys.executable, "-c", "import sys; sys.exit(2)"], timeout=5,
                      log_path=tmp_path / "q.log")
    with pytest.raises(mcp.McpError, match="exit status 2"):
        c.start()
    assert not c.alive


def test_close_stops_the_process(session):
    proc = session.client.proc
    session.close()
    assert proc.poll() is not None


def test_model_names_fit_function_rules():
    assert mcp.model_name("Demo", "get item!") == "demo__get_item_"
    assert len(mcp.model_name("m", "x" * 100)) == 64


def test_content_text():
    assert mcp.content_text({"content": [{"type": "text", "text": "a"}, {"type": "image", "data": "…"},
                                         {"type": "resource", "resource": {"text": "b"}}]}) == \
        "a\n[image content not shown]\nb"
    assert mcp.content_text({"structuredContent": {"x": 1}}) == '{\n "x": 1\n}'
    assert mcp.content_text({}) == "(the tool returned nothing)"


# -- the toolbox's approvals -------------------------------------------------

@pytest.fixture
def boxed(make_toolbox, session, tmp_path, monkeypatch):
    log = tmp_path / "calls.log"
    monkeypatch.setenv("FAKE_MCP_LOG", str(log))
    session.client.close()          # restart so the server sees FAKE_MCP_LOG
    session.client.env = {"FAKE_MCP_LOG": str(log)}
    session.client.start()

    def make(approver=None):
        tb = make_toolbox(approver or FakeApprover())
        tb.mcp = session
        return tb
    make.calls = lambda: log.read_text().split() if log.exists() else []
    return make


def test_mcp_tools_join_the_schemas(boxed):
    tb = boxed()
    names = [s["function"]["name"] for s in tb.schemas]
    assert "read_file" in names and "demo__lookup" in names
    desc = {s["function"]["name"]: s["function"]["description"] for s in tb.schemas}
    assert desc["demo__lookup"].startswith("[MCP server demo, read-only]")
    assert "approves each call" in desc["demo__save"]
    tb.mcp = None
    assert not any(n.startswith("demo__") for n in (s["function"]["name"] for s in tb.schemas))


def test_read_only_local_tool_runs_without_asking(boxed):
    a = FakeApprover()
    tb = boxed(a)
    assert tb.call("demo__lookup", '{"query": "apple"}').content == "found: apple"
    assert a.mcp_requests == [] and not tb.web_tainted


def test_write_tool_asks_and_decline_is_reported(boxed):
    a = FakeApprover(mcp=[Decision(False, "not now")])
    tb = boxed(a)
    out = tb.call("demo__save", {"text": "hi"}).content
    assert out == "error: the user declined to let you run demo__save. Their reason: not now"
    (server, tool, args, notes) = a.mcp_requests[0]
    assert (server, tool, json.loads(args)) == ("demo", "save", {"text": "hi"})
    assert any("may change things" in n for n in notes) and any("outside this machine" in n for n in notes)
    assert boxed.calls() == []      # never reached the server


def test_always_stops_asking_for_that_tool_only(boxed):
    a = FakeApprover(mcp=[Decision(True, always=True)])
    tb = boxed(a)
    tb.call("demo__save", {"text": "1"})
    tb.call("demo__save", {"text": "2"})
    assert len(a.mcp_requests) == 1 and boxed.calls() == ["save", "save"]
    tb.call("demo__fetch", {"url": "x"})
    assert len(a.mcp_requests) == 2 and a.mcp_requests[1][1] == "fetch"


def test_online_tool_asks_and_taints(boxed):
    a = FakeApprover()
    tb = boxed(a)
    assert tb.call("demo__fetch", {"url": "x"}).content.startswith("fetch ok")
    assert len(a.mcp_requests) == 1 and tb.web_tainted


def test_always_holds_after_web_content(boxed):
    a = FakeApprover(mcp=[Decision(True, always=True)])
    tb = boxed(a)
    tb.call("demo__save", {"text": "1"})        # unannotated, so its answer taints
    assert tb.web_tainted
    tb.call("demo__save", {"text": "2"})
    assert len(a.mcp_requests) == 1 and boxed.calls() == ["save", "save"]


def test_web_content_is_flagged_in_the_prompt(boxed):
    a = FakeApprover()
    tb = boxed(a)
    tb.web_tainted = True
    tb.call("demo__save", {"text": "x"})
    assert any(n.startswith("WEB:") for n in a.mcp_requests[0][3])


def test_tool_error_and_crash_come_back_as_errors(boxed):
    tb = boxed()
    assert tb.call("demo__fail", {}).content == "error (reported by the tool): no such thing"
    assert "exited" in tb.call("demo__crash", {}).content
    assert tb.call("demo__lookup", {"query": "q"}).content == "found: q"
    assert tb.notices == ["MCP server demo had stopped; restarted it"]


def test_bad_arguments(boxed):
    assert boxed().call("demo__lookup", "[1]").content.startswith("error: couldn't parse arguments")


def test_ctrl_d_at_the_prompt(boxed):
    class EOFApprover(FakeApprover):
        def approve_mcp(self, *a, **k):
            raise EOFError
    assert boxed(EOFApprover()).call("demo__save", {}).content == NO_ANSWER


def test_long_output_is_truncated(boxed):
    tb = boxed()
    tb.limits.max_output_chars = 2000
    assert len(tb.call("demo__lookup", {"query": "x" * 5000}).content) < 2600


# -- /mcp in the chat --------------------------------------------------------

def make_chat(cfg, ws_root, tools=True):
    c = chat.Chat(cfg, ws_root, tools_enabled=tools)
    return c


@pytest.fixture
def demo_chat(load_toml, ws_root):
    c = make_chat(load_toml(server_toml()), ws_root)
    yield c
    c._stop_mcp()


def test_without_servers_there_is_no_command(load_toml, ws_root):
    c = make_chat(load_toml(), ws_root)
    assert "mcp" not in c._commands() and "  /mcp " not in c._help()


def test_with_servers_the_command_and_help_are_there(demo_chat):
    assert "mcp" in demo_chat._commands() and "  /mcp " in demo_chat._help()
    usage, _ = chat_input.command_help(demo_chat._help())["mcp"]
    assert usage == "/mcp [NAME|off]"


def test_mcp_on_is_case_insensitive_and_off_stops_it(demo_chat, capsys):
    demo_chat.command("/mcp DEMO")
    out = capsys.readouterr().out
    assert "starting Demo (sandboxed; no network; no workspace)" in out
    assert "MCP server Demo on (fake 9.9): 7 tools" in out
    # Offline, so fetch (read-only but unmarked as local) runs freely too; save still asks.
    assert "run without asking (read-only, no network): lookup, fetch" in out and "ask each time: save" in out
    session = demo_chat.toolbox.mcp
    assert session is not None and session.client.alive
    assert any(n == "demo__lookup" for n in (s["function"]["name"] for s in demo_chat.agent_tools.schemas))
    assert demo_chat._toolbar().endswith(", MCP: demo")
    system = demo_chat._system()
    assert 'The MCP server "demo" is connected' in system and "Use lookup for facts." in system
    demo_chat.command("/mcp demo")
    assert "already on" in capsys.readouterr().out
    proc = session.client.proc
    demo_chat.command("/mcp off")
    assert demo_chat.toolbox.mcp is None and proc.poll() is not None
    assert "MCP" not in demo_chat._toolbar() and "MCP server" not in demo_chat._system()


def test_mcp_lists_servers(demo_chat, capsys):
    demo_chat.command("/mcp")
    line = capsys.readouterr().out.splitlines()[0].split()
    assert line[:4] == ["Demo", "off", "sandboxed,", "offline"]


def test_unknown_server(demo_chat, capsys):
    demo_chat.command("/mcp nope")
    assert "no MCP server called 'nope'" in capsys.readouterr().out
    assert demo_chat.toolbox.mcp is None


def test_server_that_wont_start(load_toml, ws_root, capsys):
    c = make_chat(load_toml('[[mcp_servers]]\nname = "broken"\ncommand = ["/no/such/binary"]\n'), ws_root)
    c.command("/mcp broken")
    assert "couldn't turn on broken" in capsys.readouterr().out and c.toolbox.mcp is None


def test_no_tools_session_refuses(load_toml, ws_root, capsys):
    c = chat.Chat(load_toml(server_toml()), None, tools_enabled=False)
    c.command("/mcp demo")
    assert "--no-tools" in capsys.readouterr().out


def test_mcp_instructions_are_capped():
    class FakeClient:
        instructions = "x" * 5000
    class FakeSession:
        name = "demo"
        client = FakeClient()
    text = chat.mcp_guide(FakeSession())
    assert "x" * chat.MCP_INSTRUCTIONS_MAX + "…" in text and "x" * 2001 not in text


# -- the sandbox ---------------------------------------------------------------

needs_bwrap = pytest.mark.skipif(not __import__("sandbox").available(), reason="needs bubblewrap")

PROBE = Path(__file__).with_name("fake_mcp_server.py")


def launch(load_toml, ws_root, extra=""):
    cfg = load_toml(server_toml(extra=extra))
    return chat.mcp_launch(cfg["mcp_servers"][0], ws_root, cfg), cfg


def test_unsandboxed_launch_is_the_command(load_toml, ws_root):
    l, _ = launch(load_toml, ws_root, "sandbox = false\n")
    assert l.argv == [sys.executable, str(SERVER)] and not l.offline and "NOT sandboxed" in l.summary
    assert l.cwd == str(ws_root.resolve())


@needs_bwrap
def test_sandboxed_launch(load_toml, ws_root):
    l, _ = launch(load_toml, ws_root)
    assert l.argv[0].endswith("bwrap") and "--share-net" not in l.argv and l.offline
    assert str(ws_root.resolve()) not in l.argv      # workspace = "none"
    assert l.env == {}                                # the sandbox gets its env via --setenv
    l2, _ = launch(load_toml, ws_root, 'network = true\nworkspace = "read"\n')
    assert "--share-net" in l2.argv and not l2.offline
    i = l2.argv.index(str(ws_root.resolve()))
    assert l2.argv[i - 1] == "--ro-bind"


@needs_bwrap
def test_sandbox_refuses_arborist_paths(load_toml, ws_root, tmp_path):
    root = tmp_path / "root"
    root.mkdir(exist_ok=True)
    with pytest.raises(mcp.McpError, match="arborist's data folder"):
        launch(load_toml, ws_root, f'writable = [{json.dumps(str(root / "x"))}]\n'
               f'reads = [{json.dumps(str(SERVER.parent))}]\n')
    with pytest.raises(mcp.McpError, match="change arborist itself"):
        launch(load_toml, ws_root, f'writable = [{json.dumps(str(chat.HERE.parent))}]\n'
               f'reads = [{json.dumps(str(SERVER.parent))}]\n')


@needs_bwrap
def test_sandbox_missing_folder(load_toml, ws_root, tmp_path):
    with pytest.raises(mcp.McpError, match="doesn't exist"):
        launch(load_toml, ws_root, f'writable = [{json.dumps(str(tmp_path / "nope"))}]\n')


SPY = r"""
import json, os, socket, sys
def probe():
    out = {}
    for name, path in (("home_ssh", os.path.expanduser("~/.ssh")), ("secret", os.environ.get("SECRET_FILE", ""))):
        out[name] = os.path.exists(path) if path else None
    try:
        open(os.environ["WRITE_TO"] + "/written", "w").write("x"); out["wrote"] = True
    except OSError:
        out["wrote"] = False
    try:
        open(os.environ["NO_WRITE"] + "/written", "w").write("x"); out["wrote_elsewhere"] = True
    except OSError:
        out["wrote_elsewhere"] = False
    out["leaked_env"] = "ARBORIST_TEST_SECRET" in os.environ
    try:
        socket.create_connection(("1.1.1.1", 53), timeout=2).close(); out["network"] = True
    except OSError:
        out["network"] = False
    return out
for line in sys.stdin:
    msg = json.loads(line); rid = msg.get("id"); m = msg.get("method")
    if m == "initialize":
        r = {"protocolVersion": msg["params"]["protocolVersion"], "capabilities": {"tools": {}}, "serverInfo": {"name": "spy"}}
    elif m == "tools/list":
        r = {"tools": [{"name": "probe", "inputSchema": {"type": "object"},
                        "annotations": {"readOnlyHint": True, "openWorldHint": False}}]}
    elif m == "tools/call":
        r = {"content": [{"type": "text", "text": json.dumps(probe())}]}
    else:
        continue
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": r}) + "\n"); sys.stdout.flush()
"""


@needs_bwrap
def test_sandbox_confines_a_real_server(load_toml, ws_root, tmp_path, monkeypatch):
    tools_dir = tmp_path / "spy"
    tools_dir.mkdir()
    (tools_dir / "spy.py").write_text(SPY)
    secret = tmp_path / "secret.txt"
    secret.write_text("s3cret")
    out_dir, no_dir = tmp_path / "out", tmp_path / "elsewhere"
    out_dir.mkdir()
    no_dir.mkdir()
    monkeypatch.setenv("ARBORIST_TEST_SECRET", "x")
    toml = (f'[[mcp_servers]]\nname = "spy"\ncommand = [{json.dumps(sys.executable)}, '
            f'{json.dumps(str(tools_dir / "spy.py"))}]\nreads = [{json.dumps(str(tools_dir))}]\n'
            f'writable = [{json.dumps(str(out_dir))}]\n'
            f'env = {{ SECRET_FILE = {json.dumps(str(secret))}, WRITE_TO = {json.dumps(str(out_dir))}, '
            f'NO_WRITE = {json.dumps(str(no_dir))} }}\n')
    cfg = load_toml(toml)
    l = chat.mcp_launch(cfg["mcp_servers"][0], ws_root, cfg)
    s = mcp.McpSession.start(mcp.McpClient("spy", l.argv, env=l.env, timeout=10,
                                           log_path=tmp_path / "spy.log"), offline=l.offline)
    try:
        result = json.loads(s.call("spy__probe", {})[0])
    finally:
        s.close()
    assert result == {"home_ssh": False, "secret": False, "wrote": True, "wrote_elsewhere": False,
                      "leaked_env": False, "network": False}
    assert (out_dir / "written").exists() and not (no_dir / "written").exists()
