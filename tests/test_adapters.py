"""[[adapters]]: LoRA adapters' config, server flags and per-request scales."""
from __future__ import annotations

from pathlib import Path

import pytest

import chat
import chat_input
import config

MODEL = '[model]\nrepo = "someone/Some-Model-GGUF"\nfile = "Some-Model-Q4_K_M.gguf"\n'
SHA = "0" * 64


def adapter(name="style", url="https://example.com/abc/style-lora.gguf", sha=SHA, extra=""):
    return f'[[adapters]]\nname = "{name}"\nurl = "{url}"\nsha256 = "{sha}"\n{extra}'


TWO = adapter() + adapter("domain", "https://example.com/abc/domain-lora.gguf", sha="",
                         extra="scale = 0.5\n")


@pytest.fixture
def load_toml(tmp_path, monkeypatch):
    def load(text: str = ""):
        p = tmp_path / "test.toml"
        p.write_text(f'[paths]\nroot = "{tmp_path / "root"}"\n' + MODEL + text)
        monkeypatch.setenv("ARBORIST_CONFIG", str(p))
        return config.load()
    return load


class FakeClient:
    def __init__(self, loaded):
        self.loaded = loaded
        self.asked = 0

    def lora_adapters(self):
        self.asked += 1
        if isinstance(self.loaded, Exception):
            raise self.loaded
        return self.loaded


def loaded_all(cfg):
    """What /lora-adapters says for a server that loaded every adapter."""
    return [{"id": i, "path": a["path"], "scale": 0.0} for i, a in enumerate(cfg["derived"]["adapters"])]


def make_chat(cfg, ws_root, loaded=None):
    c = chat.Chat(cfg, ws_root, tools_enabled=False)
    c.client = FakeClient(loaded_all(cfg) if loaded is None else loaded)
    return c


def lora(c):
    return c.request_body([{"role": "user", "content": "hi"}], with_tools=False).get("lora")


def test_example_config_has_no_adapters(monkeypatch):
    monkeypatch.delenv("ARBORIST_CONFIG", raising=False)
    cfg = config.load(Path(__file__).resolve().parents[1] / ".config" / "config")
    assert cfg["adapters"] == [] and config.adapter_downloads(cfg) == []
    assert not any(a.startswith("--lora") for a in config.server_args(cfg))


def test_each_adapter_is_downloaded_and_loaded_at_scale_0(load_toml):
    cfg = load_toml(TWO)
    paths = [a["path"] for a in cfg["derived"]["adapters"]]
    assert [Path(p).name for p in paths] == ["style-lora.gguf", "domain-lora.gguf"]
    assert all(Path(p).parent == Path(cfg["derived"]["model_dir"]) for p in paths)
    args = config.server_args(cfg)
    assert [args[i + 1] for i, a in enumerate(args) if a == "--lora-scaled"] == [f"{p}:0" for p in paths]
    assert "--lora" not in args and "--lora-init-without-apply" not in args
    assert config.adapter_downloads(cfg) == [
        f"https://example.com/abc/style-lora.gguf\t{paths[0]}\t{SHA}",
        f"https://example.com/abc/domain-lora.gguf\t{paths[1]}\t"]
    assert not any("ADAPTERS" in line for line in config.shell_lines(cfg))


@pytest.mark.parametrize("snippet,message", [
    (adapter(name="has space"), "name must be"),
    (adapter() + adapter(url="https://example.com/x/other.gguf"), "listed twice"),
    (adapter() + adapter("b"), "same file name"),
    (adapter(url="http://example.com/a.gguf"), "https://"),
    (adapter(url="https://example.com/a.bin"), ".gguf"),
    (adapter(url="https://example.com/a:b.gguf"), "file name can't contain"),
    (adapter(url="https://example.com/Some-Model-Q4_K_M.gguf"), "the model's"),
    (adapter(sha="ABC"), "sha256"),
    (adapter(extra="scale = 0\n"), "scale"),
    (adapter(extra="scale = 2.5\n"), "scale"),
    (adapter(extra='scale = "full"\n'), "scale"),
    (adapter(extra='colour = "red"\n'), "unknown key"),
    ('[adapters]\nname = "style"\n', r"\[\[adapters\]\]"),
])
def test_bad_adapters_are_rejected(load_toml, snippet, message):
    with pytest.raises(config.ConfigError, match=message):
        load_toml(snippet)


def test_root_llama_server_cant_parse_is_rejected(tmp_path, monkeypatch):
    p = tmp_path / "test.toml"
    p.write_text(f'[paths]\nroot = "{tmp_path}/a:b"\n' + MODEL + adapter())
    monkeypatch.setenv("ARBORIST_CONFIG", str(p))
    with pytest.raises(config.ConfigError, match="paths.root"):
        config.load()


def test_every_request_names_every_scale(load_toml, ws_root, capsys):
    cfg = load_toml(TWO)
    c = make_chat(cfg, ws_root)
    # All off to begin with, said explicitly, whatever the server's default.
    assert lora(c) == [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 0.0}]

    c._cmd_adapter(["domain"], "")
    assert lora(c) == [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 0.5}]
    assert "re-reads the conversation" in capsys.readouterr().out

    c._cmd_adapter(["style", "1.5"], "")
    c._cmd_adapter(["domain", "off"], "")
    assert lora(c) == [{"id": 0, "scale": 1.5}, {"id": 1, "scale": 0.0}]
    capsys.readouterr()
    c._cmd_adapter(["style", "on"], "")
    assert "re-reads" not in capsys.readouterr().out  # nothing changed
    assert c.client.asked == 1  # looked up once, before the first request

    c._cmd_adapter([], "")
    listing = capsys.readouterr().out
    assert "style" in listing and "on" in listing and "domain" in listing


def test_summaries_and_drafts_use_the_same_scales(load_toml, ws_root):
    c = make_chat(load_toml(adapter()), ws_root, [{"id": 3, "path": None}])
    c.client.loaded = [{"id": 3, "path": c.adapters["style"]["path"]}]
    c._cmd_adapter(["style", "on"], "")
    sent = []
    c.client.stream_chat = lambda body: sent.append(body) or iter(())
    c._summarize("transcript")
    c._generate([{"role": "user", "content": "x"}])
    assert [b["lora"] for b in sent] == [[{"id": 3, "scale": 1.0}]] * 2


@pytest.mark.parametrize("loaded,message", [
    ([], "doesn't have it loaded"),
    ([{"id": 0, "path": "/elsewhere/other-lora.gguf"}], "doesn't have it loaded"),
    (ConnectionRefusedError("refused"), "couldn't ask the server"),
])
def test_stays_off_when_the_server_lacks_it(load_toml, ws_root, capsys, loaded, message):
    c = make_chat(load_toml(adapter()), ws_root, loaded)
    c._cmd_adapter(["style", "on"], "")
    assert not c.adapters["style"]["on"] and lora(c) is None
    assert message in capsys.readouterr().out


def test_a_server_with_only_some_gets_scales_for_those(load_toml, ws_root):
    cfg = load_toml(TWO)
    c = make_chat(cfg, ws_root, [{"id": 0, "path": cfg["derived"]["adapters"][1]["path"]}])
    assert lora(c) == [{"id": 0, "scale": 0.0}] and lora(c) == [{"id": 0, "scale": 0.0}]
    assert c.client.asked == 1  # not asked again on every request


@pytest.mark.parametrize("args", [["nope"], ["style", "0"], ["style", "3"], ["style", "nan"],
                                  ["style", "maybe"]])
def test_bad_arguments_change_nothing(load_toml, ws_root, capsys, args):
    c = make_chat(load_toml(adapter()), ws_root)
    c._cmd_adapter(args, "")
    assert not c.adapters["style"]["on"] and c.adapters["style"]["scale"] == 1.0
    assert "usage: /adapter" in capsys.readouterr().out


def test_without_adapters_the_command_isnt_offered(load_toml, ws_root):
    c = make_chat(load_toml(), ws_root, [])
    assert "adapter" not in c._commands() and "/adapter" not in c._help()
    assert c._help().count("\n") < chat.HELP.count("\n")
    assert "/mimic" in c._help() and "/private" in c._help()  # the rest is intact
    assert lora(c) is None and c.client.asked == 0


def test_with_adapters_the_command_is_offered(load_toml, ws_root):
    c = make_chat(load_toml(adapter()), ws_root)
    assert "adapter" in c._commands() and "  /adapter" in c._help() and "  /mcp " not in c._help()
    usage, _ = chat_input.command_help(c._help())["adapter"]
    assert usage == "/adapter [NAME [on|off|SCALE]]"


def test_toolbar_lists_the_adapters_that_are_on(load_toml, ws_root):
    c = make_chat(load_toml(TWO), ws_root)
    assert "Adapters" not in c._toolbar()
    c._cmd_adapter(["style"], "")
    c._cmd_adapter(["domain"], "")
    assert c._toolbar().endswith(", Adapters: style, domain")
    assert chat_input.toolbar_text("B", "medium", True, 1) == \
        "Model: B, Effort: medium, Tools: ON, Context: 1%"
