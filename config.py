#!/usr/bin/env python3
"""Load and validate the config file, and hand values to the shell launcher.

Which file (default_path): $ARBORIST_CONFIG if set; else your own copy,
~/.config/arborist/config; else the example shipped in the repo,
.config/config. The launcher makes your copy from the example the first time
it runs (--init), so settings never live in the git checkout.

Usage (called by arborist.sh):
    config.py --init         create your config from the example if you have none
    config.py --shell        print `KEY=value` lines (shell-quoted) to eval
    config.py --server-args  print llama-server arguments, one per line
    config.py --adapters     print each adapter to download: URL, path, SHA-256 (tab-separated)

chat.py imports load() directly.
"""
from __future__ import annotations

import os
import re
import shlex
import shutil
import sys
import tomllib
from urllib.parse import urlparse
from pathlib import Path

HERE = Path(__file__).resolve().parent

DEFAULTS: dict = {
    "paths": {"root": "~/.local/share/arborist"},
    "build": {
        "backend": "vulkan",
        "repo": "https://github.com/ggml-org/llama.cpp.git",
        "ref": "master",
        # AMD GPU architecture for the HIP backend (e.g. "gfx1201" for an
        # RX 9070; rocminfo shows yours); required only when backend = "hip".
        "hip_target": "",
        "native": True,
        "jobs": 0,
    },
    # No default model: the toml has to say what to download and run.
    "model": {
        "name": "",
        "repo": "",
        "file": "",
        "vision": False,
        "mmproj_file": "",
        # Reasoning efforts the model's chat template accepts. Empty = the
        # model has no effort control, and none is sent.
        "efforts": [],
    },
    # Optional llama-server flags that only make sense for this model, as one
    # shell-style string. {efforts} and {effort} are filled in (see the toml).
    "options": {
        "server_args": "",
    },
    "server": {
        "host": "127.0.0.1",
        "port": 8091,
        "gpu_layers": 99,
        "ctx_size": 65536,
        "cache_type_k": "f16",
        "cache_type_v": "f16",
        "flash_attn": "on",
        "parallel": 1,
        "batch_size": 2048,
        "ubatch_size": 512,
        "threads": 0,
        "startup_timeout": 300,
        "extra_args": [],
    },
    "chat": {
        "system_prompt": "You are a helpful assistant.",
        "reasoning_effort": "",
        "show_thinking": False,
        "max_tokens": 16384,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.05,
        "presence_penalty": 0.0,
        "show_stats": True,
        # Environment variables shown to the model in its system prompt (only
        # the ones that are set). Names only; never put secrets here.
        "env_vars": ["VIRTUAL_ENV", "CONDA_DEFAULT_ENV"],
        # Park the conversation and the server's KV cache on exit, so /resume
        # can carry on without the model reading it all again.
        "resume": True,
        # Parked conversations older than this are deleted at startup. 0 keeps them.
        "resume_days": 7,
    },
    "tools": {
        "enabled": True,
        "approve_edits": "ask",
        "max_steps": 25,
        "max_read_lines": 400,
        "max_output_chars": 20000,
        "max_list_entries": 300,
        "max_grep_matches": 100,
        "max_tree_depth": 4,
        "run_timeout": 120,
        "test_timeout": 300,
        "run_sandbox": True,
        "run_env_keep": [],
        "run_writable": [],
        "run_display": False,
        "run_gpu": False,
        "max_consecutive_errors": 4,
        "max_repeat_calls": 3,
        "checkpoints": True,
        "checkpoint_days": 14,
        "web_enabled": True,
        "web_allowed_hosts": [],
        "web_page_chars": 12000,
        "web_max_pages": 25,
        "web_max_depth": 2,
        "web_timeout": 15,
    },
    "compaction": {
        "enabled": True,
        "threshold": 0.7,
        "target": 0.5,
        "keep_turns": 2,
        "keep_tool_results": 8,
        # Effort for writing summaries; "" = whatever the chat is using.
        "summary_effort": "",
    },
}

BACKENDS = {"vulkan", "cuda", "hip", "cpu"}
KV_TYPES = {"f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"}
FA_MODES = {"on", "off", "auto"}
EDIT_APPROVALS = {"ask", "auto"}
# LoRA adapters ([[adapters]]): what one entry may set, and the most strength
# /adapter accepts (past ~2 a projection-style adapter overshoots and output
# degrades).
ADAPTER_KEYS = {"name": "", "url": "", "sha256": "", "scale": 1.0}
ADAPTER_MAX_SCALE = 2.0
# MCP servers ([[mcp_servers]]), started only by /mcp NAME in the chat.
MCP_KEYS = {"name": "", "command": [], "env": {}, "cwd": "", "timeout": 60,
            # The bubblewrap sandbox, on unless turned off per server.
            "sandbox": True, "network": False, "workspace": "none", "reads": [], "writable": []}
MCP_WORKSPACE = {"none", "read", "write"}
MCP_MAX_TIMEOUT = 600


class ConfigError(Exception):
    pass


def _merge(base: dict, override: dict) -> dict:
    override = dict(override)
    # [[adapters]] is a list of tables, not a section of settings.
    adapters = override.pop("adapters", [])
    if not isinstance(adapters, list) or not all(isinstance(a, dict) for a in adapters):
        raise ConfigError("adapters must be [[adapters]] tables")
    servers = override.pop("mcp_servers", [])
    if not isinstance(servers, list) or not all(isinstance(m, dict) for m in servers):
        raise ConfigError("mcp_servers must be [[mcp_servers]] tables")
    out = {"adapters": [], "mcp_servers": []}
    for i, a in enumerate(adapters, 1):
        unknown = set(a) - set(ADAPTER_KEYS)
        if unknown:
            raise ConfigError(f"unknown key(s) in adapter {i}: {', '.join(sorted(unknown))}")
        out["adapters"].append({**ADAPTER_KEYS, **a})
    for i, m in enumerate(servers, 1):
        unknown = set(m) - set(MCP_KEYS)
        if unknown:
            raise ConfigError(f"unknown key(s) in MCP server {i}: {', '.join(sorted(unknown))}")
        out["mcp_servers"].append({**MCP_KEYS, **m})
    for section, defaults in base.items():
        user = override.get(section, {})
        if not isinstance(user, dict):
            raise ConfigError(f"[{section}] must be a table")
        unknown = set(user) - set(defaults)
        if unknown:
            raise ConfigError(f"unknown key(s) in [{section}]: {', '.join(sorted(unknown))}")
        out[section] = {**defaults, **user}
    unknown_sections = set(override) - set(base)
    if unknown_sections:
        raise ConfigError(f"unknown section(s): {', '.join(sorted(unknown_sections))}")
    return out


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ConfigError(msg)


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _check_types(c: dict) -> None:
    """Types first, so the range checks below never meet a string where a
    number belongs (TOML's "8091" and 8091 are different things)."""
    b, s, ch = c["build"], c["server"], c["chat"]
    for key in ("repo", "ref"):
        _check(isinstance(b[key], str) and b[key].strip() != "", f"build.{key} must be a non-empty string")
    _check(isinstance(b["native"], bool), "build.native must be true or false")
    _check(_is_int(b["jobs"]) and b["jobs"] >= 0, "build.jobs must be a whole number (0 = all cores)")
    _check(isinstance(s["host"], str) and s["host"] != "" and not any(ch_.isspace() for ch_ in s["host"]),
           'server.host must be a host name or address, e.g. "127.0.0.1"')
    for key in ("port", "gpu_layers", "ctx_size", "parallel", "batch_size", "ubatch_size", "threads",
                "startup_timeout"):
        _check(_is_int(s[key]), f"server.{key} must be a whole number, not {s[key]!r}")
    _check(isinstance(ch["system_prompt"], str), "chat.system_prompt must be a string")
    _check(isinstance(ch["reasoning_effort"], str), "chat.reasoning_effort must be a string")
    for key in ("show_thinking", "show_stats"):
        _check(isinstance(ch[key], bool), f"chat.{key} must be true or false")
    for key in ("max_tokens", "top_k"):
        _check(_is_int(ch[key]), f"chat.{key} must be a whole number, not {ch[key]!r}")
    for key in ("temperature", "top_p", "min_p", "presence_penalty"):
        _check(_is_number(ch[key]), f"chat.{key} must be a number, not {ch[key]!r}")
    _check(isinstance(c["tools"]["enabled"], bool), "tools.enabled must be true or false")


def _validate_adapters(c: dict) -> None:
    names, files = set(), set()
    for i, a in enumerate(c["adapters"], 1):
        _check(isinstance(a["name"], str) and re.fullmatch(r"[A-Za-z0-9_-]+", a["name"]) is not None,
               f"adapter {i}: name must be letters, digits, - or _ (it's what /adapter takes)")
        where = f"adapter {a['name']!r}"
        _check(a["name"] not in names, f"{where} is listed twice")
        names.add(a["name"])
        _check(isinstance(a["url"], str) and a["url"].startswith("https://") and a["url"].endswith(".gguf"),
               f"{where}: url must be an https:// URL of a .gguf file")
        file = Path(urlparse(a["url"]).path).name
        # llama-server's --lora-scaled takes FNAME:SCALE and splits on ':' and ','.
        _check(not any(ch_ in file for ch_ in ":,%"), f"{where}: the url's file name can't contain ':', ',' or '%'")
        _check(file != c["model"]["file"] and file != c["model"]["mmproj_file"],
               f"{where}: the url's file name is the model's")
        _check(file not in files, f"{where}: another adapter downloads to the same file name, {file}")
        files.add(file)
        _check(isinstance(a["sha256"], str) and (a["sha256"] == "" or re.fullmatch(r"[0-9a-f]{64}", a["sha256"])),
               f"{where}: sha256 must be \"\" or 64 lowercase hex digits")
        _check(_is_number(a["scale"]) and 0 < a["scale"] <= ADAPTER_MAX_SCALE,
               f"{where}: scale must be a number above 0 and at most {ADAPTER_MAX_SCALE:g}")
    if c["adapters"]:
        root = os.path.expanduser(c["paths"]["root"])
        _check(not any(ch_ in root for ch_ in ":,"),
               "paths.root can't contain ':' or ',' while [[adapters]] are set "
               "(llama-server's --lora-scaled can't take such a path)")


def _validate_mcp_servers(c: dict) -> None:
    names = set()
    for i, m in enumerate(c["mcp_servers"], 1):
        # The name prefixes the server's tool names for the model, so it has
        # to fit a function name: letters, digits, - and _.
        _check(isinstance(m["name"], str) and re.fullmatch(r"[A-Za-z0-9_-]{1,32}", m["name"]) is not None,
               f"MCP server {i}: name must be 1-32 letters, digits, - or _ (it's what /mcp takes)")
        where = f"MCP server {m['name']!r}"
        _check(m["name"].lower() != "off", f"{where}: 'off' is what /mcp off takes; pick another name")
        _check(m["name"].lower() not in names, f"{where} is listed twice (names ignore case)")
        names.add(m["name"].lower())
        _check(isinstance(m["command"], list) and m["command"] != []
               and all(isinstance(a, str) and a for a in m["command"]),
               f'{where}: command must be a list of strings, e.g. ["python3", "-m", "my_mcp_server"]')
        _check(isinstance(m["env"], dict) and all(
            isinstance(k, str) and k.replace("_", "").isalnum() and isinstance(v, str) for k, v in m["env"].items()),
            f'{where}: env must be a table of NAME = "value" strings')
        _check(isinstance(m["cwd"], str), f"{where}: cwd must be a folder, or \"\" for the workspace")
        if m["cwd"]:
            _check(Path(os.path.expanduser(m["cwd"])).is_dir(), f"{where}: cwd {m['cwd']!r} isn't a folder")
        _check(_is_number(m["timeout"]) and 0 < m["timeout"] <= MCP_MAX_TIMEOUT,
               f"{where}: timeout must be seconds, above 0 and at most {MCP_MAX_TIMEOUT}")
        for key in ("sandbox", "network"):
            _check(isinstance(m[key], bool), f"{where}: {key} must be true or false")
        _check(m["workspace"] in MCP_WORKSPACE,
               f"{where}: workspace must be one of {sorted(MCP_WORKSPACE)} (what the sandbox shows of it)")
        for key in ("reads", "writable"):
            _check(isinstance(m[key], list) and all(isinstance(v, str) and v for v in m[key]),
                   f'{where}: {key} must be a list of folders, e.g. ["~/code/my-mcp-server"]')
            for v in m[key]:
                _check(os.path.isabs(os.path.expanduser(v)), f"{where}: {key} entry {v!r} must be an absolute path (or start with ~)")


def _validate(c: dict) -> None:
    b, m, s, ch = c["build"], c["model"], c["server"], c["chat"]
    _check_types(c)
    _check(b["backend"] in BACKENDS, f"build.backend must be one of {sorted(BACKENDS)}")
    if b["backend"] == "hip":
        _check(isinstance(b["hip_target"], str) and b["hip_target"].startswith("gfx"),
               'build.backend = "hip" needs build.hip_target, e.g. "gfx1201" (see rocminfo)')
    for key in ("name", "repo", "file", "mmproj_file"):
        _check(isinstance(m[key], str), f"model.{key} must be a string")
    _check(m["repo"].count("/") == 1, 'model.repo must be a Hugging Face repo id, e.g. "owner/name-gguf"')
    _check(m["file"].endswith(".gguf") and "/" not in m["file"],
           'model.file must be a .gguf file name in model.repo, e.g. "Model-Q4_K_M.gguf"')
    _check(isinstance(m["vision"], bool), "model.vision must be true or false")
    if m["vision"]:
        _check(m["mmproj_file"].endswith(".gguf") and "/" not in m["mmproj_file"],
               "model.vision = true needs model.mmproj_file (a .gguf file name in model.repo)")
    efforts = m["efforts"]
    _check(isinstance(efforts, list) and all(isinstance(e, str) and e and "," not in e for e in efforts),
           'model.efforts must be a list of effort names, e.g. ["low", "medium", "high"]')
    _check(len(set(efforts)) == len(efforts), "model.efforts has duplicates")
    if efforts:
        _check(ch["reasoning_effort"] in efforts,
               f"chat.reasoning_effort must be one of model.efforts {efforts}")
    _check(isinstance(c["options"]["server_args"], str), "options.server_args must be a string")
    model_options(c)  # raises ConfigError on a bad string or placeholder
    _check(s["cache_type_k"] in KV_TYPES and s["cache_type_v"] in KV_TYPES,
           f"server.cache_type_k/v must be one of {sorted(KV_TYPES)}")
    _check(s["flash_attn"] in FA_MODES, f"server.flash_attn must be one of {sorted(FA_MODES)}")
    if s["cache_type_v"] not in ("f16", "f32", "bf16"):
        _check(s["flash_attn"] != "off", "a quantized V cache needs server.flash_attn = 'on' or 'auto'")
    _check(1 <= int(s["port"]) <= 65535, "server.port out of range")
    _check(0 < int(s["ctx_size"]) <= 262144, "server.ctx_size must be 1..262144")
    _check(int(s["parallel"]) >= 1, "server.parallel must be >= 1")
    _check(int(s["ubatch_size"]) <= int(s["batch_size"]), "server.ubatch_size must be <= batch_size")
    _check(isinstance(s["extra_args"], list) and all(isinstance(a, str) for a in s["extra_args"]),
           "server.extra_args must be a list of strings")
    _check(int(ch["max_tokens"]) > 0, "chat.max_tokens must be > 0")
    t = c["tools"]
    _check(t["approve_edits"] in EDIT_APPROVALS,
           f"tools.approve_edits must be one of {sorted(EDIT_APPROVALS)} (running code always asks)")
    for key in ("max_steps", "max_read_lines", "max_output_chars", "max_list_entries",
                "max_grep_matches", "max_tree_depth", "run_timeout", "test_timeout",
                "web_page_chars", "web_max_pages", "web_timeout"):
        _check(isinstance(t[key], int) and not isinstance(t[key], bool) and t[key] > 0,
               f"tools.{key} must be a positive integer")
    # Below this a run's log has no room next to its header and instructions.
    _check(t["max_output_chars"] >= 2000, "tools.max_output_chars must be at least 2000")
    _check(t["web_page_chars"] <= t["max_output_chars"],
           "tools.web_page_chars must not exceed tools.max_output_chars")
    _check(isinstance(t["web_max_depth"], int) and 0 <= t["web_max_depth"] <= 5,
           "tools.web_max_depth must be 0..5")
    _check(t["web_max_pages"] <= 200, "tools.web_max_pages must be at most 200")
    _check(isinstance(t["web_enabled"], bool), "tools.web_enabled must be true or false")
    _check(isinstance(t["web_allowed_hosts"], list) and all(
        isinstance(h, str) and h and "/" not in h for h in t["web_allowed_hosts"]),
        "tools.web_allowed_hosts must be a list of host names, e.g. [\"docs.python.org\"]")
    for key in ("max_consecutive_errors", "max_repeat_calls"):
        _check(isinstance(t[key], int) and not isinstance(t[key], bool) and t[key] >= 0,
               f"tools.{key} must be a whole number (0 turns the check off)")
    _check(isinstance(t["checkpoints"], bool), "tools.checkpoints must be true or false")
    for key in ("run_sandbox", "run_display", "run_gpu"):
        _check(isinstance(t[key], bool), f"tools.{key} must be true or false")
    _check(isinstance(t["run_writable"], list) and all(isinstance(v, str) and v for v in t["run_writable"]),
           'tools.run_writable must be a list of folders, e.g. ["~/.cache/my-tool"]')
    _check(isinstance(t["run_env_keep"], list) and all(
        isinstance(v, str) and v.replace("_", "").isalnum() for v in t["run_env_keep"]),
        'tools.run_env_keep must be a list of variable names, e.g. ["DATABASE_URL"]')
    _check(isinstance(t["checkpoint_days"], int) and not isinstance(t["checkpoint_days"], bool)
           and t["checkpoint_days"] >= 0, "tools.checkpoint_days must be a whole number (0 keeps them forever)")
    _check(isinstance(ch["resume"], bool), "chat.resume must be true or false")
    _check(isinstance(ch["resume_days"], int) and not isinstance(ch["resume_days"], bool)
           and ch["resume_days"] >= 0, "chat.resume_days must be a whole number (0 keeps them forever)")
    _check(isinstance(ch["env_vars"], list) and all(
        isinstance(v, str) and v.replace("_", "").isalnum() for v in ch["env_vars"]),
        'chat.env_vars must be a list of variable names, e.g. ["VIRTUAL_ENV"]')
    _validate_adapters(c)
    _validate_mcp_servers(c)
    k = c["compaction"]
    _check(isinstance(k["enabled"], bool), "compaction.enabled must be true or false")
    for key in ("threshold", "target"):
        _check(isinstance(k[key], (int, float)) and not isinstance(k[key], bool) and 0 < k[key] < 1,
               f"compaction.{key} must be a fraction between 0 and 1, e.g. 0.7")
    _check(k["target"] < k["threshold"], "compaction.target must be below compaction.threshold")
    for key in ("keep_turns", "keep_tool_results"):
        _check(isinstance(k[key], int) and not isinstance(k[key], bool) and k[key] >= 1,
               f"compaction.{key} must be at least 1")
    _check(isinstance(k["summary_effort"], str), "compaction.summary_effort must be a string")
    if k["summary_effort"]:
        _check(k["summary_effort"] in efforts,
               f"compaction.summary_effort must be \"\" or one of model.efforts {efforts}")


EXAMPLE = HERE / ".config" / "config"  # the commented example shipped with arborist


def user_path() -> Path:
    """Your own config: $XDG_CONFIG_HOME/arborist/config, usually ~/.config/arborist/config."""
    base = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / "arborist" / "config"


def default_path() -> Path:
    """$ARBORIST_CONFIG, else your own config, else the shipped example. The file is TOML."""
    if os.environ.get("ARBORIST_CONFIG"):
        return Path(os.environ["ARBORIST_CONFIG"])
    user = user_path()
    return user if user.exists() else EXAMPLE


def ensure_user_config() -> Path | None:
    """First run: copy the shipped example to user_path(), so your settings
    aren't edits to a file git tracks. Returns the new file, or None when
    there was nothing to do ($ARBORIST_CONFIG is set, or you have one)."""
    if os.environ.get("ARBORIST_CONFIG"):
        return None
    user = user_path()
    if user.exists():
        return None
    user.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(EXAMPLE, user)
    return user


def load(path: str | os.PathLike | None = None) -> dict:
    path = Path(path or default_path())
    if not path.exists():
        raise ConfigError(f"config not found: {path}")
    with open(path, "rb") as f:
        try:
            raw = tomllib.load(f)
        except tomllib.TOMLDecodeError as e:
            raise ConfigError(f"{path}: {e}") from e
    cfg = _merge(DEFAULTS, raw)
    _validate(cfg)

    # Derived values, so the shell and Python agree on every path.
    root = Path(os.path.expanduser(cfg["paths"]["root"])).resolve()
    m = cfg["model"]
    model_file = m["file"]
    # Plain HTTP on purpose: llama-server runs locally and speaks no TLS.
    # noinspection HttpUrlsUsage
    base_url = f"http://{cfg['server']['host']}:{cfg['server']['port']}"
    cfg["derived"] = {
        "config_path": str(path.resolve()),
        "root": str(root),
        "src_dir": str(root / "llama.cpp"),
        "build_dir": str(root / "llama.cpp" / f"build-{cfg['build']['backend']}"),
        "server_bin": str(root / "llama.cpp" / f"build-{cfg['build']['backend']}" / "bin" / "llama-server"),
        # What the chat calls the model; the file name if the toml gives none.
        "model_name": m["name"].strip() or Path(model_file).stem,
        "model_dir": str(root / "models"),
        "model_file": model_file,
        "model_path": str(root / "models" / model_file),
        "model_url": f"https://huggingface.co/{m['repo']}/resolve/main/{model_file}",
        "mmproj_path": str(root / "models" / m["mmproj_file"]),
        "mmproj_url": f"https://huggingface.co/{m['repo']}/resolve/main/{m['mmproj_file']}",
        "log_dir": str(root / "logs"),
        "history_dir": str(root / "history"),
        "memory_path": str(root / "memory" / "memory.toml"),
        # /mimic's list of phrases to keep out of drafts (created on first use).
        "mimic_banned_path": str(root / "memory" / "banned_phrases.txt"),
        "checkpoint_dir": str(root / "checkpoints"),
        # Parked conversations (/resume), and the KV caches llama-server saves
        # for them (its --slot-save-path).
        "session_dir": str(root / "sessions"),
        "kv_dir": str(root / "kv"),
        "base_url": base_url,
        # [[adapters]], with where each is saved (next to the model).
        "adapters": [{**a, "path": str(root / "models" / Path(urlparse(a["url"]).path).name)}
                     for a in cfg["adapters"]],
    }
    return cfg


def model_options(cfg: dict) -> list[str]:
    """options.server_args, split like a shell would, with {efforts}/{effort} filled in."""
    raw = cfg["options"]["server_args"]
    try:
        words = shlex.split(raw)
    except ValueError as e:
        raise ConfigError(f"options.server_args: {e}") from None
    values = {"efforts": ",".join(cfg["model"]["efforts"]),
              "effort": cfg["chat"]["reasoning_effort"]}
    out = []
    for w in words:
        try:
            w = w.format(**values)
        except KeyError as e:
            raise ConfigError(f"options.server_args: unknown placeholder {{{e.args[0]}}}; "
                              "use {efforts} or {effort}") from None
        except (ValueError, IndexError) as e:
            raise ConfigError(f"options.server_args: {e} (write {{{{ or }}}} for a literal brace)") from None
        if ("{efforts}" in raw and not values["efforts"]) or ("{effort}" in raw and not values["effort"]):
            raise ConfigError("options.server_args uses {efforts}/{effort} but model.efforts "
                              "or chat.reasoning_effort is empty")
        out.append(w)
    return out


def server_args(cfg: dict) -> list[str]:
    s, d = cfg["server"], cfg["derived"]
    args = [
        "--model", d["model_path"],
        "--host", s["host"],
        "--port", str(s["port"]),
        "--n-gpu-layers", str(s["gpu_layers"]),
        "--ctx-size", str(s["ctx_size"]),
        "--flash-attn", s["flash_attn"],
        "--cache-type-k", s["cache_type_k"],
        "--cache-type-v", s["cache_type_v"],
        "--parallel", str(s["parallel"]),
        "--batch-size", str(s["batch_size"]),
        "--ubatch-size", str(s["ubatch_size"]),
        "--jinja",
        # Thinking arrives as a separate `reasoning_content` stream, so the
        # client can hide or dim it.
        "--reasoning-format", "deepseek",
        "--no-webui",
        # The fork reports model loading (incl. "offloaded N/N layers to GPU",
        # which arborist.sh checks) at level 4; the default of 3 hides it. Adds a
        # few lines per request to the log, nothing per token.
        "--log-verbosity", "4",
        # Default CORS is '*', which lets any web page open in your browser
        # call this server. Only allow localhost pages.
        "--cors-origins", "localhost",
    ]
    if int(s["threads"]) > 0:
        args += ["--threads", str(s["threads"])]
    if cfg["model"]["vision"]:
        args += ["--mmproj", d["mmproj_path"]]
    if cfg["chat"]["resume"]:
        # Lets the chat save a slot's KV cache to a file in this folder and
        # load it back (/resume). The server only takes bare file names here,
        # so no client can make it write anywhere else.
        args += ["--slot-save-path", d["kv_dir"]]
    for a in d["adapters"]:
        # Loaded at scale 0: a request that doesn't name a scale gets the
        # stored one, so an adapter is off unless asked for. (Not
        # --lora-init-without-apply: that only skips applying it at load,
        # and requests still default to --lora's 1.0.)
        args += ["--lora-scaled", f"{a['path']}:0"]
    args += model_options(cfg)
    args += s["extra_args"]
    return args


def shell_lines(cfg: dict) -> list[str]:
    b, d, s, m = cfg["build"], cfg["derived"], cfg["server"], cfg["model"]
    values = {
        "CFG_BACKEND": b["backend"],
        "CFG_REPO": b["repo"],
        "CFG_REF": b["ref"],
        "CFG_HIP_TARGET": b["hip_target"],
        "CFG_NATIVE": "ON" if b["native"] else "OFF",
        "CFG_JOBS": str(b["jobs"] or os.cpu_count() or 4),
        "CFG_VISION": "1" if m["vision"] else "0",
        "CFG_MODEL_REPO": m["repo"],
        "CFG_STARTUP_TIMEOUT": str(s["startup_timeout"]),
        **{f"CFG_{k.upper()}": str(v) for k, v in d.items() if k != "adapters"},
    }
    return [f"{k}={shlex.quote(v)}" for k, v in values.items()]


def adapter_downloads(cfg: dict) -> list[str]:
    """One line per adapter for the launcher to fetch: URL, path, SHA-256
    (may be empty), tab-separated."""
    return [f"{a['url']}\t{a['path']}\t{a['sha256']}" for a in cfg["derived"]["adapters"]]


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[1] not in ("--init", "--shell", "--server-args", "--adapters"):
        print(__doc__, file=sys.stderr)
        return 2
    if argv[1] == "--init":
        try:
            made = ensure_user_config()
        except OSError as e:
            # Not fatal: the shipped example is used as it is.
            print(f"couldn't create {user_path()} ({e}); using {EXAMPLE}", file=sys.stderr)
            return 0
        if made:
            print(made)
        return 0
    try:
        cfg = load()
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 1
    lines = {"--shell": shell_lines, "--server-args": server_args,
             "--adapters": adapter_downloads}[argv[1]](cfg)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
