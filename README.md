# arborist

A terminal coding assistant that runs a local model on your own GPU. One script
builds [llama.cpp](https://github.com/ggml-org/llama.cpp), downloads a GGUF
model from Hugging Face, starts the server, and drops you into a chat where the
model can read, search and edit files in the current directory, run code and
tests, and look things up on the web, asking you before anything that changes
a file, runs code, or goes online.

This is a personal project, built over a few days. It's here in case you want
to fiddle with your own version, see [License](#license).

## What it runs on

**Linux only.** Code the model writes runs in a bubblewrap sandbox, which is
a Linux feature, and the launcher is bash. macOS and native Windows aren't
supported; WSL2 is Linux and should work, but is untested.

| | Tested | Should work, untested |
|---|---|---|
| Distro | Linux Mint (Ubuntu base) | Other Debian/Ubuntu, Fedora, Arch: the launcher prints install commands for `apt`, `dnf` and `pacman` |
| GPU | AMD RX 9070 (16 GB) through Vulkan | Any GPU with a Vulkan driver; NVIDIA through CUDA (`build.backend = "cuda"`); AMD through ROCm (`"hip"`); CPU only, slowly |
| Model | PrismML's Bonsai 2.5 27B | Any GGUF model llama.cpp can run (see [Another model](#another-model)) |

The shipped settings are that tested setup. Anything in the right-hand
column is a config change away, but nobody has run it: expect to adjust
things.

## Requirements

- Python 3.11 or newer (Ubuntu 22.04's `python3` is 3.10, which is too old),
  plus [`prompt_toolkit`](https://github.com/prompt-toolkit/python-prompt-toolkit)
  for the chat prompt (listed in `pyproject.toml`). The launcher installs it with
  `pip install --target` into arborist's data folder (`~/.local/share/arborist/python-packages`)
  if it isn't already importable, so the system Python is left alone; that needs `pip`.
  Without it the chat still works, with a plain `input()` prompt. `pytest` for the tests.
- `bubblewrap` (`bwrap`) to run code the model writes
- `git`, `cmake`, `curl`, a C++ compiler; `ninja` optional but faster
- For your GPU backend: Vulkan headers and `glslc` (the default), or the CUDA
  toolkit, or ROCm
- Disk for the build plus the model (~10 GB for the default)

If something is missing, the launcher names it and prints the install command
for your distro. For the default (Vulkan) setup, all at once:

```sh
# Debian, Ubuntu, Mint
sudo apt install build-essential cmake ninja-build git curl bubblewrap python3-pip \
  libvulkan-dev glslc spirv-headers mesa-vulkan-drivers

# Fedora
sudo dnf install gcc-c++ make cmake ninja-build git curl bubblewrap python3-pip \
  vulkan-headers vulkan-loader-devel glslc spirv-headers-devel mesa-vulkan-drivers

# Arch (plus your GPU's Vulkan driver: vulkan-radeon, nvidia-utils or vulkan-intel)
sudo pacman -S base-devel cmake ninja git curl bubblewrap python-pip \
  vulkan-headers vulkan-icd-loader shaderc spirv-headers
```

## Quick start

```sh
git clone https://github.com/BProgramming/arborist ~/arborist
cd ~/some/project            # the model's tools work on this folder
~/arborist/arborist.sh
```

The first run creates your config (`~/.config/arborist/config`, a copy of the
[example](.config/config)), clones and builds llama.cpp, downloads and
checksums the model, starts the server and opens the chat. Later runs reuse
all of that. When you leave the chat, a server the script started is stopped.

On anything but a 16 GB card, stop after the config is created
(`./arborist.sh status` is enough to create it) and read
[Configuration](#configuration) before the first real run: the example's
context size assumes 16 GB of VRAM.

### Run it from anywhere with one word

Add an alias to your shell so you can just type `agent` in any project folder.
Open your bash config:

```sh
nano ~/.bashrc
```

Add this line at the bottom (change the path if you cloned it somewhere else):

```sh
alias agent="$HOME/arborist/arborist.sh"
```

Save with Ctrl-O, Enter, then exit with Ctrl-X. Load it into the current
terminal (new terminals pick it up automatically):

```sh
source ~/.bashrc
```

Now `cd` into a project and run `agent`. Everything below works through the
alias too: `agent --no-tools`, `agent status`, `agent stop`. The script finds
its own config wherever it's called from. (On zsh, use `~/.zshrc` instead.)

| Command | What it does |
|---|---|
| `./arborist.sh` | set up anything missing, start the server, open a chat |
| `./arborist.sh --workspace DIR` | same, with the tools working on `DIR` |
| `./arborist.sh --no-tools` | plain chat; the model gets no file, run or web tools |
| `./arborist.sh setup` | build and download only |
| `./arborist.sh server` | run the server in the foreground for other clients (OpenAI-compatible API) |
| `./arborist.sh update` | pull the configured llama.cpp ref and rebuild |
| `./arborist.sh rebuild` | rebuild from the current source |
| `./arborist.sh status` | what's built, downloaded and running |
| `./arborist.sh stop` | stop a server the script left running |
| `./arborist.sh task run --task FILE` | delegate one task (see [Delegated tasks](#delegated-tasks)) |

## Configuration

Your settings are in `~/.config/arborist/config` (TOML), commented line by
line; lines tagged `PERF` affect speed or memory. `/config` in the chat opens
it in `$VISUAL` or `$EDITOR` (else `nano` or `vi`), and `./arborist.sh status`
prints which file is in use. Arborist looks in three places, in this order:

1. the file `ARBORIST_CONFIG` names, if that variable is set;
2. `~/.config/arborist/config` (under `$XDG_CONFIG_HOME` if you've set one).
   The first run creates it as a copy of the example;
3. the example itself, [`.config/config`](.config/config) in the repo.

So your settings are never edits to a file git tracks, and pulling a new
arborist doesn't touch them. A setting added later that your copy doesn't
mention takes its built-in default; the example shows what's new.

**The example is one working setup** (Bonsai 2.5 27B on a 16 GB AMD card
through Vulkan), not a set of universal defaults.

### Another GPU

- `build.backend`: `vulkan` (any GPU with a Vulkan driver; the default),
  `cuda` (NVIDIA, needs the CUDA toolkit), `hip` (AMD through ROCm; also set
  `build.hip_target` to your GPU's architecture, which `rocminfo` shows) or
  `cpu`. Each backend builds into its own folder, so switching back doesn't
  rebuild.
- `server.ctx_size`: the main VRAM lever. The model file, plus the KV cache
  for that many tokens, plus 1-2 GB for the desktop, has to fit. The example
  config's comment works the numbers for Bonsai 2.5 and suggests values for
  12 GB and 8 GB cards.
- `server.gpu_layers`: lower it only as a last resort. After loading, the
  launcher prints how many layers made it onto the GPU, and warns if some
  didn't.

### Another model

Set `model.repo` and `model.file` to any GGUF on Hugging Face. Then set
`model.efforts` to the reasoning levels its chat template accepts (or `[]`
for a model with no effort control), clear `options.server_args`, and
remove any [`[[adapters]]`](#lora-adapters) (an adapter fits only the weights
it was trained on). `options.server_args` flags are specific to Bonsai, and arborist won't start with `{efforts}` in
them while `model.efforts` is empty. Check the `[chat]` sampling values
against what the model's authors recommend.

`build.repo` can stay as it is. It points at PrismML's fork of llama.cpp,
which Bonsai's PQ2_0 and PTQ1_0 files need and which runs ordinary GGUF models
too. To build stock llama.cpp instead, set `build.repo` to
`https://github.com/ggml-org/llama.cpp.git` and `build.ref` to `master`; the
next start switches the source and rebuilds. Stock llama.cpp (b11556 or newer)
can run Bonsai 2.5 too, from its `Q2_0` file: set `model.file` to
`Ternary-Bonsai-2.5-27B-Q2_0.gguf` and clear `options.server_args`. Older stock
builds load that file without complaint and produce garbage.

Everything arborist keeps lives under `paths.root` (default
`~/.local/share/arborist`): the llama.cpp source and build, model weights,
server logs, saved chats, memory (`memory/memory.toml`), workspace checkpoints, and parked
chats with their KV caches (`sessions/`, `kv/`). Output from runs
the model makes is logged in `.arborist-logs/` inside the workspace.

## Memory

The model saves notes with its `remember` tool to `memory/memory.toml` under
`paths.root`. Each note goes in one of two places: `[general]`, for facts about
you that hold everywhere, or a block named after the folder arborist was started
in, for facts about that project:

```toml
[general]
memories = ["2026-10-26: Prefers tabs over spaces"]
outdated = []

["~/code/project1"]
memories = ["2026-10-26: Tests now use pytest"]
outdated = ["2026-10-20: Tests use unittest"]
```

A session sees `[general]` plus the blocks for its own folder, the folders
above it and the folders inside it. Started in `~/code/project1` it sees notes
saved for `~/code` (say, "all my repos use ruff"); started in `~/code` it sees
the `project1` notes too. Notes for sibling folders stay out. A `--no-tools`
chat uses the folder it was started in.

`memories` go into the system prompt (up to a size limit: this folder's notes
first, then parent folders, nearest first, then general, then subfolders). `outdated` notes stay out of the prompt,
but `/recall` still finds them. When the model saves a note that looks like one
already in that block, you're shown both and asked whether to **replace** the
old one (it moves to `outdated`), **keep** both, or **skip** saving. Edit the
file freely, comments included: arborist edits it in place, adding or moving
only the lines for the notes it saves, and checks the result before writing. If
you've laid a block out in a way it can't edit safely, it reports that and
leaves the file alone. An old `memory.md` is imported into `[general]` the
first time, and renamed `memory.md.migrated`.

## Resuming

When you leave a chat (`/exit`, Ctrl-D), arborist parks it: the conversation
goes to `sessions/` under `paths.root`, and llama-server saves its KV cache
for it to `kv/`. That cache is the model's processed reading of the whole
conversation, the expensive part of every request. Start arborist in the same
folder later and the banner shows `Parked: …`; `/resume` puts the conversation
back and loads the cache into the server, so your next message is the only
new text the model has to read. `/stats` shows how much came from the cache
(`prompt 85 @ 900 tok/s, 41,203 cached`).

- **One parked chat per folder** (a `--no-tools` chat parks separately). The
  next chat you leave there replaces it. A chat you leave empty doesn't.
- **The resumed chat is the same conversation.** Same system prompt, memories
  and date as when it was parked (that's what lets the cache match), with a
  note to the model saying when it was resumed and that files may have
  changed. The model has to read files again before editing them. If web
  content was in the conversation, edits still ask in `auto` mode.
- **The cache is skipped, not wrong, when it can't match:** another model or
  KV cache type, a changed system prompt (settings or an arborist update), or
  a server that was already running before you turned this on (`agent stop`,
  then start again). The conversation still comes back; the model just reads
  it all once.
- **It costs disk**: about 64 KiB per token at f16 (a 30k-token chat is ~2 GB,
  and saving or loading it takes a few seconds). Parked chats are deleted after
  `chat.resume_days` (default 7). `chat.resume = false` turns it all off.
- The cache is saved for the chat's slot (slot 0, the only one with
  `server.parallel = 1`). If you run a delegated task or a second chat on the
  same server while the chat is open, the slot may hold the other session,
  and the saved cache won't match; nothing breaks, it just isn't reused.
  While another session is [private](#private-sessions), the cache isn't
  saved at all (the messages still park).
- **A server stays up while anyone is using it.** If the chat whose launcher
  started the server leaves while another chat or task is still attached,
  the server keeps running; `./arborist.sh stop` stops it afterwards.

## Private sessions

Type `/private` and nothing from the session is kept once you leave. You can
do it partway through a chat: the conversation carries on, and what the
session has already written is taken back first:

- **Memories the model saved this session**: you're asked about each one
  (Enter removes it, `n` keeps it). A removed note's replaced notes become
  current again. Ctrl-C at the question calls `/private` off, with nothing
  changed.
- **Input history**: this session's entries come out of the history file;
  lines from other arborist windows stay.
- **Checkpoints**: this session's move to a store in the scratch folder below
  (with the older ones, so `/undo` and `/diff` still reach as far back), and
  the normal store is rewound to how it was when the session started and
  garbage-collected, so their labels (which quote your messages) are gone
  from disk. A store the session created is deleted.
- **Logs and build output**: run logs and compiled programs are deleted, and
  this session's entries come out of the error logs.

From then on:

- **Not parked.** No `sessions/` file, no saved KV cache; `/resume` is off. On
  exit arborist asks llama-server to erase the chat's slot, so the server
  doesn't hold the conversation either. (That needs the server's cache saving,
  which `chat.resume = true` turns on; without it you're told the cache stays
  in the server's memory, never on disk, until the server stops.)
- **No memory saves.** The model gets no `remember` tool and is told why.
  Existing memories are still read, and `/recall` still works.
- **No input history.** Lines you type stay in memory for ↑ and are gone on exit.
- **Logs and checkpoints go to a scratch folder**, `private/<pid>/` under
  `paths.root`, deleted on exit. If arborist is killed before it can clean
  up, the next start deletes the folder.

**Other sessions on the same server.** Every chat and delegated task uses the
server's one cache slot, so a private session isn't alone with the model if
another session is attached. Arborist keeps track of who is (a locked file
per session under `active/` in `paths.root`; a session that crashes drops
out on its own) and tells you:

- a session that **starts while a private one is open** is warned at startup;
- a session that **goes private while others are open** is warned then, and
  again before your next message if another one has started since;
- **no session saves the cache while another one is private**, so a normal
  chat that parks can't write the private conversation to disk. It says so
  when it parks.

Only sessions sharing `paths.root` and the server's host and port see each
other; some other program pointed at the same server is invisible to this.

It lasts until you leave; `/clear` doesn't end it. What it can't take back:
files the model changed in your workspace stay changed, `/save` writes the
file you asked for, and a parked chat you `/resume`d is still parked (until
the next normal chat you leave in that folder replaces it). If anything can't
be taken back, it says what. The toolbar shows `PRIVATE` while it's on.

## LoRA adapters

A LoRA adapter is a small add-on trained for one set of weights. It can
change the model's style, teach it a domain, or fit it to your codebase.
List adapters in your config as `[[adapters]]` tables (see the commented
example there) and switch them in the chat with `/adapter`:

| | |
|---|---|
| `/adapter` | list them, with whether each is on and its scale |
| `/adapter NAME` | toggle one |
| `/adapter NAME on`, `/adapter NAME off` | set it |
| `/adapter NAME 1.5` | on, at that scale for this session (above 0, at most 2; default the entry's `scale`) |

- **Downloaded and checked like the model.** The launcher fetches each
  adapter's `url` into the models folder and checks it against `sha256`. Pin
  the URL to a commit or revision so the file can't change under you.
- **Off unless you turn it on, everywhere.** The server loads each adapter
  with `--lora-scaled PATH:0`, so a request that doesn't name a scale gets the
  plain model. That includes delegated tasks and anything else on
  `./arborist.sh server`. At scale 0 llama.cpp leaves an adapter out of the
  computation entirely. On top of that, every chat request names each
  adapter's scale, 0 while off, so a server started with one on (by hand)
  can't switch it on for you. Every session starts with all of them off, and
  the toolbar lists the ones that are on. They apply to the conversation, and
  to `/compact` summaries and `/mimic` drafts.
- **Switching makes the next reply re-read the whole conversation.**
  llama-server drops a slot's cached prompt when an adapter's scale changes,
  so the new setting applies to everything, not only the new turn.
- **The server has to have loaded it.** Adapters added to the config after
  the server started aren't loaded until it restarts (`./arborist.sh stop`,
  then start again). `/adapter` says so and leaves the adapter off, because
  llama-server silently ignores a scale for an adapter it doesn't have.
- **An adapter fits one set of weights.** Remove your adapters when you
  change the model. With none configured, `/adapter` isn't offered at all.
- **Approval prompts, the sandbox and the workspace limits don't change.** An
  adapter changes how the model behaves, not what arborist lets it do.

## MCP servers

An [MCP](https://modelcontextprotocol.io) server gives the model extra tools:
a database, an issue tracker, anything with an MCP server that talks over
stdio. List servers in your config as `[[mcp_servers]]` tables; **none runs
until you turn it on** with `/mcp NAME` in the chat:

```toml
[[mcp_servers]]
name = "notes"                                  # what /mcp takes; case doesn't matter
command = ["python3", "-m", "my_mcp_server"]    # started as is, no shell
cwd = "~/code/my-mcp-server"                     # "" (the default): the workspace
env = { NOTES_DB = "~/.local/share/my-mcp-server/notes.db" }   # set for the server
timeout = 60                                    # seconds to wait for each answer
# The sandbox (bubblewrap), on unless you turn it off:
sandbox = true                                  # false: run it as you, with your files and network
network = false                                 # true: let it use the network
workspace = "none"                              # or "read", "write": what it sees of the workspace
reads = []                                      # more folders it may read
writable = ["~/.local/share/my-mcp-server"]     # folders it may write
```

**Servers run in a sandbox by default,** the same bubblewrap sandbox code runs
use. A sandboxed server sees `/usr` and `/etc`, its own program's install folder
(found from `command`), its `cwd`, and the folders in `reads`, all read-only; the
folders in `writable`; an empty throwaway home directory; and nothing else of
yours (`~/.ssh`, other projects and arborist's data folder are invisible). It
gets no environment variables but `PATH`, `HOME`, the locale ones and its own
`env`, no network unless `network = true`, and no workspace unless `workspace`
says so (the workspace's `.git` and virtualenvs stay read-only even with
`"write"`). Folders in arborist's data folder, and writable folders that would
cover arborist's code or config, are refused. A program that needs more (a
desktop session, Docker, credentials in your home) won't work sandboxed: give it
the folders it needs, or set `sandbox = false`, and `/mcp` then says in red that
it runs unsandboxed. Without bubblewrap, a sandboxed server won't start.
Network is all or nothing: bubblewrap can't allow just one site.

| Command | What it does |
|---|---|
| `/mcp` | list the servers, which one is on, and the tools you've said [a]lways to |
| `/mcp NAME` | start that server; its tools join the model's (named `NAME__tool`) |
| `/mcp off` | stop it; its tools go away |

- **One server at a time.** Turning one on turns off the one before. Leaving
  the chat stops it.
- **Read-only local tools run without asking.** Those are the tools the server
  marks both read-only (`readOnlyHint`) and local (`openWorldHint: false`). On
  a sandboxed server with no network, every tool it marks read-only counts as
  local too, since it can't reach anything outside.
  Every other tool asks each time: it may change things, or reach outside this
  machine, or the server didn't say. Answer `[y]es`, `[n]o` (with an optional
  reason for the model) or `[a]lways`, which stops asking about that one tool
  until `/mcp off` or you leave.
- **Answers from online tools count as web content.** After one, file edits
  and new memories ask again even in `auto` mode, as after `fetch_url`.
- **Turning a server on or off changes the model's tool list,** so the next
  reply reads the whole conversation again (like switching an adapter).
- The server's messages (stderr) go to `mcp-NAME.log` in the logs folder under
  `paths.root`. A server that dies is restarted once, at the next call.
- `/config` applies `[[mcp_servers]]` changes right away; a server that's on
  keeps its old settings until you turn it off and on.
- Arborist speaks the stdio transport only (no HTTP servers) and offers servers
  none of the client features (sampling, roots, elicitation).

## Chat commands

| Command | What it does |
|---|---|
| `/help` | list the commands |
| `/exit`, `/quit` | leave (Ctrl-D works too) |
| `/clear` | forget the conversation, keep the system prompt |
| `/effort LEVEL` | how long the model thinks (levels from `model.efforts`) |
| `/think` | toggle showing the model's thinking |
| `/tools` | toggle the file, run and web tools for this session |
| `/file PATH [PATH…]` | attach file contents to your next message |
| `/system [TEXT]` | show the system prompt, or replace it (clears the conversation) |
| `/retry` | regenerate the last reply (file changes are not undone) |
| `/save [PATH]` | write the conversation to Markdown |
| `/resume` | carry on with the chat parked when you last left one in this folder, KV cache included (see [Resuming](#resuming)) |
| `/stats` | context usage and last-reply speed |
| `/recall [-n] TERM` | search the memories this folder can see, outdated ones too, and attach the hits to your next message (`-n` only shows them) |
| `/undo [ID]` | restore the workspace's files from before the model's last change (or checkpoint `ID`); previews and asks first. Files in a separate git repository nested inside the workspace aren't covered (arborist says so at startup); start it inside that repository instead |
| `/checkpoints` | list workspace checkpoints, newest first |
| `/compact` | shrink the conversation now: stub old tool output, then summarise older turns |
| `/diff [-f] [PATH…]` | files changed since this session started, in the workspace or under `PATH` (`-f`/`--full`: the whole diff) |
| `/config` | open your config in `$VISUAL` or `$EDITOR` (else nano or vi); `[tools]` changes apply right away, the rest after a restart |
| `/private` | keep nothing from this session once you leave, taking back what it has written so far (see [Private sessions](#private-sessions)) |
| `/adapter [NAME [on\|off\|SCALE]]` | switch a LoRA adapter on or off, or list them; only with `[[adapters]]` configured (see [LoRA adapters](#lora-adapters)) |
| `/mcp [NAME\|off]` | turn an MCP server on or off, or list them; only with `[[mcp_servers]]` configured (see [MCP servers](#mcp-servers)) |
| `/mimic [LIMIT] PROMPT` | write `PROMPT` in the voice of the files in this folder, into `NAME.draft` next to them (see [Writing in your voice](#writing-in-your-voice)) |

### The prompt

With `prompt_toolkit` (see [Requirements](#requirements)) the prompt helps as
you type:

- **Command menu.** Typing `/` opens a menu of commands with their help text,
  narrowing as you type. ↑/↓ or Tab pick one; Enter runs it. A name you've
  typed partway that only one command matches is finished for you when you
  press Enter (`/che` runs `/checkpoints`).
- **`/undo `** lists recent checkpoint IDs with when they were taken and what
  they were for. **`/save `** suggests `arborist_conversation_YYYYMMDDHHMMSS.md`
  (the current time) in the folder you started in. Pressing Enter without
  picking one keeps the usual meaning: newest checkpoint, or the history folder.
- **Multi-line messages.** Alt+Enter starts a new line, Enter sends. You can
  move up into earlier lines to edit them. Pasted text arrives in one piece,
  newlines included (bracketed paste), and is sent only when you press Enter.
- **History.** ↑/↓ step through earlier messages (kept in
  `~/.local/share/arborist/history/prompt_history`). Matching history shows as
  grey text after the cursor; → accepts it.
- **Toolbar** along the bottom: `Model: …, Effort: …, Tools: ON/OFF, Context: N%`.

When prompt_toolkit is missing, or input isn't a terminal, you get the plain
readline prompt instead: Enter sends, and a multi-line paste is joined into one
message.

`"""` on its own line starts and ends a multi-line message (in either prompt). Ctrl-C stops the
current reply, tool or run. A pasted path like `/etc/hosts` is sent as text,
not treated as a command; `//help me` sends the literal `/help me`. Commands
are handled by arborist and never reach the model. Arguments split like a
shell's, so quote ones with spaces: `/file "my notes.md"`.

### Writing in your voice

`/mimic` writes something new in the style of the files in the folder you
started arborist in: keep your past LinkedIn posts in one folder, say, and
start arborist there.

```text
/mimic 3000 why I stopped hand-writing migrations: the schema drift that finally convinced me
```

- **References.** Files directly in the folder (not subfolders, hidden files,
  symlinks or binaries), read newest first by modification time until they'd
  fill half the context window, or all of them. They're given to the model
  oldest first, so your recent writing sits right before the instruction.
  Editing an old file makes it the newest.
- **Output.** `NAME.draft` in the same folder, named from the time it was
  written (`mimic_20261125102108.draft`); an existing file is never replaced
  (`NAME-2.draft` instead). `.draft` files are
  never read as references, so the tool doesn't learn from its own output.
  Edit the draft until it's yours, then drop the `.draft` and it joins the set.
- **Length.** `LIMIT` is a ceiling in characters, and optional: leave it out,
  or use `0` when the prompt starts with a number (`/mimic 0 3 things…`). The
  model is asked for about that many; if the draft is longer, it gets one
  request to shorten it to a word count that lands a little under. Then the
  draft is written whatever its length, and the report says so:
  `file why-i-stopped-hand-writing-migrations.draft generated, character count = 2814 (limit 3000)`.
- **Phrases that sound machine-made.** Listed one per line in
  `~/.local/share/arborist/memory/banned_phrases.txt`, created with a starter
  list the first time. Any phrase found in the folder's files is yours, so it's
  dropped from the list there. The rest are named to the model, and any that
  turn up in the draft anyway are reported.
- **What it put in.** The report starts `read 23/41 files (context limit)` or
  `(all files)`: if a draft sounds off, check how much the model saw.

Your prompt carries the point you want to make; the files carry the voice. A
one-line topic gets you generic content in your rhythm, so give it your actual
take.

## What the model can do

| Tool | What it does | Asks you first? |
|---|---|---|
| `view_tree` | directory tree of the workspace | no |
| `outline_file` | a source file's imports, classes and functions with line numbers | no |
| `read_file` | read a text file, in pages; spreadsheets (`.ods`, `.xlsx`) come back as CSV, one section per sheet, read-only | no |
| `list_files` | find files by glob | no |
| `grep` | regex search across files | no |
| `edit_file` | replace exact text in a file | yes, with a diff (unless `approve_edits = "auto"`) |
| `write_file` | create or overwrite a file | yes, with a diff (unless `approve_edits = "auto"`) |
| `check_dependencies` | check that a file's interpreter/compiler and imports are installed | no |
| `run_file` | run a `.py`, `.rs`, `.dart`, `.js` or `.ts` file | **always** |
| `run_tests` | run the project's tests (pytest/unittest, cargo, dart/flutter, npm, node) | **always** |
| `fetch_url` | read a web page as text | **every new page**, showing the URL and the model's reason |
| `crawl_docs` | follow links (a page's sidebar and menus included) under one docs directory and search them | **once per crawl**, showing the start URL and how far it may go |
| `remember` | save a one-line note for future sessions, for this folder or everywhere | when it looks like a saved note (replace/keep/skip), or after web content is in the conversation |

`view_tree`, `list_files` and `grep` skip `.gitignore`d files. There are
guardrails for small models: a step limit per message, and a forced pause
that makes the model explain itself and ask you when it fails several times
in a row or repeats the same call. When tests fail, the model lists the bugs
and the chat asks whether to let it fix them.

## Security

This runs a model that acts on your files with your permissions. The approval
prompts are the main safety mechanism, so read them. Specifically:

- **Everything in the workspace is readable without asking.** File tools are
  confined to the folder you start from (symlinks out of it are refused, by
  `grep` and the listings as well as `read_file`), but
  inside it the model can read anything, including `.env` files, keys, and
  credential files in any subfolder. The search tools skip `.gitignore`d
  files, but `read_file` still opens one asked for by name. **Don't start
  arborist from your home directory or any folder above secrets.** It refuses
  `/`, and warns when the workspace is your home directory, `~/Documents`,
  `~/Desktop` or `~/Downloads`, or a folder holding several separate projects.
  Repos nested inside the workspace are listed with their own `.gitignore`.
- **arborist protects itself.** Its own code and config can be read by the
  model (useful for reviewing arborist with arborist) but never changed:
  edits are refused before you're asked, and runs see them read-only. Its
  data folder (`paths.root`: models, memory, chats, checkpoints) can't be
  read at all, and runs see it empty.
- **Code the model writes runs in a bubblewrap sandbox.** `run_file`,
  `run_tests` and the dependency checks before them run under `bwrap`, which
  must be installed (package `bubblewrap`); without it nothing runs. Inside,
  a run sees `/usr`, `/etc` and the toolchain folders it needs (read-only,
  with credential files in them blanked), the workspace (writable), an empty
  throwaway home directory, and a fresh `/tmp`. It has no network (loopback
  only, its own), can't reach local sockets (Docker, D-Bus, your desktop,
  the llama-server), can't read anything else of yours (`~/.ssh`, other
  projects, arborist's memory), can't see other processes, and can't create
  namespaces of its own. In the workspace, every `.git`, virtualenv and
  `node_modules`, however deep (a cloned repo in a subfolder, a venv called
  `env`), is read-only, so a run can't plant a git hook or poison an
  environment you use yourself. A run can still create a new repo or venv;
  if it does, arborist warns you and names the hooks and `.pth` files to check
  before you use git or Python there; the same goes for a symlink it
  points out of the workspace. Dependency checks get a read-only
  workspace, and the one check that asks an interpreter where its packages
  live (which may be the project's own `.venv/bin/python`) sees only `/usr`,
  `/etc` and that interpreter's install folders.
  Every run asks first, says whether the model wrote the file this session
  and whether it changed after the diff you were shown (`[v]iew` shows it),
  warns when web content is in the conversation, and lists any folder
  outside the workspace it can write; afterwards arborist lists every file it added, changed or deleted
  (by ctime, so resetting a timestamp doesn't hide an edit). The openings
  are all off by default and named in `[tools]`: `run_writable`,
  `run_env_keep`, `run_display` (your Wayland socket only; X11 isn't
  offered) and `run_gpu`. `run_sandbox = false` turns it all off, and every
  run prompt then says so in red. The model can't edit anything in `.git`,
  and arborist's own git calls ignore a repo's `core.fsmonitor`, which could
  otherwise run a command.
- **Nothing on screen can be disguised.** Model replies, program output, file
  contents in diffs, file names and URLs pass through a filter that shows
  any terminal control sequence as visible text (`␛[2K`), so nothing can
  erase or redraw a prompt, hide text, or copy to your clipboard (OSC 52).
  Bidirectional overrides ("Trojan Source") show as `<U+202E>`. Edit prompts
  highlight dotted names (`file.py`, `some.host.com`); a diff too long to
  show at once must be viewed in full before `y` is accepted; edits applied
  without asking (`auto`, or `[a]ll`) are still printed in full; saved
  memories are shown in full.
- **Every web request the model chooses asks first.** The prompt shows the
  full URL, so you can see anything tucked into it (a model that has read a
  secret could otherwise send it out inside a query string). Approval covers
  only that one call. Reading further into a page already fetched doesn't
  ask, since nothing is sent. Within one approved call, requests to the same
  host go ahead: a same-host redirect, `robots.txt`, and the pages a crawl
  reaches by following the site's own links (those URLs come from the site,
  not the model). A redirect to a different host asks again.
  `tools.web_allowed_hosts` turns the prompt off for the hosts you list,
  which reopens that leak for them; it's empty by default.
- **The model is never given credentials.** Web requests are plain GETs with
  no cookies or auth headers, only to public addresses (localhost, LAN and
  private ranges are refused, redirects included). The system prompt includes the
  values of only the environment variables named in `chat.env_vars`, so
  never list one that holds a secret.
- **Web pages can contain prompt injection.** Fetched text is labelled as
  reference, not instructions. Once web content is in the conversation,
  edits and new memories ask again even in `auto` mode. Runs always ask.
- **MCP servers run sandboxed unless you say otherwise.** By default a server
  sees only the folders its config names, gets none of your environment's
  secrets, and has no network (see [MCP servers](#mcp-servers)). With
  `sandbox = false` it runs as you, with your files, network and credentials,
  like any program you start yourself; only turn that off for servers you
  trust. Either way, its tools' markings (read-only, local) are the server's
  own claims, and they decide which tools run without asking: a lying server
  can act unasked, but sandboxed, only inside its `writable` folders, and
  offline, only on this machine. A tool that makes no claim is treated as
  changing things and going online. Approval prompts show the full arguments,
  so you can see anything the model tucks into them.
- **The server has no auth.** It listens on `127.0.0.1`, so any program
  running as any user on your machine can use it. With `chat.resume` on, that
  includes loading a parked chat's cache into a slot and prompting the model
  with it, which would let another local user read that conversation through
  the server. The server only takes bare file names, so it can't be made to
  read or write outside `kv/`. Don't change `server.host`
  to `0.0.0.0` on a network you don't trust.
- **Local data is plain text.** Saved chats include file contents the model
  read; memory notes are in `memory/memory.toml`; parked chats are in `sessions/`
  (readable only by you), with their KV caches in `kv/`; checkpoints are copies of
  workspace files (anything covered by `.gitignore` is skipped, but an
  un-ignored `.env` gets copied). All of it is under `paths.root`.
- **Supply chain.** The build uses whatever is at `build.ref`; pin a commit
  hash once you have a build you trust. The model checksum comes from the same
  Hugging Face repo as the file, so it catches a corrupt download, not a
  compromised repo.

## Delegated tasks

`task run` hands the model one job to do on its own, so another assistant (or
you) can assign work and review the result afterwards:

```sh
cd ~/some/project
agent task run --task task.md                     # auto mode (default)
agent task run --task task.md --mode interactive  # you approve each edit and run
agent task status [ID]                            # what the newest (or named) task is doing now
agent task list                                   # tasks, newest first
agent task clean ID…                              # or: clean --all
```

The model never works on your project directly. It gets a copy under
`paths.root/tasks/ID/work`, made with git: your commits plus anything
uncommitted (staged, unstaged and untracked, minus what `.gitignore` excludes).
Runs use your project's `.venv`/`venv` read-only, since the copy has none. After
a run, the harness tells the model to carry on (or to fix failing tests) until
it finishes, gets stuck, or uses up `--max-turns` (default 12) or `--timeout`
(default 30 minutes). Then the task folder holds:

| File | What's in it |
|---|---|
| `report.json` | status, the model's final report, files changed, test results, the plan, warnings |
| `changes.patch` | everything the task changed; `git -C REPO apply --3way changes.patch` |
| `transcript.md` | the whole conversation, tool calls included |
| `task.md`, `logs/` | the task as given, and output from every run |

The status is `done`, `tests_failing` (the model said it was done but its last
test run failed), `plan_incomplete` (it kept trying to finish with steps of its
plan still open), `blocked`, `out_of_steps`, `out_of_turns`, `stopped`,
`interrupted`, `timed_out` or `error`.

**The plan.** A task has one extra tool, `update_plan`. The model starts by
writing a short plan (at most 10 steps), then marks each step `in_progress` and
`done` as it goes. A step can name a test file. The model is told to write that
test first, from what the task says should happen, and the harness won't mark
the step done until `run_tests` has passed on that file (or a folder holding it)
with no edits since. Until then it stays open, and the tool result says why. A
small model will tick off work it hasn't done, so the harness checks instead of
trusting it.

Every go-ahead after a run repeats the plan and names the next step, so the
plan survives compaction. A reply that tries to finish with steps still open
is sent back; after two such replies in a row with no tool calls, the task
ends as `plan_incomplete`. `report.json` has the plan under `plan`: every step,
the ones still `open`, the ones `dropped` (taken out of the plan before they
were done), the ones `unchecked` (done with no test behind them, so
look at those yourself), and the ones gone `stale` (proven, then files changed
after, or a later run covering them failed). `task status` shows the plan too.

Compaction, in tasks and in the chat, keeps two tool results while they
matter: the newest test report when it failed, and the newest read of the file
the model last edited. If older turns get summarised, a failing report is
carried into the summary as it was.

**auto** asks nothing: edits apply in the copy, and runs go ahead only in the
bwrap sandbox with every `[tools]` opening (`run_writable`, `run_env_keep`,
`run_display`, `run_gpu`) forced off. It refuses to start without a working
sandbox. Web and memory tools are off. **interactive** uses the same copy and
report, but asks you about every edit and run as the chat does (web tools
follow `web_enabled`), and asks before telling the model to carry on. It needs
a terminal. Either way, nothing reaches your project until someone reviews and
applies the patch.

`task run` starts the server if it isn't up and leaves it running, since tasks
tend to come in batches; `agent stop` frees the GPU.

[`claude/arborist-delegate/SKILL.md`](claude/arborist-delegate/SKILL.md) is a
Claude Code skill for using this from Claude Code: when to delegate, how to
write a task a small model can follow, and how to review the result. Link it
into `~/.claude/skills/` to use it.

## Tests

```sh
pip install -r requirements-dev.txt   # pytest and prompt_toolkit
python -m pytest
```

The prompt tests drive prompt_toolkit through a pipe instead of a terminal;
they skip if it isn't installed.

Tests for missing toolchains (Rust, Dart, Node) skip themselves. Sandbox tests
skip if bwrap can't run, unless `ARBORIST_REQUIRE_SANDBOX=1` is set; CI sets it,
so they never skip there. `tests/test_audit.py` holds the two security audits:
nothing leaves without your approval or a config option, and nothing changes
on disk without being shown to you. CI runs everything on Python 3.11 and 3.13,
plus `shellcheck` on the launcher.

For what CI can't check (your distro's bwrap, your toolchains, your Wayland
session, GPU, D-Bus and Docker sockets, a running llama-server, your real
home folder):

```sh
python3 scripts/local-checks.py           # checks, then the test suite
python3 scripts/local-checks.py --window  # also opens a pygame window via Wayland
```

## License

[0BSD](LICENSE): do anything you like with it, no attribution required.
