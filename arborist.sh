#!/usr/bin/env bash
# arborist.sh — build, download and chat with a local GGUF model.
#
#   ./arborist.sh          set up anything missing, start the server, open a chat
#                          (tools work on the current directory; pass
#                          --workspace DIR or --no-tools to change that)
#   ./arborist.sh setup    build + download only
#   ./arborist.sh server   run the server in the foreground (for other clients)
#   ./arborist.sh update   pull the latest fork and rebuild
#   ./arborist.sh rebuild  rebuild from the current source
#   ./arborist.sh status   show what's installed and whether a server is up
#   ./arborist.sh stop     stop a server this script left running
#   ./arborist.sh task run --task FILE [--mode auto|interactive]
#                          delegate one task: the model works on a copy of the
#                          project and writes a report and a patch for review
#                          (starts the server if needed and leaves it running)
#   ./arborist.sh task status [ID] | list | clean ID… | clean --all
#
# Settings, including which model, live in ~/.config/arborist/config, created
# from the example in .config/config on the first run (or point
# ARBORIST_CONFIG at another file). Inference runs in C++ (llama.cpp, or the
# fork named in the config); config + chat are Python.

set -Eeuo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"

# ------------------------------------------------------------------ output ---
if [[ -t 1 && -z "${NO_COLOR:-}" ]]; then
  B=$'\033[1m'; D=$'\033[2m'; R=$'\033[31m'; G=$'\033[32m'; Y=$'\033[33m'; X=$'\033[0m'
else
  B='' D='' R='' G='' Y='' X=''
fi
step() { printf '%s==>%s %s\n' "$G$B" "$X" "$*"; }
info() { printf '    %s%s%s\n' "$D" "$*" "$X"; }
warn() { printf '%swarning:%s %s\n' "$Y$B" "$X" "$*" >&2; }
die()  { printf '%serror:%s %s\n' "$R$B" "$X" "$*" >&2; exit 1; }

trap 'die "failed at line $LINENO: $BASH_COMMAND"' ERR

# ------------------------------------------------------------------ config ---
load_config() {
  command -v "$PY" >/dev/null || die "python3 not found"
  "$PY" -c 'import sys; sys.exit(sys.version_info < (3, 11))' \
    || die "Python 3.11+ is needed (for tomllib); found $("$PY" --version 2>&1)"
  local out made
  made="$("$PY" "$HERE/config.py" --init)" || die "could not set up the config"
  if [[ -n "$made" ]]; then
    {
      step "Created your config: $made"
      info "It's a copy of the example in $HERE/.config/config. Edit it to change the model,"
      info "GPU backend or anything else (/config in the chat opens it)."
    } >&2
  fi
  out="$("$PY" "$HERE/config.py" --shell)" || die "could not load config"
  eval "$out"
  mapfile -t SERVER_ARGS < <("$PY" "$HERE/config.py" --server-args)
  # [[adapters]]: one "URL<tab>path<tab>SHA-256" line each.
  mapfile -t ADAPTERS < <("$PY" "$HERE/config.py" --adapters)
  mkdir -p "$CFG_ROOT" "$CFG_MODEL_DIR" "$CFG_LOG_DIR" "$CFG_HISTORY_DIR" "$CFG_KV_DIR"
  PID_FILE="$CFG_ROOT/server.pid"
  # Python packages the chat uses (pyproject.toml), installed here rather than
  # into the system Python, which Debian/Ubuntu mark as externally managed.
  PY_DEPS_DIR="$CFG_ROOT/python-packages"
  SERVER_LOG="$CFG_LOG_DIR/server.log"
}

# ------------------------------------------------------------ dependencies ---
pkg_manager() {
  # The package manager whose names the install hints use; empty if unknown.
  local m
  for m in apt-get dnf pacman; do
    if command -v "$m" >/dev/null; then printf '%s' "$m"; return 0; fi
  done
}

packages_for() {
  # packages_for MANAGER GROUP: what GROUP is called on that distro family.
  case "$1:$2" in
    apt-get:base)   echo "build-essential cmake ninja-build git curl" ;;
    apt-get:vulkan) echo "libvulkan-dev glslc spirv-headers mesa-vulkan-drivers" ;;
    apt-get:cuda)   echo "nvidia-cuda-toolkit" ;;
    apt-get:bwrap)  echo "bubblewrap" ;;
    apt-get:pip)    echo "python3-pip" ;;
    dnf:base)       echo "gcc-c++ make cmake ninja-build git curl" ;;
    dnf:vulkan)     echo "vulkan-headers vulkan-loader-devel glslc spirv-headers-devel mesa-vulkan-drivers" ;;
    dnf:bwrap)      echo "bubblewrap" ;;
    dnf:pip)        echo "python3-pip" ;;
    pacman:base)    echo "base-devel cmake ninja git curl" ;;
    pacman:vulkan)  echo "vulkan-headers vulkan-icd-loader shaderc spirv-headers" ;;
    pacman:cuda)    echo "cuda" ;;
    pacman:bwrap)   echo "bubblewrap" ;;
    pacman:pip)     echo "python-pip" ;;
  esac
}

install_hint() {
  # install_hint GROUP...: the command that installs those groups here, or
  # the Debian/Ubuntu package names to look for when the distro isn't known.
  local m group pkgs="" found
  m="$(pkg_manager)"
  for group in "$@"; do
    found="$(packages_for "${m:-apt-get}" "$group")"
    pkgs+="${found:+ $found}"
  done
  [[ -z "$pkgs" ]] && return 0
  case "$m" in
    apt-get) echo "sudo apt install$pkgs" ;;
    dnf)     echo "sudo dnf install$pkgs" ;;
    pacman)  echo "sudo pacman -S$pkgs" ;;
    *)       echo "install with your package manager (Debian/Ubuntu names):$pkgs" ;;
  esac
}

check_deps() {
  local missing=() groups=(base) notes=()
  for c in git cmake curl; do command -v "$c" >/dev/null || missing+=("$c"); done
  command -v c++ >/dev/null || command -v g++ >/dev/null || missing+=("c++ compiler")
  command -v ninja >/dev/null || info "Ninja not found; using make (slower builds, same binary)."
  command -v bwrap >/dev/null \
    || info "bubblewrap (bwrap) not found: the model can't run code until it's installed ($(install_hint bwrap))."

  case "$CFG_BACKEND" in
    vulkan)
      command -v glslc >/dev/null || missing+=("glslc")
      [[ -f /usr/include/vulkan/vulkan.h ]] || missing+=("Vulkan headers")
      groups+=(vulkan)
      [[ "$(pkg_manager)" == pacman ]] \
        && notes+=("plus your GPU's Vulkan driver: vulkan-radeon, nvidia-utils or vulkan-intel")
      ;;
    cuda)
      command -v nvcc >/dev/null || missing+=("CUDA toolkit (nvcc)")
      groups+=(cuda)
      [[ -z "$(packages_for "$(pkg_manager)" cuda)" ]] \
        && notes+=("the CUDA toolkit comes from NVIDIA's repository: developer.nvidia.com/cuda-downloads")
      ;;
    hip)
      command -v hipconfig >/dev/null || missing+=("ROCm (hipconfig)")
      notes+=("ROCm comes from AMD's repository: rocm.docs.amd.com")
      ;;
  esac

  if ((${#missing[@]})); then
    printf '%smissing:%s %s\n' "$R$B" "$X" "${missing[*]}" >&2
    printf '  %s\n' "$(install_hint "${groups[@]}")" >&2
    ((${#notes[@]})) && printf '  (%s)\n' "${notes[@]}" >&2
    exit 1
  fi

  if [[ "$CFG_BACKEND" == vulkan ]] && command -v vulkaninfo >/dev/null; then
    if ! vulkaninfo --summary 2>/dev/null | grep -qiE 'deviceType *= *PHYSICAL_DEVICE_TYPE_DISCRETE_GPU'; then
      warn "Vulkan doesn't report a discrete GPU, so the model may run on an integrated GPU or the CPU. Check 'vulkaninfo --summary' and your GPU driver (an older Mesa may not know a new card)."
    fi
  fi
}

# ------------------------------------------------------- python packages ---
py_path() { printf '%s' "$PY_DEPS_DIR${PYTHONPATH:+:$PYTHONPATH}"; }

python_deps() {
  # The [project] dependencies from pyproject.toml, one per line.
  "$PY" -c 'import sys, tomllib
with open(sys.argv[1], "rb") as f:
    print("\n".join(tomllib.load(f)["project"]["dependencies"]))' "$HERE/pyproject.toml" 2>/dev/null \
    || true  # the caller reports an empty list
}

ensure_python_deps() {
  # Optional: without these the chat falls back to a plain prompt.
  if PYTHONPATH="$(py_path)" "$PY" -c 'import prompt_toolkit' 2>/dev/null; then
    return 0
  fi
  local deps=()
  mapfile -t deps < <(python_deps)
  ((${#deps[@]})) || { warn "Couldn't read the dependencies from pyproject.toml."; return 0; }
  if ! "$PY" -m pip --version >/dev/null 2>&1; then
    warn "pip isn't installed, so the chat will use the plain prompt (no command menu or toolbar)."
    info "Install pip ($(install_hint pip)) and run ./arborist.sh again."
    return 0
  fi
  step "Installing Python packages (${deps[*]}) into $PY_DEPS_DIR..."
  if ! "$PY" -m pip install --quiet --disable-pip-version-check --upgrade \
      --target "$PY_DEPS_DIR" "${deps[@]}" >"$CFG_LOG_DIR/pip-install.log" 2>&1; then
    tail -5 "$CFG_LOG_DIR/pip-install.log" >&2
    warn "Installing them failed (log: $CFG_LOG_DIR/pip-install.log); the chat will use the plain prompt."
    return 0
  fi
  info "Installed."
}

# ---------------------------------------------------------------- build ---
build_stamp() {
  # Anything that changes the binary goes in here; a mismatch forces a rebuild.
  local commit
  commit="$(git -C "$CFG_SRC_DIR" rev-parse HEAD 2>/dev/null || echo none)"
  echo "$commit|$CFG_BACKEND|$CFG_HIP_TARGET|$CFG_NATIVE"
}

fetch_source() {
  # The ref last checked out is kept beside the clone, so a build.ref (or
  # build.repo) edited in the config takes effect on the next start instead
  # of silently building the old source.
  local update="${1:-0}" ref_file="$CFG_SRC_DIR/.git/arborist-ref" origin
  if [[ ! -d "$CFG_SRC_DIR/.git" ]]; then
    step "Cloning $CFG_REPO ($CFG_REF)..."
    git clone --filter=blob:none "$CFG_REPO" "$CFG_SRC_DIR"
    update=1
  else
    origin="$(git -C "$CFG_SRC_DIR" remote get-url origin 2>/dev/null || true)"
    if [[ "$origin" != "$CFG_REPO" ]]; then
      step "build.repo changed: switching the source from $origin to $CFG_REPO..."
      git -C "$CFG_SRC_DIR" remote set-url origin "$CFG_REPO"
      update=1
    elif [[ -f "$ref_file" && "$(cat "$ref_file")" != "$CFG_REF" ]]; then
      step "build.ref changed from $(cat "$ref_file") to $CFG_REF..."
      update=1
    fi
  fi
  if ((update)); then
    step "Checking out $CFG_REF..."
    git -C "$CFG_SRC_DIR" fetch --quiet origin "$CFG_REF"
    git -C "$CFG_SRC_DIR" checkout --quiet --detach FETCH_HEAD
    info "at $(git -C "$CFG_SRC_DIR" log -1 --format='%h %cs %s')"
  fi
  # (A clone from before this file existed is taken to be at the current ref.)
  if ((update)) || [[ ! -f "$ref_file" ]]; then
    printf '%s\n' "$CFG_REF" >"$ref_file"
  fi
}

build() {
  local force="${1:-0}" stamp_file="$CFG_BUILD_DIR/.build-stamp"
  if ((!force)) && [[ -x "$CFG_SERVER_BIN" && -f "$stamp_file" ]] \
     && [[ "$(cat "$stamp_file")" == "$(build_stamp)" ]]; then
    info "Llama-server is built and current (running via $CFG_BACKEND)."
    return
  fi

  step "Building llama-server ($CFG_BACKEND, $CFG_JOBS jobs)..."
  local args=(
    -S "$CFG_SRC_DIR" -B "$CFG_BUILD_DIR"
    -DCMAKE_BUILD_TYPE=Release            # PERF: optimized build; Debug is many times slower
    -DGGML_NATIVE="$CFG_NATIVE"           # PERF: -march=native for CPU-side code
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
    -DLLAMA_OPENSSL=OFF                   # we download weights ourselves; no HTTPS in the server
  )
  command -v ninja >/dev/null && args+=(-G Ninja)
  local env_prefix=()

  case "$CFG_BACKEND" in
    vulkan)
      args+=(-DGGML_VULKAN=ON)
      ;;
    cuda)
      # FA_ALL_QUANTS: needed for a quantized KV cache with flash attention
      # (see hip below); costs build time only.
      args+=(-DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON)
      ;;
    hip)
      # PERF: compile kernels only for your GPU's architecture. A mismatch
      # here doesn't fail the build — it fails at runtime with "no kernel image".
      args+=(-DGGML_HIP=ON -DGPU_TARGETS="$CFG_HIP_TARGET"
             # Required for quantized KV cache with flash attention on HIP;
             # without it mixed K/V types abort. Costs build time only.
             -DGGML_CUDA_FA_ALL_QUANTS=ON)
      env_prefix=(env HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)")
      ;;
    cpu) ;;
  esac

  rm -f "$stamp_file"
  "${env_prefix[@]}" cmake "${args[@]}" >"$CFG_LOG_DIR/cmake-configure.log" 2>&1 \
    || { tail -30 "$CFG_LOG_DIR/cmake-configure.log" >&2; die "CMake configure failed (log: $CFG_LOG_DIR/cmake-configure.log)."; }
  # Full output goes to the log; the terminal gets a one-line progress counter.
  if ! "${env_prefix[@]}" cmake --build "$CFG_BUILD_DIR" -j "$CFG_JOBS" --target llama-server 2>&1 \
      | tee "$CFG_LOG_DIR/cmake-build.log" \
      | awk '/^\[[0-9]+\/[0-9]+\]/ { printf "\r\033[K    %s", substr($0, 1, 90); fflush() } END { print "" }' \
      || [[ ! -x "$CFG_SERVER_BIN" ]]; then
    tail -30 "$CFG_LOG_DIR/cmake-build.log" >&2
    die "Build failed (log: $CFG_LOG_DIR/cmake-build.log)."
  fi
  build_stamp >"$stamp_file"
  info "Built $CFG_SERVER_BIN."
}

# ------------------------------------------------------------- download ---
remote_info() {
  # "SHA256 BYTES" for a file, from the Hugging Face tree API; empty if unavailable.
  local file="$1"
  curl -fsSL --connect-timeout 5 --max-time 20 \
      "https://huggingface.co/api/models/$CFG_MODEL_REPO/tree/main" 2>/dev/null | "$PY" -c '
import json, sys
name = sys.argv[1]
try:
    for f in json.load(sys.stdin):
        if f.get("path") == name and f.get("lfs"):
            print(f["lfs"]["oid"], int(f["lfs"].get("size") or f.get("size") or 0)); break
except Exception:
    pass
' "$file" || true
}

download() {
  # download URL DEST [SHA256]: a pinned SHA256 is used as given; without one
  # it's asked of Hugging Face (model.repo).
  local url="$1" dest="$2" pinned="${3:-}" name ok_marker
  name="$(basename "$dest")"
  ok_marker="$dest.verified"
  [[ -f "$dest" && -f "$ok_marker" ]] && { info "$name present"; return; }

  local want="$pinned" size=0 remote
  if [[ -z "$want" ]]; then
    remote="$(remote_info "$name")"
    [[ -n "$remote" ]] && read -r want size <<<"$remote"
  fi
  [[ "$size" =~ ^[0-9]+$ ]] || size=0

  if [[ ! -f "$dest" ]]; then
    if ((size > 0)); then
      # Room for what's left to fetch, plus 100 MB to spare.
      local avail_kb have=0 need_kb
      [[ -f "$dest.part" ]] && have="$(stat -c %s "$dest.part" 2>/dev/null || echo 0)"
      avail_kb="$(df -Pk "$(dirname "$dest")" | awk 'NR==2 { print $4 }')"
      need_kb=$(( (size > have ? size - have : 0) / 1024 + 102400 ))
      ((avail_kb >= need_kb)) \
        || die "Only $((avail_kb / 1048576)) GB free in $(dirname "$dest"); $name needs $((need_kb / 1048576 + 1)) GB."
    fi
    step "Downloading $name..."
    # -C - resumes a partial .part file if a previous download was interrupted.
    curl -fL --retry 5 --retry-delay 3 -C - --progress-bar -o "$dest.part" "$url" \
      || die "Download failed — rerun to resume ($dest.part)."
    mv "$dest.part" "$dest"
  fi

  local got
  if [[ -n "$want" ]]; then
    step "Verifying $name..."
    got="$(sha256sum "$dest" | cut -d' ' -f1)"
    if [[ "$got" != "$want" ]]; then
      mv "$dest" "$dest.bad"
      die "Checksum mismatch for $name (moved to $dest.bad); rerun to download again."
    fi
    info "SHA256 ok."
    touch "$ok_marker"
  else
    # No marker: it's checked on a later start, once the checksum can be fetched.
    warn "Couldn't fetch a checksum for $name; using it unverified for now."
  fi
}

fetch_models() {
  download "$CFG_MODEL_URL" "$CFG_MODEL_PATH"
  if [[ "$CFG_VISION" == 1 ]]; then
    download "$CFG_MMPROJ_URL" "$CFG_MMPROJ_PATH"
  fi
  local line url path sha
  for line in "${ADAPTERS[@]}"; do
    IFS=$'\t' read -r url path sha <<<"$line"
    download "$url" "$path" "$sha"
  done
}

# --------------------------------------------------------------- server ---
server_up() { curl -fs -o /dev/null --max-time 2 "$CFG_BASE_URL/health"; }

start_server() {
  if server_up; then
    info "Reusing the server already running at $CFG_BASE_URL."
    STARTED_SERVER=0
    return
  fi
  step "Starting llama-server on $CFG_BASE_URL..."
  info "Log: $SERVER_LOG."
  # setsid puts the server in its own session so Ctrl-C in the chat (which
  # stops a reply) doesn't also reach the server and kill it.
  local launcher=()
  command -v setsid >/dev/null && launcher=(setsid)
  "${launcher[@]}" "$CFG_SERVER_BIN" "${SERVER_ARGS[@]}" </dev/null >"$SERVER_LOG" 2>&1 &
  SERVER_PID=$!
  echo "$SERVER_PID" >"$PID_FILE"
  STARTED_SERVER=1

  local waited=0
  # /health returns 503 while the model loads, 200 when ready.
  until server_up; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      tail -25 "$SERVER_LOG" >&2
      die "Llama-server exited during startup (full log: $SERVER_LOG)."
    fi
    ((waited >= CFG_STARTUP_TIMEOUT)) && { stop_server; die "Server not ready after ${CFG_STARTUP_TIMEOUT}s."; }
    printf '\r    %sLoading model… %ss%s' "$D" "$waited" "$X."
    sleep 1
    ((waited += 1))
  done
  # \033[K clears the rest of the progress line; \n ends it so the next
  # message starts on its own line.
  printf '\r\033[K    Loading model… Done.\n'
  report_offload
}

report_offload() {
  # Surface the line that tells you whether the GPU is actually doing the work.
  # (The fork logs the GPU's name only at debug level, so this is the one to use.)
  [[ "$CFG_BACKEND" == cpu ]] && return 0
  local offload="" _
  # The server writes its log from a background thread; give it a moment.
  for _ in {1..20}; do
    # Lowercase on purpose: this matches llama.cpp's own log text, not ours.
    offload="$(grep -m1 -E 'offloaded [0-9]+/[0-9]+ layers' "$SERVER_LOG" || true)"
    [[ -n "$offload" ]] && break
    sleep 0.25
  done
  if [[ -z "$offload" ]]; then
    info "Couldn't find the layer-offload line in the server log. If replies run at only a few tokens/sec, the GPU isn't being used (see log)."
  elif [[ "$offload" =~ offloaded\ ([0-9]+)/([0-9]+) ]] && ((BASH_REMATCH[1] < BASH_REMATCH[2])); then
    warn "Only ${BASH_REMATCH[1]} of ${BASH_REMATCH[2]} layers are on the GPU — expect a large slowdown."
    warn "Lower server.ctx_size, or use a smaller packing or quantization of the model (model.file)."
  else
    local clean_text="offloaded${offload#*offloaded}"
    info "O${clean_text:1}."
  fi
}

is_server() {
  # Whether PID is a llama-server. server.pid outlives a reboot or a crash,
  # and by then the number can belong to something else of yours.
  local cmdline
  cmdline="$(tr '\0' ' ' <"/proc/$1/cmdline" 2>/dev/null || true)"
  [[ "$cmdline" == *llama-server* ]]
}

stop_server() {
  local pid="${SERVER_PID:-}"
  [[ -z "$pid" && -f "$PID_FILE" ]] && pid="$(cat "$PID_FILE")"
  [[ -z "$pid" ]] && return 0
  if kill -0 "$pid" 2>/dev/null && ! is_server "$pid"; then
    warn "server.pid names process $pid, which isn't llama-server; leaving it alone."
  elif kill -0 "$pid" 2>/dev/null; then
    kill "$pid" 2>/dev/null || true
    for _ in {1..20}; do kill -0 "$pid" 2>/dev/null || break; sleep 0.25; done
    kill -9 "$pid" 2>/dev/null || true
  fi
  rm -f "$PID_FILE"
}

stop_server_unless_shared() {
  # On leaving a chat: other sessions (a second chat, a delegated task) may
  # still be attached to the server this launcher started.
  local n
  n="$("$PY" "$HERE/presence.py" --count 2>/dev/null || echo 0)"
  if [[ "$n" =~ ^[0-9]+$ ]] && ((n > 0)); then
    info "Leaving the server running: $n other session(s) still use it. Stop it later with ./arborist.sh stop."
    return 0
  fi
  stop_server
}

# ------------------------------------------------------------- commands ---
setup() {
  check_deps
  ensure_python_deps
  fetch_source 0
  build 0
  fetch_models
}

cmd_chat() {
  setup
  start_server
  if ((STARTED_SERVER)); then
    trap 'stop_server_unless_shared' EXIT
    trap 'exit 130' INT TERM
  fi
  # Ctrl-C belongs to the chat client (it stops a reply); keep it from
  # killing this script while chat.py runs.
  trap '' INT
  # PYTHONPATH reaches chat.py only: runs of the model's code get a minimal
  # environment without it (runners.SAFE_ENV).
  PYTHONPATH="$(py_path)" "$PY" "$HERE/chat.py" "$@" || true
  trap 'exit 130' INT
}

cmd_task() {
  # Only `task run` needs the model; list and clean just read the task folders.
  if [[ "${1:-}" == run ]]; then
    setup >&2
    start_server >&2
    # Left running on purpose: tasks tend to come in batches, and loading the
    # model takes a while. `./arborist.sh stop` frees the GPU.
  fi
  exec "$PY" "$HERE/task.py" "$@"
}

cmd_server() {
  setup
  server_up && die "A server is already running at $CFG_BASE_URL."
  step "Serving on $CFG_BASE_URL (Ctrl-C to stop)."
  exec "$CFG_SERVER_BIN" "${SERVER_ARGS[@]}"
}

cmd_status() {
  printf '%sconfig%s   %s\n' "$B" "$X" "$CFG_CONFIG_PATH"
  printf '%sbackend%s  %s\n' "$B" "$X" "$CFG_BACKEND"
  if [[ -x "$CFG_SERVER_BIN" ]]; then
    printf '%sbinary%s   %s (%s)\n' "$B" "$X" "$CFG_SERVER_BIN" \
      "$(git -C "$CFG_SRC_DIR" log -1 --format='%h %cs' 2>/dev/null || echo '?')"
  else
    printf '%sbinary%s   Not built\n' "$B" "$X"
  fi
  if [[ -f "$CFG_MODEL_PATH" ]]; then
    printf '%smodel%s    %s — %s (%s)\n' "$B" "$X" "$CFG_MODEL_NAME" "$CFG_MODEL_FILE" "$(du -h "$CFG_MODEL_PATH" | cut -f1)"
  else
    printf '%smodel%s    %s — not downloaded\n' "$B" "$X" "$CFG_MODEL_NAME"
  fi
  if server_up; then
    printf '%sserver%s   %sUp%s at %s\n' "$B" "$X" "$G" "$X" "$CFG_BASE_URL"
  else
    printf '%sserver%s   Down\n' "$B" "$X"
  fi
}

main() {
  load_config
  STARTED_SERVER=0
  local cmd="${1:-chat}"
  # Options with no command go to the chat: ./arborist.sh --workspace ~/proj
  if [[ "$cmd" == -* && "$cmd" != -h && "$cmd" != --help ]]; then
    cmd=chat
  elif (($#)); then
    shift
  fi
  case "$cmd" in
    chat)    cmd_chat "$@" ;;
    setup)   setup; step "Ready. Run ./arborist.sh to chat." ;;
    server)  cmd_server ;;
    update)  check_deps; fetch_source 1; build 1 ;;
    rebuild) check_deps; fetch_source 0; build 1 ;;
    status)  cmd_status ;;
    task)    cmd_task "$@" ;;
    stop)    stop_server; info "Stopped" ;;
    -h|--help|help) sed -n '2,21p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' ;;
    *) die "Unknown command: $cmd (try --help)." ;;
  esac
}

main "$@"
