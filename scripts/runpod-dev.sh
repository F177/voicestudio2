#!/usr/bin/env bash
# Bootstrap + run VoiceStudio in dev mode (hot reload) on a RunPod pod.
#
# Usage (on the pod, first time or after every restart):
#   bash runpod-dev.sh            # install anything missing, then start dev:web
#   SETUP_ONLY=1 bash runpod-dev.sh   # install only, don't start servers
#
# Everything heavy lives under /workspace (the network volume) so it survives
# pod restarts: the repo, bun, uv, the uv/pip cache, and Hugging Face models.
# Re-running is idempotent and fast once the first setup has finished.
#
# Override with env vars: REPO_URL, REPO_DIR, BRANCH, WORKSPACE.
set -euo pipefail

WORKSPACE="${WORKSPACE:-/workspace}"
REPO_URL="${REPO_URL:-https://github.com/debpalash/VoiceStudio.git}"
REPO_DIR="${REPO_DIR:-$WORKSPACE/VoiceStudio}"
BRANCH="${BRANCH:-}"

log() { printf '\n==> %s\n' "$*"; }

[ -d "$WORKSPACE" ] || { echo "No $WORKSPACE directory. Attach a network volume (or set WORKSPACE)." >&2; exit 1; }

# --- Persist tools and caches on the volume --------------------------------
export BUN_INSTALL="$WORKSPACE/.bun"
export UV_INSTALL_DIR="$WORKSPACE/.local/bin"
export UV_CACHE_DIR="$WORKSPACE/.cache/uv"
export HF_HOME="${HF_HOME:-$WORKSPACE/.cache/huggingface}"
NODE_DIR="$WORKSPACE/.node"
export PATH="$NODE_DIR/bin:$BUN_INSTALL/bin:$UV_INSTALL_DIR:$PATH"
mkdir -p "$UV_INSTALL_DIR" "$UV_CACHE_DIR" "$HF_HOME"

# --- System packages (container disk: reinstalled after a pod reset) -------
need_apt=()
for cmd in git curl ffmpeg xz-utils python3; do
  bin="$cmd"; [ "$cmd" = "xz-utils" ] && bin="xz"
  command -v "$bin" >/dev/null 2>&1 || need_apt+=("$cmd")
done
if [ "${#need_apt[@]}" -gt 0 ]; then
  log "Installing system packages: ${need_apt[*]}"
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -y
  apt-get install -y "${need_apt[@]}"
fi

# --- Node 22 LTS on the volume (VoiceStudio needs >= 22.12; apt ships 18) ---
if ! [ -x "$NODE_DIR/bin/node" ]; then
  NODE_VERSION="$(curl -fsSL https://nodejs.org/dist/index.json | python3 -c \
    'import json,sys; print(next(r["version"] for r in json.load(sys.stdin) if r["lts"] and r["version"].startswith("v22.")))')"
  log "Installing Node $NODE_VERSION"
  mkdir -p "$NODE_DIR"
  curl -fsSL "https://nodejs.org/dist/$NODE_VERSION/node-$NODE_VERSION-linux-x64.tar.xz" \
    | tar xJ -C "$NODE_DIR" --strip-components=1
fi
# libsndfile is needed by most audio Python packages.
dpkg -s libsndfile1 >/dev/null 2>&1 || { apt-get update -y && apt-get install -y libsndfile1; }

# --- bun + uv (installed once onto the volume) ------------------------------
if ! command -v bun >/dev/null 2>&1; then
  log "Installing bun"
  curl -fsSL https://bun.sh/install | bash
fi
if ! command -v uv >/dev/null 2>&1; then
  log "Installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$UV_INSTALL_DIR" UV_NO_MODIFY_PATH=1 sh
fi

# --- Repo -------------------------------------------------------------------
# A checkout uploaded from your own machine (no .git) is used as-is, so the pod
# runs your fork rather than a fresh clone of upstream.
if [ ! -f "$REPO_DIR/package.json" ]; then
  log "Cloning $REPO_URL into $REPO_DIR"
  git clone "$REPO_URL" "$REPO_DIR"
fi
cd "$REPO_DIR"
if [ -n "$BRANCH" ] && [ -d .git ]; then
  git fetch origin "$BRANCH"
  git checkout "$BRANCH"
fi

# --- JS deps (fast no-op when already installed) ----------------------------
log "Installing JavaScript dependencies"
bun install

if [ "${SETUP_ONLY:-0}" = "1" ]; then
  log "Setup finished (SETUP_ONLY=1). Start later with: bun run dev:web"
  exit 0
fi

# --- audio.cpp (Fish Audio Drama 3 etc.) ------------------------------------
# The upstream Linux prebuilt needs glibc 2.43 (Ubuntu 24.04 has 2.39), so use
# a CUDA build from source. BUILD_AUDIOCPP=1 builds it once onto the volume
# (installs the CUDA 12.8 toolkit if nvcc is missing; ~10 min).
AUDIOCPP_SRC="$WORKSPACE/drama3/audio.cpp"
AUDIOCPP_BIN="$AUDIOCPP_SRC/build/linux-cuda-release/bin/audiocpp_server"
if [ "${BUILD_AUDIOCPP:-0}" = "1" ] && [ ! -x "$AUDIOCPP_BIN" ]; then
  log "Building audio.cpp v0.9.4 with CUDA"
  export PATH="/usr/local/cuda/bin:$PATH"
  if ! command -v nvcc >/dev/null 2>&1; then
    curl -fsSLo /tmp/cuda-keyring.deb \
      https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
    dpkg -i /tmp/cuda-keyring.deb
    apt-get update -y && apt-get install -y cuda-toolkit-12-8
  fi
  # Fresh containers ship an empty apt index even when CUDA is preinstalled.
  apt-get update -y && apt-get install -y cmake build-essential ccache
  [ -d "$AUDIOCPP_SRC" ] || git clone --depth 1 --branch v0.9.4 \
    https://github.com/0xShug0/audio.cpp.git "$AUDIOCPP_SRC"
  (cd "$AUDIOCPP_SRC" && scripts/build_linux.sh --backend cuda --cuda-arch native --ccache \
    --target audiocpp_cli --target audiocpp_server)
fi
if [ -x "$AUDIOCPP_BIN" ]; then
  export OMNIVOICE_AUDIOCPP_BIN="$AUDIOCPP_BIN"
  log "audio.cpp runtime: $AUDIOCPP_BIN"
fi
# Reuse Drama 3 weights already on the volume instead of a 24 GB re-download;
# DOWNLOAD_DRAMA3=1 fetches the pinned Q4_K package when it is missing.
DRAMA3_DIR="$WORKSPACE/drama3/models"
if [ "${DOWNLOAD_DRAMA3:-0}" = "1" ] && [ ! -f "$DRAMA3_DIR/drama-3-backbone-8bit-experts-Q4_K_S.gguf" ]; then
  log "Downloading Fish Audio Drama 3 weights (~24.6 GB)"
  mkdir -p "$DRAMA3_DIR"
  uvx --from "huggingface_hub[cli]" hf download Jmica/Drama-3-GGUF \
    drama-3-backbone-8bit-experts-Q4_K_S.gguf LICENSE NOTICE README.md \
    --revision 060acc8e5d9e5d16baf647c775dfe1a1438f5f35 --local-dir "$DRAMA3_DIR"
fi
if [ -f "$DRAMA3_DIR/drama-3-backbone-8bit-experts-Q4_K_S.gguf" ]; then
  export OMNIVOICE_AUDIOCPP_DRAMA3_MODEL="$DRAMA3_DIR"
  log "Fish Audio Drama 3 weights: $DRAMA3_DIR"
fi

# Speaker detection (pyannote) needs a Hugging Face token. Use the pod env
# (RunPod secret) if set, otherwise the private copy on the volume.
HF_TOKEN_FILE="$WORKSPACE/.secrets/hf_token"
if [ -z "${HF_TOKEN:-}" ] && [ -s "$HF_TOKEN_FILE" ]; then
  HF_TOKEN="$(cat "$HF_TOKEN_FILE")"
  export HF_TOKEN
fi
if [ -n "${HF_TOKEN:-}" ]; then
  log "Hugging Face token: loaded"
else
  log "HF_TOKEN is not set: dubbing treats every line as one speaker until you add it (write it to $HF_TOKEN_FILE, chmod 600)."
fi

# --- Crowd-aware separation (BS-RoFormer + Crowd RoFormer) -------------------
# Keeps audience laughter/applause in the background instead of deleting it
# with the original voice (services/speech_separation.py). Own venv: the
# audio-separator ONNX/torch pins are not the app's. SEPARATOR=demucs opts out.
if [ "${SEPARATOR:-roformer_crowd}" = "roformer_crowd" ]; then
  SEP_VENV="$WORKSPACE/.venvs/separator"
  if [ ! -x "$SEP_VENV/bin/audio-separator" ]; then
    log "Installing audio-separator (RoFormer models)"
    uv venv "$SEP_VENV" --python 3.11
    uv pip install --python "$SEP_VENV/bin/python" "audio-separator[gpu]"
  fi
  export OMNIVOICE_SEPARATOR=roformer_crowd
  export OMNIVOICE_AUDIO_SEPARATOR_BIN="$SEP_VENV/bin/audio-separator"
  export OMNIVOICE_AUDIO_SEPARATOR_MODELS="$WORKSPACE/.cache/audio-separator"
  log "Separation: BS-RoFormer + Crowd RoFormer (audience kept in the background)"
fi

# --- Delivery analysis (emotion2vec+ / AudioSet AST, docs/dubbing/delivery-analysis.md)
ANALYSIS_VENV="$WORKSPACE/.venvs/analysis"
if [ "${DELIVERY_ANALYSIS:-1}" = "1" ]; then
  if [ ! -x "$ANALYSIS_VENV/bin/python" ] || ! "$ANALYSIS_VENV/bin/python" -c "import funasr, transformers" 2>/dev/null; then
    log "Installing delivery-analysis models environment"
    uv venv "$ANALYSIS_VENV" --python 3.11
    uv pip install --python "$ANALYSIS_VENV/bin/python" torch torchaudio --index-url https://download.pytorch.org/whl/cu128
    uv pip install --python "$ANALYSIS_VENV/bin/python" funasr transformers accelerate jiwer soundfile scipy numpy
  fi
  export OMNIVOICE_DELIVERY_ANALYZER_PYTHON="$ANALYSIS_VENV/bin/python"
  log "Delivery analysis: $OMNIVOICE_DELIVERY_ANALYZER_PYTHON"
fi

# --- Local LLM (Ollama) for translation -------------------------------------
# Models live on the volume; the binary is reinstalled after a pod reset.
# VoiceStudio uses it through Settings → LLM → "Ollama (local)".
export OLLAMA_MODELS="$WORKSPACE/.ollama/models"
OLLAMA_MODEL="${OLLAMA_MODEL:-qwen2.5:14b}"
if [ "${SKIP_OLLAMA:-0}" != "1" ]; then
  mkdir -p "$OLLAMA_MODELS"
  if ! command -v ollama >/dev/null 2>&1; then
    log "Installing Ollama"
    command -v zstd >/dev/null 2>&1 || apt-get install -y zstd
    curl -fsSL https://ollama.com/install.sh | sh
  fi
  if ! curl -sf http://127.0.0.1:11434/api/version >/dev/null 2>&1; then
    # Small context + q8 KV cache keep Qwen 2.5 14B near 10 GB, and a short
    # keep-alive hands the GPU back to Whisper/Drama 3 between dubbing stages.
    OLLAMA_HOST=127.0.0.1:11434 OLLAMA_KEEP_ALIVE=2m OLLAMA_CONTEXT_LENGTH=8192 \
      OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 \
      setsid nohup ollama serve > "$WORKSPACE/ollama.log" 2>&1 < /dev/null &
    for _ in $(seq 1 30); do curl -sf http://127.0.0.1:11434/api/version >/dev/null 2>&1 && break; sleep 1; done
  fi
  ollama list 2>/dev/null | grep -q "^${OLLAMA_MODEL}" || ollama pull "$OLLAMA_MODEL"
  log "Local LLM: Ollama $OLLAMA_MODEL on 127.0.0.1:11434"
fi

# --- Run --------------------------------------------------------------------
# dev:web runs setup:api (builds the Python env; slow once, quick afterwards),
# then the FastAPI backend (:3900, auto-reload) and Vite UI (:3901, HMR).
# Both bind to localhost; reach them with an SSH tunnel:
#   ssh -L 3901:localhost:3901 -L 3900:localhost:3900 root@<pod-ip> -p <port>
# then open http://localhost:3901
log "Starting dev servers (backend :3900, UI :3901)"
exec bun run dev:web
