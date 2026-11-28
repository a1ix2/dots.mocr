#!/usr/bin/env bash
#
# Start llama-server in router mode on a remote host, using a model preset.
#
# Typical use:
#   ./scripts/serve-router.sh --host router-host \
#       --preset presets/dots.mocr-router.ini
#
# The preset is copied to <remote-home>/bin/dots.mocr-router.ini and the
# server is started detached. The script waits for /health and prints the
# model ids that the router reports.
#
# Stop it with:
#   ./scripts/serve-router.sh --host router-host --stop
#
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

HOST="${DOTS_MOCR_HOST:-}"
PRESET=""
PORT="${DOTS_MOCR_PORT:-8900}"
MODELS_MAX="${DOTS_MOCR_MODELS_MAX:-4}"
REMOTE_DIR="${DOTS_MOCR_REMOTE_DIR:-bin}"
LLAMA_SERVER="${DOTS_MOCR_LLAMA_SERVER:-bin/llama.cpp/build-static/bin/llama-server}"
LOG_LEVEL="${DOTS_MOCR_LOG_LEVEL:-4}"
STOP=0
ALLOW_PLACEHOLDERS=0

usage() {
    cat <<'EOF'
Usage: serve-router.sh --host SSH_HOST [options]

Options:
  --host HOST              SSH host/alias of the machine running llama-server (required,
                           or set DOTS_MOCR_HOST).
  --preset FILE            Local preset.ini to copy. Default: presets/dots.mocr-router.ini
                           if present, otherwise presets/dots.mocr-router.ini.example.
  --port N                 Router HTTP port (default: 8900).
  --models-max N           Maximum simultaneously loaded models (default: 4).
  --remote-dir DIR         Remote directory for the preset, pid and log, relative to the
                           remote $HOME unless absolute (default: bin).
  --llama-server PATH      Remote llama-server binary, relative to the remote $HOME unless
                           absolute (default: bin/llama.cpp/build-static/bin/llama-server).
  --log-level N            llama-server verbosity (default: 4).
  --allow-placeholders     Start even if the preset still contains /path/to/ paths.
  --stop                   Stop a router started by this script and exit.
  -h, --help               Show this help.

Environment equivalents: DOTS_MOCR_HOST, DOTS_MOCR_PORT, DOTS_MOCR_MODELS_MAX,
DOTS_MOCR_REMOTE_DIR, DOTS_MOCR_LLAMA_SERVER, DOTS_MOCR_LOG_LEVEL.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --host) HOST="$2"; shift 2 ;;
        --preset) PRESET="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --models-max) MODELS_MAX="$2"; shift 2 ;;
        --remote-dir) REMOTE_DIR="$2"; shift 2 ;;
        --llama-server) LLAMA_SERVER="$2"; shift 2 ;;
        --log-level) LOG_LEVEL="$2"; shift 2 ;;
        --allow-placeholders) ALLOW_PLACEHOLDERS=1; shift ;;
        --stop) STOP=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ -z "$HOST" ]]; then
    echo "error: --host is required (or set DOTS_MOCR_HOST)" >&2
    usage >&2
    exit 2
fi

command -v ssh >/dev/null || { echo "error: ssh not found" >&2; exit 2; }

if [[ "$STOP" == "1" ]]; then
    ssh "$HOST" bash -s -- "$REMOTE_DIR" <<'REMOTE'
set -euo pipefail
RD="$1"
case "$RD" in /*) ;; *) RD="$HOME/$RD" ;; esac
PIDFILE="$RD/dots.mocr-router.pid"
if [[ ! -f "$PIDFILE" ]]; then
    echo "no pid file at $PIDFILE (not started by this script?)"
    exit 0
fi
PID="$(cat "$PIDFILE")"
if [[ -z "$PID" ]] || ! kill -0 "$PID" 2>/dev/null; then
    echo "router is not running (stale pid $PID)"
    rm -f "$PIDFILE"
    exit 0
fi
kill -TERM -- "-$PID" 2>/dev/null || kill -TERM "$PID" 2>/dev/null || true
for _ in $(seq 1 20); do
    kill -0 "$PID" 2>/dev/null || break
    sleep 0.5
done
kill -KILL -- "-$PID" 2>/dev/null || true
rm -f "$PIDFILE"
echo "stopped router (pid $PID)"
REMOTE
    exit 0
fi

# Resolve the preset.
if [[ -z "$PRESET" ]]; then
    if [[ -f "$ROOT/presets/dots.mocr-router.ini" ]]; then
        PRESET="$ROOT/presets/dots.mocr-router.ini"
    else
        PRESET="$ROOT/presets/dots.mocr-router.ini.example"
        echo "note: using the example preset ($PRESET); copy it to presets/dots.mocr-router.ini and edit the paths."
    fi
fi
if [[ ! -f "$PRESET" ]]; then
    echo "error: preset not found: $PRESET" >&2
    exit 2
fi
if [[ "$ALLOW_PLACEHOLDERS" != "1" ]] && grep -v '^[[:space:]]*[;#]' "$PRESET" | grep -q '/path/to/'; then
    echo "error: preset still contains /path/to/ placeholders: $PRESET" >&2
    echo "       edit the paths, or pass --allow-placeholders to start anyway." >&2
    exit 2
fi
command -v scp >/dev/null || { echo "error: scp not found" >&2; exit 2; }

# Create the remote directory and copy the preset.
ssh "$HOST" bash -s -- "$REMOTE_DIR" <<'REMOTE'
set -euo pipefail
RD="$1"
case "$RD" in /*) ;; *) RD="$HOME/$RD" ;; esac
mkdir -p "$RD"
REMOTE
scp -q "$PRESET" "$HOST:$REMOTE_DIR/dots.mocr-router.ini"

# Start the router. setsid makes it a process-group leader so --stop can
# terminate the router and all model children together.
RUNNING="$(ssh "$HOST" "pgrep -x llama-server | tr '\n' ' '" 2>/dev/null || true)"
if [[ -n "${RUNNING// /}" ]]; then
    echo "warning: llama-server already running on $HOST (pids: $RUNNING); VRAM may be contended" >&2
fi

START_SCRIPT="$(mktemp "${TMPDIR:-/tmp}/dots.mocr-router-start.XXXXXX")"
trap 'rm -f "$START_SCRIPT"' EXIT
cat >"$START_SCRIPT" <<'REMOTE'
set -euo pipefail
RD="$1"; SERVER="$2"; PORT="$3"; MAX="$4"; LV="$5"
case "$RD" in /*) ;; *) RD="$HOME/$RD" ;; esac
case "$SERVER" in /*) ;; *) SERVER="$HOME/$SERVER" ;; esac
PIDFILE="$RD/dots.mocr-router.pid"
if [[ -f "$PIDFILE" ]]; then
    OLD="$(cat "$PIDFILE")"
    if [[ -n "$OLD" ]] && kill -0 "$OLD" 2>/dev/null; then
        echo "error: router already running with pid $OLD" >&2
        exit 3
    fi
fi
if [[ ! -x "$SERVER" ]]; then
    echo "error: llama-server not executable: $SERVER" >&2
    exit 2
fi
nohup setsid "$SERVER" \
    --models-preset "$RD/dots.mocr-router.ini" \
    --models-max "$MAX" \
    --no-ui --host 0.0.0.0 --port "$PORT" -lv "$LV" \
    --log-file "$RD/dots.mocr-router.log" \
    </dev/null >"$RD/dots.mocr-router.out" 2>&1 &
PID=$!
echo "$PID" >"$PIDFILE"
echo "$PID"
REMOTE
START_PID="$(ssh "$HOST" bash -s -- "$REMOTE_DIR" "$LLAMA_SERVER" "$PORT" "$MODELS_MAX" "$LOG_LEVEL" < "$START_SCRIPT")"
rm -f "$START_SCRIPT"

echo "started router on $HOST (pid $START_PID, port $PORT)"
echo "waiting for the router to load all preset models ..."

READY=0
MODELS_JSON=""
for _ in $(seq 1 90); do
    MODELS_JSON="$(ssh "$HOST" "curl -fsS -m 3 http://127.0.0.1:$PORT/v1/models" 2>/dev/null || true)"
    TOTAL="$(printf '%s' "$MODELS_JSON" | grep -o '"id":"[^"]*"' | wc -l | tr -d ' ' || true)"
    LOADED="$(printf '%s' "$MODELS_JSON" | grep -o '"value":"loaded"' | wc -l | tr -d ' ' || true)"
    if [[ "$TOTAL" -gt 0 && "$LOADED" == "$TOTAL" ]]; then
        READY=1
        break
    fi
    sleep 2
done

if [[ "$READY" != "1" ]]; then
    echo "error: not all models loaded; check $REMOTE_DIR/dots.mocr-router.log on $HOST" >&2
    printf '%s' "$MODELS_JSON" | grep -o '"id":"[^"]*"\|"value":"[^"]*"' | sed 's/^/  /' >&2 || true
    exit 1
fi

echo "ready ($LOADED/$TOTAL models loaded):"
printf '%s' "$MODELS_JSON" | grep -o '"id":"[^"]*"' | cut -d'"' -f4 | sed 's/^/  - /' || true

cat <<EOF

Client:
  python -m dots_mocr.parser --ip <host-address> --port $PORT \\
    --model_names dots.mocr-1,dots.mocr-2 \\
    --describe_model_names desc-1,desc-2 \\
    --num_thread 8 --describe_num_thread 2 \\
    --describe-image --aggregate paper.pdf

Stop:
  $0 --host $HOST --stop
EOF
