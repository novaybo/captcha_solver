#!/usr/bin/env bash
set -euo pipefail

# Long-run training wrapper
# Usage: ./scripts/run_training_long.sh start|stop|status|logs

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

LOG_DIR="logs"
PIDFILE=".train_long.pid"
LOGFILE="$LOG_DIR/train_long.out"

mkdir -p "$LOG_DIR"

# Defaults (override by exporting env vars before calling this script)
: "${AUTO_IMPROVE:=1}"
: "${USE_FOCAL:=1}"
: "${TARGETED_AUGMENT:=1}"
: "${USE_CLASS_WEIGHTS:=1}"
: "${USE_SEQUENCE:=1}"
: "${RESUME:=1}"
: "${TRAIN_EPOCHS:=1000}"
: "${FT_EPOCHS:=200}"
: "${TRAIN_BATCH_SIZE:=16}"
: "${AUGMENT:=1}"
: "${CONF_BOOST:=5.0}"
: "${CONF_MIN:=100}"
: "${HARD_MAX:=1000}"
: "${FT_LR:=1e-4}"
: "${FOCAL_GAMMA:=2.5}"
: "${TEST_SAMPLES:=50}"
: "${BEAM_WIDTH:=3}"

_start() {
  if [ -f "$PIDFILE" ]; then
    pid=$(cat "$PIDFILE")
    if kill -0 "$pid" 2>/dev/null; then
      echo "Training already running (PID $pid). Use ./scripts/run_training_long.sh stop to stop it."; return 0
    else
      echo "Found stale PID file. Removing."; rm -f "$PIDFILE"
    fi
  fi

  echo "Starting long training: TRAIN_EPOCHS=$TRAIN_EPOCHS, FT_EPOCHS=$FT_EPOCHS"
  echo "Logs -> $LOGFILE"

  env \
    AUTO_IMPROVE="$AUTO_IMPROVE" \
    USE_FOCAL="$USE_FOCAL" \
    TARGETED_AUGMENT="$TARGETED_AUGMENT" \
    USE_CLASS_WEIGHTS="$USE_CLASS_WEIGHTS" \
    USE_SEQUENCE="$USE_SEQUENCE" \
    RESUME="$RESUME" \
    TRAIN_EPOCHS="$TRAIN_EPOCHS" \
    FT_EPOCHS="$FT_EPOCHS" \
    TRAIN_BATCH_SIZE="$TRAIN_BATCH_SIZE" \
    AUGMENT="$AUGMENT" \
    CONF_BOOST="$CONF_BOOST" \
    CONF_MIN="$CONF_MIN" \
    HARD_MAX="$HARD_MAX" \
    FT_LR="$FT_LR" \
    FOCAL_GAMMA="$FOCAL_GAMMA" \
    TEST_SAMPLES="$TEST_SAMPLES" \
    BEAM_WIDTH="$BEAM_WIDTH" \
    ./scripts/run_training.sh --train >> "$LOGFILE" 2>&1 &

  echo $! > "$PIDFILE"
  echo "Started (PID $(cat "$PIDFILE"))"
}

_stop() {
  if [ ! -f "$PIDFILE" ]; then
    echo "No PID file found."; return 0
  fi
  pid=$(cat "$PIDFILE")
  echo "Stopping PID $pid"
  kill "$pid" || true
  rm -f "$PIDFILE"
}

_status() {
  if [ -f "$PIDFILE" ]; then
    pid=$(cat "$PIDFILE")
    if kill -0 "$pid" 2>/dev/null; then
      echo "Running (PID $pid)"; ps -p "$pid" -o pid,cmd,etime || true
    else
      echo "PID file exists but process not running.";
    fi
  else
    echo "Not running.";
  fi
}

_logs() {
  tail -n 200 "$LOGFILE"
}

case "${1:-}" in
  start)
    _start ;;
  stop)
    _stop ;;
  status)
    _status ;;
  logs)
    _logs ;;
  *)
    echo "Usage: $0 start|stop|status|logs" ; exit 1 ;;
esac
