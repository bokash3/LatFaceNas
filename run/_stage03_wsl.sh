#!/usr/bin/env bash
set -euo pipefail

MODE="$1"
ENV_NAME="$2"
PROJECT_ROOT="$3"
CHECKPOINT="$4"
ARCH_JSON="$5"
OUT_DIR="$6"
PYTHON_HINT="${7:-}"

have_export_stack() {
    "$1" - <<'PY' >/dev/null 2>&1
import importlib.util
import torch
ok = importlib.util.find_spec("litert_torch") is not None or importlib.util.find_spec("ai_edge_torch") is not None
raise SystemExit(0 if ok else 1)
PY
}

resolve_python() {
    local candidate=""

    # 1) Explicit hint from the Windows runner has highest priority.
    if [ -n "$PYTHON_HINT" ] && [ -x "$PYTHON_HINT" ]; then
        if have_export_stack "$PYTHON_HINT"; then
            echo "$PYTHON_HINT"
            return 0
        fi
        echo "[ERROR] WSL Python hint exists but lacks torch + litert_torch/ai_edge_torch: $PYTHON_HINT" >&2
        return 21
    fi

    # 2) Search common conda/venv locations directly.  This does not require conda shell init.
    local candidates=(
        "$HOME/anaconda3/envs/$ENV_NAME/bin/python"
        "$HOME/miniconda3/envs/$ENV_NAME/bin/python"
        "$HOME/miniforge3/envs/$ENV_NAME/bin/python"
        "$HOME/mambaforge/envs/$ENV_NAME/bin/python"
        "$HOME/.conda/envs/$ENV_NAME/bin/python"
        "/opt/conda/envs/$ENV_NAME/bin/python"
        "$HOME/$ENV_NAME/bin/python"
        "$HOME/.venvs/$ENV_NAME/bin/python"
        "$HOME/venvs/$ENV_NAME/bin/python"
    )
    for candidate in "${candidates[@]}"; do
        if [ -x "$candidate" ] && have_export_stack "$candidate"; then
            echo "$candidate"
            return 0
        fi
    done

    # 3) If conda itself is available, ask it for the environment path.
    if command -v conda >/dev/null 2>&1; then
        local env_path
        env_path="$(conda env list 2>/dev/null | awk -v e="$ENV_NAME" '$1==e {print $NF; exit}')"
        if [ -n "$env_path" ] && [ -x "$env_path/bin/python" ] && have_export_stack "$env_path/bin/python"; then
            echo "$env_path/bin/python"
            return 0
        fi
    fi

    # 4) Last resort: current python/python3, but only if the required export stack is present.
    for candidate in "$(command -v python 2>/dev/null || true)" "$(command -v python3 2>/dev/null || true)"; do
        if [ -n "$candidate" ] && [ -x "$candidate" ] && have_export_stack "$candidate"; then
            echo "$candidate"
            return 0
        fi
    done

    echo "[ERROR] Could not locate a WSL Python environment named '$ENV_NAME' with torch + litert_torch/ai_edge_torch." >&2
    echo "[ERROR] Checked common conda/venv paths and current python/python3." >&2
    echo "[HINT] From WSL, run:  which python ; python -c \"import torch; import litert_torch; print('OK')\"" >&2
    echo "[HINT] Or from PowerShell pass: -WslPython '/absolute/wsl/path/to/python'" >&2
    return 20
}

PYTHON_BIN="$(resolve_python)" || exit $?

echo "[WSL] distro: $(grep -s '^PRETTY_NAME=' /etc/os-release | cut -d= -f2- | tr -d '\"' || true)"
echo "[WSL] requested env: $ENV_NAME"
echo "[WSL] python: $PYTHON_BIN"
"$PYTHON_BIN" --version
"$PYTHON_BIN" - <<'PY'
import importlib.util, torch
backend = 'litert_torch' if importlib.util.find_spec('litert_torch') else ('ai_edge_torch' if importlib.util.find_spec('ai_edge_torch') else 'missing')
print(f"[WSL] torch: {torch.__version__}")
print(f"[WSL] exporter backend: {backend}")
PY

for p in "$PROJECT_ROOT" "$CHECKPOINT" "$ARCH_JSON"; do
    if [ ! -e "$p" ]; then
        echo "[ERROR] Required path is not visible inside WSL: $p" >&2
        exit 22
    fi
done

if [ "$MODE" = "preflight" ]; then
    echo "[OK] Stage 03 WSL preflight passed."
    exit 0
fi

if [ "$MODE" != "run" ]; then
    echo "[ERROR] Unknown mode: $MODE" >&2
    exit 23
fi

mkdir -p "$OUT_DIR"
cd "$PROJECT_ROOT"
"$PYTHON_BIN" "$PROJECT_ROOT/measurement/phone/export_tflite.py" \
    --supernet "$CHECKPOINT" \
    --archs "$ARCH_JSON" \
    --out-dir "$OUT_DIR" \
    --expect 42
