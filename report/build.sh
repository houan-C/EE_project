#!/usr/bin/env bash
set -euo pipefail

# Compile report/專題報告書_v2.tex from any working directory.
# Options:
#   --once      Run XeLaTeX once instead of twice (faster for minor text edits)
#   --keep-aux  Keep .aux, .log, .toc, .out files after a successful build

PASSES=2
KEEP_AUX=0

for arg in "$@"; do
    case "$arg" in
        --once) PASSES=1 ;;
        --keep-aux) KEEP_AUX=1 ;;
        -h|--help)
            echo "Usage: $(basename "$0") [--once] [--keep-aux]"
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 1
            ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

TEX_PATH="report/專題報告書_v2.tex"
LOG_PATH="report/專題報告書_v2.log"
PDF_PATH="report/專題報告書_v2.pdf"
FMT_PATH="/tmp/xelatex.fmt"

run_compile() {
    if kpsewhich xelatex.fmt >/dev/null 2>&1; then
        xelatex -interaction=nonstopmode -halt-on-error -output-directory=report "$TEX_PATH" >/dev/null
    else
        if [[ ! -f "$FMT_PATH" ]]; then
            echo "[build.sh] Building missing XeLaTeX format cache at $FMT_PATH ..."
            xetex -ini -etex -output-directory=/tmp -jobname=xelatex "*xelatex.ini" >/dev/null
        fi
        xetex -fmt=/tmp/xelatex -interaction=nonstopmode -halt-on-error -output-directory=report "$TEX_PATH" >/dev/null
    fi
}

echo "[build.sh] Compiling $TEX_PATH ($PASSES pass(es))..."
for ((i = 1; i <= PASSES; i++)); do
    if ! run_compile; then
        echo "[build.sh] Compilation failed on pass $i. Check $LOG_PATH:" >&2
        tail -n 30 "$LOG_PATH" >&2 || true
        exit 1
    fi
done

if [[ -f "$LOG_PATH" ]]; then
    grep -E "Output written" "$LOG_PATH" || true
    WARN_LINES="$(grep -E "Overfull|Undefined|Warning|Error" "$LOG_PATH" || true)"
    if [[ -n "$WARN_LINES" ]]; then
        echo "[build.sh] Warnings detected:"
        echo "$WARN_LINES"
    else
        echo "[build.sh] Clean build (0 warnings / 0 overfulls)."
    fi
fi

if [[ "$KEEP_AUX" -eq 0 ]]; then
    rm -f report/*.aux report/*.log report/*.toc report/*.out
fi

echo "[build.sh] Done -> $ROOT_DIR/$PDF_PATH"
