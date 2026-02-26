#!/bin/bash
#SBATCH --job-name=qwen3-base
#SBATCH --partition=hpc-mid
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.log

set -euo pipefail

MODEL="Qwen/Qwen3-30B-A3B-Base"
PORT=8234
PROJECT_DIR="$HOME/2026/pretrain_harness"
INFO_FILE="$PROJECT_DIR/server_info.txt"

cd "$PROJECT_DIR"

# --- set up uv project if needed ---
if [ ! -f "pyproject.toml" ]; then
    echo "=== Initializing uv project ==="
    uv init --no-readme --name pretrain-harness
fi

echo "=== Installing vllm ==="
uv add vllm --quiet 2>/dev/null || uv add vllm

echo "=== Starting vLLM server ==="
echo "Node: $(hostname)"
echo "Port: $PORT"

cat > "$INFO_FILE" <<EOF
HOST=$(hostname)
PORT=$PORT
MODEL=$MODEL
EOF

echo "Server info written to $INFO_FILE"
echo "Connect with: uv run python chat.py"
echo "============================================="

uv run python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --dtype bfloat16 \
    --port "$PORT" \
    --max-model-len 32768 \
    --trust-remote-code \
    --disable-log-requests
