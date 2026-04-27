#!/usr/bin/env bash
set -euo pipefail
cd /workspace
export PATH="/usr/local/cuda/bin:${PATH:-}"
export PYTHONPATH="/workspace:${PYTHONPATH:-}"
if ! python3 -c "import openai" 2>/dev/null; then
  pip3 install "openai>=1.0" -i --default-timeout=60 https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
fi
exec python3 -m agent.agent_framework
