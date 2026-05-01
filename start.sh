#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -x ".venv/bin/streamlit" ]; then
  echo "Streamlit bulunamadi. Once su komutu calistir:"
  echo "  source .venv/bin/activate && pip install -r requirements.txt"
  exit 1
fi

exec .venv/bin/streamlit run app.py \
  --server.headless true \
  --server.port 8501 \
  --server.fileWatcherType none
