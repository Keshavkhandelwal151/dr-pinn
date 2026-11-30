#!/bin/bash
# Mac/Linux shortcut for run.py. Uses ~/Downloads/drpinn-models if it exists, otherwise downloads the models.
cd "$(dirname "$0")"
PY=$(command -v python3 || command -v python)
if [ -d "$HOME/Downloads/drpinn-models/checkpoints" ] && [ ! -f checkpoints/m5_full/final.pt ]; then
  exec "$PY" run.py --models "$HOME/Downloads/drpinn-models" "$@"
fi
exec "$PY" run.py "$@"
