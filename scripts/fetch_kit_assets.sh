#!/usr/bin/env bash
# Download the KiT weights and demo market data into kit_runtime/.
#
#   bash scripts/fetch_kit_assets.sh
#
# Uses hf-mirror.com because huggingface.co is not reachable from the lab
# network.  Everything lands in kit_runtime/{ckpt,data} (git-ignored).
# Point KIT_RUNTIME elsewhere to change the destination.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME="${KIT_RUNTIME:-$REPO_ROOT/kit_runtime}"
CKPT="$RUNTIME/ckpt"
DATA="$RUNTIME/data"
ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
PY="${PYTHON:-python}"

mkdir -p "$CKPT" "$DATA"

if ! "$PY" -c "import huggingface_hub" >/dev/null 2>&1; then
  echo "huggingface_hub is missing; install it first: $PY -m pip install huggingface_hub" >&2
  exit 1
fi

echo "==> KiT weights  (Lucifer744/KiT_model -> $CKPT)  via $ENDPOINT"
export CKPT_TARGET="$CKPT"
export DATA_TARGET="$DATA"
export HF_ENDPOINT="$ENDPOINT"
"$PY" - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download("Lucifer744/KiT_model", repo_type="model",
                  local_dir=os.environ["CKPT_TARGET"], local_dir_use_symlinks=False)
PY

echo "==> market data   (Lucifer744/KiT_data_demo -> $DATA)"
"$PY" - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download("Lucifer744/KiT_data_demo", repo_type="dataset",
                  local_dir=os.environ["DATA_TARGET"], local_dir_use_symlinks=False)
PY

echo "==> done"
echo "    weights: $(du -sh "$CKPT" | cut -f1)"
echo "    data   : $(du -sh "$DATA" | cut -f1)"
echo "Next: python -m kit_control.train_context_adapter --help"
