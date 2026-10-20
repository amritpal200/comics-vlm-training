#!/usr/bin/env bash
set -euo pipefail
: "${COMIC_STORAGE:?Set your MN5 project/scratch storage path}"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/comic_env.sh"
bundle="${1:?Usage: bash scripts/install_comics_offline.sh /absolute/path/to/offline}"
bundle="$(cd "$bundle" && pwd)"
(cd "$bundle" && sha256sum -c SHA256SUMS)
if [ -e "$COMIC_ENV" ]; then
  echo "$COMIC_ENV already exists; refusing to overwrite it." >&2
  exit 1
fi
export UV_OFFLINE=1
# Keep the transferred runtime at this path: the venv refers to it.
python_path="$(UV_PYTHON_INSTALL_DIR="$bundle/python" "$bundle/uv" python find --offline --managed-python 3.13)"
"$bundle/uv" venv --offline --python "$python_path" "$COMIC_ENV"
"$bundle/uv" pip sync --offline --no-index --find-links "$bundle/wheels" \
  --python "$COMIC_ENV/bin/python" "$bundle/requirements.txt"
"$bundle/uv" pip check --python "$COMIC_ENV/bin/python"
echo "Environment installed offline at $COMIC_ENV. Run preflight on an allocated GPU node."
