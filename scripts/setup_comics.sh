#!/usr/bin/env bash
# Run yourself on internet-connected CVC. Creates a dedicated uv environment.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."
source "$script_dir/comic_env.sh"
source_tree="${COMIC_MAESTRO_SOURCE:-/home/asingh/Comics/Comics_Maestro/DocMaestro}"
bundle="${COMIC_BUNDLE:-$COMIC_STORAGE/training_env_bundle}"
mkdir -p "$bundle" "$WANDB_DIR" "$TILELANG_TMP_DIR"
if [ -e "$COMIC_ENV" ]; then
  echo "Environment already exists at $COMIC_ENV. Inspect it before reusing; no overwrite." >&2
  exit 1
fi
uv python install 3.13
uv venv --python 3.13 "$COMIC_ENV"
uv pip compile requirements-comics.in --python "$COMIC_ENV/bin/python" \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  --emit-index-url --output-file "$bundle/requirements-comics.txt"
uv pip sync --python "$COMIC_ENV/bin/python" "$bundle/requirements-comics.txt"
wheel="$("$COMIC_ENV/bin/python" utils/package_comic_data.py --source "$source_tree" --output "$bundle")"
uv pip install --python "$COMIC_ENV/bin/python" --no-deps "$wheel"
uv pip check --python "$COMIC_ENV/bin/python"
uv pip freeze --python "$COMIC_ENV/bin/python" > "$bundle/installed.txt"
echo "Installed candidate stack. Next run utils/comic_preflight.py; no training was started."
