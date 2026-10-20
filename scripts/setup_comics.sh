#!/usr/bin/env bash
# Run yourself on internet-connected CVC. Creates a dedicated uv environment.
set -euo pipefail
resume=false
if [[ $# -eq 1 && "$1" == --resume ]]; then
  resume=true
elif [[ $# -ne 0 ]]; then
  echo "Usage: bash scripts/setup_comics.sh [--resume]" >&2
  exit 2
fi
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."
source "$script_dir/comic_env.sh"
source_tree="${COMIC_MAESTRO_SOURCE:-/home/asingh/Comics/Comics_Maestro/DocMaestro}"
bundle="${COMIC_BUNDLE:-$COMIC_STORAGE/training_env_bundle}"
if [ -e "$COMIC_ENV" ]; then
  if ! "$resume"; then
    echo "Environment already exists at $COMIC_ENV. Use --resume to retry setup in it." >&2
    exit 1
  fi
  if [[ ! -f "$COMIC_ENV/pyvenv.cfg" || ! -x "$COMIC_ENV/bin/python" ]]; then
    echo "Cannot resume: $COMIC_ENV is not a usable virtual environment." >&2
    exit 1
  fi
  "$COMIC_ENV/bin/python" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 13) and sys.prefix != sys.base_prefix else "Resume requires a Python 3.13 virtual environment")'
elif "$resume"; then
  echo "Cannot resume: $COMIC_ENV does not exist. Run setup without --resume." >&2
  exit 1
else
  uv python install 3.13
  uv venv --python 3.13 "$COMIC_ENV"
fi
mkdir -p "$bundle" "$WANDB_DIR" "$TILELANG_TMP_DIR"
# Route only PyTorch ecosystem packages to cu130; ordinary dependencies use PyPI.
# Repeat routing during sync because index annotations are comments, not settings.
uv pip compile requirements-comics.in --python "$COMIC_ENV/bin/python" \
  --torch-backend cu130 --default-index https://pypi.org/simple \
  --emit-index-annotation --output-file "$bundle/requirements-comics.txt"
uv pip sync --python "$COMIC_ENV/bin/python" \
  --torch-backend cu130 --default-index https://pypi.org/simple \
  "$bundle/requirements-comics.txt"
wheel="$("$COMIC_ENV/bin/python" utils/package_comic_data.py --source "$source_tree" --output "$bundle")"
uv pip install --python "$COMIC_ENV/bin/python" --no-deps "$wheel"
uv pip check --python "$COMIC_ENV/bin/python"
uv pip freeze --python "$COMIC_ENV/bin/python" > "$bundle/installed.txt"
echo "Installed candidate stack. Next run utils/comic_preflight.py; no training was started."
