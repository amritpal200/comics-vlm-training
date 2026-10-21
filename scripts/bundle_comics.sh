#!/usr/bin/env bash
# User-run on CVC AFTER successful preflight/debug training.
# uv manages environments. pip is used only as a wheel downloader (uv has no
# `pip download` subcommand); nothing is installed by pip.
set -euo pipefail
resume=false
if [[ "${1:-}" == --resume ]]; then
  resume=true
  shift
fi
if (($#)); then
  echo "Usage: bash scripts/bundle_comics.sh [--resume]" >&2
  exit 1
fi
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."
source "$script_dir/comic_env.sh"
bundle="${COMIC_BUNDLE:-$COMIC_STORAGE/training_env_bundle}"
out="$bundle/offline"
if [ -e "$out/SHA256SUMS" ]; then
  echo "$out already has a completed manifest; refusing to modify it." >&2
  exit 1
fi
if [ -e "$out" ] && ! "$resume"; then
  echo "$out exists; use --resume to continue an incomplete bundle." >&2
  exit 1
fi
if "$resume" && [ ! -f "$out/requirements.txt" ]; then
  echo "Cannot resume without $out/requirements.txt." >&2
  exit 1
fi
mkdir -p "$out/wheels"
cp "$bundle/"*.whl "$out/wheels/"
cp -L "$(command -v uv)" "$out/uv"
"$COMIC_ENV/bin/python" - "$out/requirements.txt" <<'PY'
import importlib.metadata as m
from pathlib import Path
import sys
lines = sorted(f"{d.metadata['Name']}=={d.version}" for d in m.distributions())
target = Path(sys.argv[1])
content = "\n".join(lines) + "\n"
if target.exists() and target.read_text() != content:
    raise SystemExit("Installed packages changed since bundling began; use a new bundle directory.")
target.write_text(content)
PY
python_version="$("$COMIC_ENV/bin/python" -c 'import platform; print(platform.python_version())')"
uv python install --no-bin --install-dir "$out/python" "$python_version"
# pip's explicit --platform list does not imply all older glibc tags.
# MN5 glibc 2.34 also accepts e.g. NVIDIA's manylinux_2_27 wheels.
platform_args=()
for minor in {34..5}; do
  platform_args+=(--platform "manylinux_2_${minor}_x86_64")
done
platform_args+=(--platform manylinux2014_x86_64 --platform manylinux2010_x86_64
               --platform manylinux1_x86_64 --platform linux_x86_64)
uv tool run --from pip pip download --only-binary=:all: \
  --python-version 3.13 --implementation cp --abi cp313 \
  "${platform_args[@]}" \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  --find-links "$out/wheels" --dest "$out/wheels" -r "$out/requirements.txt"
git rev-parse HEAD > "$out/repo-base-commit.txt"
git diff > "$out/uncommitted.patch"
"$COMIC_ENV/bin/python" - "$out" <<'PY'
import hashlib
from pathlib import Path
import sys
root = Path(sys.argv[1])
with (root / "SHA256SUMS").open("w") as output:
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS":
            with path.open("rb") as stream:
                sha = hashlib.file_digest(stream, "sha256").hexdigest()
            output.write(f"{sha}  {path.relative_to(root)}\n")
PY
echo "Offline bundle: $out"
echo "Transfer the complete bundle, committed repo, model snapshot, catalog, and dataset."
echo "No MN5 install or job was started."
