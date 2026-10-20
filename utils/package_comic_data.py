"""Build a pure-Python data-only wheel, without installing ComicMaestro inference.

Copies the complete instructions package and schema with their JSON resources.
The content hash is in the wheel version, so changed source is never silently
reused by uv's wheel cache. No network or third-party build backend is required.
"""
import argparse
import base64
import csv
import hashlib
import io
from pathlib import Path
import zipfile


def build(source, output):
    source, output = Path(source), Path(output)
    package = source / "src/comic_maestro"
    files = [package / "__init__.py", package / "schema.py"]
    files += sorted(p for p in (package / "instructions").rglob("*")
                    if p.suffix in (".py", ".json") and "__pycache__" not in p.parts)
    if not files or not (package / "instructions/compact.py").is_file():
        raise ValueError("Expected a ComicMaestro checkout containing src/comic_maestro")
    contents = {str(p.relative_to(package.parent)): p.read_bytes() for p in files}
    checksum = hashlib.sha256()
    for name, data in sorted(contents.items()):
        checksum.update(name.encode() + b"\0" + data)
    version = "0.2.0+" + checksum.hexdigest()[:16]
    dist = f"comic_maestro_data-{version}.dist-info"
    contents[f"{dist}/METADATA"] = (
        f"Metadata-Version: 2.1\nName: comic-maestro-data\nVersion: {version}\n"
        "Requires-Python: >=3.11\nRequires-Dist: pillow>=11,<13\nRequires-Dist: pyyaml>=6,<7\n\n"
        "Data-only snapshot of ComicMaestro. No inference backends.\n"
    ).encode()
    contents[f"{dist}/WHEEL"] = b"Wheel-Version: 1.0\nGenerator: comic-data\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    records = io.StringIO()
    writer = csv.writer(records, lineterminator="\n")
    for name, data in contents.items():
        sha = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        writer.writerow([name, f"sha256={sha}", len(data)])
    writer.writerow([f"{dist}/RECORD", "", ""])
    contents[f"{dist}/RECORD"] = records.getvalue().encode()
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"comic_maestro_data-{version}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in contents.items():
            archive.writestr(name, data)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(build(args.source, args.output))
