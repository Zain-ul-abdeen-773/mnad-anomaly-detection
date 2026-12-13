"""Put the production models' ONNX graphs next to the web app, verified against the registry.

    python -m scripts.fetch_web_models            # use local files when their SHA-256 matches
    python -m scripts.fetch_web_models --fetch    # otherwise download them from the GitHub Releases

The in-browser engine (web/src/engine) loads ``models/<file>.onnx`` from the site itself, because
GitHub Release downloads cannot be fetched cross-origin from a web page. The files are not committed
(63 MB each); the Pages workflow runs this script before building the site.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml

from serve.models import CACHE, REGISTRY, http_download, materialise, production

TARGET = Path("web/public/models")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fetch", action="store_true", help="download missing files from the model releases")
    parser.add_argument("--out", type=Path, default=TARGET)
    args = parser.parse_args()
    registry = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    served = 0
    for entry in production(registry):
        if "onnx" not in entry:
            print(f"{entry['name']}@{entry['version']}: no ONNX export registered, skipped")
            continue
        name = Path(entry["onnx"]["path"]).name
        source = materialise(entry, "onnx", name, CACHE, http_download if args.fetch else None)
        shutil.copyfile(source, args.out / name)
        served += 1
        print(f"{entry['name']}@{entry['version']}: {args.out / name} (SHA-256 verified)")
    if not served:
        raise SystemExit("no ONNX model registered for production")


if __name__ == "__main__":
    main()
