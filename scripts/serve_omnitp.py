"""Start the OmniTP OpenAI-compatible HTTP service."""

import argparse
import os
from pathlib import Path
import sys


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Start the OmniTP OpenAI-compatible HTTP service.",
        epilog="Additional options are passed through to the HTTP server.",
        allow_abbrev=False,
    )
    parser.add_argument("--config", required=True, help="path to an OmniTP JSON configuration")
    parser.add_argument("--host", help="HTTP listen address")
    parser.add_argument("--port", help="HTTP listen port")
    args, extra = parser.parse_known_args()

    cuda_path = os.environ.get("CUDA_PATH")
    if os.name == "nt" and cuda_path:
        cuda_bin = Path(cuda_path) / "bin"
        path = os.environ.get("PATH", "").split(os.pathsep)
        existing = {os.path.normcase(os.path.normpath(entry.strip('"'))) for entry in path}
        cuda_dirs = [
            str(directory)
            for directory in (cuda_bin / "x64", cuda_bin)
            if directory.is_dir() and os.path.normcase(os.path.normpath(directory)) not in existing
        ]
        os.environ["PATH"] = os.pathsep.join(cuda_dirs + path)

    root = Path(__file__).resolve().parents[1]
    runtime = root / "runtime"
    if os.name == "nt" and runtime.is_dir():
        os.environ["PATH"] = os.pathsep.join((str(runtime), os.environ.get("PATH", "")))

    sys.path.insert(0, str(root / "terminal"))
    from serve.server import main as serve

    forwarded = ["--engine", "strata", "--config", args.config]
    for name in ("host", "port"):
        value = getattr(args, name)
        if value is not None:
            forwarded.extend((f"--{name}", value))
    return serve([*forwarded, *extra])


if __name__ == "__main__":
    raise SystemExit(main())
