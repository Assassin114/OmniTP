"""Export the tokenizer files OmniTP uses from a GGUF model."""

import argparse
from pathlib import Path
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", required=True, help="GGUF model path (first shard for split models)")
    parser.add_argument("--out", required=True, type=Path, help="parent directory for tokenizer/")
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "terminal" / "tools"))
    from strata_tokenizer import extract

    extract(args.gguf, args.out)
    directory = args.out / "tokenizer"
    required = ("vocab.json", "merges.txt", "token_type.json")
    missing = [name for name in required if not (directory / name).is_file()]
    if missing:
        parser.exit(1, f"Tokenizer export incomplete in {directory}: missing {', '.join(missing)}\n")
    print(f"OmniTP tokenizer exported to {directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
