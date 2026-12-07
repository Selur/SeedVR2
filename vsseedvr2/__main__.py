"""Command line: `python -m vsseedvr2 models` and `python -m vsseedvr2 download [model] [--model-dir DIR]`."""

from __future__ import annotations

import argparse

from . import DEFAULT_MODEL, download, models


def main() -> int:
    parser = argparse.ArgumentParser(prog="vsseedvr2")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("models", help="list the known DiT models")
    dl = sub.add_parser("download", help="download a DiT model and the VAE")
    dl.add_argument("model", nargs="?", default=DEFAULT_MODEL)
    dl.add_argument("--model-dir", default=None)
    args = parser.parse_args()
    if args.command == "models":
        print("\n".join(models()))
    else:
        download(args.model, args.model_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
