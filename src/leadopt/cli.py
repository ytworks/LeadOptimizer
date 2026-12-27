"""Offline CLI for inspecting the leadopt configuration contract."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from leadopt.config import Config, load_config


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="leadopt", allow_abbrev=False)
    commands = parser.add_subparsers(required=True)
    schema = commands.add_parser("schema", help="Print the v1 JSON Schema", allow_abbrev=False)
    schema.add_argument("--json", action="store_true", help="Write a single compact JSON object")
    schema.add_argument("--config", type=Path, help="Also validate and resolve this YAML file")
    args = parser.parse_args(argv)
    result = Config.model_json_schema()
    if args.config is not None:
        try:
            resolved = load_config(args.config)
        except (OSError, ValueError) as exc:
            print(json.dumps({"status": "invalid_input", "error": str(exc)}, ensure_ascii=False))
            return 2
        result = {"status": "ok", "schema": result, "resolved": resolved.model_dump(mode="json")}
    print(json.dumps(result, indent=None if args.json else 2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
