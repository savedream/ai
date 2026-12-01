"""Validate an available v2.3 package without printing the underlying utterances."""
import argparse
import json
from pathlib import Path

from runtime_v23 import validate_package


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    _, summary = validate_package(args.data_dir)
    print(json.dumps({name: stats["rows"] for name, stats in summary.items()}, indent=2))
