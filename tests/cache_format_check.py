"""Standalone pure-Python checks for stable ADMM cache hashing."""
from __future__ import annotations

import pathlib
import sys


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diagnostics import stable_hash  # noqa: E402


def main() -> None:
    assert stable_hash({"a": 1, "b": 2}) == stable_hash({"b": 2, "a": 1})
    assert stable_hash({"radius": 0.0008}) != stable_hash({"radius": 0.001})
    print("ADMM cache identity checks passed")


if __name__ == "__main__":
    main()
