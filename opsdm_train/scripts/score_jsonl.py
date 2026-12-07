#!/usr/bin/env python3
"""Count rows whose ``correct`` field is True."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: score_jsonl.py RESULT.jsonl", file=sys.stderr)
        return 2
    path = Path(argv[1])
    n = ok = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            n += 1
            if row.get("correct") is True:
                ok += 1
    acc = (ok / n * 100.0) if n else 0.0
    print(f"{ok}/{n} = {acc:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
