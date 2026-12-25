"""Checks that every claim in the README's "Claim | Test" table names tests that exist.

    python tests/readme_claims.py

It fails on a claim with no test, and on a name that no file in tests/ defines. It
can't tell whether the test proves the claim: that takes reading both.
"""

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def problems(readme, defined):
    """What's wrong with the claims table in this text, one line per problem."""
    rows, inside = [], False
    for line in readme.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells == ["Claim", "Test"]:
            inside = True
        elif not line.startswith("|"):
            inside = False
        elif inside and set(line) - set("|-: "):
            rows.append(cells)
    if not rows:
        return ["there's no table headed Claim and Test"]
    found = []
    for claim, *rest in rows:
        names = re.findall(r"`(test_\w+)`", " ".join(rest))
        if len(rest) != 1 or not names:
            found.append(f"no test: {claim}")
        found += [f"{name} doesn't exist: {claim}" for name in names if name not in defined]
    return found


def defined_tests():
    return {node.name for path in (ROOT / "tests").glob("test_*.py")
            for node in ast.parse(path.read_text(encoding="utf-8")).body
            if isinstance(node, ast.FunctionDef)}


def main():
    found = problems((ROOT / "README.md").read_text(encoding="utf-8"), defined_tests())
    print("\n".join(found) or "every claim in README.md names tests that exist")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
