#!/usr/bin/env bash
# readme_commands.sh has to stop on a "Command" table row it can't read, before
# it runs anything. awk differs between systems, so CI runs this on Ubuntu too.
set -euo pipefail

tests=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir "$work/tests"
cp "$tests/readme_commands.sh" "$work/tests/"
echo "awk is $(readlink -f "$(command -v awk)")"

while IFS= read -r row; do
    row="$row" awk '{print} /^\| Command /{getline; print; print ENVIRON["row"]}' "$tests/../README.md" > "$work/README.md"
    grep -qxF -- "$row" "$work/README.md" || { echo "the test didn't add: $row"; exit 1; }
    if bash "$work/tests/readme_commands.sh" > "$work/log" 2>&1; then
        echo "passed with a malformed row: $row"; exit 1
    fi
    grep -q '^not one command:' "$work/log" || { echo "failed for another reason: $row"; cat "$work/log"; exit 1; }
    ! grep -q '^+ ' "$work/log" || { echo "ran commands before stopping: $row"; exit 1; }
    echo "stops on: $row"
done <<'ROWS'
| `echo one` or `echo two` | two commands |
| echo one | no backticks |
| see `echo one` | a sentence |
| `echo one \| cat` | a pipe, which the script would cut short |
|  | nothing |
ROWS
