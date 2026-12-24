#!/usr/bin/env bash
# Runs the README the way a newcomer would: its bash blocks in order in one
# shell, then each command in its table, then its Python example. CI runs this
# on a bare Ubuntu. The clone comes from this checkout instead of GitHub, so a
# pull request is tested on its own README and code.
set -euo pipefail

name=glassbox
repo=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0="url.$repo.insteadOf" \
       GIT_CONFIG_VALUE_0="https://github.com/devfrankduah/$name.git"

blocks() {
    awk -v fence="\`\`\`$1" '$0 == fence {on = 1; next} $0 == "```" {on = 0} on' "$repo/README.md"
}

# The first cell of every row in the table headed "Command". A cell that isn't
# one command in backticks fails, so no row is skipped or cut short.
table_commands() {
    awk -F'|' '/^\| Command /{getline; on = 1; next} !/^\|/{on = 0} on {
        if ($2 !~ /^ *`[^`]+` *$/) {print "not one command:" $2 > "/dev/stderr"; exit 1}
        gsub(/^ *`|` *$/, "", $2)
        print $2
    }' "$repo/README.md"
}

# A dashboard runs until it's stopped, so fetch its page and then stop it.
fetch='curl -fsS -o /dev/null --retry 30 --retry-delay 1 --retry-connrefused http://localhost:8000'
{
    echo 'set -ex'
    blocks bash
    # Not GitHub's main: the README's clone address has to be the one replaced above.
    echo "test \"\$(git rev-parse HEAD)\" = $(git -C "$repo" rev-parse HEAD)"
    table_commands |
        sed -E "s#^python -m $name\.web\$#& \& $fetch || { kill \$!; exit 1; }; kill \$!#"
    echo 'PYTHONPATH=. python ../example.py'
} > "$work/commands.sh"
blocks python > "$work/example.py"

# If the README's layout changes, fail here instead of passing on nothing.
for expected in 'git clone ' "python -m $name.demo" "python -m $name.web & curl" 'python -m pytest'; do
    grep -qF -- "$expected" "$work/commands.sh" || { echo "found no '$expected' in the README"; exit 1; }
done
grep -q "from $name import" "$work/example.py"

cd "$work"
bash commands.sh
echo "The README's command blocks, command table and Python example ran."
