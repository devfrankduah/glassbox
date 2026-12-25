#!/usr/bin/env bash
# Runs the README the way a newcomer would: its bash blocks in order in one
# shell, then each command in its table, then its Python example. CI runs this
# on a bare Ubuntu, and on Windows in Command Prompt, with the two changes the
# README asks for there. The clone comes from this checkout instead of GitHub, so
# a pull request is tested on its own README and code.
set -euo pipefail

name=glassbox
repo=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
windows=
if command -v cygpath > /dev/null; then      # Git's bash on Windows
    windows=yes
    repo=$(cygpath -m "$repo")      # C:/..., which programs outside this shell understand
fi
tr -d '\r' < "$repo/README.md" > "$work/README.md"     # Git writes Windows line ends there
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0="url.$repo.insteadOf" \
       GIT_CONFIG_VALUE_0="https://github.com/devfrankduah/$name.git"

blocks() {
    awk -v fence="\`\`\`$1" '$0 == fence {on = 1; next} $0 == "```" {on = 0} on' "$work/README.md"
}

# The first cell of every row in the table headed "Command". A cell that isn't
# one command in backticks fails, so no row is skipped or cut short.
table_commands() {
    awk -F'|' '/^\| Command /{getline; on = 1; next} !/^\|/{on = 0} on {
        if ($2 !~ /^ *`[^`]+` *$/) {print "not one command:" $2 > "/dev/stderr"; exit 1}
        gsub(/^ *`|` *$/, "", $2)
        print $2
    }' "$work/README.md"
}

# The commands as a Command Prompt script that stops at the first one that fails.
for_windows() {
    grep -qF 'with `py` instead of `python3`' "$work/README.md"
    grep -qF '`.venv\Scripts\activate` instead of the `source` line' "$work/README.md"
    sed -E -e '/^set -ex$/d' -e 's#^python3 #py #' \
        -e 's#^source \.venv/bin/activate$#call .venv\\Scripts\\activate#' \
        -e 's#^PYTHONPATH=\. (.*)$#set PYTHONPATH=.\&\& \1#' "$work/commands.sh" |
        awk '{print; print "@if %errorlevel% neq 0 exit /b 1"}
             # A computer can have a python of its own, so the rest would run without this too.
             /^call /{print "python -c \"import sys; sys.exit(sys.prefix == sys.base_prefix)\" || exit /b 1"}
             END {print "echo > finished"}'
}

# A dashboard runs until it's stopped, so fetch its page and then stop it.
fetch='--retry 30 --retry-delay 1 --retry-connrefused http://localhost:8000'
if [[ $windows ]]; then
    dashboard="powershell -NoProfile -Command \"\$server = Start-Process python '-m $name.web' -NoNewWindow -PassThru;\
 curl.exe -fsS -o NUL $fetch; \$failed = \$LASTEXITCODE; taskkill /t /f /pid \$server.Id; exit \$failed\""
else
    dashboard="python -m $name.web & curl -fsS -o /dev/null $fetch || { kill \$!; exit 1; }; kill \$!"
fi
{
    echo 'set -ex'
    blocks bash
    # Not GitHub's main: the README's clone address has to be the one replaced above.
    echo "git diff --exit-code $(git -C "$repo" rev-parse HEAD)"
    table_commands |
        awk -v web="python -m $name.web" -v dashboard="$dashboard" '{print ($0 == web ? dashboard : $0)}'
    echo 'PYTHONPATH=. python ../example.py'
} > "$work/commands.sh"
blocks python > "$work/example.py"

# If the README's layout changes, fail here instead of passing on nothing.
for expected in 'git clone ' "python -m $name.demo" "$dashboard" 'python -m pytest'; do
    grep -qF -- "$expected" "$work/commands.sh" || { echo "found no '$expected' in the README"; exit 1; }
done
grep -q "from $name import" "$work/example.py"

cd "$work"
if [[ $windows ]]; then
    for_windows > commands.cmd
    cmd //c commands.cmd
    test -e "$name/finished" || { echo "the commands stopped early"; exit 1; }
else
    bash commands.sh
fi
echo "The README's command blocks, command table and Python example ran."
