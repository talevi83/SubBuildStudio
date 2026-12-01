#!/usr/bin/env bash
# Writes <file>.sha256 next to each file ("<hash>  <file name>", the format `sha256sum -c` reads),
# so a downloaded installer can be checked against the one the release workflow built:
#   .github/scripts/write-sha256.sh <file>...
# Linux has sha256sum, macOS shasum, the Windows runner's Git Bash both.
set -euo pipefail
[[ $# -gt 0 ]] || { echo "usage: $0 <file>..." >&2; exit 2; }

hash_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}

for file in "$@"; do
    printf '%s  %s\n' "$(hash_of "$file" | tr -d '\\')" "$(basename "$file")" > "$file.sha256"
    cat "$file.sha256"
done
