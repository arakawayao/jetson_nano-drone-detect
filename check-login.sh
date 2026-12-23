#!/usr/bin/env bash
set -eu
expected=${NX_SSH_KEY_FINGERPRINT:-}
printf 'Account: %s\n' "$(id -un)"
for entry in "$HOME" "$HOME/.ssh" "$HOME/.ssh/authorized_keys"; do
    if [[ -e "$entry" ]]; then
        stat -Lc '%n owner=%U mode=%a' "$entry"
    else
        printf 'Missing: %s\n' "$entry"
    fi
done
file="$HOME/.ssh/authorized_keys"
if [[ -z "$expected" ]]; then
    echo KEY_FINGERPRINT_NOT_CONFIGURED
elif [[ ! -r "$file" ]]; then
    echo KEY_FILE_UNREADABLE
elif ssh-keygen -lf "$file" 2>/dev/null | awk -v fp="$expected" '$2==fp {found=1} END {exit !found}'; then
    echo KEY_MATCH
else
    echo KEY_NOT_FOUND_OR_MALFORMED
fi
