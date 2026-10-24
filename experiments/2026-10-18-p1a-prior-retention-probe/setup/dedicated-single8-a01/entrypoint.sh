#!/usr/bin/env bash
set -euo pipefail
set -o noclobber
umask 077
D=/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/setup/dedicated-resident8-a01
test "$(sha256sum "$D/resident.py" | cut -d" " -f1)" = d42fb9158cdccc9478bbed10c4b8c7db0e691f9f6ae748c3e6283935e164d48d
exec timeout --signal=TERM --kill-after=180s 1209600s /usr/bin/python3 "$D/resident.py" > "$D/native.private.log" 2>&1
