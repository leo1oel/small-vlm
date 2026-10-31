#!/usr/bin/env bash
set -euo pipefail
test "$(sha256sum /mnt/bn/tiktok-mm-5/aiic/users/liushuai/context-for-vla/runs/small-vlm-one8-member-20261019-a01/attempts/01/worker.sh | cut -d" " -f1)" = c90af4ca2dd61d607d1122faf838a51387f6e3816aee4a3a4e0ef9669188c79d
exec bash /mnt/bn/tiktok-mm-5/aiic/users/liushuai/context-for-vla/runs/small-vlm-one8-member-20261019-a01/attempts/01/worker.sh
