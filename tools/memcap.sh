#!/usr/bin/env bash
# Memory watchdog: run a command with a hard RAM cap so a runaway process cannot freeze the desktop.
#
#   tools/memcap.sh python print/src/make_parts.py            # default cap 6G
#   MEMCAP=3G tools/memcap.sh python -m pytest
#
# The command runs in its own systemd user scope (a cgroup) with MemoryMax=$MEMCAP and no swap.
# If it goes over, the kernel kills only that command (exit code 137) and prints nothing else;
# the rest of the machine is unaffected. Without the cap, a CadQuery/OpenCascade operation that
# runs away can take all 30 GB and freeze the session before the kernel's OOM killer acts.
set -euo pipefail
cap="${MEMCAP:-6G}"
if [[ $# -eq 0 ]]; then
    sed -n '2,10p' "$0"
    exit 2
fi
if ! command -v systemd-run >/dev/null || ! systemctl --user is-system-running >/dev/null 2>&1; then
    echo "memcap: no systemd user session; running with ulimit -v instead (virtual memory, cruder)" >&2
    kb=$(numfmt --from=iec "$cap" | awk '{print int($1/1024)}')
    ulimit -v "$kb"
    exec "$@"
fi
set +e
systemd-run --user --scope --quiet --collect -p MemoryMax="$cap" -p MemorySwapMax=0 -- "$@"
rc=$?
if [[ $rc -eq 137 ]]; then
    echo "memcap: killed — went over $cap of RAM (raise with MEMCAP=8G if that is expected)" >&2
fi
exit $rc
