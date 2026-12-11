#!/usr/bin/env bash
# Launch N ranks of a command with the Lancius ring environment set.
#
#   tools/run_distributed.sh <ranks> <base_port> <command...>
#
# Every rank gets LANCIUS_RANK, LANCIUS_WORLD, LANCIUS_HOSTS and
# LANCIUS_PORT_BASE; rank r listens on base_port + r. By default all hosts
# are 127.0.0.1 (single machine); set LANCIUS_HOSTS to a comma-separated
# per-rank host list to spread ranks across machines and run this script on
# each host with the right ranks (or launch them with ssh).
#
# Per-rank logs go to a fresh temp directory, printed at the end.
set -u
N=${1:-}
BASE=${2:-}
if [ -z "$N" ] || [ -z "$BASE" ] || [ "$#" -lt 3 ]; then
    echo "usage: $0 <ranks> <base_port> <command...>" >&2
    exit 2
fi
shift 2

HOSTS=${LANCIUS_HOSTS:-$(python3 -c "print(','.join(['127.0.0.1'] * int('$N')))")}
LOGDIR=$(mktemp -d "${TMPDIR:-/tmp}/lancius_dist.XXXXXX") || exit 1

pids=()
for ((r = 0; r < N; r++)); do
    LANCIUS_RANK=$r \
    LANCIUS_WORLD=$N \
    LANCIUS_HOSTS="$HOSTS" \
    LANCIUS_PORT_BASE=$BASE \
        "$@" >"$LOGDIR/rank_$r.log" 2>&1 &
    pids+=("$!")
done

rc=0
for p in "${pids[@]}"; do
    wait "$p" || rc=1
done
echo "rank logs: $LOGDIR"
exit "$rc"
