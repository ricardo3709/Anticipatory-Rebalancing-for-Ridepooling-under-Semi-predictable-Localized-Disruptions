#!/bin/bash
# Pack the per-run files that no analysis script reads into one archive per
# arm, to stay under the file-count quota on Gadi scratch.
#
#   NCI/pack_run_details.sh <runs directory>          pack
#   NCI/pack_run_details.sh <runs directory> --unpack  restore the files
#
# Each run directory holds 13 files. Four are read by analysis/ and by the
# runner and stay in place:
#   run_summary.json  requests.csv.gz  coverage.csv.gz  exposure.json
# The other nine (dispatches, events, forecasts, opportunity_costs, the three
# rebalance_epoch* files, source_zones, vehicles) go into
#   <runs directory>/<arm>/run_details.tar
# with their path below the arm (<run directory>/<file>).
#
# A file is removed only after its archive has been written, lists the same
# number of files, and compares equal to the files on disk (tar -d). An arm
# that already has an archive is skipped, so the script can be rerun.

set -uo pipefail

RUNS="${1:?usage: pack_run_details.sh <runs directory> [--unpack]}"
MODE="${2:-pack}"
ARCHIVE="run_details.tar"
cd "${RUNS}" || exit 2

if [[ "${MODE}" == "--unpack" ]]; then
    for arm in */; do
        arm="${arm%/}"
        [[ -f "${arm}/${ARCHIVE}" ]] || continue
        if tar -xf "${arm}/${ARCHIVE}" -C "${arm}"; then
            echo "UNPACKED ${arm}"
        else
            echo "FAIL ${arm}" >&2
        fi
    done
    exit 0
fi

FAILED=0
for arm in */; do
    arm="${arm%/}"
    out="${arm}/${ARCHIVE}"
    if [[ -e "${out}" ]]; then
        echo "SKIP ${arm} (archive exists)"
        continue
    fi
    list="$(mktemp)"
    ( cd "${arm}" && find . -mindepth 2 -maxdepth 2 -type f \
        ! -name run_summary.json ! -name requests.csv.gz \
        ! -name coverage.csv.gz ! -name exposure.json | sort ) > "${list}"
    n="$(wc -l < "${list}")"
    if (( n == 0 )); then
        echo "NONE ${arm}"
        rm -f "${list}"
        continue
    fi
    if tar -cf "${out}.part" -C "${arm}" -T "${list}" \
        && [[ "$(tar -tf "${out}.part" | wc -l)" -eq "${n}" ]] \
        && tar -df "${out}.part" -C "${arm}"; then
        mv "${out}.part" "${out}"
        ( cd "${arm}" && xargs -d '\n' rm -f -- < "${list}" )
        echo "OK ${arm} ${n}"
    else
        echo "FAIL ${arm} (nothing removed)" >&2
        rm -f "${out}.part"
        FAILED=1
    fi
    rm -f "${list}"
done
exit "${FAILED}"
