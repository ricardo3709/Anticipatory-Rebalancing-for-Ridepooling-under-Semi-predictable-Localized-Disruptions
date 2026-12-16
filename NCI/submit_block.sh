#!/bin/bash
# Submit every arm of an experiment block to Gadi (normalsr, one full node
# per job). Run on a Gadi login node, from the repository root, with the
# project Python environment active:
#
#   NCI/submit_block.sh experiments/blocks/b0.txt            # submit
#   NCI/submit_block.sh experiments/blocks/b0.txt --dry-run  # only print the qsub lines
#   NCI/submit_block.sh experiments/blocks/b0.txt --status   # complete/total runs per arm
#   NCI/submit_block.sh experiments/blocks/b0.txt --merge    # runs.csv per arm (after all jobs)
#
# A block file lists one run-spec path per line (blank lines and lines
# starting with # are ignored). Each arm is split into as many task groups as
# it needs so that every job fills at most one node:
#   groups = ceil(number of runs in the arm / workers per node)
# All jobs are independent, so the scheduler runs as many nodes at once as
# the queue allows (10 jobs = 1,040 cores).
#
# Environment overrides:
#   NCI_WORKER_PROCESSES   workers per node (default 96)
#   NCI_WALLTIME           walltime per job (default 24:00:00)
#   NCI_PBS_SCRIPT         job script (default NCI/run_arm_normalsr_fullnode.pbs)
#   NCI_PACK_ARMS          1: several small arms share one node. Each job is
#                          filled with arms, in block-file order, until their
#                          runs add up to NCI_WORKER_PROCESSES, and runs them
#                          side by side (NCI/run_packed_arms_normalsr_fullnode.pbs,
#                          one log per arm). For blocks of many arms with few
#                          runs each (b7). Default 0: one job per arm group.
#   NCI_MAIL_EVENTS        PBS email per simulation job (qsub -m). Default n
#                          (none); abe = aborted, begun, ended.
#   PYTHON                 interpreter used on the login node (default python3)
#
# Re-running the same command after a failure resubmits the block; the runner
# skips runs whose run_summary.json already exists.

set -euo pipefail

BLOCK_FILE="${1:?usage: NCI/submit_block.sh <block file> [--dry-run|--status|--merge]}"
DRY_RUN="${2:-}"
case "${DRY_RUN}" in
    ""|--dry-run|--status|--merge) ;;
    *) echo "Unknown option: ${DRY_RUN}" >&2; exit 2 ;;
esac
: "${PYTHON:=python3}"

: "${NCI_WORKER_PROCESSES:=96}"
: "${NCI_WALLTIME:=24:00:00}"
: "${NCI_PBS_SCRIPT:=NCI/run_arm_normalsr_fullnode.pbs}"
: "${NCI_MAIL_EVENTS:=n}"
: "${NCI_PACK_ARMS:=0}"
: "${NCI_PACK_SCRIPT:=NCI/run_packed_arms_normalsr_fullnode.pbs}"

if [[ ! -d Simulator_Disruption || ! -f "${NCI_PBS_SCRIPT}" ]]; then
    echo "Run from the repository root (Simulator_Disruption/ and ${NCI_PBS_SCRIPT} must exist)." >&2
    exit 2
fi
if [[ ! -f "${BLOCK_FILE}" ]]; then
    echo "Block file not found: ${BLOCK_FILE}" >&2
    exit 2
fi

BLOCK_NAME="$(basename "${BLOCK_FILE}" .txt)"
if [[ "${DRY_RUN}" == "--status" || "${DRY_RUN}" == "--merge" ]]; then
    DONE_ALL=0; TOTAL_ALL=0
    while IFS= read -r ARM || [[ -n "${ARM}" ]]; do
        ARM="${ARM%%#*}"; ARM="$(echo "${ARM}" | xargs)"
        [[ -z "${ARM}" ]] && continue
        if [[ "${DRY_RUN}" == "--merge" ]]; then
            SIM_RUN_SPEC="${ARM}" "${PYTHON}" NCI/main_parallel_nci.py --merge
        else
            read -r DONE TOTAL <<< "$(SIM_RUN_SPEC="${ARM}" "${PYTHON}" NCI/main_parallel_nci.py --status | tail -1)"
            echo "${DONE}/${TOTAL}  ${ARM}"
            DONE_ALL=$(( DONE_ALL + DONE )); TOTAL_ALL=$(( TOTAL_ALL + TOTAL ))
        fi
    done < "${BLOCK_FILE}"
    [[ "${DRY_RUN}" == "--status" ]] && echo "Block ${BLOCK_NAME}: ${DONE_ALL}/${TOTAL_ALL} runs complete."
    exit 0
fi
mkdir -p NCI/logs
SUBMIT_LOG="NCI/logs/submitted_${BLOCK_NAME}_$(date +%Y%m%dT%H%M%S).tsv"
TOTAL_RUNS=0
TOTAL_JOBS=0
JOB_IDS=()


# Packed mode: one job for several arms (see NCI_PACK_ARMS above).
PACK_LIST=""
PACK_RUNS=0
PACK_INDEX=0
STAMP="$(date +%Y%m%dT%H%M%S)"
submit_pack() {
    [[ -z "${PACK_LIST}" ]] && return 0
    local LIST_FILE="NCI/logs/arms_${BLOCK_NAME}_${STAMP}_${PACK_INDEX}.txt"
    local JOB_NAME
    JOB_NAME="$(echo "${BLOCK_NAME}_pack${PACK_INDEX}" | cut -c1-230)"
    local CMD=(qsub -N "${JOB_NAME}" -l "walltime=${NCI_WALLTIME}" -m "${NCI_MAIL_EVENTS}"
               -v "ARM_LIST_FILE=${LIST_FILE}" "${NCI_PACK_SCRIPT}")
    if [[ "${DRY_RUN}" == "--dry-run" ]]; then
        echo "${CMD[*]}   # ${PACK_RUNS} runs:"
        printf '%b' "${PACK_LIST}" | cut -f1 | sed 's/^/#   /'
    else
        printf '%b' "${PACK_LIST}" > "${LIST_FILE}"
        local JOB_ID
        JOB_ID="$("${CMD[@]}")"
        JOB_IDS+=("${JOB_ID}")
        printf '%s\t%s\t%s\t%s\n' "${JOB_ID}" "${LIST_FILE}" "packed" "${PACK_RUNS}" | tee -a "${SUBMIT_LOG}"
    fi
    TOTAL_JOBS=$(( TOTAL_JOBS + 1 ))
    PACK_INDEX=$(( PACK_INDEX + 1 ))
    PACK_LIST=""
    PACK_RUNS=0
}
if [[ "${NCI_PACK_ARMS}" == "1" && ! -f "${NCI_PACK_SCRIPT}" ]]; then
    echo "Packed job script not found: ${NCI_PACK_SCRIPT}" >&2
    exit 2
fi

while IFS= read -r ARM || [[ -n "${ARM}" ]]; do
    ARM="${ARM%%#*}"
    ARM="$(echo "${ARM}" | xargs)"
    [[ -z "${ARM}" ]] && continue
    if [[ ! -f "${ARM}" ]]; then
        echo "Run spec not found: ${ARM}" >&2
        exit 3
    fi

    # Number of runs in this arm, as the runner itself counts them.
    N_RUNS="$(SIM_RUN_SPEC="${ARM}" "${PYTHON}" NCI/main_parallel_nci.py --count-tasks)"
    if ! [[ "${N_RUNS}" =~ ^[0-9]+$ ]] || (( N_RUNS == 0 )); then
        echo "Could not count runs for ${ARM} (got: ${N_RUNS})" >&2
        exit 3
    fi
    if [[ "${NCI_PACK_ARMS}" == "1" ]]; then
        if (( N_RUNS > NCI_WORKER_PROCESSES )); then
            echo "${ARM} has ${N_RUNS} runs, more than NCI_WORKER_PROCESSES=${NCI_WORKER_PROCESSES}: submit it without NCI_PACK_ARMS." >&2
            exit 3
        fi
        if (( PACK_RUNS + N_RUNS > NCI_WORKER_PROCESSES )); then
            submit_pack
        fi
        PACK_LIST+="${ARM}\t${N_RUNS}\n"
        PACK_RUNS=$(( PACK_RUNS + N_RUNS ))
        TOTAL_RUNS=$(( TOTAL_RUNS + N_RUNS ))
        continue
    fi
    GROUPS_NEEDED=$(( (N_RUNS + NCI_WORKER_PROCESSES - 1) / NCI_WORKER_PROCESSES ))
    ARM_NAME="$(basename "${ARM}" .json)"

    for (( G = 0; G < GROUPS_NEEDED; G++ )); do
        JOB_NAME="$(echo "${ARM_NAME}_g${G}" | cut -c1-230)"
        CMD=(qsub -N "${JOB_NAME}" -l "walltime=${NCI_WALLTIME}" -m "${NCI_MAIL_EVENTS}"
             -v "SIM_RUN_SPEC=${ARM},NCI_TASK_GROUP_INDEX=${G},NCI_TASK_GROUP_COUNT=${GROUPS_NEEDED},NCI_WORKER_PROCESSES=${NCI_WORKER_PROCESSES}"
             "${NCI_PBS_SCRIPT}")
        if [[ "${DRY_RUN}" == "--dry-run" ]]; then
            echo "${CMD[*]}"
        else
            JOB_ID="$("${CMD[@]}")"
            JOB_IDS+=("${JOB_ID}")
            printf '%s\t%s\t%s/%s\t%s\n' "${JOB_ID}" "${ARM}" "${G}" "${GROUPS_NEEDED}" "${N_RUNS}" | tee -a "${SUBMIT_LOG}"
        fi
        TOTAL_JOBS=$(( TOTAL_JOBS + 1 ))
    done
    TOTAL_RUNS=$(( TOTAL_RUNS + N_RUNS ))
done < "${BLOCK_FILE}"
[[ "${NCI_PACK_ARMS}" == "1" ]] && submit_pack

echo "Block ${BLOCK_NAME}: ${TOTAL_RUNS} runs in ${TOTAL_JOBS} jobs (${NCI_WORKER_PROCESSES} workers per node)."

if [[ "${DRY_RUN}" != "--dry-run" ]]; then
    echo "Job list: ${SUBMIT_LOG}"
fi
