#!/usr/bin/env bash
# Runs the seven 1-epoch HAR stack-watermark probes of the c-stack-watermark CI job,
# at most four at a time, and writes <out_dir>/wm_<name>.json for each
# (float sym8 adamw finetune bfp bfp8full_float bfp8full_bfp).
#
# Usage: tools/ci/run_watermark_probes.sh <build_dir> <out_dir>
#   <build_dir>  an examples_memprofile build tree, e.g. build/examples_memprofile
#   <out_dir>    directory for the JSON reports (created if missing)
#
# Ordering rules:
#   - The two bfp8full probes train on BFP data that `--write-bfp-data` writes, so that step
#     (a quick conversion) runs alone before any probe starts.
#   - train_c and train_c_adamw both write examples/har_classifier/outputs/c_predictions.npy,
#     so float and adamw run one after another in the same lane.
# The seven probes run in four lanes; a lane runs its probes one after another. The lanes
# are balanced by probe run time. The trainers use repo-relative paths, so the script runs
# them from the repo root.
#
# Every probe runs even when another one fails. After all have finished, the script prints
# each probe's output in a fixed order, then `probe <name> failed (rc=<n>)` for every
# failure, and exits 1 if there was one. Works with bash 3.2 (macOS) and bash 5.

set -u

if [ "$#" -ne 2 ]; then
    echo "usage: $0 <build_dir> <out_dir>" >&2
    exit 2
fi
build_dir=$(cd "$1" && pwd) || exit 1
mkdir -p "$2" || exit 1
out_dir=$(cd "$2" && pwd) || exit 1
cd "$(dirname "$0")/../.." || exit 1

bin=$build_dir/examples/har_classifier
work=$(mktemp -d) || exit 1
trap 'rm -rf "$work"' EXIT

# run_probe <name> VAR=value... <binary> [arg]: runs one probe with exactly these variables on
# top of the inherited environment; records its output and exit status under $work.
run_probe() {
    local name=$1
    shift
    env "$@" >"$work/$name.log" 2>&1
    echo "$?" >"$work/$name.rc"
}

# bfp8full, both heads: the full-integer training path behind the FULL gate.
# It trains on pre-converted BFP data: write it once (same data for both heads).
bfp8full_env="BFP_WEIGHT_BLOCK=channel BFP_WIRE_BLOCK=16 BFP_MANTISSA_BITS=8 BFP_EXPONENT_BITS=8 BFP_GRADS=1 BFP_STATE=1"
# shellcheck disable=SC2086 # bfp8full_env is a list of VAR=value words
run_probe bfp8full_data BFP_HEAD=bfp $bfp8full_env \
    "$bin/train_c_har_classifier_bfp" --write-bfp-data

pids=""
(
    run_probe float EPOCHS=1 SEED=1 LOG_PATH="$out_dir/wm_float.json" \
        "$bin/train_c_har_classifier"
    run_probe adamw EPOCHS=1 SEED=1 LOG_PATH="$out_dir/wm_adamw.json" \
        "$bin/train_c_har_classifier_adamw"
) &
pids="$pids $!"
(
    run_probe sym8 EPOCHS=1 SEED=1 SYM_BITS=8 LOG_PATH="$out_dir/wm_sym8.json" \
        "$bin/train_c_har_classifier_sym"
    run_probe bfp EPOCHS=1 SEED=1 BFP_HEAD=bfp BFP_WEIGHT_BLOCK=32 BFP_WIRE_BLOCK=16 \
        BFP_MANTISSA_BITS=6 BFP_EXPONENT_BITS=8 LOG_PATH="$out_dir/wm_bfp.json" \
        "$bin/train_c_har_classifier_bfp"
) &
pids="$pids $!"
(
    # shellcheck disable=SC2086
    run_probe bfp8full_float EPOCHS=1 SEED=1 BFP_HEAD=float $bfp8full_env \
        LOG_PATH="$out_dir/wm_bfp8full_float.json" "$bin/train_c_har_classifier_bfp"
    run_probe finetune STAGE1_EPOCHS=1 STAGE2_EPOCHS=1 SEED=1 \
        LOG_PATH="$out_dir/wm_finetune.json" "$bin/train_c_har_classifier_finetune"
) &
pids="$pids $!"
(
    # shellcheck disable=SC2086
    run_probe bfp8full_bfp EPOCHS=1 SEED=1 BFP_HEAD=bfp $bfp8full_env \
        LOG_PATH="$out_dir/wm_bfp8full_bfp.json" "$bin/train_c_har_classifier_bfp"
) &
pids="$pids $!"

for pid in $pids; do
    wait "$pid"
done

status=0
for name in bfp8full_data float sym8 adamw finetune bfp bfp8full_float bfp8full_bfp; do
    echo "===== probe $name ====="
    cat "$work/$name.log" 2>/dev/null
done
for name in bfp8full_data float sym8 adamw finetune bfp bfp8full_float bfp8full_bfp; do
    rc=$(cat "$work/$name.rc" 2>/dev/null) || rc="none"
    if [ "$rc" != 0 ]; then
        echo "probe $name failed (rc=$rc)" >&2
        status=1
    fi
done
exit "$status"
