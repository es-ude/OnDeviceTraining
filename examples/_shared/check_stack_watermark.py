"""Stack-watermark report/gate for instrumented examples (hardening item 6).

Reads RunLog JSONs produced by ODT_MEM_PROFILE builds (mem_instrument) and
compares memory.stack_peak_b against a per-platform budget. Stage 1 is
REPORT-ONLY: over-budget prints WARN and exits 0; pass --enforce to gate.

Budget maintenance rule: NEVER raise a budget in the same PR that raised the
consumption — a raise is its own reviewed PR with a fresh measurement as
evidence. If this check fires, either fix the regression or justify the new
budget in a dedicated PR.
"""
from __future__ import annotations

import argparse
import json
import sys

# Stack budgets in bytes per platform and config; None reports the peak
# without a limit (UNCALIBRATED).
# linux: uncalibrated until the CI job has produced peaks; set them from the
# c-stack-watermark job logs, then --enforce, in a dedicated PR.
#
# "float" covers BOTH float HAR trainers (train_c_har_classifier and
# train_c_har_classifier_adamw): same model + microbatch, optimizer state is
# heap-side. Re-key per binary if the two ever diverge.
#
# "finetune" (train_c_har_classifier_finetune) is a bucket of its own: its
# RunLog reflects stage 2 (frozen conv backbone, head-only optimizer), whose
# training step never runs the conv backward, so its peak sits far below
# "float" and sharing that budget would stop catching its own regressions.
BUDGETS_B: dict[str, dict[str, int | None]] = {
    "darwin": {
        "float": 35960,
        "sym": 60160,
        "finetune": 12208,
        "bfp": None,  # bfp: UNCALIBRATED BY DESIGN (report-only until a calibration PR)
    },
    "linux": {
        "float": None,
        "sym": None,
        "finetune": None,
        "bfp": None,  # bfp: UNCALIBRATED BY DESIGN (report-only until a calibration PR)
    },
}


def _config_of(log: dict) -> str:
    impl = log.get("impl")
    if impl == "c-finetune":
        return "finetune"
    if impl == "c-bfp":
        return "bfp"
    memory = log.get("memory", {})  # legacy: float/sym keyed on sym_bits
    return "float" if memory.get("sym_bits", -1) < 0 else "sym"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", help="RunLog JSON path(s)")
    parser.add_argument("--enforce", action="store_true",
                        help="exit 1 on over-budget (default: warn only)")
    parser.add_argument("--platform", choices=sorted(BUDGETS_B),
                        default=("darwin" if sys.platform == "darwin" else "linux"))
    args = parser.parse_args(argv)

    rc = 0
    for path in args.logs:
        with open(path) as f:
            log = json.load(f)
        memory = log.get("memory", {})
        peak = memory.get("stack_peak_b", 0)
        if not peak:
            print(f"ERROR {path}: no stack_peak_b — not an ODT_MEM_PROFILE build?")
            return 2
        config = _config_of(log)
        budget = BUDGETS_B[args.platform][config]
        if budget is None:
            print(f"UNCALIBRATED {path}: {config} peak {peak} B on {args.platform} "
                  f"(no budget yet — record this value to calibrate)")
        elif peak <= budget:
            print(f"OK   {path}: {config} peak {peak} B <= budget {budget} B")
        else:
            print(f"WARN {path}: {config} peak {peak} B EXCEEDS budget {budget} B "
                  f"(+{peak - budget} B) — fix the regression or raise the budget "
                  f"in a dedicated PR (see module docstring)")
            if args.enforce:
                rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
