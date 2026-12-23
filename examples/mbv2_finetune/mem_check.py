"""Checks on the memory numbers train_c_mbv2 reports."""


def stack_saturated(peak: int, region: int) -> bool:
    """True when a peak stack measured by measurePeakStackBytes reached 90 % of its region: the
    region has no guard page, so a run that came that close may have overflowed unseen, and it
    counts as failed. Integer arithmetic, so the 90 % edge is exact."""
    return 10 * peak >= 9 * region
