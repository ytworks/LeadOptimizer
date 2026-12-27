"""Resolve the host CPU allocation once per consumer, including cpuset limits."""

import os
from typing import Literal


def available_cpus() -> int:
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return os.cpu_count() or 1


def cpu_workers(requested: int | Literal["auto"], *, auto_limit: int | None = None) -> int:
    if requested != "auto":
        return requested
    available = available_cpus()
    return available if auto_limit is None else min(available, auto_limit)
