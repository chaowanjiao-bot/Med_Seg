"""Metric summaries use explicit sampling units and metric-specific denominators."""
import numpy as np


def describe(rows, names, ddof=1):
    if not rows:
        raise ValueError("No metric rows to summarize")
    result = {"ddof": ddof, "valid_n": {}, "mean": {}, "std": {}}
    for name in names:
        values = np.asarray([row[name] for row in rows], dtype=float)
        if name in {"hd95_mm", "asd_mm"}:
            # Older CSVs used +inf for an absent surface.
            values = values[np.isfinite(values)]
        elif not np.isfinite(values).all():
            raise ValueError(f"Non-finite metric: {name}")
        n = len(values)
        result["valid_n"][name] = n
        result["mean"][name] = float(values.mean()) if n else None
        result["std"][name] = float(values.std(ddof=ddof)) if n > ddof else None
    return result


def print_metrics(summary):
    for name, mean in summary["mean"].items():
        std = summary["std"][name]
        n = summary["valid_n"][name]
        print(f"{name}: mean={mean} std={std} n={n}")
