import json
from pathlib import Path
from typing import Any, Dict


PATH_KEYS = {
    "data_root",
    "processed_root",
    "nnunet_data_root",
    "split_json",
    "cv_split_dir",
    "mobile_sam_checkpoint",
    "run_dir",
}


def load_json(path: str | Path, resolve_base: str | Path | None = None) -> Dict[str, Any]:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    base = Path(resolve_base) if resolve_base is not None else path.parent
    for key in PATH_KEYS:
        value = data.get(key)
        if isinstance(value, str) and value:
            candidate = Path(value)
            if not candidate.is_absolute():
                data[key] = str((base / candidate).resolve())
    return data


def get_gpu_ids(config: Dict[str, Any]) -> list[int]:
    value = config.get("gpu_ids", [])
    if isinstance(value, list):
        return [int(v) for v in value]
    if isinstance(value, str) and value.strip():
        return [int(v.strip()) for v in value.split(",") if v.strip()]
    return []
