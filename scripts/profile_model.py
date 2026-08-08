import argparse
import json
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch
from sam2d3d.models.factory import build_model_from_config
from sam2d3d.utils.config import load_json

def main():
    parser = argparse.ArgumentParser(description="Profile manuscript model parameters, FLOPs, memory and latency.")
    parser.add_argument("--config", required=True); parser.add_argument("--checkpoint")
    parser.add_argument("--warmup", type=int, default=5); parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args(); config = load_json(args.config, resolve_base=ROOT)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model_from_config(config).to(device).eval()
    if args.checkpoint: model.load_state_dict(torch.load(args.checkpoint, map_location=device)["model"])
    total = sum(p.numel() for p in model.parameters()); trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    patch = tuple(config["test_patch_size"]); x = torch.randn(1, 1, *patch, device=device); flops = None
    try:
        from thop import profile
        flops, _ = profile(model, inputs=(x,), verbose=False)
    except ImportError: pass
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for _ in range(args.warmup): model(x)
        if device.type == "cuda": torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(args.repeats): model(x)
        if device.type == "cuda": torch.cuda.synchronize()
    result = {"device": str(device), "patch_dhw": patch, "total_parameters": total, "trainable_parameters": trainable,
              "flops_per_patch": flops, "seconds_per_patch": (time.perf_counter()-start)/args.repeats,
              "peak_memory_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
              "note": "Full-volume figures require measuring the complete sliding-window pipeline."}
    print(json.dumps(result, indent=2))
if __name__ == "__main__": main()
