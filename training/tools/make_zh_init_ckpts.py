"""Create single-voice row-0 initialisation checkpoints from released Paradee v1.3 weights."""

from __future__ import annotations

import argparse
import glob
import os

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--hf-cache",
        default=None,
        help="Hugging Face hub cache root. Defaults to ~/.cache/huggingface/hub.",
    )
    parser.add_argument("--out", default="init", help="output directory")
    args = parser.parse_args()

    cache = args.hf_cache or os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
    matches = glob.glob(os.path.join(cache, "models--sahilmahendrakar--Paradee-8M-v1.3", "snapshots", "*", "pytorch"))
    if not matches:
        raise FileNotFoundError(f"released Paradee v1.3 weights not found under {cache}")
    base = sorted(matches)[-1]
    os.makedirs(args.out, exist_ok=True)
    for src, dst in [("text_side.pt", "text_v13_row0.pt"), ("decoder.pt", "dec_v13_row0.pt")]:
        ck = torch.load(os.path.join(base, src), map_location="cpu")
        state = {key: value.clone() for key, value in ck["model"].items()}
        state["style"] = state["style"][:1].clone()
        path = os.path.join(args.out, dst)
        torch.save(
            {"model": state, "voices": ["zf_001"], "source": "sahilmahendrakar/Paradee-8M-v1.3 row0 af_heart"},
            path,
        )
        print(path, "style", tuple(state["style"].shape), "sizeMB", os.path.getsize(path) / 1e6)


if __name__ == "__main__":
    main()