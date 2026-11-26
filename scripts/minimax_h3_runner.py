"""Generate one video with the upstream MiniMax H3 Turbo Diffusers example."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-frame", required=True, type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    source = root / "submodules/Minimax-H3-Turbo"
    inference = source / "inference_minimax_h3.py"
    if not inference.is_file():
        parser.error("Initialize submodules/Minimax-H3-Turbo before using the H3 runner.")
    checkpoints = root / "ckpts/minimax-h3"
    lora_path = checkpoints / "turbo/minimax_h3_fl2v_turbo_8step_v1.0_bf16.safetensors"
    if not lora_path.is_file():
        parser.error(f"Missing H3 LoRA checkpoint at {lora_path}. See docs/videogen.md.")
    model_path = checkpoints / "base"
    if not (model_path / "modular_model_index.json").is_file():
        parser.error(f"Missing H3 base checkpoint at {model_path}. See docs/videogen.md.")
    prompt = args.prompt
    if args.negative_prompt:
        prompt += f"\nAvoid: {args.negative_prompt}"
    job = {
        "task": "i2va",
        "image": str(args.first_frame.resolve(strict=True)),
        "prompt": prompt,
        "duration": 124 / 24,
        "aspect_ratio": "16:9",
        "megapixels": 0.5,
    }
    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        jobs = work / "jobs.json"
        jobs.write_text(json.dumps({"examples": [job]}), encoding="utf-8")
        output = work / "output"
        command = [
            sys.executable, str(inference), "--jobs-json", str(jobs), "--output-dir", str(output),
            "--model-id", str(model_path), "--lora-path", str(lora_path),
            "--inference-steps", "8", "--seed", str(args.seed),
        ]
        subprocess.run(command, check=True)
        videos = list(output.glob("*.mp4"))
        if len(videos) != 1:
            raise RuntimeError(f"Expected one MiniMax H3 output, found {len(videos)}")
        shutil.copyfile(videos[0], args.output)


if __name__ == "__main__":
    main()
