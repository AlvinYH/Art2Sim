"""Generate one silent video with the pinned, unmodified LightX2V H3 backend."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-cache", action="store_true", help="Build the upstream AdaLN cache before inference")
    parser.add_argument("--first-frame", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model-dir", type=Path, default=Path(os.environ["ART2SIM_H3_MODEL_DIR"])
                        if "ART2SIM_H3_MODEL_DIR" in os.environ else root / "ckpts/minimax-h3/base/FL2VA")
    parser.add_argument("--lora", type=Path, default=root / "ckpts/minimax-h3/turbo/minimax_h3_fl2v_turbo_8step_v1.0_bf16.safetensors")
    args = parser.parse_args()
    if not args.prepare_cache and (args.first_frame is None or args.prompt is None or args.output is None):
        parser.error("Generation requires --first-frame, --prompt and --output.")
    if args.negative_prompt:
        parser.error("The CFG-distilled H3 backend does not accept a negative prompt.")
    source = root / "submodules/LightX2V"
    if not (source / "lightx2v/pipeline.py").is_file():
        parser.error("Initialize submodules/LightX2V. See docs/videogen.md.")
    model = args.model_dir.resolve(strict=True)
    for path in (model / "transformer_lightx2v/model.safetensors.index.json", model / "vae/config.json", args.lora):
        if not path.is_file():
            parser.error(f"Missing {path}. Follow the weight preparation steps in docs/videogen.md.")
    os.environ.setdefault("PLATFORM", "cuda")
    os.environ.setdefault("DTYPE", "BF16")
    os.environ.setdefault("SENSITIVE_LAYER_DTYPE", "FP32")
    sys.path.insert(0, str(source))
    import numpy as np
    from PIL import Image
    from lightx2v import LightX2VPipeline

    config = json.loads((root / "configs/videogen/h3.json").read_text(encoding="utf-8"))
    config["dit_original_ckpt"] = str(model / "transformer_lightx2v")
    config["adaln_cache_dir"] = str(root / "ckpts/minimax-h3/adaln_cache")
    config["lora_configs"][0]["path"] = str(args.lora.resolve(strict=True))
    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        settings = work / "config.json"
        settings.write_text(json.dumps(config), encoding="utf-8")
        if args.prepare_cache:
            subprocess.run([sys.executable, str(source / "tools/cache_minimax_h3_adaln/cache_minimax_h3_adaln.py"),
                            "--model_path", str(model), "--config_json", str(settings),
                            "--model-variant", "fl2av"], check=True)
            return
        height, width = config["size"]
        with Image.open(args.first_frame) as image:
            image = image.convert("RGB")
            factor = min(width / image.width, height / image.height)
            image = image.resize((round(image.width * factor), round(image.height * factor)), Image.Resampling.LANCZOS)
            dx, dy = width - image.width, height - image.height
            pixels = np.pad(np.asarray(image), ((dy // 2, dy - dy // 2), (dx // 2, dx - dx // 2), (0, 0)), mode="edge")
            conditioning = work / "first_frame.png"
            Image.fromarray(pixels).save(conditioning)
        pipeline = LightX2VPipeline(model_path=str(model), model_cls="minimax_h3", model_variant="fl2av")
        pipeline.create_generator(config_json=str(settings))
        generated = work / "generated.mp4"
        pipeline.generate(task="i2av", seed=args.seed, prompt=args.prompt.strip(),
                          image_path=str(conditioning), save_result_path=str(generated))
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(generated), "-map", "0:v:0", "-an",
                        "-c:v", "copy", str(args.output)], check=True)


if __name__ == "__main__":
    main()
