# Video generation

Generate a RoboCasa interaction video in two steps:

1. `sample-robocasa` samples a kitchen layout and style, places a person, samples a camera that sees both the person and the target fixture, and renders a first frame.
2. `videogen` animates that frame with [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) and an eight-step Turbo LoRA. The output is a silent MP4 with 124 frames at 24 fps and 832×544 resolution.

The backend is the [LightX2V](https://github.com/ModelTC/LightX2V/tree/880b7b156a4eb3ae8af8979a8d44b5e5945e17d2) submodule, pinned at `880b7b1`. The generated video is a prior only. Reconstruction cases additionally need the masks and contact annotations described in [Reconstruction](reconstruction.md#annotate-a-new-clip).

## Requirements

- Linux, Python 3.12, FFmpeg
- NVIDIA driver supporting CUDA 12.8
- One 80 GB GPU with CPU offload, and enough host RAM to hold the model
- About 300 GB of disk (the raw checkpoint is about 144 GB)

## Install

```bash
bash scripts/install_h3.sh
source .venv-h3/bin/activate
```

This creates `.venv-h3` with PyTorch 2.11, LightX2V, and the rendering dependencies (MuJoCo, RoboCasa, robosuite). It is separate from the reconstruction environment (`.venv-recon`). Set `ART2SIM_H3_ENV` to use another environment path and `ART2SIM_H3_PYTHON` to choose the Python executable.

## Download assets

**Kitchen.** Downloads the RoboCasa textures, fixtures, and props used by the kitchen layouts.

```bash
python -m pipeline.videogen.assets --kitchen
```

**Person.** Download [Amara](https://www.innerscene.com/tools/library/3d-parts/amara-3d-person-standing-office-2a16c294) (CC0, Innerscene) and save it as `data/videogen/humans/amara.glb`. Any textured, static, Y-up GLB works.

## Prepare MiniMax H3

```bash
hf download MiniMaxAI/MiniMax-H3 --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc \
  --include 'FL2VA/*' --local-dir ckpts/minimax-h3/base
hf download lightx2v/Minimax-h3-Turbo --revision ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e \
  minimax_h3_fl2v_turbo_8step_v1.0_bf16.safetensors --local-dir ckpts/minimax-h3/turbo
python -m pipeline.videogen.weights
CUDA_VISIBLE_DEVICES=0 python -m pipeline.videogen.h3 --prepare-cache
```

| Step | What it does |
| --- | --- |
| `weights` | Converts the DiT and VAE for LightX2V and writes `transformer_lightx2v/` and `vae/` under `ckpts/minimax-h3/base/FL2VA/`. The source weights are kept. `--part dit` or `--part vae` converts one component. |
| `--prepare-cache` | Builds the AdaLN cache at `ckpts/minimax-h3/adaln_cache`, which CPU offload requires. Rebuild it after changing the checkpoint, inference steps, flow shifts, GPU architecture, or PyTorch version. |

Set `ART2SIM_H3_MODEL_DIR` to point at a different FL2VA directory.

## Sample and generate

```bash
export MUJOCO_GL=egl
python -m cli.art2sim sample-robocasa \
  --human data/videogen/humans/amara.glb \
  --work-dir runs/robocasa_video --seed 42

CUDA_VISIBLE_DEVICES=0 python -m cli.art2sim videogen \
  --first-frame runs/robocasa_video/first_frame.png \
  --prompt-file runs/robocasa_video/prompt.txt \
  --output runs/robocasa_video/video.mp4 --seed 42
```

`sample-robocasa` writes to the work directory:

| File | Content |
| --- | --- |
| `first_frame.png` | rendered first frame |
| `prompt.txt` | text prompt for H3 |
| `scene.json` | seed, layout and style IDs, fixture, person placement, calibrated camera |
| `scene.xml`, `state.npz` | exported MuJoCo scene |
| `human_mask.png`, `target_mask.png` | person and target fixture masks |

The person is scaled to 1.7 m with feet on the floor. The seed controls person placement and camera candidates.

| Option | Values | Default |
| --- | --- | --- |
| `--fixture` | `Microwave`, `Fridge`, `HingeCabinet`, `Drawer` | `Microwave` |
| `--layout` | 1–60 | sampled |
| `--style` | 1–60 | sampled |
| `--seed` | integer | 42 |

## Use your own first frame

`videogen` accepts any image and prompt. The prompt below is the template that `sample-robocasa` writes to `prompt.txt`:

```bash
CUDA_VISIBLE_DEVICES=0 python -m cli.art2sim videogen \
  --first-frame my_frame.png --output my_video.mp4 --prompt \
  "A fixed tripod shot in a realistic kitchen. Exactly one adult reaches for the handle and pulls the microwave door open in one smooth motion, then holds it open. Keep the entire body visible. Preserve the person's identity, clothes, kitchen layout and rigid appliance geometry. Natural full-body movement and stable hand contact. The camera stays completely still: no pan, tilt, zoom, reframing or cuts. No other people."
```

The image is resized to the 832×544 canvas, preserving aspect ratio and padding the edges.
