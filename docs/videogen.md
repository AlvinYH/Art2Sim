# RoboCasa image-to-video

Sample a kitchen layout and style, place one person without kitchen collisions, sample a camera that contains the person and target fixture, and render a first frame. MiniMax H3 then generates 124 frames at 24 fps, 832×544, using an eight-step Turbo LoRA. Art2Sim saves a silent MP4.

The backend is the unmodified [LightX2V](https://github.com/ModelTC/LightX2V/tree/880b7b156a4eb3ae8af8979a8d44b5e5945e17d2) submodule at `880b7b1`. The scene code is adapted from ArtHOI4D's RoboCasa export, human placement, and camera/rendering logic. Historical batch scheduling, manual review pages, reconstruction annotations, and physics are outside this example.

## Environment

Use Linux, Python 3.12, FFmpeg/ffprobe, an NVIDIA driver that supports CUDA 12.8, and an 80 GB GPU with CPU offload. The raw base checkpoint occupies about 144 GB; keep roughly 300 GB free if retaining both raw and converted weights. CPU offload also requires enough host RAM to hold the model.

From the repository root:

```bash
bash scripts/install_h3.sh
source .venv-h3/bin/activate
```

The script installs PyTorch 2.11.0, the pinned LightX2V source, and the dependencies needed for rendering. RoboCasa and robosuite are pinned to compatible commits; their unrelated training extras are not installed. Keep this environment separate from the reconstruction environment, which uses NumPy 1.26 and PyTorch 2.8.

Use a dedicated environment without `sglang`. Its optional operator registrations conflicted with this LightX2V revision in the existing validation environment; native PyTorch attention does not need it.

If GitHub downloads fail on your network, supply a working archive/Git mirror without changing the recorded upstream URLs or revisions:

```bash
ART2SIM_GITHUB_BASE=https://gh-proxy.com/https://github.com bash scripts/install_h3.sh
```

A mirror's availability is independent of Art2Sim. `ART2SIM_H3_ENV` selects an existing environment, and `ART2SIM_H3_PYTHON` selects the Python executable used to create a new one.

## Kitchen and person assets

Download the official [RoboCasa](https://github.com/robocasa/robocasa) textures, fixtures, and Lightwheel props embedded in the kitchen layouts. The empty `Kitchen` environment does not need the separate Objaverse or AI-generated loose-object datasets.

```bash
python -m pipeline.videogen.assets --kitchen
```

Use a textured, static, Y-up GLB person. The example [Amara](https://www.innerscene.com/tools/library/3d-parts/amara-3d-person-standing-office-2a16c294) asset is released as CC0 by Innerscene, adapted from MakeHuman assets:

```bash
python -m pipeline.videogen.assets --human
```

The publisher restricts downloads from some regions; this endpoint returned HTTP 403 in our validation environment. If that applies, use a lawfully obtained local copy of the GLB or another licensed static person and pass its path with `--human`. The downloader reports HTTP errors and does not substitute a different asset. The example expects `data/videogen/humans/amara.glb`.

## Prepare MiniMax H3

Download the official FL2VA partition and the Turbo LoRA:

```bash
# Use a Hugging Face mirror when the official endpoint is unavailable.
export HF_ENDPOINT=https://hf-mirror.com
hf download MiniMaxAI/MiniMax-H3 --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc \
  --include 'FL2VA/*' --local-dir ckpts/minimax-h3/base
hf download lightx2v/Minimax-h3-Turbo --revision ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e \
  minimax_h3_fl2v_turbo_8step_v1.0_bf16.safetensors --local-dir ckpts/minimax-h3/turbo
python -m pipeline.videogen.weights
CUDA_VISIBLE_DEVICES=0 python -m pipeline.videogen.h3 --prepare-cache
```

The preparation script preserves the source weights and writes `transformer_lightx2v/` and `vae/` below `ckpts/minimax-h3/base/FL2VA/`. It converts the released per-head fused QKV and SwiGLU ordering, and retains the VAE latent normalization. These conversions are required for this pinned backend. Use `--part dit` or `--part vae` to prepare one component; existing output directories are not overwritten.

To use another prepared model directory, set `ART2SIM_H3_MODEL_DIR` to its FL2VA directory. The eight-step configuration uses native PyTorch attention and does not require SageAttention or quantized checkpoints. CPU offload requires the upstream AdaLN cache; the last command prepares it under `ckpts/minimax-h3/adaln_cache`. Rebuild the cache after changing the checkpoint, inference steps, flow shifts, GPU architecture, or PyTorch version; the backend checks its manifest and does not overwrite an existing cache.

## Sample and generate

Use a new work directory for each sample:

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

`sample-robocasa` samples layout/style IDs and uses the seed for person placement and camera candidates. It writes `first_frame.png`, person/target masks, `scene.json` with the selected IDs and calibrated camera, the exported `scene.xml`/`state.npz`, and `prompt.txt`. It scales the person to 1.7 m with their feet on the floor. The selected appliance must exist in the sampled layout; failed placement or camera sampling is reported, so choose another seed/layout when necessary. Use `--fixture Fridge`, `HingeCabinet`, or `Drawer` for another interaction, and `--layout` / `--style` for a specific kitchen.

The MP4 is a generated video prior. It does not include the masks and contact annotations required by reconstruction case bundles. Preparing those annotations is a separate step.

For your own image, the existing command also accepts `--prompt "..."`. Images are resized with their aspect ratio preserved and edge padding to the H3 canvas. CFG-distilled H3 does not accept `--negative-prompt`; a custom `--runner` can still implement that interface.
