# Image-to-video example

Generate a video from your own first-frame image and prompt. The example uses the public MiniMax H3 Turbo Diffusers recipe with eight denoising steps. It produces 124 frames at 24 fps. The upstream single-GPU BF16 recipe uses an 80 GB GPU with CPU offload. [MiniMax H3 memory requirements](https://huggingface.co/docs/diffusers/main/en/api/pipelines/minimax_h3#memory)

## Set up the video environment

```bash
cd Art2Sim
git submodule update --init -- submodules/Minimax-H3-Turbo
uv venv --python 3.12 .venv-h3
source .venv-h3/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cu126 \
  'torch==2.8.0+cu126' 'torchvision==0.23.0+cu126'
uv pip install \
  'diffusers==0.43.0' 'transformers==5.24.1' 'peft==0.18.1' \
  'accelerate==1.12.0' 'av==19.0.2' 'huggingface-hub==2.4.0'
```

The pinned I2VA snapshot uses about 144 GB on disk. Download the model components and the 8-step LoRA checkpoint.

```bash
hf download MiniMaxAI/MiniMax-H3 --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc \
  --include modular_model_index.json --include model_index.json \
  --include 'audio_scheduler/*' --include 'audio_vae/*' --include 'processor/*' \
  --include 'scheduler/*' --include 'text_encoder/*' --include 'tokenizer/*' \
  --include 'transformer/*' --include 'vae/*' \
  --local-dir ckpts/minimax-h3/base
hf download lightx2v/Minimax-h3-Turbo --revision ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e \
  minimax_h3_fl2v_turbo_8step_v1.0_bf16.safetensors --local-dir ckpts/minimax-h3/turbo
```

## Generate an MP4

```bash
python -m cli.art2sim videogen \
  --first-frame first_frame.png \
  --prompt "A person opens a kitchen cabinet. Fixed camera, full body in view." \
  --output generated.mp4
```

Install FFmpeg so Art2Sim can validate the video stream.
