<div align="center">

# Art2Sim

### Learning Physically Executable Full-Body Humanoid Interaction<br>with Articulated Objects from Video Priors

[Hang Ye](https://alvinyh.github.io/)<sup>1,&#42;</sup> &nbsp;·&nbsp;
[Yuan Xu](https://xy02-05.github.io/)<sup>1,&#42;</sup> &nbsp;·&nbsp;
[Baiting Zhan](https://github.com/WarrahZBT)<sup>2,&#42;</sup> &nbsp;·&nbsp;
[Jinlu Zhang](https://jinluzhang.site/)<sup>1</sup><br>
[Tianshu Wu](https://tianshuwu.github.io/)<sup>1</sup> &nbsp;·&nbsp;
[Qin Xu](https://github.com/Gbaki20)<sup>3</sup> &nbsp;·&nbsp;
[Hao Dong](https://zsdonghao.github.io/)<sup>1</sup> &nbsp;·&nbsp;
[Yizhou Wang](https://cfcs.pku.edu.cn/english/people/faculty/yizhouwang/index.htm)<sup>1,✉</sup>

<sup>1</sup> CFCS, School of Computer Science, Peking University<br>
<sup>2</sup> Yuanpei College, Peking University &nbsp;&nbsp; <sup>3</sup> School of EECS, Peking University

<sup>&#42;</sup> Equal contribution &nbsp;&nbsp; <sup>✉</sup> Corresponding author

<p>
  <a href="https://alvinyh.github.io/Art2Sim"><img src="https://img.shields.io/badge/Project-Page-2f80ed?style=for-the-badge&logo=githubpages&logoColor=white" alt="Project page"></a>
  <a href="https://arxiv.org/abs/2611.41803"><img src="https://img.shields.io/badge/arXiv-2611.41803-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv 2611.41803"></a>
  <a href="https://drive.google.com/open?id=1gLigp5VC0x3x5vLJZDN5Kr0doRkhsGOK"><img src="https://img.shields.io/badge/Demo-Cases-34a853?style=for-the-badge&logo=googledrive&logoColor=white" alt="Demo cases"></a>
</p>
<p>
  <img src="https://img.shields.io/badge/Python-3.12-3776ab?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/PyTorch-2.8-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch 2.8">
  <img src="https://img.shields.io/badge/CUDA-12.6-76b900?logo=nvidia&logoColor=white" alt="CUDA 12.6">
  <a href="https://github.com/AlvinYH/Art2Sim/stargazers"><img src="https://img.shields.io/github/stars/AlvinYH/Art2Sim?style=social" alt="GitHub stars"></a>
</p>

<img src="docs/assets/teaser.jpg" width="92%" alt="Art2Sim teaser">

</div>

## Overview

**Art2Sim** turns monocular interaction videos, paired with articulated assets, into whole-body humanoid interactions that a physics simulator can execute. The humanoid keeps contact with the correct moving link and drives the passive joint.

<div align="center">
<img src="docs/assets/pipeline.jpg" width="92%" alt="Art2Sim pipeline">
</div>

- **Contact-Aware Articulated Reconstruction** tracks the articulation over the whole trajectory and aligns the arm and hand with the moving link using vision-language contact cues and a grasp prior. It is nearly 10× faster than frame-by-frame baselines on generated videos.
- **Articulation-Guided Physics Refinement** learns a residual policy on top of a frozen whole-body tracker, with fine-grained contact and phase-grounded progress rewards. On real D3D-HOI videos it raises execution success from 38.6% to 68.1%.

## Quick start

### 1. Install

You need Linux x86-64, FFmpeg, a C++ compiler, the CUDA 12.6 development toolkit, and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/AlvinYH/Art2Sim.git
cd Art2Sim
bash scripts/install_recon.sh --download-models
source .venv-recon/bin/activate
```

This creates the `.venv-recon` environment and downloads the model checkpoints. SAM 3 and SAM 3D Body require access approval on Hugging Face ([SAM 3](https://huggingface.co/facebook/sam3), [SAM 3D Body](https://huggingface.co/facebook/sam-3d-body-dinov3)). Download the neutral [SMPL-X](https://smpl-x.is.tue.mpg.de/) model to `ckpts/body_model/smplx/SMPLX_NEUTRAL.npz`. Set `ART2SIM_CUDA_HOME` if CUDA 12.6 is not in `/usr/local/cuda-12.6`.

### 2. Reconstruct a demo case

Download [`art2sim-demo-cases.tar.gz`](https://drive.google.com/open?id=1gLigp5VC0x3x5vLJZDN5Kr0doRkhsGOK) to the repository root. It contains one real D3D-HOI clip and one generated RoboCasa clip, each with its asset and annotations.

```bash
mkdir -p data && tar -xzf art2sim-demo-cases.tar.gz -C data
python -m cli.art2sim run --case data/robocasa_demo/case.json --work-dir runs/robocasa_demo
```

Replace `robocasa_demo` with `d3dhoi_demo` for the real clip. The result is written to `runs/robocasa_demo/output/result.pt`.

### 3. View the result

```bash
python -m cli.art2sim view --result runs/robocasa_demo/output/result.pt \
  --asset data/robocasa_demo/asset/visual_asset.npz \
  --smplx-model ckpts/body_model/smplx/SMPLX_NEUTRAL.npz
```

Open http://127.0.0.1:8080 in a browser. Add `--contact-region data/robocasa_demo/annotations/contact_vertices.npz` to highlight the contact region.

## Pipeline

### Video generation

Art2Sim takes real videos or generated ones. To generate a video, sample a RoboCasa kitchen with a person, render the first frame, and animate it with [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3). Video generation uses its own environment and an 80 GB GPU. Install it and prepare the kitchen assets, the person model, and the H3 weights by following the [video generation guide](docs/videogen.md), then run:

```bash
python -m cli.art2sim sample-robocasa --human data/videogen/humans/amara.glb --work-dir runs/robocasa_video
python -m cli.art2sim videogen --first-frame runs/robocasa_video/first_frame.png \
  --prompt-file runs/robocasa_video/prompt.txt --output runs/robocasa_video/video.mp4
```

### Reconstruction

Reconstruction takes a case: a video, its articulated asset, and annotations (object and moving-part masks, contact labels, and the contact region). The demo cases show the format. To build a case from your own clip, annotate the moving part with the browser tool and label finger contact with a vision-language model.

See the [reconstruction guide](docs/reconstruction.md) for the case format, the annotation tools, running preprocessing and the solver separately, and the output format.

### Physics refinement

Coming soon.

## Citation

```bibtex
@article{ye2026art2sim,
  title   = {Art2Sim: Learning Physically Executable Full-Body Humanoid Interaction with Articulated Objects from Video Priors},
  author  = {Ye, Hang and Xu, Yuan and Zhan, Baiting and Zhang, Jinlu and Wu, Tianshu and Xu, Qin and Dong, Hao and Wang, Yizhou},
  journal = {arXiv preprint arXiv:2611.41803},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.41803}
}
```

## Acknowledgments

This repo is built on the excellent work [D3D-HOI](https://github.com/facebookresearch/d3d-hoi), [HOI-FHLI](https://github.com/zhenkirito123/hoifhli_release), [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body), [RoboCasa](https://github.com/robocasa/robocasa), [PHC-X](https://github.com/ZhengyiLuo/Omnigrasp), [Omnigrasp](https://github.com/ZhengyiLuo/Omnigrasp), and [InterMimic](https://github.com/Sirui-Xu/InterMimic). Thanks for these great projects.

## License

Art2Sim code is released under the [MIT License](LICENSE). Upstream code, checkpoints, and datasets keep their own terms; see [third-party sources](docs/reconstruction.md#model-files).
