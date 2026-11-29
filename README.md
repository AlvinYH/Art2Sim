# Art2Sim

**Art2Sim: Learning Physically Executable Full-Body Humanoid Interaction with Articulated Objects from Video Priors**

Art2Sim reconstructs articulated human–object interactions from monocular video and matched visual assets. This release covers real D3D-HOI clips and generated RoboCasa clips. The output contains SMPL-X motion, object root poses, and joint trajectories that you can play in Viser.

## Install reconstruction

On Linux x86-64, install FFmpeg, a C++ compiler, the CUDA 12.6 development toolkit, and [uv](https://docs.astral.sh/uv/). Then run:

```bash
git clone https://github.com/AlvinYH/Art2Sim.git
cd Art2Sim
bash scripts/install_recon.sh
source .venv-recon/bin/activate
```

The installer creates one Python 3.12 environment for preprocessing, reconstruction, and Viser on both datasets. Set `ART2SIM_CUDA_HOME` if CUDA 12.6 is installed outside `/usr/local/cuda-12.6`.

Run `bash scripts/install_recon.sh --download-models` to fetch DA3, CoTracker, MHR, the hand prior, and the SAM checkpoints. You can also download SAM manually. Download the neutral SMPL-X model separately. [SAM 3](https://huggingface.co/facebook/sam3) · [SAM 3D Body](https://huggingface.co/facebook/sam-3d-body-dinov3) · [SMPL-X and model file locations](docs/reconstruction.md#model-files)

## Download a case and reconstruct it

Download the archive to the repository root. It contains both cases with their videos, matched visual assets, and annotations. [art2sim-demo-cases.tar.gz on Google Drive](https://drive.google.com/open?id=1gLigp5VC0x3x5vLJZDN5Kr0doRkhsGOK)

```bash
mkdir -p data
tar -xzf art2sim-demo-cases.tar.gz -C data
```

Run one of the following commands from the repository root:

```bash
python -m cli.art2sim run --case data/d3dhoi_demo/case.json --work-dir runs/d3dhoi_demo
python -m cli.art2sim run --case data/robocasa_demo/case.json --work-dir runs/robocasa_demo
```

Art2Sim computes depth, SMPL-X motion, and point tracks locally. These outputs are written to the selected run directory. See the [case layout](docs/reconstruction.md#case-layout) for the contents of each bundle.

The final result is `RUN/output/result.pt`. Both datasets use `asset/visual_asset.npz` for the articulated mesh. Pass the file from the case bundle to Viser.

```bash
python -m cli.art2sim view --result runs/robocasa_demo/output/result.pt \
  --asset data/robocasa_demo/asset/visual_asset.npz \
  --smplx-model ckpts/body_model/smplx/SMPLX_NEUTRAL.npz
```

Open **http://127.0.0.1:8080** in a browser. Use `--contact-region` with the bundle's `contact_vertices.npz` to display the contact region. The same command can open an existing result without running reconstruction again.

## Generate a video

Use the optional H3 environment to sample a RoboCasa kitchen layout, place a textured person, and render a random camera view. Then generate a short interaction video with MiniMax H3 through the pinned LightX2V submodule. You can also use your own first frame and prompt. [Setup, asset downloads, and example](docs/videogen.md)

Download kitchen assets with `python -m pipeline.videogen.assets --kitchen` (use `--human` for the example person) and prepare weights with `python -m pipeline.videogen.weights`. Shell installers remain in `scripts/`.

## Roadmap

- [ ] Physics / reinforcement learning

## License

Art2Sim code is available under the [MIT License](LICENSE). Upstream code, checkpoints, and datasets retain their respective terms. See [third-party sources](docs/reconstruction.md#model-files).
