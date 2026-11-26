# Reconstruction

## Model files

The reconstruction installer can download the model files and the hand prior.

```bash
bash scripts/install_recon.sh --download-models
```

- Save SAM 3 as `ckpts/sam3/sam3.pt`. [Download SAM 3](https://huggingface.co/facebook/sam3)
- Put `model.ckpt`, `model_config.yaml`, and `assets/mhr_model.pt` under `ckpts/sam3d_body/`. [Download SAM 3D Body](https://huggingface.co/facebook/sam-3d-body-dinov3)
- Put the neutral [SMPL-X](https://smpl-x.is.tue.mpg.de/) NPZ in `ckpts/body_model/smplx/`. To use a different location, pass `--smplx-model` to `preprocess` and `view`.
- The model download step obtains the [HOI-FHLI hand prior and MANO-to-SMPL-X correspondence files](https://github.com/zhenkirito123/hoifhli_release/tree/2f16006d249acff0e79ec3429a993c086ccc54d4) in `data/hoifhli_release/`.
- D3D-HOI and its matched CAD assets originate from [D3D-HOI](https://github.com/facebookresearch/d3d-hoi) and [PartNet-Mobility](https://huggingface.co/datasets/sapien-sim/PartNetMobility). Kitchen fixture assets originate from [RoboCasa](https://github.com/robocasa/robocasa).

The reconstruction submodules provide [SAM 3](https://github.com/facebookresearch/sam3), [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body), [MHR](https://github.com/facebookresearch/MHR), [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), and [CoTracker](https://github.com/facebookresearch/co-tracker). The installer fixes PyTorch and the CUDA extension source revisions. Code, weights, and data distributed by those projects retain their own terms.

Art2Sim reconstructs the motion of articulated CAD meshes. Depth Anything 3 provides depth and camera estimates. Reconstruction uses nvdiffrast for mesh rasterization, and Viser displays the resulting meshes and motion. If Depth Anything 3 prints a `gsplat` warning at startup, depth inference can proceed with the installed environment.

## Case layout

Extract `art2sim-demo-cases.tar.gz` into `data/` to create `data/d3dhoi_demo/` and `data/robocasa_demo/`. Each directory contains:

```text
data/d3dhoi_demo/
  case.json
  video.mp4
  asset/visual_asset.npz
  annotations/
```

Keep its relative paths intact and pass its `case.json` to `run` or `preprocess`. Both example bundles use `"asset": "asset/visual_asset.npz"`. This file stores the visual meshes, link hierarchy, and joint definitions. Set `asset` to the file's location relative to `case.json` if you rename or move it. Use the supplied geometry with its matching contact annotation because the annotation indexes the asset's vertices.

| Case | Case-specific inputs |
| --- | --- |
| D3D-HOI | Support metadata and initial joint values when supplied |
| RoboCasa | Camera calibration at video resolution, ground level, fixture root pose, and initial joint states |

Both cases provide object and moving-part mask sequences, contact labels, active-joint metadata, and the object contact region. Depth, SMPL-X motion, point tracks, and reconstructed trajectories are generated locally in the run directory. The object mask directories contain one `00000.png`-style image per decoded frame. Files and directories referenced by a manifest are resolved relative to that manifest. [D3D-HOI example manifest](../examples/d3dhoi.json) and [RoboCasa example manifest](../examples/robocasa.json).

## Preprocessing

D3D-HOI estimates a gravity-aligned camera and initializes the object pose and scale from the video and matched asset. RoboCasa loads the supplied camera and fixture state. Both write the same observation layout for reconstruction.

Use the separate commands to inspect the preprocessed inputs or to rerun the solver. The same sequence works for both cases.

```bash
case=robocasa_demo
python -m cli.art2sim preprocess --case "data/$case/case.json" --work-dir "runs/$case"
python -m cli.art2sim recon --work-dir "runs/$case"
```

## Outputs

- `RUN/preprocess/` holds the frame sequence, masks, camera, motion, object initialization, tracks, and contact inputs consumed by the solver.
- `RUN/output/result_object_pose_recon.pt` holds the intermediate object trajectory.
- `RUN/output/result.pt` holds the final reconstruction. The `world` block uses metric Z-up coordinates. `object.pose` maps object coordinates to world coordinates. `object.joint_values` has a column per `object.joint_names` entry, in radians for revolute joints and meters for prismatic joints. `human` stores SMPL-X pose, shape, and root motion. `meta.fps` is the playback rate.

Use a fresh working directory for each case. Reuse the same work directory with `recon` to rerun the solver. Load results and body-model files only from sources you trust.
