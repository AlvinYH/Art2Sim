# Reconstruction

Art2Sim turns one video and its matched articulated asset into SMPL-X motion, an object root trajectory, and joint trajectories. This page covers model files, the case format, annotation tools, and outputs. For installation and a first run, see the [README](../README.md).

## Model files

| Model | Location | Source |
| --- | --- | --- |
| SAM 3 | `ckpts/sam3/sam3.pt` | [Hugging Face](https://huggingface.co/facebook/sam3) |
| SAM 3D Body | `ckpts/sam3d_body/` (`model.ckpt`, `model_config.yaml`, `assets/mhr_model.pt`) | [Hugging Face](https://huggingface.co/facebook/sam-3d-body-dinov3) |
| SMPL-X (neutral) | `ckpts/body_model/smplx/SMPLX_NEUTRAL.npz` | [SMPL-X](https://smpl-x.is.tue.mpg.de/) |
| Depth Anything 3, CoTracker, MHR | `ckpts/` | fetched by the installer |
| HOI-FHLI hand prior | `data/hoifhli_release/` | [hoifhli_release](https://github.com/zhenkirito123/hoifhli_release/tree/2f16006d249acff0e79ec3429a993c086ccc54d4) |

SAM 3 and SAM 3D Body require access approval on Hugging Face. After approval, run `hf auth login` and then:

```bash
bash scripts/install_recon.sh --download-models
```

SMPL-X is downloaded manually. To store it elsewhere, pass `--smplx-model` to `preprocess` and `view`.

**Upstream projects.** The submodules provide [SAM 3](https://github.com/facebookresearch/sam3), [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body), [MHR](https://github.com/facebookresearch/MHR), [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), and [CoTracker](https://github.com/facebookresearch/co-tracker). Depth Anything 3 gives depth and camera estimates, nvdiffrast rasterizes meshes, and Viser displays the result. Each project keeps its own license.

**Data.** D3D-HOI clips and CAD assets come from [D3D-HOI](https://github.com/facebookresearch/d3d-hoi) and [PartNet-Mobility](https://huggingface.co/datasets/sapien-sim/PartNetMobility). Kitchen fixtures come from [RoboCasa](https://github.com/robocasa/robocasa).

## Case layout

A case is a directory with a `case.json` manifest. Paths in the manifest are relative to it.

```text
data/d3dhoi_demo/
  case.json
  video.mp4
  asset/visual_asset.npz
  annotations/
    masks/full/            object masks, one 00000.png-style image per frame
    masks/active_part/     moving-part masks
    contact_labels.npz
    active_joints.json
    contact_vertices.npz
```

`asset/visual_asset.npz` stores the visual meshes, link hierarchy, and joint definitions. `contact_vertices.npz` indexes this asset's vertices, so always use the two together.

| Case | Inputs specific to the dataset |
| --- | --- |
| D3D-HOI | support metadata, initial joint values |
| RoboCasa | camera calibration at video resolution, ground level, fixture root pose, initial joint states |

Example manifests: [D3D-HOI](../examples/d3dhoi.json), [RoboCasa](../examples/robocasa.json).

## Run in stages

`run` is `preprocess` followed by `recon`. The stages can also be run separately:

```bash
case=robocasa_demo
python -m cli.art2sim preprocess --case "data/$case/case.json" --work-dir "runs/$case"
python -m cli.art2sim recon --work-dir "runs/$case"
```

`recon` reuses the preprocessed inputs, so you can rerun the solver on the same work directory. Use a new work directory for each case.

**Preprocessing.** D3D-HOI estimates a gravity-aligned camera, then initializes the object pose and scale from the video and asset. RoboCasa loads the supplied camera and fixture state. Both write the same observation layout.

**Gravity frame (D3D-HOI).** Set `world.gravity_frame_source` to one of:

- `ground_plane` (default): fits the floor from `annotations.ground_mask_dir`, which must include `00000.png`.
- `table_plane`: fits a visible support surface. `world.table_plane_prompt` names the surface to segment.
- `camera_upright`: takes gravity as the camera's up axis (world +Z is camera −Y).

The gravity transform is a pure rotation. The floor height is estimated separately from the human.

## Annotate a new clip

### Moving-part masks

`annotations.active_part_mask_dir` takes a mask sequence for the moving part. The demo bundles include one. For a new clip, use the browser annotator, which propagates your selection with SAM 2.1.

```bash
uv pip install 'gradio==5.49.1'
SAM2_BUILD_CUDA=0 uv pip install --no-deps --no-build-isolation \
  'git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4'
mkdir -p ckpts/sam2
curl -fL https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt \
  -o ckpts/sam2/sam2.1_hiera_large.pt
python scripts/annotate_active_part.py --video data/my_case/video.mp4 \
  --output-dir data/my_case/annotations/masks/active_part
```

Open `http://127.0.0.1:23345`, pick a frame where the part is clearly visible, and add positive or negative points or drag a box. Select **Propagate**, check the sequence, then select **Save active_part masks**. The output directory must not exist yet.

The full-object masks, active-joint metadata, and contact-region vertices come from separate files.

### Finger contact

Provide `annotations.contact_labels` as an NPZ with a boolean array `labels` of shape `(T, 10)`. Columns are left thumb to pinky, then right thumb to pinky.

To generate the labels during `preprocess` or `run`, pass an OpenAI-compatible endpoint. The model receives sampled video frames and projected hand crops.

```bash
uv pip install openai
python -m cli.art2sim preprocess --case data/my_case/case.json --work-dir runs/my_case \
  --vlm-base-url "$VLM_BASE_URL" --vlm-model "$VLM_MODEL"
```

The CLI prompts for the API key. To skip the prompt, set `ART2SIM_VLM_API_KEY`. The key is never written to the manifest, configs, or outputs. Labels are saved to `RUN/preprocess/contact/contact_labels.npz`.

## Outputs

```text
RUN/
  preprocess/                    frames, masks, camera, motion, object init, tracks, contact inputs
  output/
    result_object_pose_recon.pt  intermediate object trajectory
    result.pt                    final reconstruction
```

`result.pt` contains:

| Key | Content |
| --- | --- |
| `world` | metric, Z-up coordinates |
| `object.pose` | object-to-world transform |
| `object.joint_names` | joint names |
| `object.joint_values` | one column per joint name; radians (revolute) or meters (prismatic) |
| `human` | SMPL-X pose, shape, and root motion |
| `meta.fps` | playback rate |
