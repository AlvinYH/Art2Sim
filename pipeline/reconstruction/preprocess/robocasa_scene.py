"""Install the camera and initial object state of a resolved RoboCasa case."""

import json
from pathlib import Path

import numpy as np
import torch

from pipeline.reconstruction.preprocess.camera.io import (
    write_camera_extrinsics,
    write_camera_intrinsics,
    write_camera_robocasa_ground_plane,
)
from pipeline.reconstruction.preprocess.ground_plane import Plane
from pipeline.reconstruction.preprocess.object_init.io import write_object_init_result


def load_case(config):
    case_path = str(config["world"]["robocasa_case_json"])
    if not case_path:
        raise ValueError("world.robocasa_case_json must identify a RoboCasa case JSON")
    path = Path(case_path).expanduser().resolve()
    return json.loads(path.read_text(encoding="utf-8"))


def install_camera(video_dir, runtime, config):
    case = load_case(config)
    camera = case["camera"]
    width, height = camera["image_size"]
    if (int(width), int(height)) != (int(runtime["image_width"]), int(runtime["image_height"])):
        raise ValueError("RoboCasa camera image size does not match the input video")
    T_c2w = np.asarray(camera["T_c2w"], dtype=np.float32)
    T_w2c = np.asarray(camera["T_w2c"], dtype=np.float32)
    write_camera_intrinsics(video_dir, source="robocasa", producer=__name__,
                            K_fullimg=np.asarray(camera["K"], dtype=np.float32),
                            image_height=height, image_width=width, num_frames=int(runtime["num_frames"]))
    write_camera_extrinsics(video_dir, source="robocasa", producer=__name__, T_c2w=T_c2w, T_w2c=T_w2c)
    ground_z = float(case["world"]["ground_offset"])
    plane = Plane.from_camera_to_world(T_c2w, ground_z=ground_z)
    write_camera_robocasa_ground_plane(video_dir, normal=plane.normal, offset=plane.offset)


def initialize_object(video_dir, config, object_input):
    from pipeline.reconstruction.optimization.data_loader.assets import load_object_axes, load_object_renderer
    from pipeline.reconstruction.preprocess.object_init.support import extract_support_vertices_for_pose
    from pipeline.utils.articulation_utils import split_joint_values

    case = load_case(config)
    target = case["target"]
    camera = np.asarray(case["camera"]["T_w2c"], dtype=np.float32)
    pose = target["root_pose_world"]
    T_o2w = np.eye(4, dtype=np.float32)
    if "rotation_matrix" in pose:
        T_o2w[:3, :3] = np.asarray(pose["rotation_matrix"], dtype=np.float32)
    else:
        yaw = float(pose["yaw_rad"])
        c, s = np.cos(yaw), np.sin(yaw)
        T_o2w[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    T_o2w[:3, 3] = np.asarray(pose["translation"], dtype=np.float32)
    values = {joint["name"]: float(joint["value"]) for joint in target["init_q"]}
    renderer = load_object_renderer(object_source_uri=object_input.object_source_uri, device=torch.device("cpu"))
    hinge, slider = split_joint_values(renderer, values)
    tensor_asset = renderer.asset.tensorize(device=torch.device("cpu"), dtype=torch.float32, include_materials=False)
    hinge_fk, slider_fk = split_joint_values(renderer, values, tensor_asset=tensor_asset)
    _, object_up_dir = load_object_axes(renderer)
    support = extract_support_vertices_for_pose(
        renderer=renderer, tensor_asset=tensor_asset, pose_cam=camera @ T_o2w,
        hinge_vals=hinge_fk, slider_vals=slider_fk, scale=np.ones(3),
        object_up_dir=object_up_dir, device=torch.device("cpu"),
    )
    return write_object_init_result(video_dir, {
        "object_source": {"type": object_input.object_source_type, "uri": str(object_input.object_source_uri)},
        "pose_cam": (camera @ T_o2w).tolist(), "scale_xyz": [1.0, 1.0, 1.0],
        "hinge": hinge.tolist(), "slider": slider.tolist(),
        "support": {"normal_cam": support["normal_cam"].tolist(),
                    "centroid_cam": support["centroid_cam"].tolist(),
                    "vertex_indices": support["support_vertex_indices"].tolist()},
    })
