"""Sample and render a full-body RoboCasa first frame for image-to-video.

Uses the scene export, collision envelope, and camera conventions of the
ArtHOI4D RoboCasa scripts without their batch curation or physics stages.
"""

import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image
import trimesh


_JOINT_PART = {"Microwave": "microjoint", "Fridge": "door", "HingeCabinet": "door", "Drawer": "joint"}
_ACTION = {"Microwave": "pulls the microwave door open", "Fridge": "pulls the refrigerator door open",
           "HingeCabinet": "opens the cabinet door", "Drawer": "pulls the drawer open"}


def _export_person(source, output):
    scene = trimesh.load(source, force="scene")
    meshes = list(scene.dump(concatenate=False))
    if not meshes:
        raise ValueError(f"The human GLB contains no meshes: {source}")
    bounds = np.array([mesh.bounds for mesh in meshes])
    lower, upper = bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)
    height = float(upper[1] - lower[1])
    if height <= 0:
        raise ValueError("The GLB person must be Y-up with a positive height")
    transform = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
    transform[:3, :3] *= 1.7 / height
    offset = np.array([(lower[0] + upper[0]) / 2, lower[1], (lower[2] + upper[2]) / 2])
    transform[:3, 3] = -transform[:3, :3] @ offset
    entries = []
    for index, mesh in enumerate(meshes):
        mesh.apply_transform(transform)
        folder = output / f"mesh_{index:02d}"
        folder.mkdir(parents=True)
        obj = folder / "mesh.obj"
        mesh.export(obj)
        entry = {"obj": obj}
        materials = list(folder.glob("*.mtl"))
        if len(materials) != 1:
            raise ValueError(f"Expected one exported OBJ material: {obj}")
        textures = [line[len("map_Kd "):] for line in materials[0].read_text().splitlines()
                    if line.startswith("map_Kd ")]
        if textures:
            entry["texture"] = folder / textures[0]
        else:
            entry["rgba"] = mesh.visual.material.main_color.astype(float) / 255
        entries.append(entry)
    bounds = np.array([mesh.bounds for mesh in meshes])
    return entries, np.array([bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)])


def _append_person(tree, entries):
    asset, world = tree.find("asset"), tree.find("worldbody")
    person = ET.SubElement(world, "body", name="art2sim_person")
    for index, entry in enumerate(entries):
        name = f"art2sim_person_{index}"
        ET.SubElement(asset, "mesh", name=name, file=str(entry["obj"]))
        material = ET.SubElement(asset, "material", name=name)
        if "texture" in entry:
            ET.SubElement(asset, "texture", name=name, type="2d", file=str(entry["texture"]))
            material.set("texture", name)
        else:
            material.set("rgba", " ".join(map(str, entry["rgba"])))
        ET.SubElement(person, "geom", name=name, type="mesh", mesh=name, material=name,
                      contype="0", conaffinity="0", group="1")
    proxy = ET.SubElement(world, "body", name="art2sim_clearance")
    ET.SubElement(proxy, "geom", name="art2sim_clearance", type="box", pos="0 0 0.86",
                  size="0.25 0.22 0.85", contype="1", conaffinity="1", group="3")
    camera_proxy = ET.SubElement(world, "body", name="art2sim_camera_clearance")
    ET.SubElement(camera_proxy, "geom", name="art2sim_camera_clearance", type="sphere",
                  size="0.08", contype="1", conaffinity="1", group="3")
    ET.SubElement(world, "camera", name="art2sim_camera", pos="0 0 1.5")
    visual = tree.find("visual")
    if visual is None:
        visual = ET.SubElement(tree, "visual")
    settings = visual.find("global")
    if settings is None:
        settings = ET.SubElement(visual, "global")
    settings.set("offwidth", "832")
    settings.set("offheight", "544")


def _hide_robot(tree, model):
    for body in tree.iter("body"):
        if "name" in body.attrib and body.attrib["name"].startswith(("robot0_", "mobilebase0_", "manipulator_", "gripper0_")):
            body_id = model.body(body.attrib["name"]).id
            if body.find("inertial") is None and model.body_mass[body_id] > 0:
                ET.SubElement(body, "inertial", pos=" ".join(map(str, model.body_ipos[body_id])),
                              quat=" ".join(map(str, model.body_iquat[body_id])), mass=str(model.body_mass[body_id]),
                              diaginertia=" ".join(map(str, model.body_inertia[body_id])))
            for geom in body.findall("geom"):
                geom.set("group", "3")
                if "name" in geom.attrib:
                    model.geom_group[model.geom(geom.attrib["name"]).id] = 3


def _place_person(model, data, anchor, target_geoms, rng):
    proxy = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "art2sim_clearance")
    geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "art2sim_clearance")
    person = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "art2sim_person")
    for _ in range(128):
        angle, radius = rng.uniform(-np.pi, np.pi), rng.uniform(0.8, 1.25)
        position = np.array([anchor[0] + radius * np.cos(angle), anchor[1] + radius * np.sin(angle), 0.0])
        yaw = np.arctan2(anchor[1] - position[1], anchor[0] - position[0]) + np.pi / 2
        model.body_pos[proxy] = position
        model.body_pos[person] = position
        model.body_quat[person] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_forward(model, data)
        blocked = False
        for contact in data.contact[:data.ncon]:
            if geom not in (contact.geom1, contact.geom2):
                continue
            other = contact.geom2 if contact.geom1 == geom else contact.geom1
            if model.geom_group[other] != 3 and model.geom_type[other] != mujoco.mjtGeom.mjGEOM_PLANE:
                blocked = True
                break
        if blocked:
            continue
        origin = position + [0, 0, 1.2]
        direction = anchor - origin
        distance = np.linalg.norm(direction)
        hit = np.array([-1], dtype=np.int32)
        visible_groups = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)
        depth = mujoco.mj_ray(model, data, origin, direction / distance, visible_groups, True, person, hit)
        if depth >= 0 and depth < distance - 0.05 and int(hit[0]) not in target_geoms:
            continue
        return position, float(yaw)
    raise RuntimeError("No collision-free person placement with a view of the target; sample a different seed/layout")


def _camera(position, look_at, fov):
    forward = look_at - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack((right, -up, forward))
    transform[:3, 3] = position
    focal = 544 / (2 * np.tan(np.deg2rad(fov) / 2))
    return transform, np.array([[focal, 0, 416], [0, focal, 272], [0, 0, 1]])


def _corners(bounds):
    return np.array([[bounds[x, 0], bounds[y, 1], bounds[z, 2]]
                     for x in (0, 1) for y in (0, 1) for z in (0, 1)])


def _render_camera(context, rng):
    model, data = context["model"], context["data"]
    renderer = mujoco.Renderer(model, width=832, height=544)
    camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "art2sim_camera")
    camera_body = model.body("art2sim_camera_clearance").id
    camera_geom = model.geom("art2sim_camera_clearance").id
    renderer._scene_option.geomgroup[:] = [0, 1, 0, 0, 0, 0]
    person_points = _corners(context["person_bounds"])
    yaw = context["yaw"]
    rotation = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    person_points = person_points @ rotation.T + context["position"]
    target_points = []
    for geom in context["target_geoms"]:
        center, half = model.geom_aabb[geom, :3], model.geom_aabb[geom, 3:]
        points = _corners(np.array([center - half, center + half]))
        target_points.extend(points @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom])
    points = np.concatenate((person_points, np.asarray(target_points)))
    try:
        for candidate in range(64):
            heading = yaw - np.pi / 2
            angle = heading + rng.choice([-1, 1]) * rng.uniform(np.deg2rad(85), np.deg2rad(155))
            radius = rng.uniform(2.0, 3.2)
            position = context["position"] + [radius * np.cos(angle), radius * np.sin(angle), rng.uniform(1.2, 1.65)]
            look_at = (context["anchor"] + context["position"]) / 2
            look_at[2] = 0.95
            fov = float(rng.uniform(65, 80))
            transform, K = _camera(position, look_at, fov)
            local = (points - position) @ transform[:3, :3]
            uv = local @ K.T
            uv = uv[:, :2] / uv[:, 2:3]
            if np.any(local[:, 2] <= 0) or np.any(uv < [12, 12]) or np.any(uv > [820, 532]):
                continue
            model.cam_pos[camera_id] = position
            gl_rotation = transform[:3, :3] @ np.diag([1, -1, -1])
            mujoco.mju_mat2Quat(model.cam_quat[camera_id], gl_rotation.ravel())
            model.cam_fovy[camera_id] = fov
            model.body_pos[camera_body] = position
            mujoco.mj_forward(model, data)
            blocked = False
            for contact in data.contact[:data.ncon]:
                if camera_geom in (contact.geom1, contact.geom2):
                    other = contact.geom2 if contact.geom1 == camera_geom else contact.geom1
                    if model.geom_group[other] != 3:
                        blocked = True
                        break
            if blocked:
                continue
            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera=camera_id)
            segmentation = renderer.render()
            geom_ids = segmentation[:, :, 0]
            person_mask = np.isin(geom_ids, context["person_geoms"])
            target_mask = np.isin(geom_ids, context["target_geoms"])
            person_area = float(np.prod(np.ptp(uv[:8], axis=0)))
            target_area = float(np.prod(np.ptp(uv[8:], axis=0)))
            person_fraction = float(person_mask.sum()) / person_area
            target_fraction = float(target_mask.sum()) / target_area
            if person_mask.sum() < 2000 or target_mask.sum() < 400 or person_fraction < 0.3 or target_fraction < 0.35:
                continue
            renderer.disable_segmentation_rendering()
            renderer.enable_depth_rendering()
            renderer.update_scene(data, camera=camera_id)
            near_fraction = float(np.mean(renderer.render() < 0.55))
            renderer.disable_depth_rendering()
            if near_fraction > 0.05:
                continue
            renderer.update_scene(data, camera=camera_id)
            rgb = renderer.render()
            return rgb, person_mask, target_mask, {
                "image_size": [832, 544], "K": K.tolist(), "T_c2w": transform.tolist(),
                "T_w2c": np.linalg.inv(transform).tolist(), "fov_y_deg": fov, "sample_index": candidate,
                "person_visible_bbox_fraction": person_fraction, "target_visible_bbox_fraction": target_fraction,
                "near_geometry_fraction": near_fraction,
            }
    finally:
        renderer.close()
    raise RuntimeError("No camera keeps the whole person and target visible; sample a different seed/layout")


def sample_scene(args):
    import robocasa
    import robosuite

    source = args.human.resolve(strict=True)
    output = args.work_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    entries, person_bounds = _export_person(source, output / "human")
    rng = np.random.default_rng(args.seed)
    layout = args.layout if args.layout is not None else int(rng.integers(1, 61))
    style = args.style if args.style is not None else int(rng.integers(1, 61))
    print(f"[videogen] RoboCasa layout={layout} style={style} fixture={args.fixture}", flush=True)
    env = robosuite.make("Kitchen", robots="PandaOmron", layout_and_style_ids=[(layout, style)],
                         has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, seed=args.seed)
    try:
        env.reset()
        fixtures = [f for f in env.fixtures.values() if type(f).__name__ == args.fixture
                    or (args.fixture == "Fridge" and type(f).__name__.startswith("Fridge"))]
        if not fixtures:
            raise ValueError(f"Layout {layout}, style {style} has no {args.fixture}; choose a different seed/layout")
        fixture = fixtures[int(rng.integers(len(fixtures)))]
        tree = ET.fromstring(env.sim.model.get_xml())
        tree.find("compiler").set("inertiagrouprange", env.model.root.find("compiler").attrib["inertiagrouprange"])
        qpos = env.sim.data.qpos.copy()
        fixture_info = {"name": fixture.name, "class": type(fixture).__name__,
                        "translation": np.asarray(fixture.pos).tolist(), "yaw_rad": float(fixture.rot)}
    finally:
        env.close()
    _append_person(tree, entries)
    model = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
    _hide_robot(tree, model)
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    joints = [j for j in range(model.njnt) if fixture_info["name"] in model.joint(j).name
              and _JOINT_PART[args.fixture] in model.joint(j).name]
    if not joints:
        raise ValueError(f"No matching articulated joint in {fixture_info['name']}")
    joint = joints[int(rng.integers(len(joints)))]
    fixture_info["joint"] = model.joint(joint).name
    anchor = data.xipos[model.jnt_bodyid[joint]].copy()
    target_geoms = [g for g in range(model.ngeom) if model.geom_group[g] == 1
                    and model.body(int(model.geom_bodyid[g])).name.startswith(fixture_info["name"])]
    if not target_geoms:
        raise ValueError("The selected fixture has no visible mesh geometry")
    position, yaw = _place_person(model, data, anchor, target_geoms, rng)
    person_geoms = [g for g in range(model.ngeom) if model.geom(g).name.startswith("art2sim_person_")]
    context = {"model": model, "data": data, "anchor": anchor, "position": position, "yaw": yaw,
               "person_bounds": person_bounds, "person_geoms": person_geoms, "target_geoms": target_geoms}
    rgb, human_mask, target_mask, camera = _render_camera(context, rng)
    Image.fromarray(rgb).save(output / "first_frame.png")
    Image.fromarray((human_mask * 255).astype(np.uint8)).save(output / "human_mask.png")
    Image.fromarray((target_mask * 255).astype(np.uint8)).save(output / "target_mask.png")
    np.savez_compressed(output / "state.npz", qpos=data.qpos)
    person = tree.find("worldbody/body[@name='art2sim_person']")
    person.set("pos", " ".join(map(str, position)))
    person.set("quat", " ".join(map(str, model.body_quat[model.body("art2sim_person").id])))
    xml_camera = tree.find("worldbody/camera[@name='art2sim_camera']")
    xml_camera.set("pos", " ".join(map(str, model.cam_pos[model.camera("art2sim_camera").id])))
    xml_camera.set("quat", " ".join(map(str, model.cam_quat[model.camera("art2sim_camera").id])))
    xml_camera.set("fovy", str(camera["fov_y_deg"]))
    world = tree.find("worldbody")
    world.remove(world.find("body[@name='art2sim_clearance']"))
    world.remove(world.find("body[@name='art2sim_camera_clearance']"))
    ET.ElementTree(tree).write(output / "scene.xml", encoding="utf-8", xml_declaration=True)
    approach = "takes a small step closer, then " if np.linalg.norm(anchor[:2] - position[:2]) > 0.95 else ""
    prompt = (f"A fixed tripod shot in a realistic kitchen. Exactly one adult {approach}reaches for the handle and {_ACTION[args.fixture]} "
              "in one smooth motion, then holds it open. Keep the entire body visible. Preserve the person's identity, "
              "clothes, kitchen layout and rigid appliance geometry. Natural full-body movement and stable hand contact. "
              "The camera stays completely still: no pan, tilt, zoom, reframing or cuts. No other people.")
    (output / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
    metadata = {"seed": args.seed, "layout_id": layout, "style_id": style, "fixture": fixture_info,
                "human": {"source": str(source), "height_m": 1.7, "position": position.tolist(), "yaw_rad": yaw},
                "camera": camera, "robocasa_version": robocasa.__version__}
    (output / "scene.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return output / "first_frame.png"
