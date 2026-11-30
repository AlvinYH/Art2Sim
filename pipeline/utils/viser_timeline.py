"""Reusable Viser timeline scene layout and interactive player.

Adapters should convert domain-specific outputs into :class:`TimelineScene`.
The player then owns all GUI, playback, camera, visibility, and atomic-update
behavior. Two animation paths are intentionally explicit:

* deformable mesh: fixed faces with ``vertices=(T, V, 3)``;
* rigid mesh: fixed ``vertices=(V, 3)`` under a transform track.

The timeline plays reconstructed human and object motion.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
import time
import asyncio
import inspect
import json
from datetime import datetime
from typing import Any, Literal, Tuple

import cv2
import numpy as np


Rgb = Tuple[int, int, int]
Material = Literal["standard", "toon3", "toon5"]
MeshSide = Literal["front", "back", "double"]


@dataclass(frozen=True)
class MeshStyle:
    """Uniform solid-color style shared by static and deformable meshes."""

    color: Rgb
    opacity: float | None = None
    material: Material = "standard"
    side: MeshSide = "double"
    wireframe: bool = False
    flat_shading: bool = False
    cast_shadow: bool = True
    receive_shadow: bool | float = True


@dataclass(frozen=True)
class TimelineGroup:
    """One user-facing visibility group."""

    key: str
    label: str
    initial_visible: bool = True


@dataclass(frozen=True)
class TransformTrack:
    """Per-frame rigid transform for a scene node."""

    name: str
    transforms: np.ndarray
    group: str


@dataclass(frozen=True)
class MeshTrack:
    """Fixed-topology mesh with either static or per-frame vertices."""

    name: str
    vertices: np.ndarray
    faces: np.ndarray
    style: MeshStyle
    group: str
    transform_track: str | None = None
    frame_colors: np.ndarray | None = None
    frame_opacities: np.ndarray | None = None
    uvs: np.ndarray | None = None
    texture_image: np.ndarray | None = None

    @property
    def is_deformable(self) -> bool:
        return self.vertices.ndim == 3

    @property
    def is_textured(self) -> bool:
        return self.texture_image is not None

    def vertices_at(self, frame_index: int) -> np.ndarray:
        return self.vertices[frame_index] if self.is_deformable else self.vertices

    def color_at(self, frame_index: int) -> Rgb:
        if self.frame_colors is None:
            return self.style.color
        color = self.frame_colors[frame_index]
        return tuple(int(value) for value in color)  # type: ignore[return-value]

    def opacity_at(self, frame_index: int) -> float | None:
        if self.frame_opacities is None:
            return self.style.opacity
        return float(self.frame_opacities[frame_index])


@dataclass(frozen=True)
class CameraTrack:
    """Optional calibrated input camera shown as a Viser frustum."""

    K: np.ndarray
    T_c2w: np.ndarray
    width: int
    height: int
    frame_paths: tuple[Path, ...] = ()
    initial_visible: bool = False
    color: Rgb = (102, 140, 214)
    line_width: float = 1.5

    def K_at(self, frame_index: int) -> np.ndarray:
        return self.K[frame_index] if self.K.ndim == 3 else self.K

    def pose_at(self, frame_index: int) -> np.ndarray:
        return self.T_c2w[frame_index] if self.T_c2w.ndim == 3 else self.T_c2w

    def load_rgb(self, frame_index: int) -> np.ndarray | None:
        if not self.frame_paths:
            return None
        path = self.frame_paths[frame_index]
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read source frame: {path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


@dataclass(frozen=True)
class TimelineScene:
    """Renderer-independent scene contract for a time-indexed visualization."""

    title: str
    source_path: Path
    fps: float
    num_frames: int
    mesh_tracks: tuple[MeshTrack, ...]
    transform_tracks: tuple[TransformTrack, ...] = ()
    groups: tuple[TimelineGroup, ...] = ()
    frame_info: tuple[str, ...] = ()
    ground_z: float | None = None
    camera: CameraTrack | None = None
    up_direction: Literal["+x", "-x", "+y", "-y", "+z", "-z"] = "+z"
    focus_points: np.ndarray | None = None
    focus_contact: np.ndarray | None = None

    def validate(self) -> None:
        if self.num_frames <= 0:
            raise ValueError(f"num_frames must be positive, got {self.num_frames}")
        if not np.isfinite(self.fps) or self.fps <= 0.0:
            raise ValueError(f"fps must be positive and finite, got {self.fps}")
        if not self.mesh_tracks:
            raise ValueError("TimelineScene requires at least one mesh track")

        group_keys = [group.key for group in self.groups]
        if len(group_keys) != len(set(group_keys)):
            raise ValueError(f"Timeline group keys must be unique: {group_keys}")
        group_key_set = set(group_keys)

        transform_names = [track.name for track in self.transform_tracks]
        if len(transform_names) != len(set(transform_names)):
            raise ValueError(f"Transform track names must be unique: {transform_names}")
        transform_name_set = set(transform_names)
        for track in self.transform_tracks:
            transforms = np.asarray(track.transforms)
            if transforms.shape != (self.num_frames, 4, 4):
                raise ValueError(
                    f"Transform track {track.name!r} must be (T,4,4), got "
                    f"{transforms.shape}"
                )
            if track.group not in group_key_set:
                raise ValueError(f"Unknown group {track.group!r} on {track.name!r}")

        mesh_names = [track.name for track in self.mesh_tracks]
        if len(mesh_names) != len(set(mesh_names)):
            raise ValueError(f"Mesh track names must be unique: {mesh_names}")
        for track in self.mesh_tracks:
            vertices = np.asarray(track.vertices)
            faces = np.asarray(track.faces)
            expected_vertex_dims = (2, 3)
            if vertices.ndim not in expected_vertex_dims or vertices.shape[-1] != 3:
                raise ValueError(
                    f"Mesh {track.name!r} vertices must be (V,3) or (T,V,3), "
                    f"got {vertices.shape}"
                )
            if vertices.ndim == 3 and vertices.shape[0] != self.num_frames:
                raise ValueError(
                    f"Mesh {track.name!r} has {vertices.shape[0]} frames, "
                    f"expected {self.num_frames}"
                )
            if faces.ndim != 2 or faces.shape[1] != 3:
                raise ValueError(f"Mesh {track.name!r} faces must be (F,3), got {faces.shape}")
            vertex_count = int(vertices.shape[-2])
            if faces.size and (int(faces.min()) < 0 or int(faces.max()) >= vertex_count):
                raise ValueError(
                    f"Mesh {track.name!r} faces reference vertices outside [0,{vertex_count})"
                )
            if track.group not in group_key_set:
                raise ValueError(f"Unknown group {track.group!r} on {track.name!r}")
            if track.transform_track is not None:
                if track.transform_track not in transform_name_set:
                    raise ValueError(
                        f"Mesh {track.name!r} references unknown transform track "
                        f"{track.transform_track!r}"
                    )
                parent_prefix = track.transform_track.rstrip("/") + "/"
                if not track.name.startswith(parent_prefix):
                    raise ValueError(
                        f"Rigid mesh {track.name!r} must be a child of "
                        f"{track.transform_track!r}"
                    )
            if track.frame_colors is not None:
                colors = np.asarray(track.frame_colors)
                if colors.shape != (self.num_frames, 3):
                    raise ValueError(
                        f"Mesh {track.name!r} frame_colors must be (T,3), got {colors.shape}"
                    )
            if track.frame_opacities is not None:
                opacities = np.asarray(track.frame_opacities)
                if opacities.shape != (self.num_frames,):
                    raise ValueError(
                        f"Mesh {track.name!r} frame_opacities must be (T,), "
                        f"got {opacities.shape}"
                    )
            if (track.uvs is None) != (track.texture_image is None):
                raise ValueError(
                    f"Mesh {track.name!r} must provide both uvs and texture_image"
                )
            if track.is_textured:
                uvs = np.asarray(track.uvs)
                texture_image = np.asarray(track.texture_image)
                if track.is_deformable:
                    raise ValueError(f"Textured mesh {track.name!r} must be rigid")
                if uvs.shape != (vertex_count, 2):
                    raise ValueError(
                        f"Mesh {track.name!r} uvs must be ({vertex_count},2), "
                        f"got {uvs.shape}"
                    )
                if texture_image.ndim != 3 or texture_image.shape[2] not in {3, 4}:
                    raise ValueError(
                        f"Mesh {track.name!r} texture_image must be (H,W,3/4), "
                        f"got {texture_image.shape}"
                    )
                if track.frame_colors is not None or track.frame_opacities is not None:
                    raise ValueError(
                        f"Textured mesh {track.name!r} cannot use per-frame material values"
                    )

        if self.frame_info and len(self.frame_info) != self.num_frames:
            raise ValueError(
                f"frame_info has {len(self.frame_info)} entries, expected {self.num_frames}"
            )
        if self.focus_points is not None and np.asarray(self.focus_points).shape != (self.num_frames, 2, 3):
            raise ValueError("focus_points must be (T,2,3)")
        if self.focus_contact is not None and np.asarray(self.focus_contact).shape != (self.num_frames, 2):
            raise ValueError("focus_contact must be (T,2)")
        if self.camera is not None:
            camera = self.camera
            if camera.K.shape not in {(3, 3), (self.num_frames, 3, 3)}:
                raise ValueError(f"Camera K has invalid shape {camera.K.shape}")
            if camera.T_c2w.shape not in {(4, 4), (self.num_frames, 4, 4)}:
                raise ValueError(f"Camera T_c2w has invalid shape {camera.T_c2w.shape}")
            if camera.width <= 0 or camera.height <= 0:
                raise ValueError(f"Invalid camera size {(camera.width, camera.height)}")
            if camera.frame_paths and len(camera.frame_paths) < self.num_frames:
                raise ValueError(
                    f"Camera has {len(camera.frame_paths)} images, expected {self.num_frames}"
                )

    def scene_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Return conservative bounds across all mesh tracks and frames."""

        transforms = {track.name: track.transforms for track in self.transform_tracks}
        bounds_min = np.full(3, np.inf, dtype=np.float32)
        bounds_max = np.full(3, -np.inf, dtype=np.float32)
        for mesh in self.mesh_tracks:
            vertices = mesh.vertices
            if mesh.transform_track is None:
                points = vertices.reshape(-1, 3)
                bounds_min = np.minimum(bounds_min, points.min(axis=0))
                bounds_max = np.maximum(bounds_max, points.max(axis=0))
                continue

            local_min = vertices.reshape(-1, 3).min(axis=0)
            local_max = vertices.reshape(-1, 3).max(axis=0)
            corners = np.asarray(
                [
                    [x, y, z]
                    for x in (local_min[0], local_max[0])
                    for y in (local_min[1], local_max[1])
                    for z in (local_min[2], local_max[2])
                ],
                dtype=np.float32,
            )
            poses = transforms[mesh.transform_track]
            world_corners = (
                np.einsum("tij,cj->tci", poses[:, :3, :3], corners)
                + poses[:, None, :3, 3]
            ).reshape(-1, 3)
            bounds_min = np.minimum(bounds_min, world_corners.min(axis=0))
            bounds_max = np.maximum(bounds_max, world_corners.max(axis=0))
        return bounds_min, bounds_max


class ViserTimelineViewer:
    """Generic Viser player for a validated :class:`TimelineScene`."""

    def __init__(
        self,
        scene: TimelineScene,
        *,
        host: str = "0.0.0.0",
        port: int = 8080,
        autoplay: bool = True,
        playback_controls_visible: bool = True,
        embedded: bool = False,
    ) -> None:
        import viser
        import viser.transforms as vtf

        scene.validate()
        self.scene = scene
        self._vtf = vtf
        self.server = viser.ViserServer(host=str(host), port=int(port), label="Art2Sim")
        self.server.gui.configure_theme(
            control_layout="floating" if embedded else "collapsible",
            control_width="small" if embedded else "medium",
            dark_mode=False,
            show_logo=not embedded,
            show_share_button=not embedded,
            brand_color=(67, 111, 212),
        )
        self.server.scene.set_up_direction(scene.up_direction)
        self._update_lock = threading.RLock()
        self._current_frame = 0
        self._world_frame = None
        self._fixed_focus_target: np.ndarray | None = None
        self._updating_focus_camera = False
        self._preserve_camera_on_focus_disable = False
        self._focus_camera_rays: dict[object, np.ndarray] = {}
        self._recording = False
        self._recording_paused = False
        self._recording_frames: list[np.ndarray] = []
        self._recording_task: asyncio.Task[Any] | None = None
        self._recording_fps = 30.0
        initial_group_visibility = {
            group.key: bool(group.initial_visible) for group in scene.groups
        }

        bounds_min, bounds_max = scene.scene_bounds()
        self._scene_center = (bounds_min + bounds_max) * 0.5
        self._scene_radius = max(float(np.linalg.norm(bounds_max - bounds_min) * 0.5), 0.5)
        self._free_camera_position = self._scene_center + self._scene_radius * np.asarray(
            [1.35, -1.75, 0.95],
            dtype=np.float32,
        )
        self.server.initial_camera.position = tuple(
            float(value) for value in self._free_camera_position
        )
        self.server.initial_camera.look_at = tuple(
            float(value) for value in self._scene_center
        )
        self.server.initial_camera.up = (0.0, 0.0, 1.0)

        self._ground_handle: Any = None
        if scene.ground_z is not None:
            grid_size = max(float(np.max(bounds_max[:2] - bounds_min[:2])) * 1.4, 2.0)
            self._ground_handle = self.server.scene.add_grid(
                "/ground",
                width=grid_size,
                height=grid_size,
                plane="xy",
                cell_size=0.25,
                section_size=1.0,
                position=(
                    float(self._scene_center[0]),
                    float(self._scene_center[1]),
                    float(scene.ground_z),
                ),
            )
        self._world_frame = self.server.scene.add_frame(
            "/world",
            axes_length=max(self._scene_radius * 0.15, 0.15),
        )

        self._transform_tracks = {track.name: track for track in scene.transform_tracks}
        self._transform_handles: dict[str, Any] = {}
        self._transform_wxyz: dict[str, np.ndarray] = {}
        for track in scene.transform_tracks:
            self._transform_wxyz[track.name] = np.asarray(
                vtf.SO3.from_matrix(track.transforms[:, :3, :3]).wxyz,
                dtype=np.float64,
            )
            self._transform_handles[track.name] = self.server.scene.add_frame(
                track.name,
                show_axes=False,
                wxyz=self._transform_wxyz[track.name][0],
                position=track.transforms[0, :3, 3],
                visible=initial_group_visibility[track.group],
            )

        self._mesh_tracks = {track.name: track for track in scene.mesh_tracks}
        self._mesh_handles: dict[str, Any] = {}
        for track in scene.mesh_tracks:
            self._mesh_handles[track.name] = self._add_mesh_track(
                track,
                visible=initial_group_visibility[track.group],
            )

        self._camera_handle: Any = None
        self._camera_wxyz: np.ndarray | None = None
        self._camera_is_constant = True
        if scene.camera is not None:
            camera_poses = scene.camera.T_c2w
            camera_rotations = (
                camera_poses[None, :3, :3]
                if camera_poses.ndim == 2
                else camera_poses[:, :3, :3]
            )
            self._camera_wxyz = np.asarray(
                vtf.SO3.from_matrix(camera_rotations).wxyz,
                dtype=np.float64,
            )
            self._camera_is_constant = bool(
                scene.camera.K.ndim == 2 and scene.camera.T_c2w.ndim == 2
            )

        self.server.gui.add_markdown(
            f"**{scene.title}**  \n"
            f"**Source:** `{scene.source_path.name}`  \n"
            f"**Frames:** {scene.num_frames} · **FPS:** {scene.fps:g}",
            visible=not embedded,
        )
        with self.server.gui.add_folder(
            "Playback",
            expand_by_default=True,
            visible=bool(playback_controls_visible and not embedded),
        ):
            self._play = self.server.gui.add_checkbox("Autoplay", initial_value=bool(autoplay))
            self._loop = self.server.gui.add_checkbox("Loop", initial_value=True)
            self._frame = self.server.gui.add_slider(
                "Frame",
                min=0,
                max=scene.num_frames - 1,
                step=1,
                initial_value=0,
            )
            self._fps = self.server.gui.add_slider(
                "Playback FPS",
                min=1.0,
                max=60.0,
                step=1.0,
                initial_value=float(np.clip(scene.fps, 1.0, 60.0)),
            )
            self._frame_info = self.server.gui.add_markdown("")

        self._group_controls: dict[str, Any] = {}
        self._display_folder = self.server.gui.add_folder(
            "Display",
            expand_by_default=True,
            visible=not embedded,
        )
        with self._display_folder:
            for group in scene.groups:
                control = self.server.gui.add_checkbox(
                    group.label,
                    initial_value=group.initial_visible,
                )
                control.on_update(
                    lambda _event, group_key=group.key: self._set_group_visibility(group_key)
                )
                self._group_controls[group.key] = control
            self._show_ground = (
                self.server.gui.add_checkbox("Ground", initial_value=True)
                if self._ground_handle is not None
                else None
            )
            if self._show_ground is not None:
                self._show_ground.on_update(
                    lambda _event: setattr(
                        self._ground_handle,
                        "visible",
                        self._show_ground.value,
                    )
                )
            self._show_camera = (
                self.server.gui.add_checkbox(
                    "Input camera",
                    initial_value=scene.camera.initial_visible,
                )
                if scene.camera is not None
                else None
            )
            self._show_camera_rgb = (
                self.server.gui.add_checkbox(
                    "Show RGB in camera",
                    initial_value=False,
                    hint="Streams per-frame JPEGs during playback; off by default for smoothness.",
                )
                if scene.camera is not None
                else None
            )
            if self._show_camera is not None:
                self._show_camera.on_update(self._on_camera_visibility)
            if self._show_camera_rgb is not None:
                self._show_camera_rgb.on_update(
                    lambda _event: self.set_frame(self._current_frame, force=True)
                )
            self._show_axes = self.server.gui.add_checkbox("Axes", initial_value=True)
            self._show_axes.on_update(
                lambda _event: setattr(
                    self._world_frame, "visible", self._show_axes.value
                )
            )

        with self.server.gui.add_folder(
            "View",
            expand_by_default=True,
            visible=not embedded,
        ):
            self._free_camera_button = self.server.gui.add_button("Reset free view")
            self._input_camera_button = (
                self.server.gui.add_button("Switch to input camera")
            if scene.camera is not None
                else None
            )
            self._highlight_hand = self.server.gui.add_checkbox(
                "Highlight hand/contact",
                initial_value=False,
                disabled=scene.focus_points is None,
            )
            self._focus_mode_control = self.server.gui.add_dropdown(
                "Focus mode", options=("Fix current contact", "Track contact"), initial_value="Fix current contact"
            )
            self._highlight_hand.on_update(self._on_focus_toggle)
            self._focus_mode_control.on_update(self._on_focus_mode)

        with self.server.gui.add_folder("Capture & record", expand_by_default=True, visible=not embedded):
            self._capture_path = self.server.gui.add_text(
                "Save path", initial_value=str(Path.cwd() / "viser_captures")
            )
            self._record_fps = self.server.gui.add_slider(
                "Record FPS", min=1.0, max=60.0, step=1.0, initial_value=30.0
            )
            self._screenshot_button = self.server.gui.add_button("Screenshot")
            self._camera_export_button = self.server.gui.add_button("Export camera JSON")
            self._record_start_button = self.server.gui.add_button("Start recording")
            self._record_pause_button = self.server.gui.add_button("Pause recording", disabled=True)
            self._record_stop_button = self.server.gui.add_button("Stop recording", disabled=True)
            self._capture_status = self.server.gui.add_markdown("")

        self._frame.on_update(lambda _event: self.set_frame(int(self._frame.value)))
        self._free_camera_button.on_click(self._reset_free_camera)
        if self._input_camera_button is not None:
            self._input_camera_button.on_click(self._set_input_camera)
        self._play.on_update(lambda _event: self._sync_play_button())
        self._screenshot_button.on_click(self._on_screenshot)
        self._camera_export_button.on_click(self._on_camera_export)
        self._record_start_button.on_click(self._on_record_start)
        self._record_pause_button.on_click(self._on_record_pause)
        self._record_stop_button.on_click(self._on_record_stop)
        self.server.on_client_connect(self._on_client_connect)
        self.set_frame(0, force=True)

    def _add_mesh_track(self, track: MeshTrack, *, visible: bool) -> Any:
        style = track.style
        if not track.is_textured:
            return self.server.scene.add_mesh_simple(
                track.name,
                track.vertices_at(0),
                track.faces,
                color=track.color_at(0),
                opacity=track.opacity_at(0),
                material=style.material,
                wireframe=style.wireframe,
                flat_shading=style.flat_shading,
                side=style.side,
                cast_shadow=style.cast_shadow,
                receive_shadow=style.receive_shadow,
                visible=visible,
            )

        import trimesh
        from PIL import Image

        assert track.uvs is not None
        assert track.texture_image is not None
        textured_mesh = trimesh.Trimesh(
            vertices=track.vertices,
            faces=track.faces,
            visual=trimesh.visual.texture.TextureVisuals(
                uv=np.asarray(track.uvs, dtype=np.float32),
                material=trimesh.visual.material.SimpleMaterial(
                    image=Image.fromarray(np.asarray(track.texture_image, dtype=np.uint8)),
                    diffuse=track.color_at(0),
                ),
            ),
            process=False,
        )
        return self.server.scene.add_mesh_trimesh(
            track.name,
            textured_mesh,
            cast_shadow=style.cast_shadow,
            receive_shadow=style.receive_shadow,
            visible=visible,
        )

    def _sync_play_button(self) -> None:
        """Keep the playback checkbox usable as an explicit pause/resume control."""
        self._play.label = "Playing (click to pause)" if self._play.value else "Paused (click to play)"

    def _capture_directory(self) -> Path:
        directory = Path(str(self._capture_path.value)).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    async def _client_render(
        self,
        client: Any,
        *,
        height: int = 720,
        width: int = 1280,
        transport_format: str = "jpeg",
    ) -> np.ndarray:
        result = await asyncio.to_thread(
            client.get_render,
            height=height,
            width=width,
            transport_format=transport_format,
            timeout=15.0,
        )
        if inspect.isawaitable(result):
            result = await result
        image = np.asarray(result)
        if image.ndim != 3 or image.shape[2] not in (3, 4):
            raise RuntimeError(f"Viser returned an unsupported render shape: {image.shape}")
        if image.dtype != np.uint8:
            image = np.clip(image * 255.0 if np.issubdtype(image.dtype, np.floating) and image.max() <= 1.0 else image, 0, 255).astype(np.uint8)
        return image

    async def _on_screenshot(self, _event: Any) -> None:
        clients = tuple(self.server.get_clients().values())
        if not clients:
            self._capture_status.content = "No client connected; cannot take a screenshot."
            return
        image = await self._client_render(
            clients[0], height=2160, width=3840, transport_format="png"
        )
        if image.shape[2] != 4:
            raise RuntimeError("Viser PNG render must return RGBA pixels")
        path = self._capture_directory() / f"frame_{self._current_frame:06d}_{datetime.now():%Y%m%d_%H%M%S_%f}.png"
        if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA if image.shape[2] == 4 else cv2.COLOR_RGB2BGR)):
            raise RuntimeError(f"Failed to save screenshot: {path}")
        self._capture_status.content = f"Saved screenshot: `{path}`"

    def _on_camera_export(self, event: Any) -> None:
        client = event.client
        if client is None:
            self._capture_status.content = "No client connected; cannot export the camera."
            return
        camera = client.camera
        camera_params = {
            "position": [float(value) for value in camera.position],
            "wxyz": [float(value) for value in camera.wxyz],
            "look_at": [float(value) for value in camera.look_at],
            "up_direction": [float(value) for value in camera.up_direction],
            "fov_y_radians": float(camera.fov),
            "aspect": float(camera.aspect),
            "frame": int(self._current_frame),
        }
        path = self._capture_directory() / f"camera_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
        path.write_text(json.dumps(camera_params, indent=2) + "\n", encoding="utf-8")
        self._capture_status.content = f"Saved camera: `{path}`"

    async def _record_loop(self, client: Any) -> None:
        interval = 1.0 / self._recording_fps
        next_capture = time.perf_counter()
        while self._recording:
            if not self._recording_paused:
                frame = await self._client_render(client)
                now = time.perf_counter()
                self._recording_frames.append(frame)
                next_capture += interval
                while next_capture <= now:
                    self._recording_frames.append(frame)
                    next_capture += interval
                await asyncio.sleep(max(0.0, next_capture - time.perf_counter()))
            else:
                next_capture = time.perf_counter()
                await asyncio.sleep(0.05)

    async def _on_record_start(self, _event: Any) -> None:
        if self._recording:
            self._recording_paused = False
            return
        clients = tuple(self.server.get_clients().values())
        if not clients:
            self._capture_status.content = "No client connected; cannot record."
            return
        self._recording = True
        self._recording_paused = False
        self._recording_frames = []
        self._recording_fps = float(self._record_fps.value)
        self._recording_task = asyncio.create_task(self._record_loop(clients[0]))
        self._record_start_button.disabled = True
        self._record_pause_button.disabled = False
        self._record_stop_button.disabled = False
        self._capture_status.content = "Recording…"

    async def _on_record_pause(self, _event: Any) -> None:
        if self._recording:
            self._recording_paused = not self._recording_paused
            self._record_pause_button.label = "Resume recording" if self._recording_paused else "Pause recording"

    async def _on_record_stop(self, _event: Any) -> None:
        if not self._recording:
            return
        self._recording = False
        if self._recording_task is not None:
            await self._recording_task
            self._recording_task = None
        frames = self._recording_frames
        self._recording_frames = []
        self._record_start_button.disabled = False
        self._record_pause_button.disabled = True
        self._record_stop_button.disabled = True
        if not frames:
            self._capture_status.content = "Recording stopped (no frames)."
            return
        path = self._capture_directory() / f"reconstruction_{datetime.now():%Y%m%d_%H%M%S}.mp4"
        first = frames[0]
        height, width = first.shape[:2]
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), self._recording_fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open video writer: {path}")
        try:
            for frame in frames:
                writer.write(cv2.cvtColor(frame[..., :3], cv2.COLOR_RGB2BGR))
        finally:
            writer.release()
        self._capture_status.content = f"Saved recording: `{path}`"

    @property
    def scene_center(self) -> np.ndarray:
        """World-space center used for normalized cross-view camera syncing."""

        return self._scene_center.copy()

    @property
    def scene_radius(self) -> float:
        """Conservative scene radius used for cross-view camera scaling."""

        return float(self._scene_radius)

    def _group_is_visible(self, group_key: str) -> bool:
        return bool(self._group_controls[group_key].value)

    def _set_group_visibility(self, group_key: str) -> None:
        visible = self._group_is_visible(group_key)
        with self.server.atomic():
            for name, track in self._transform_tracks.items():
                if track.group == group_key:
                    self._transform_handles[name].visible = visible
            for name, track in self._mesh_tracks.items():
                if track.group == group_key:
                    self._mesh_handles[name].visible = visible
        if visible:
            self.set_frame(self._current_frame, force=True)

    def set_group_visibility(self, group_key: str, visible: bool) -> None:
        """Set one visibility group from an external/shared controller."""

        self.set_group_visibilities({group_key: visible})

    def set_group_visibilities(self, visibility: dict[str, bool]) -> None:
        """Atomically update multiple groups, then publish one coherent frame."""

        unknown = set(visibility).difference(self._group_controls)
        if unknown:
            raise KeyError(f"Unknown timeline groups: {sorted(unknown)}")
        with self.server.atomic():
            for group_key, value in visibility.items():
                visible = bool(value)
                self._group_controls[group_key].value = visible
                for name, track in self._transform_tracks.items():
                    if track.group == group_key:
                        self._transform_handles[name].visible = visible
                for name, track in self._mesh_tracks.items():
                    if track.group == group_key:
                        self._mesh_handles[name].visible = visible
        if any(bool(value) for value in visibility.values()):
            self.set_frame(self._current_frame, force=True)

    def replace_scene(self, scene: TimelineScene) -> None:
        """Replace timeline data while preserving the Viser server and clients.

        The new scene must expose the same group keys so external controls keep
        stable semantics. Mesh topology may change because old scene handles are
        removed atomically before the new handles are installed.
        """

        scene.validate()
        old_groups = set(self._group_controls)
        new_groups = {group.key for group in scene.groups}
        if old_groups != new_groups:
            raise ValueError(
                f"Replacement scene groups must remain {sorted(old_groups)}, "
                f"got {sorted(new_groups)}"
            )

        # Do not wrap a full scene replacement in one Viser atomic batch.
        # A complete articulated asset can contain several large meshes; one
        # giant buffered message can stall browsers behind reverse proxies.
        # Stream removal/addition updates while holding the local scene lock.
        with self._update_lock:
            for handle in self._mesh_handles.values():
                handle.remove()
            for handle in self._transform_handles.values():
                handle.remove()
            if self._camera_handle is not None:
                self._camera_handle.remove()
                self._camera_handle = None
            if self._ground_handle is not None:
                self._ground_handle.remove()
                self._ground_handle = None

            self.scene = scene
            self.server.scene.set_up_direction(scene.up_direction)
            bounds_min, bounds_max = scene.scene_bounds()
            self._scene_center = (bounds_min + bounds_max) * 0.5
            self._scene_radius = max(
                float(np.linalg.norm(bounds_max - bounds_min) * 0.5),
                0.5,
            )
            self._free_camera_position = self._scene_center + self._scene_radius * np.asarray(
                [1.35, -1.75, 0.95],
                dtype=np.float32,
            )
            self.server.initial_camera.position = tuple(
                float(value) for value in self._free_camera_position
            )
            self.server.initial_camera.look_at = tuple(
                float(value) for value in self._scene_center
            )
            self.server.initial_camera.up = (0.0, 0.0, 1.0)

            if scene.ground_z is not None:
                grid_size = max(
                    float(np.max(bounds_max[:2] - bounds_min[:2])) * 1.4,
                    2.0,
                )
                self._ground_handle = self.server.scene.add_grid(
                    "/ground",
                    width=grid_size,
                    height=grid_size,
                    plane="xy",
                    cell_size=0.25,
                    section_size=1.0,
                    position=(
                        float(self._scene_center[0]),
                        float(self._scene_center[1]),
                        float(scene.ground_z),
                    ),
                    visible=(
                        True
                        if self._show_ground is None
                        else bool(self._show_ground.value)
                    ),
                )

            self._transform_tracks = {
                track.name: track for track in scene.transform_tracks
            }
            self._transform_handles = {}
            self._transform_wxyz = {}
            for track in scene.transform_tracks:
                self._transform_wxyz[track.name] = np.asarray(
                    self._vtf.SO3.from_matrix(track.transforms[:, :3, :3]).wxyz,
                    dtype=np.float64,
                )
                self._transform_handles[track.name] = self.server.scene.add_frame(
                    track.name,
                    show_axes=False,
                    wxyz=self._transform_wxyz[track.name][0],
                    position=track.transforms[0, :3, 3],
                    visible=self._group_is_visible(track.group),
                )

            self._mesh_tracks = {track.name: track for track in scene.mesh_tracks}
            self._mesh_handles = {}
            for track in scene.mesh_tracks:
                self._mesh_handles[track.name] = self._add_mesh_track(
                    track,
                    visible=self._group_is_visible(track.group),
                )

            self._camera_wxyz = None
            self._camera_is_constant = True
            if scene.camera is not None:
                camera_poses = scene.camera.T_c2w
                camera_rotations = (
                    camera_poses[None, :3, :3]
                    if camera_poses.ndim == 2
                    else camera_poses[:, :3, :3]
                )
                self._camera_wxyz = np.asarray(
                    self._vtf.SO3.from_matrix(camera_rotations).wxyz,
                    dtype=np.float64,
                )
                self._camera_is_constant = bool(
                    scene.camera.K.ndim == 2 and scene.camera.T_c2w.ndim == 2
                )

            self._frame.max = scene.num_frames - 1
            self._frame.value = 0
            self._fps.value = float(np.clip(scene.fps, 1.0, 60.0))
            self._current_frame = 0

        self.set_frame(0, force=True)

    def _on_camera_visibility(self, _event: object) -> None:
        assert self._show_camera is not None
        if self._show_camera.value:
            self.set_frame(self._current_frame, force=True)
        elif self._camera_handle is not None:
            self._camera_handle.visible = False

    def _camera_pose(self, frame_index: int) -> tuple[np.ndarray, np.ndarray]:
        assert self.scene.camera is not None
        assert self._camera_wxyz is not None
        pose = self.scene.camera.pose_at(frame_index)
        wxyz = (
            self._camera_wxyz[0]
            if self.scene.camera.T_c2w.ndim == 2
            else self._camera_wxyz[frame_index]
        )
        return pose, wxyz

    def _update_camera_frustum(self, frame_index: int, *, force: bool = False) -> None:
        camera = self.scene.camera
        if camera is None or self._show_camera is None or not self._show_camera.value:
            return
        show_rgb = bool(self._show_camera_rgb is not None and self._show_camera_rgb.value)
        if (
            not force
            and self._camera_is_constant
            and not show_rgb
            and self._camera_handle is not None
        ):
            self._camera_handle.visible = True
            return
        K = camera.K_at(frame_index)
        pose, wxyz = self._camera_pose(frame_index)
        vertical_fov = 2.0 * np.arctan(float(camera.height) / (2.0 * float(K[1, 1])))
        image = camera.load_rgb(frame_index) if show_rgb else None
        self._camera_handle = self.server.scene.add_camera_frustum(
            "/input_camera",
            fov=float(vertical_fov),
            aspect=float(camera.width / camera.height),
            scale=max(self._scene_radius * 0.18, 0.15),
            line_width=camera.line_width,
            color=camera.color,
            image=image,
            format="jpeg" if image is not None else "auto",
            jpeg_quality=80 if image is not None else None,
            wxyz=wxyz,
            position=pose[:3, 3],
            visible=True,
        )

    def set_frame(self, frame_index: int, *, force: bool = False) -> None:
        """Atomically publish all mesh and transform changes for one frame."""

        with self._update_lock, self.server.atomic():
            frame_index = int(np.clip(frame_index, 0, self.scene.num_frames - 1))
            for name, track in self._mesh_tracks.items():
                if not self._group_is_visible(track.group):
                    continue
                handle = self._mesh_handles[name]
                if track.is_deformable:
                    handle.vertices = track.vertices_at(frame_index)
                if track.frame_colors is not None:
                    handle.color = track.color_at(frame_index)
                if track.frame_opacities is not None:
                    handle.opacity = track.opacity_at(frame_index)
                handle.visible = True

            for name, track in self._transform_tracks.items():
                if not self._group_is_visible(track.group):
                    continue
                handle = self._transform_handles[name]
                handle.wxyz = self._transform_wxyz[name][frame_index]
                handle.position = track.transforms[frame_index, :3, 3]
                handle.visible = True

            self._update_camera_frustum(frame_index, force=force)
            if self.scene.frame_info:
                self._frame_info.content = self.scene.frame_info[frame_index]
            else:
                self._frame_info.content = (
                    f"**Frame:** {frame_index + 1}/{self.scene.num_frames}"
                )
            self._current_frame = frame_index
        self._update_focus_camera()

    def _focus_target(self) -> np.ndarray | None:
        if self.scene.focus_points is None or not bool(self._highlight_hand.value):
            return None
        frame = self._current_frame
        points = np.asarray(self.scene.focus_points)[frame]
        contact = (
            np.asarray(self.scene.focus_contact)[frame]
            if self.scene.focus_contact is not None
            else np.ones(2, dtype=bool)
        )
        valid = points[np.asarray(contact, dtype=bool)]
        if valid.size == 0:
            valid = points
        return np.mean(valid, axis=0)

    def _on_focus_toggle(self, _event: Any) -> None:
        self._fixed_focus_target = None
        if self._highlight_hand.value:
            self._update_focus_camera()
        elif self._preserve_camera_on_focus_disable:
            self._preserve_camera_on_focus_disable = False
        else:
            self._restore_default_focus()

    def _on_focus_mode(self, _event: Any) -> None:
        self._fixed_focus_target = None
        self._update_focus_camera()

    def _restore_default_focus(self) -> None:
        self._updating_focus_camera = True
        try:
            for client in self.server.get_clients().values():
                client.camera.look_at = self._scene_center
        finally:
            self._updating_focus_camera = False

    def _on_client_connect(self, client: Any) -> None:
        @client.camera.on_update
        def _cancel_focus_on_camera_move(camera: Any) -> None:
            if self._updating_focus_camera or not self._highlight_hand.value:
                return
            target = (
                self._fixed_focus_target
                if self._fixed_focus_target is not None
                else self._focus_target()
            )
            if target is None:
                return
            offset = np.asarray(camera.position) - target
            norm = float(np.linalg.norm(offset))
            ray = offset / norm if norm > 1.0e-6 else offset
            if client.client_id not in self._focus_camera_rays:
                self._focus_camera_rays[client.client_id] = ray
                return
            expected = self._focus_camera_rays[client.client_id]
            moved = not np.allclose(camera.look_at, target, atol=1.0e-4) or not np.allclose(
                ray, expected, atol=1.0e-3
            )
            if moved:
                self._preserve_camera_on_focus_disable = True
                self._highlight_hand.value = False
                self._fixed_focus_target = None

    def _update_focus_camera(self) -> None:
        target = self._focus_target()
        if target is None:
            return
        if (
            self._focus_mode_control.value == "Fix current contact"
            and self._fixed_focus_target is not None
        ):
            target = self._fixed_focus_target
        elif self._focus_mode_control.value == "Fix current contact":
            self._fixed_focus_target = target.copy()
        self._updating_focus_camera = True
        try:
            for client in self.server.get_clients().values():
                with client.atomic():
                    client.camera.look_at = target
                offset = np.asarray(client.camera.position) - target
                norm = float(np.linalg.norm(offset))
                self._focus_camera_rays[client.client_id] = (
                    offset / norm if norm > 1.0e-6 else offset
                )
        finally:
            self._updating_focus_camera = False

    def _reset_free_camera(self, event: Any) -> None:
        client = event.client
        if client is None:
            return
        self.set_free_camera_view(client)

    def set_free_camera_view(self, client: Any | None = None) -> None:
        """Reset one client, or every connected client, to the free camera."""

        clients = (
            (client,)
            if client is not None
            else tuple(self.server.get_clients().values())
        )
        for target_client in clients:
            with target_client.atomic():
                target_client.camera.position = self._free_camera_position
                target_client.camera.look_at = self._scene_center
                target_client.camera.up_direction = np.asarray([0.0, 0.0, 1.0])

    def _set_input_camera(self, event: Any) -> None:
        client = event.client
        if client is None:
            return
        self.set_input_camera_view(client)

    def set_input_camera_view(self, client: Any | None = None) -> None:
        """Move one client, or every connected client, to the input camera."""

        if self.scene.camera is None:
            return
        clients = (
            (client,)
            if client is not None
            else tuple(self.server.get_clients().values())
        )
        camera = self.scene.camera
        K = camera.K_at(self._current_frame)
        pose, wxyz = self._camera_pose(self._current_frame)
        vertical_fov = 2.0 * np.arctan(float(camera.height) / (2.0 * float(K[1, 1])))
        for target_client in clients:
            with target_client.atomic():
                target_client.camera.position = pose[:3, 3]
                target_client.camera.wxyz = wxyz
                target_client.camera.fov = float(vertical_fov)

    def run_forever(self) -> None:
        """Advance the global timeline in real time until interrupted."""

        last_step_time = time.perf_counter()
        try:
            while True:
                if not self.server.get_clients() or not self._play.value:
                    last_step_time = time.perf_counter()
                    time.sleep(0.03)
                    continue
                now = time.perf_counter()
                fps = max(float(self._fps.value), 1.0)
                elapsed = now - last_step_time
                if elapsed < 1.0 / fps:
                    time.sleep(min(0.005, 1.0 / fps - elapsed))
                    continue
                steps = max(int(elapsed * fps), 1)
                next_frame = self._current_frame + steps
                if next_frame >= self.scene.num_frames:
                    if self._loop.value:
                        next_frame %= self.scene.num_frames
                    else:
                        next_frame = self.scene.num_frames - 1
                        self._play.value = False
                last_step_time += steps / fps
                self._frame.value = int(next_frame)
        except KeyboardInterrupt:
            self.server.stop()


def render_timeline(
    scene: TimelineScene,
    *,
    host: str = "0.0.0.0",
    port: int = 8080,
    autoplay: bool = True,
    playback_controls_visible: bool = True,
    embedded: bool = False,
) -> ViserTimelineViewer:
    """Start the standard viewer for any adapter-produced timeline scene."""

    return ViserTimelineViewer(
        scene,
        host=host,
        port=port,
        autoplay=autoplay,
        playback_controls_visible=playback_controls_visible,
        embedded=embedded,
    )


__all__ = [
    "CameraTrack",
    "MeshStyle",
    "MeshTrack",
    "TimelineGroup",
    "TimelineScene",
    "TransformTrack",
    "ViserTimelineViewer",
    "render_timeline",
]
