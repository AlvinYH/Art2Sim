"""Time-parameterized optimization variables for object and human trajectories."""

from __future__ import annotations

import math
import torch

from pipeline.reconstruction.optimization.solver.state import HumanState, ObjectState


def _fourier_time_features(frame_times: torch.Tensor, num_frequencies: int) -> torch.Tensor:
    if num_frequencies < 0:
        raise RuntimeError(f"num_frequencies must be non-negative, got {num_frequencies}")
    if num_frequencies == 0:
        return frame_times
    frequencies = (2.0 ** torch.arange(
        num_frequencies,
        device=frame_times.device,
        dtype=frame_times.dtype,
    )).reshape(1, -1)
    angles = frame_times * frequencies
    return torch.cat([frame_times, torch.sin(angles), torch.cos(angles)], dim=-1)


def _make_time_mlp(
    *,
    input_dim: int,
    output_dim: int,
    hidden_dim: int,
    num_layers: int,
    zero_init: bool,
) -> torch.nn.Sequential:
    if hidden_dim <= 0:
        raise RuntimeError(f"hidden_dim must be positive, got {hidden_dim}")
    if num_layers <= 0:
        raise RuntimeError(f"num_layers must be positive, got {num_layers}")
    layers: list[torch.nn.Module] = []
    previous_dim = input_dim
    for _ in range(num_layers - 1):
        layers.append(torch.nn.Linear(previous_dim, hidden_dim))
        layers.append(torch.nn.ReLU())
        previous_dim = hidden_dim
    final = torch.nn.Linear(previous_dim, output_dim)
    if zero_init:
        torch.nn.init.zeros_(final.weight)
        torch.nn.init.zeros_(final.bias)
    layers.append(final)
    return torch.nn.Sequential(*layers)


def _make_uniform_cubic_bspline_basis(
    *,
    num_frames: int,
    spacing: int,
    device: torch.device,
) -> torch.Tensor:
    """Build a clamped uniform cubic B-spline frame-to-control interpolation matrix."""
    if num_frames <= 0:
        raise RuntimeError(f"num_frames must be positive, got {num_frames}")
    if spacing <= 0:
        raise RuntimeError(f"cubic spline spacing must be positive, got {spacing}")
    num_controls = int(math.ceil((num_frames - 1) / float(spacing))) + 3
    frame_ids = torch.arange(num_frames, device=device, dtype=torch.float32)
    positions = frame_ids / float(spacing) + 1.0
    base = torch.floor(positions).to(dtype=torch.long)
    offsets = positions - base.to(dtype=torch.float32)
    weights = torch.stack(
        [
            ((1.0 - offsets) ** 3) / 6.0,
            (3.0 * offsets**3 - 6.0 * offsets**2 + 4.0) / 6.0,
            (-3.0 * offsets**3 + 3.0 * offsets**2 + 3.0 * offsets + 1.0) / 6.0,
            offsets**3 / 6.0,
        ],
        dim=1,
    )
    indices = torch.stack([base - 1, base, base + 1, base + 2], dim=1)
    indices = indices.clamp(min=0, max=num_controls - 1)
    basis = torch.zeros((num_frames, num_controls), dtype=torch.float32, device=device)
    basis.scatter_add_(dim=1, index=indices, src=weights)
    return basis


def _validate_human_pose_state(base_state: HumanState) -> None:
    expected_dimensions = (
        ("body_pose", base_state.body_pose, 63),
        ("left_hand_pose", base_state.left_hand_pose, 45),
        ("right_hand_pose", base_state.right_hand_pose, 45),
    )
    num_frames: int | None = None
    for name, tensor, dimension in expected_dimensions:
        if tensor.ndim != 2 or int(tensor.shape[1]) != dimension:
            raise RuntimeError(
                f"Human time parameterization expects {name} with shape (T,{dimension}), "
                f"got {tuple(tensor.shape)}"
            )
        if num_frames is None:
            num_frames = int(tensor.shape[0])
        elif int(tensor.shape[0]) != num_frames:
            raise RuntimeError(
                f"Human time parameterization frame count mismatch for {name}: "
                f"{tensor.shape[0]} vs {num_frames}"
            )


class JointTimeMLP(torch.nn.Module):
    """Time MLP ablation for per-frame hinge and slider coordinates."""

    def __init__(
        self,
        *,
        base_state: ObjectState,
        cfg,
        hinge_limits: torch.Tensor | None,
        slider_limits: torch.Tensor | None,
    ) -> None:
        super().__init__()
        hinge_base = base_state.hinge
        slider_base = base_state.slider
        if hinge_base.ndim != 2 or slider_base.ndim != 2:
            raise RuntimeError(
                "JointTimeMLP expects expanded joint tensors with shape (T,J); "
                f"got hinge={tuple(hinge_base.shape)} slider={tuple(slider_base.shape)}"
            )
        if int(hinge_base.shape[0]) != int(slider_base.shape[0]):
            raise RuntimeError(
                f"hinge/slider frame mismatch: {hinge_base.shape[0]} vs {slider_base.shape[0]}"
            )

        self.num_frames = int(hinge_base.shape[0])
        self.num_hinge = int(hinge_base.shape[1])
        self.num_slider = int(slider_base.shape[1])
        self.num_joints = self.num_hinge + self.num_slider
        self.emb_freqs = int(cfg.emb_freqs)
        self.hidden_dim = int(cfg.hidden_dim)
        self.num_layers = int(cfg.num_layers)
        self.residual = bool(cfg.residual)
        self.zero_init = bool(cfg.zero_init)
        self.constrain_to_joint_limits = bool(cfg.constrain_to_joint_limits)
        if self.emb_freqs < 0:
            raise RuntimeError(f"JointTimeMLP emb_freqs must be non-negative, got {self.emb_freqs}")
        if self.hidden_dim <= 0:
            raise RuntimeError(f"JointTimeMLP hidden_dim must be positive, got {self.hidden_dim}")
        if self.num_layers <= 0:
            raise RuntimeError(f"JointTimeMLP num_layers must be positive, got {self.num_layers}")

        self.register_buffer("hinge_base", hinge_base.detach().clone())
        self.register_buffer("slider_base", slider_base.detach().clone())
        if self.constrain_to_joint_limits:
            self._register_limit_buffers(
                hinge_limits=hinge_limits,
                slider_limits=slider_limits,
            )
        frame_times = torch.linspace(
            0.0,
            1.0,
            self.num_frames,
            device=hinge_base.device,
            dtype=torch.float32,
        )
        self.register_buffer("frame_times", frame_times.reshape(-1, 1))

        input_dim = 1 + 2 * self.emb_freqs
        self.out_layer_list = torch.nn.ModuleList(
            [
                _make_time_mlp(
                    input_dim=input_dim,
                    output_dim=1,
                    hidden_dim=self.hidden_dim,
                    num_layers=self.num_layers,
                    zero_init=self.zero_init,
                )
                for _ in range(self.num_joints)
            ]
        )

    def _register_limit_buffers(
        self,
        *,
        hinge_limits: torch.Tensor | None,
        slider_limits: torch.Tensor | None,
    ) -> None:
        if hinge_limits is None or slider_limits is None:
            raise RuntimeError("JointTimeMLP joint limits are required when constraint is enabled")
        hinge = hinge_limits.detach().to(device=self.hinge_base.device, dtype=self.hinge_base.dtype).clone()
        slider = slider_limits.detach().to(device=self.slider_base.device, dtype=self.slider_base.dtype).clone()
        if tuple(hinge.shape) != (self.num_hinge, 2):
            raise RuntimeError(
                f"JointTimeMLP hinge limits have shape {tuple(hinge.shape)}, expected ({self.num_hinge}, 2)"
            )
        if tuple(slider.shape) != (self.num_slider, 2):
            raise RuntimeError(
                f"JointTimeMLP slider limits have shape {tuple(slider.shape)}, expected ({self.num_slider}, 2)"
            )
        if hinge.numel() > 0 and not bool(torch.all(hinge[:, 0] <= hinge[:, 1]).item()):
            raise RuntimeError("JointTimeMLP hinge lower limit exceeds upper limit")
        if slider.numel() > 0 and not bool(torch.all(slider[:, 0] <= slider[:, 1]).item()):
            raise RuntimeError("JointTimeMLP slider lower limit exceeds upper limit")
        self.register_buffer("hinge_limit_lower", hinge[:, 0])
        self.register_buffer("hinge_limit_upper", hinge[:, 1])
        self.register_buffer("slider_limit_lower", slider[:, 0])
        self.register_buffer("slider_limit_upper", slider[:, 1])

    def forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.num_joints == 0:
            return self.hinge_base, self.slider_base
        time_features = _fourier_time_features(self.frame_times, self.emb_freqs)
        joint_delta = torch.cat([layer(time_features) for layer in self.out_layer_list], dim=1)
        if self.residual:
            joint_values = torch.cat([self.hinge_base, self.slider_base], dim=1) + joint_delta
        else:
            joint_values = joint_delta
        hinge = joint_values[:, : self.num_hinge]
        slider = joint_values[:, self.num_hinge :]
        if self.constrain_to_joint_limits:
            if self.num_hinge > 0:
                hinge = torch.maximum(
                    torch.minimum(hinge, self.hinge_limit_upper.reshape(1, -1)),
                    self.hinge_limit_lower.reshape(1, -1),
                )
            if self.num_slider > 0:
                slider = torch.maximum(
                    torch.minimum(slider, self.slider_limit_upper.reshape(1, -1)),
                    self.slider_limit_lower.reshape(1, -1),
                )
        return hinge, slider


class HumanCubicSpline(torch.nn.Module):
    """Cubic B-spline ablation for absolute SMPL-X body and hand trajectories."""

    def __init__(self, *, base_state: HumanState, cfg, optimize_cfg) -> None:
        super().__init__()
        _validate_human_pose_state(base_state)
        self.num_frames = int(base_state.body_pose.shape[0])
        self.residual = bool(cfg.spline.residual)
        self.zero_init = bool(cfg.spline.zero_init)
        self.init_from_base = bool(cfg.spline.init_from_base)
        self.optimize_human_root = bool(optimize_cfg.human_root)
        self.optimize_human_body = bool(optimize_cfg.human_body)
        self.optimize_human_arm = bool(optimize_cfg.human_arm)
        self.optimize_human_hand = bool(optimize_cfg.human_hand)
        root_orientation_mode = str(cfg.root_orientation_mode)
        if root_orientation_mode not in {"fixed", "per_frame"}:
            raise RuntimeError(f"Unsupported human root orientation mode: {root_orientation_mode!r}")
        if self.residual and self.init_from_base:
            raise RuntimeError("HumanCubicSpline init_from_base requires non-residual mode")

        global_orient = base_state.global_orient.detach().clone()
        if self.optimize_human_root and root_orientation_mode == "per_frame":
            self.global_orient = torch.nn.Parameter(global_orient)
        else:
            self.register_buffer("global_orient", global_orient)
        self.register_buffer("transl", base_state.transl.detach().clone())
        self.register_buffer("root_translation_axes", base_state.root_translation_axes.detach().clone())
        shared_translation = base_state.shared_transl_residual.detach().clone()
        if self.optimize_human_root:
            self.shared_transl_residual = torch.nn.Parameter(shared_translation)
        else:
            self.register_buffer("shared_transl_residual", shared_translation)
        self.register_buffer("body_pose_base", base_state.body_pose.detach().clone())
        self.register_buffer("left_hand_base", base_state.left_hand_pose.detach().clone())
        self.register_buffer("right_hand_base", base_state.right_hand_pose.detach().clone())
        self.register_buffer(
            "body_basis",
            _make_uniform_cubic_bspline_basis(
                num_frames=self.num_frames,
                spacing=int(cfg.spline.body_spacing),
                device=base_state.body_pose.device,
            ),
        )
        self.register_buffer(
            "hand_basis",
            _make_uniform_cubic_bspline_basis(
                num_frames=self.num_frames,
                spacing=int(cfg.spline.hand_spacing),
                device=base_state.body_pose.device,
            ),
        )

        body_controls = self._init_controls(self.body_basis, self.body_pose_base)
        left_controls = self._init_controls(self.hand_basis, self.left_hand_base)
        right_controls = self._init_controls(self.hand_basis, self.right_hand_base)
        if not self.init_from_base and not self.zero_init:
            torch.nn.init.normal_(body_controls, mean=0.0, std=1.0e-5)
            torch.nn.init.normal_(left_controls, mean=0.0, std=1.0e-5)
            torch.nn.init.normal_(right_controls, mean=0.0, std=1.0e-5)
        self.body_controls = torch.nn.Parameter(body_controls)
        self.left_hand_controls = torch.nn.Parameter(left_controls)
        self.right_hand_controls = torch.nn.Parameter(right_controls)
        self.body_controls.requires_grad_(self.optimize_human_body or self.optimize_human_arm)
        self.left_hand_controls.requires_grad_(self.optimize_human_hand)
        self.right_hand_controls.requires_grad_(self.optimize_human_hand)

    def _init_controls(self, basis: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.init_from_base:
            return torch.linalg.lstsq(basis, target.detach()).solution.to(dtype=torch.float32)
        return torch.zeros((int(basis.shape[1]), int(target.shape[1])), dtype=torch.float32, device=target.device)

    def _compose(self, raw: torch.Tensor, base: torch.Tensor, *, enabled: bool) -> torch.Tensor:
        if not enabled:
            return base
        return base + raw if self.residual else raw

    def param_groups(self) -> dict[str, list[torch.Tensor]]:
        return {
            "root_translation": [self.shared_transl_residual] if self.shared_transl_residual.requires_grad else [],
            "root_orientation": [self.global_orient] if self.global_orient.requires_grad else [],
            "body": [self.body_controls] if self.body_controls.requires_grad else [],
            "hand": [
                parameter
                for parameter in (self.left_hand_controls, self.right_hand_controls)
                if parameter.requires_grad
            ],
        }

    def forward(self) -> HumanState:
        body_enabled = self.optimize_human_body or self.optimize_human_arm
        return HumanState(
            global_orient=self.global_orient,
            transl=self.transl,
            shared_transl_residual=self.shared_transl_residual,
            root_translation_axes=self.root_translation_axes,
            body_pose=self._compose(
                self.body_basis @ self.body_controls,
                self.body_pose_base,
                enabled=body_enabled,
            ),
            left_hand_pose=self._compose(
                self.hand_basis @ self.left_hand_controls,
                self.left_hand_base,
                enabled=self.optimize_human_hand,
            ),
            right_hand_pose=self._compose(
                self.hand_basis @ self.right_hand_controls,
                self.right_hand_base,
                enabled=self.optimize_human_hand,
            ),
        )


class HumanTimeMLP(torch.nn.Module):
    """Time MLP ablation for absolute SMPL-X body and hand trajectories."""

    def __init__(self, *, base_state: HumanState, cfg, optimize_cfg) -> None:
        super().__init__()
        _validate_human_pose_state(base_state)
        mlp_cfg = cfg.mlp
        self.num_frames = int(base_state.body_pose.shape[0])
        self.emb_freqs = int(mlp_cfg.emb_freqs)
        self.hidden_dim = int(mlp_cfg.hidden_dim)
        self.num_layers = int(mlp_cfg.num_layers)
        self.residual = bool(mlp_cfg.residual)
        self.zero_init = bool(mlp_cfg.zero_init)
        self.optimize_human_root = bool(optimize_cfg.human_root)
        self.optimize_human_body = bool(optimize_cfg.human_body)
        self.optimize_human_arm = bool(optimize_cfg.human_arm)
        self.optimize_human_hand = bool(optimize_cfg.human_hand)
        if self.emb_freqs < 0:
            raise RuntimeError(f"HumanTimeMLP emb_freqs must be non-negative, got {self.emb_freqs}")
        if self.hidden_dim <= 0:
            raise RuntimeError(f"HumanTimeMLP hidden_dim must be positive, got {self.hidden_dim}")
        if self.num_layers <= 0:
            raise RuntimeError(f"HumanTimeMLP num_layers must be positive, got {self.num_layers}")
        root_orientation_mode = str(cfg.root_orientation_mode)
        if root_orientation_mode not in {"fixed", "per_frame"}:
            raise RuntimeError(f"Unsupported human root orientation mode: {root_orientation_mode!r}")

        global_orient = base_state.global_orient.detach().clone()
        if self.optimize_human_root and root_orientation_mode == "per_frame":
            self.global_orient = torch.nn.Parameter(global_orient)
        else:
            self.register_buffer("global_orient", global_orient)
        self.register_buffer("transl", base_state.transl.detach().clone())
        self.register_buffer("root_translation_axes", base_state.root_translation_axes.detach().clone())
        shared_translation = base_state.shared_transl_residual.detach().clone()
        if self.optimize_human_root:
            self.shared_transl_residual = torch.nn.Parameter(shared_translation)
        else:
            self.register_buffer("shared_transl_residual", shared_translation)
        self.register_buffer("body_pose_base", base_state.body_pose.detach().clone())
        self.register_buffer("left_hand_base", base_state.left_hand_pose.detach().clone())
        self.register_buffer("right_hand_base", base_state.right_hand_pose.detach().clone())
        frame_times = torch.linspace(
            0.0,
            1.0,
            self.num_frames,
            device=base_state.body_pose.device,
            dtype=torch.float32,
        )
        self.register_buffer("frame_times", frame_times.reshape(-1, 1))

        input_dim = 1 + 2 * self.emb_freqs
        self.body_net = _make_time_mlp(
            input_dim=input_dim,
            output_dim=63,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            zero_init=self.zero_init,
        )
        self.left_hand_net = _make_time_mlp(
            input_dim=input_dim,
            output_dim=45,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            zero_init=self.zero_init,
        )
        self.right_hand_net = _make_time_mlp(
            input_dim=input_dim,
            output_dim=45,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            zero_init=self.zero_init,
        )
        body_enabled = self.optimize_human_body or self.optimize_human_arm
        self.body_net.requires_grad_(body_enabled)
        self.left_hand_net.requires_grad_(self.optimize_human_hand)
        self.right_hand_net.requires_grad_(self.optimize_human_hand)

    def _compose(self, raw: torch.Tensor, base: torch.Tensor, *, enabled: bool) -> torch.Tensor:
        if not enabled:
            return base
        return base + raw if self.residual else raw

    def param_groups(self) -> dict[str, list[torch.Tensor]]:
        return {
            "root_translation": [self.shared_transl_residual] if self.shared_transl_residual.requires_grad else [],
            "root_orientation": [self.global_orient] if self.global_orient.requires_grad else [],
            "body": [parameter for parameter in self.body_net.parameters() if parameter.requires_grad],
            "hand": [
                parameter
                for network in (self.left_hand_net, self.right_hand_net)
                for parameter in network.parameters()
                if parameter.requires_grad
            ],
        }

    def forward(self) -> HumanState:
        time_features = _fourier_time_features(self.frame_times, self.emb_freqs)
        body_enabled = self.optimize_human_body or self.optimize_human_arm
        return HumanState(
            global_orient=self.global_orient,
            transl=self.transl,
            shared_transl_residual=self.shared_transl_residual,
            root_translation_axes=self.root_translation_axes,
            body_pose=self._compose(
                self.body_net(time_features),
                self.body_pose_base,
                enabled=body_enabled,
            ),
            left_hand_pose=self._compose(
                self.left_hand_net(time_features),
                self.left_hand_base,
                enabled=self.optimize_human_hand,
            ),
            right_hand_pose=self._compose(
                self.right_hand_net(time_features),
                self.right_hand_base,
                enabled=self.optimize_human_hand,
            ),
        )
