"""Generate text-prompted masks with SAM3 video propagation."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from pipeline.utils.io import list_frame_paths, save_mask


PROJECT_ROOT = Path(__file__).resolve().parents[4]
SAM3_ROOT = PROJECT_ROOT / "submodules" / "sam3"
SAM3_VERSION = "sam3"
SAM3_CHECKPOINT = PROJECT_ROOT / "ckpts" / "sam3" / "sam3.pt"
SAM3_BPE_PATH = SAM3_ROOT / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz"
SAM3_OUTPUT_PROB_THRESH = 0.3
SAM3_PROPAGATION_DIRECTION = "both"
SAM3_ASYNC_LOADING_FRAMES = True
SAM3_COMPILE = False


def _patch_sam3_bf16_to_fp16_for_pre_ampere() -> None:
    """Keep SAM3 compile enabled on V100 by remapping CUDA bf16 autocast to fp16."""
    if not torch.cuda.is_available():
        return
    major, _ = torch.cuda.get_device_capability()
    if major >= 8:
        return
    if getattr(torch, "_arthoi4d_sam3_bf16_to_fp16_patch", False):
        return

    original_autocast = torch.autocast
    original_amp_autocast = torch.amp.autocast

    def patched_autocast(*args, **kwargs):
        args = list(args)
        device_type = kwargs.get("device_type", args[0] if args else None)
        if device_type == "cuda" and len(args) >= 2 and args[1] is torch.bfloat16:
            args[1] = torch.float16
        if device_type == "cuda" and kwargs.get("dtype") is torch.bfloat16:
            kwargs = dict(kwargs)
            kwargs["dtype"] = torch.float16
        return original_autocast(*args, **kwargs)

    torch.autocast = patched_autocast
    torch.amp.autocast = patched_autocast

    torch._arthoi4d_original_autocast = original_autocast
    torch._arthoi4d_original_amp_autocast = original_amp_autocast
    torch._arthoi4d_sam3_bf16_to_fp16_patch = True
    device_name = torch.cuda.get_device_name(torch.cuda.current_device())
    print(
        f"[SAM3] pre-Ampere CUDA detected ({device_name}, sm_{major}x); "
        "runtime patch maps CUDA bfloat16 autocast to float16 while keeping torch.compile enabled.",
        flush=True,
    )


def _restore_sam3_bf16_patch() -> None:
    """Restore global torch autocast symbols after SAM3 predictor shutdown."""
    if not getattr(torch, "_arthoi4d_sam3_bf16_to_fp16_patch", False):
        return
    if hasattr(torch, "_arthoi4d_original_autocast"):
        torch.autocast = torch._arthoi4d_original_autocast
    if hasattr(torch.amp, "autocast") and hasattr(torch, "_arthoi4d_original_amp_autocast"):
        torch.amp.autocast = torch._arthoi4d_original_amp_autocast
    torch._arthoi4d_sam3_bf16_to_fp16_patch = False


def _patch_sam3_cached_bf16_to_fp16_for_pre_ampere() -> None:
    """Keep SAM3 cached video/tracker features out of bf16 on pre-Ampere GPUs."""
    if not torch.cuda.is_available():
        return
    major, _ = torch.cuda.get_device_capability()
    if major >= 8:
        return
    if getattr(torch, "_arthoi4d_sam3_cached_bf16_to_fp16_patch", False):
        return

    def _fp16_if_bf16(value):
        if isinstance(value, torch.Tensor) and value.dtype == torch.bfloat16:
            return value.to(torch.float16)
        return value

    from sam3.model.sam3_image import Sam3ImageOnVideoMultiGPU
    from sam3.model.sam3_tracking_predictor import Sam3TrackerPredictor
    from sam3.model import vitdet as sam3_vitdet
    from sam3.perflib import fused as sam3_fused

    addmm_act_op = torch.ops.aten._addmm_activation

    def patched_addmm_act(activation, linear, mat1):
        if torch.is_grad_enabled():
            raise ValueError("Expected grad to be disabled.")
        bias = linear.bias.detach().to(torch.float16)
        mat1 = mat1.to(torch.float16)
        mat2 = linear.weight.detach().to(torch.float16)
        mat1_flat = mat1.view(-1, mat1.shape[-1])
        if activation in [torch.nn.functional.relu, torch.nn.ReLU]:
            y = addmm_act_op(
                bias, mat1_flat, mat2.t(), beta=1, alpha=1, use_gelu=False
            )
            return y.view(mat1.shape[:-1] + (y.shape[-1],))
        if activation in [torch.nn.functional.gelu, torch.nn.GELU]:
            y = addmm_act_op(
                bias, mat1_flat, mat2.t(), beta=1, alpha=1, use_gelu=True
            )
            return y.view(mat1.shape[:-1] + (y.shape[-1],))
        raise ValueError(f"Unexpected activation {activation}")

    sam3_fused.addmm_act = patched_addmm_act
    sam3_vitdet.addmm_act = patched_addmm_act

    original_image_gather = Sam3ImageOnVideoMultiGPU._gather_tensor

    def patched_image_gather(self, x):
        return original_image_gather(self, _fp16_if_bf16(x))

    Sam3ImageOnVideoMultiGPU._gather_tensor = patched_image_gather

    original_run_single_frame = Sam3TrackerPredictor._run_single_frame_inference

    def patched_run_single_frame(self, *args, **kwargs):
        compact_current_out, pred_masks_gpu = original_run_single_frame(
            self, *args, **kwargs
        )
        if isinstance(compact_current_out, dict):
            maskmem_features = _fp16_if_bf16(compact_current_out.get("maskmem_features"))
            if maskmem_features is not compact_current_out.get("maskmem_features"):
                compact_current_out = dict(compact_current_out)
                compact_current_out["maskmem_features"] = maskmem_features
        return compact_current_out, pred_masks_gpu

    Sam3TrackerPredictor._run_single_frame_inference = patched_run_single_frame

    original_run_memory_encoder = Sam3TrackerPredictor._run_memory_encoder

    def patched_run_memory_encoder(self, *args, **kwargs):
        maskmem_features, maskmem_pos_enc = original_run_memory_encoder(
            self, *args, **kwargs
        )
        return _fp16_if_bf16(maskmem_features), maskmem_pos_enc

    Sam3TrackerPredictor._run_memory_encoder = patched_run_memory_encoder

    try:
        from sam3.model.sam3_multiplex_detector import Sam3MultiplexDetector
    except ImportError:
        Sam3MultiplexDetector = None
    if Sam3MultiplexDetector is not None:
        original_multiplex_gather = Sam3MultiplexDetector._gather_tensor

        def patched_multiplex_gather(self, x):
            return original_multiplex_gather(self, _fp16_if_bf16(x))

        Sam3MultiplexDetector._gather_tensor = patched_multiplex_gather

    torch._arthoi4d_sam3_cached_bf16_to_fp16_patch = True
    print(
        "[SAM3] runtime patch maps cached SAM3 bf16 features to float16 on pre-Ampere CUDA.",
        flush=True,
    )


def _install_sam3_path() -> None:
    """Expose the local SAM3 checkout for text-prompted video masks."""
    if not SAM3_ROOT.is_dir():
        raise RuntimeError(f"SAM3 repository not found: {SAM3_ROOT}")
    if not (SAM3_ROOT / "sam3" / "model_builder.py").is_file():
        raise RuntimeError(f"SAM3 package is incomplete: {SAM3_ROOT / 'sam3'}")
    if str(SAM3_ROOT) not in sys.path:
        sys.path.insert(0, str(SAM3_ROOT))


def _has_complete_saved_masks(mask_dir: Path, frame_indices: list[int]) -> bool:
    if not mask_dir.is_dir():
        return False
    return all((mask_dir / f"{frame_idx:05d}.png").is_file() for frame_idx in frame_indices)


def _resolve_target_frame_indices(num_frames: int, frame_idx: int) -> list[int]:
    if frame_idx < 0:
        return list(range(num_frames))
    if frame_idx >= num_frames:
        raise RuntimeError(f"frame_idx out of range: {frame_idx}, total frames={num_frames}")
    return [int(frame_idx)]


def _select_obj_id(outputs: dict, frame_size_hw: tuple[int, int]) -> int | None:
    obj_ids = np.asarray(outputs["out_obj_ids"])
    if obj_ids.size == 0:
        return None

    probs = np.asarray(outputs["out_probs"], dtype=np.float32)
    masks = np.asarray(outputs["out_binary_masks"])
    height, width = frame_size_hw

    best_idx = 0
    best_score = -1e9
    for idx, obj_id in enumerate(obj_ids.tolist()):
        score = float(probs[idx]) if idx < len(probs) else 0.0
        if idx < len(masks):
            score += 0.05 * float(masks[idx].sum()) / float(height * width)
        if score > best_score:
            best_score = score
            best_idx = idx
    return int(obj_ids[best_idx])


def _extract_obj_mask(outputs: dict, obj_id: int, frame_size_hw: tuple[int, int]) -> np.ndarray:
    obj_ids = np.asarray(outputs["out_obj_ids"])
    masks = np.asarray(outputs["out_binary_masks"])
    if obj_ids.size == 0 or masks.size == 0:
        return np.zeros(frame_size_hw, dtype=bool)

    for mask_idx, current_obj_id in enumerate(obj_ids.tolist()):
        if int(current_obj_id) == obj_id:
            return np.asarray(masks[mask_idx], dtype=bool)
    return np.zeros(frame_size_hw, dtype=bool)


def _build_sam3_predictor(ckpt_path: Path, bpe_path: Path):
    autocast_enabled = torch.is_autocast_enabled()
    autocast_dtype = torch.get_autocast_gpu_dtype()
    _patch_sam3_bf16_to_fp16_for_pre_ampere()
    _install_sam3_path()
    from sam3.model_builder import build_sam3_predictor

    _patch_sam3_cached_bf16_to_fp16_for_pre_ampere()
    predictor = build_sam3_predictor(
        checkpoint_path=str(ckpt_path),
        bpe_path=str(bpe_path),
        version=SAM3_VERSION,
        compile=SAM3_COMPILE,
        async_loading_frames=SAM3_ASYNC_LOADING_FRAMES,
        warm_up=False,
    )
    predictor._art2sim_autocast_state = (autocast_enabled, autocast_dtype)
    return predictor


def build_sam3_predictor_once(checkpoint_path: str | Path | None = None):
    """Build SAM3 from the default checkpoint or one explicit dataset config path."""
    if not SAM3_BPE_PATH.is_file():
        raise RuntimeError(f"SAM3 BPE vocab not found: {SAM3_BPE_PATH}")
    checkpoint = SAM3_CHECKPOINT if checkpoint_path in {None, ""} else Path(checkpoint_path).expanduser().resolve()
    if not checkpoint.is_file():
        raise RuntimeError(
            f"SAM3 checkpoint not found: {checkpoint}\n"
            "Run: bash scripts/install_recon.sh --download-models"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("SAM3 video inference expects CUDA, but no GPU is available.")
    print(f"[SAM3] checkpoint: {checkpoint}")
    print(f"[SAM3] bpe_path  : {SAM3_BPE_PATH}")
    return _build_sam3_predictor(checkpoint, SAM3_BPE_PATH)


def shutdown_sam3_predictor(predictor) -> None:
    if predictor is not None and hasattr(predictor, "shutdown"):
        predictor.shutdown()
    if predictor is not None:
        enabled, dtype = predictor._art2sim_autocast_state
        torch.set_autocast_gpu_dtype(dtype)
        torch.set_autocast_enabled(enabled)
    _restore_sam3_bf16_patch()


def _run_prompt_session(
    predictor,
    *,
    frames_dir: Path,
    frame_size_hw: tuple[int, int],
    prompt: str,
    prompt_frame_idx: int,
    target_frame_indices: set[int],
    output_prob_thresh: float,
) -> dict[int, np.ndarray]:
    """Select one prompted instance and propagate it through the target frames."""
    # The upstream background decoder has no per-thread CUDA device selection.
    start_resp = predictor.handle_request({
        "type": "start_session", "resource_path": str(frames_dir), "offload_video_to_cpu": True,
    })
    session_id = start_resp["session_id"]

    masks_by_frame: dict[int, np.ndarray] = {}
    try:
        add_resp = predictor.handle_request(
            {
                "type": "add_prompt",
                "session_id": session_id,
                "frame_index": prompt_frame_idx,
                "text": prompt,
                "output_prob_thresh": float(output_prob_thresh),
            }
        )
        selected_obj_id = _select_obj_id(add_resp["outputs"], frame_size_hw)
        if selected_obj_id is None:
            raise RuntimeError(f"SAM3 found no valid instance for prompt '{prompt}' on frame {prompt_frame_idx}.")

        masks_by_frame[prompt_frame_idx] = _extract_obj_mask(add_resp["outputs"], selected_obj_id, frame_size_hw)
        if target_frame_indices.issubset(masks_by_frame.keys()):
            return masks_by_frame

        for stream_resp in predictor.handle_stream_request(
            {
                "type": "propagate_in_video",
                "session_id": session_id,
                "propagation_direction": SAM3_PROPAGATION_DIRECTION,
                "start_frame_index": prompt_frame_idx,
                "output_prob_thresh": float(output_prob_thresh),
            }
        ):
            frame_idx = int(stream_resp["frame_index"])
            masks_by_frame[frame_idx] = _extract_obj_mask(stream_resp["outputs"], selected_obj_id, frame_size_hw)
            if target_frame_indices.issubset(masks_by_frame.keys()):
                break
    finally:
        predictor.handle_request({"type": "close_session", "session_id": session_id})

    return masks_by_frame


def run_sam3_masks(
    video_dir: Path,
    output_dir: Path,
    prompt: str,
    *,
    prompt_frame_idx: int = 0,
    frame_idx: int = -1,
    output_prob_thresh: float = SAM3_OUTPUT_PROB_THRESH,
    predictor=None,
    checkpoint_path: str | None = None,
) -> None:
    """Generate text-prompted masks for one preprocessed sequence."""

    video_dir = Path(video_dir).expanduser().resolve()
    if not video_dir.is_dir():
        raise RuntimeError(f"video_dir not found: {video_dir}")

    frames_dir = video_dir / "frames"
    frame_paths = list_frame_paths(frames_dir)
    if not (0 <= prompt_frame_idx < len(frame_paths)):
        raise RuntimeError(f"prompt_frame_idx out of range: {prompt_frame_idx}, total frames={len(frame_paths)}")

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    target_frame_indices = _resolve_target_frame_indices(len(frame_paths), frame_idx)

    print(f"[SAM3] video_dir       : {video_dir}")
    print(f"[SAM3] frames          : {len(frame_paths)}")
    print(f"[SAM3] output_dir      : {output_dir}")
    print(f"[SAM3] prompt          : {prompt}")
    print(f"[SAM3] prompt_frame_idx: {prompt_frame_idx}")
    print(f"[SAM3] frame_idx       : {frame_idx}")
    print(f"[SAM3] prob_thresh     : {float(output_prob_thresh):.4f}")

    if _has_complete_saved_masks(output_dir, target_frame_indices):
        print(f"[SAM3] reusing masks: {output_dir}")
        return

    prompt_frame = Image.open(frame_paths[prompt_frame_idx]).convert("RGB")
    frame_width, frame_height = prompt_frame.size
    frame_size_hw = (frame_height, frame_width)

    owns_predictor = predictor is None
    if owns_predictor:
        predictor = build_sam3_predictor_once(checkpoint_path=checkpoint_path)
    try:
        # The text prompt selects one instance on the prompt frame, then SAM3
        # propagates that instance to either one requested frame or the full video.
        masks_by_frame = _run_prompt_session(
            predictor,
            frames_dir=frames_dir,
            frame_size_hw=frame_size_hw,
            prompt=prompt,
            prompt_frame_idx=prompt_frame_idx,
            target_frame_indices=set(target_frame_indices),
            output_prob_thresh=float(output_prob_thresh),
        )
    finally:
        if owns_predictor:
            shutdown_sam3_predictor(predictor)

    empty_mask = np.zeros(frame_size_hw, dtype=bool)
    for current_frame_idx in target_frame_indices:
        mask = masks_by_frame.get(current_frame_idx, empty_mask)
        save_mask(mask, output_dir / f"{current_frame_idx:05d}.png")

    print(f"[SAM3] saved masks: {output_dir}")
