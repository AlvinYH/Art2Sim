#!/usr/bin/env python3
"""Interactively annotate one active object part with SAM2 video propagation."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import cv2
import gradio as gr
import imageio.v2 as iio
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


BOX_DRAG_JS = r"""
() => {
  const root = document.querySelector('#active-part-frame');
  const payload = document.querySelector('#active-part-box textarea, #active-part-box input');
  if (!root || !payload || root.dataset.boxDragBound) return;
  root.dataset.boxDragBound = 'true';
  window.activePartPromptMode = 'point';
  let start = null;
  let overlay = null;
  const getPoint = (event) => {
    const image = root.querySelector('img');
    const rect = image.getBoundingClientRect();
    return [
      Math.max(0, Math.min(image.naturalWidth - 1, (event.clientX - rect.left) * image.naturalWidth / rect.width)),
      Math.max(0, Math.min(image.naturalHeight - 1, (event.clientY - rect.top) * image.naturalHeight / rect.height)),
    ];
  };
  const draw = (end) => {
    const image = root.querySelector('img');
    const rect = image.getBoundingClientRect();
    const left = Math.min(start[0], end[0]) * rect.width / image.naturalWidth + rect.left;
    const top = Math.min(start[1], end[1]) * rect.height / image.naturalHeight + rect.top;
    const width = Math.abs(end[0] - start[0]) * rect.width / image.naturalWidth;
    const height = Math.abs(end[1] - start[1]) * rect.height / image.naturalHeight;
    if (!overlay) {
      overlay = document.createElement('div');
      overlay.style.cssText = 'position:fixed;pointer-events:none;border:3px solid #22c55e;background:rgba(34,197,94,.12);z-index:9999';
      document.body.appendChild(overlay);
    }
    Object.assign(overlay.style, {left: `${left}px`, top: `${top}px`, width: `${width}px`, height: `${height}px`});
  };
  root.addEventListener('pointerdown', (event) => {
    if (window.activePartPromptMode !== 'box' || event.button !== 0 || event.target.tagName !== 'IMG') return;
    event.preventDefault();
    event.stopImmediatePropagation();
    start = getPoint(event);
    root.setPointerCapture(event.pointerId);
  }, true);
  root.addEventListener('pointermove', (event) => {
    if (start) draw(getPoint(event));
  }, true);
  root.addEventListener('pointerup', (event) => {
    if (!start) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    const end = getPoint(event);
    if (overlay) overlay.remove();
    overlay = null;
    const box = [Math.min(start[0], end[0]), Math.min(start[1], end[1]), Math.max(start[0], end[0]), Math.max(start[1], end[1])].map(Math.round);
    start = null;
    if (box[2] - box[0] < 2 || box[3] - box[1] < 2) return;
    payload.value = JSON.stringify(box);
    payload.dispatchEvent(new Event('input', {bubbles: true}));
    payload.dispatchEvent(new Event('change', {bubbles: true}));
  }, true);
  root.addEventListener('pointercancel', () => {
    start = null;
    if (overlay) overlay.remove();
    overlay = null;
  }, true);
}
"""


class ActivePartAnnotator:
    def __init__(self, checkpoint_path: Path, model_config: str, temporary: Path) -> None:
        from sam2.build_sam import build_sam2_video_predictor

        self.predictor = build_sam2_video_predictor(model_config, str(checkpoint_path))
        self.temporary = temporary
        self.autocast_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.frame_paths: list[Path] = []
        self.seed_frame = None
        self.inference_state = None
        self.points: list[list[float]] = []
        self.labels: list[int] = []
        self.box: np.ndarray | None = None
        self.positive = True
        self.masks: list[np.ndarray] = []
        self.preview_path: Path | None = None
        self.preview_fps = 0.0

    def load_frames(self, frames_dir: str):
        directory = Path(frames_dir)
        if not directory.is_dir():
            raise gr.Error(f"Frame directory does not exist: {directory}")
        self.frame_paths = sorted(
            directory.glob("*.jpg")
        )
        if not self.frame_paths:
            raise gr.Error(f"No JPG frames found in: {directory}")

        self.preview_fps = self.source_video_fps(directory)
        self.inference_state = self.predictor.init_state(
            video_path=str(directory), offload_video_to_cpu=True,
        )
        self.clear_points()
        image = self.read_frame(0)
        slider = gr.Slider(
            minimum=0,
            maximum=len(self.frame_paths) - 1,
            value=0,
            step=1,
            interactive=True,
        )
        return slider, image, f"Loaded {len(self.frame_paths)} frames. Add positive/negative points for the active part."

    def source_video_fps(self, frames_dir: Path) -> float:
        meta_path = frames_dir.parent / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        fps = float(meta["fps"])
        if not np.isfinite(fps) or fps <= 0.0:
            raise RuntimeError(f"Preprocess metadata must provide a valid FPS: {meta_path}")
        return fps

    def read_frame(self, index: int) -> np.ndarray:
        image = iio.imread(self.frame_paths[index])
        return image[..., :3]

    def set_frame(self, index: int):
        index = int(index)
        image = self.read_frame(index)
        if self.masks:
            return image, self.overlay(image, self.masks[index], show_prompts=index == self.seed_frame)
        return image, None

    def set_positive(self) -> str:
        self.positive = True
        return "Positive point mode: click inside the active part."

    def set_negative(self) -> str:
        self.positive = False
        return "Negative point mode: click on regions to exclude."

    def clear_points(self):
        self.seed_frame = None
        self.points.clear()
        self.labels.clear()
        self.box = None
        self.masks.clear()
        self.predictor.reset_state(self.inference_state)
        return None, None, "Cleared points and current propagated masks."

    def add_point(self, frame_index: int, image: np.ndarray, event: gr.SelectData):
        if self.inference_state is None:
            raise gr.Error("Load a frame directory first.")
        if self.seed_frame != int(frame_index):
            self.clear_points()
        self.seed_frame = int(frame_index)
        if self.box is None and not self.positive and not any(self.labels):
            raise gr.Error("Add a positive point or draw a box first.")
        x, y = event.index
        self.points.append([float(x), float(y)])
        self.labels.append(1 if self.positive else 0)
        return self.update_mask(frame_index, image)

    def add_box(self, frame_index: int, image: np.ndarray, box_payload: str):
        if self.inference_state is None:
            raise gr.Error("Load a frame directory first.")
        box = np.asarray(json.loads(box_payload), dtype=np.float32)
        if box.shape != (4,):
            raise gr.Error("Box payload must contain four coordinates.")
        self.clear_points()
        self.seed_frame = int(frame_index)
        self.box = box
        return self.update_mask(frame_index, image, "Box added. Add points to refine it, or propagate when it looks correct.")

    def update_mask(self, frame_index: int, image: np.ndarray, message: str = "Point added. Propagate when the selected part looks correct."):
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=self.autocast_dtype):
            _, _, logits = self.predictor.add_new_points_or_box(
                inference_state=self.inference_state,
                frame_idx=int(frame_index),
                obj_id=0,
                points=np.asarray(self.points, dtype=np.float32) if self.points else None,
                labels=np.asarray(self.labels, dtype=np.int32) if self.labels else None,
                box=self.box,
            )
        self.masks.clear()
        mask = (logits[0] > 0.0).squeeze().cpu().numpy()
        return self.overlay(image, mask), message

    def propagate(self):
        if self.inference_state is None:
            raise gr.Error("Load a frame directory first.")
        if not self.points and self.box is None:
            raise gr.Error("Add at least one positive point or a box to the active part first.")
        masks_by_frame: dict[int, np.ndarray] = {}
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=self.autocast_dtype):
            for reverse in (False, True):
                for index, _, logits in self.predictor.propagate_in_video(
                    self.inference_state, start_frame_idx=self.seed_frame, reverse=reverse,
                ):
                    masks_by_frame[index] = (logits[0] > 0).squeeze().cpu().numpy()
        self.masks = [masks_by_frame[index] for index in range(len(self.frame_paths))]
        self.preview_path = self.temporary / "preview.mp4"
        with iio.get_writer(self.preview_path, fps=self.preview_fps, macro_block_size=2) as writer:
            for index, mask in enumerate(self.masks):
                writer.append_data(self.overlay(self.read_frame(index), mask, show_prompts=False))
        return str(self.preview_path), "Inspect propagation before saving the masks."

    def save(self, directory: Path) -> str:
        if not self.masks:
            raise gr.Error("Propagate the mask before saving.")
        if directory.exists():
            raise gr.Error(f"Output exists: {directory}. Choose a new output directory.")
        directory.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory.parent) as temporary:
            staged = Path(temporary) / "active_part"
            staged.mkdir()
            for index, mask in enumerate(self.masks):
                iio.imwrite(staged / f"{index:05d}.png", mask.astype(np.uint8) * 255)
            staged.rename(directory)
        return f"Saved {len(self.masks)} active-part masks to {directory}"

    def overlay(self, image: np.ndarray, mask: np.ndarray, show_prompts: bool = True) -> np.ndarray:
        output = image.copy()
        output[mask] = (0.45 * output[mask] + 0.55 * np.asarray([0, 255, 0])).astype(np.uint8)
        if not show_prompts:
            return output
        for point, label in zip(self.points, self.labels):
            color = (0, 255, 0) if label == 1 else (255, 0, 0)
            cv2.circle(output, (int(point[0]), int(point[1])), 8, color, -1)
        if self.box is not None:
            x0, y0, x1, y1 = self.box.astype(int)
            cv2.rectangle(output, (x0, y0), (x1, y1), (0, 255, 0), 3)
        return output


def make_demo(annotator: ActivePartAnnotator, frames_dir: Path, output_dir: Path):
    with gr.Blocks(title="Art2Sim Active Part Annotation", css="#active-part-box{display:none}") as demo:
        gr.Markdown("# Active-part annotation\nClick or draw a box on the moving part. Inspect the propagated mask before saving.")
        status = gr.Textbox(label="Status", interactive=False)
        frame_slider = gr.Slider(minimum=0, maximum=0, value=0, step=1, interactive=False, label="Frame")
        with gr.Row():
            frame_image = gr.Image(label="Frame", interactive=False, elem_id="active-part-frame")
            selection_image = gr.Image(label="Current selection")
        box_payload = gr.Textbox(elem_id="active-part-box")
        with gr.Row():
            positive_button = gr.Button("Positive point", variant="primary")
            negative_button = gr.Button("Negative point")
            box_button = gr.Button("Box mode")
            clear_button = gr.Button("Clear points")
            propagate_button = gr.Button("Propagate", variant="primary")
            save_button = gr.Button("Save active_part masks")
        preview = gr.Video(label="Propagation preview")

        queue = {"concurrency_id": "annotation", "concurrency_limit": 1}
        frame_slider.change(annotator.set_frame, frame_slider, [frame_image, selection_image], **queue)
        frame_image.select(annotator.add_point, [frame_slider, frame_image], [selection_image, status], **queue)
        box_payload.change(annotator.add_box, [frame_slider, frame_image, box_payload], [selection_image, status], **queue)
        positive_button.click(annotator.set_positive, outputs=status, js="() => { window.activePartPromptMode = 'point'; }", **queue)
        negative_button.click(annotator.set_negative, outputs=status, js="() => { window.activePartPromptMode = 'point'; }", **queue)
        box_button.click(None, outputs=status, js="() => { window.activePartPromptMode = 'box'; return 'Box mode: drag a rectangle around the active part.'; }")
        clear_button.click(annotator.clear_points, outputs=[selection_image, preview, status], **queue)
        propagate_button.click(annotator.propagate, outputs=[preview, status], **queue)
        save_button.click(lambda: annotator.save(output_dir), outputs=status, **queue)
        demo.load(annotator.load_frames, gr.State(str(frames_dir)), [frame_slider, frame_image, status], **queue)
        demo.load(None, js=BOX_DRAG_JS)
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=23345)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "ckpts/sam2/sam2.1_hiera_large.pt")
    parser.add_argument("--model-config", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("SAM2 active-part annotation requires CUDA.")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"SAM2 checkpoint does not exist: {args.checkpoint}")
    if args.output_dir.exists():
        parser.error("--output-dir already exists. Choose a new directory.")
    torch.cuda.set_device(args.device)
    from pipeline.hoi_reconstructor import _prepare_frames

    with tempfile.TemporaryDirectory(prefix="art2sim-active-part-") as temporary:
        scratch = Path(temporary)
        frames = scratch / "frames"
        _prepare_frames(args.video, frames, max_frames=-1)
        annotator = ActivePartAnnotator(args.checkpoint, args.model_config, scratch)
        demo = make_demo(annotator, frames, args.output_dir.resolve())
        demo.launch(server_name="127.0.0.1", server_port=args.port, share=False)


if __name__ == "__main__":
    main()
