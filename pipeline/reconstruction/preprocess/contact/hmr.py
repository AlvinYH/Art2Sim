"""Generate ten-finger contact labels using the two-stage HMR/VLM workflow."""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np
import torch

from pipeline.reconstruction.preprocess.contact.labels import validate_contact_labels
from pipeline.utils.human_utils import smplx_hand_joint_id
from pipeline.utils.smplx_utils import build_smplx_model, decode_human_full_joints_sequence


SIDES = ("left", "right")
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
HERE = Path(__file__).parent


def hand_boxes(preprocess_dir, smplx_model_path, num_frames):
    camera = json.loads((preprocess_dir / "camera/meta.json").read_text())
    K = np.asarray(camera["intrinsics"]["K_fullimg"], dtype=np.float32)
    w2c = np.asarray(camera["extrinsics"]["T_w2c"], dtype=np.float32)
    motion = torch.load(preprocess_dir / "motion/result.pt", map_location="cpu", weights_only=False)
    model, _ = build_smplx_model(str(smplx_model_path))
    joints = decode_human_full_joints_sequence(
        model, motion["smpl_params_global"], num_frames,
    ).detach().cpu().numpy()
    points = joints @ w2c[:3, :3].T + w2c[:3, 3]
    valid = np.isfinite(points).all(axis=-1) & (points[..., 2] > 1e-6)
    xy = (points @ K.T)[..., :2] / np.where(valid, points[..., 2], 1)[..., None]
    for side, wrist in zip(SIDES, (20, 21), strict=True):
        ids = [wrist] + [
            smplx_hand_joint_id(side=side, finger=finger, segment=segment)
            for finger in FINGERS
            for segment in ("proximal", "middle", "distal")
        ]
        boxes = []
        for t in range(num_frames):
            hand = xy[t, ids][valid[t, ids]]
            boxes.append((hand.min(axis=0), hand.max(axis=0)) if len(hand) else None)
        yield side, boxes


def hand_crop(frame, box, side):
    height, width = frame.shape[:2]
    lower, upper = box
    lower = np.maximum(np.floor(lower) - 40, [-160, -160])
    upper = np.minimum(np.ceil(upper) + 40, [width + 160, height + 160])
    if np.any(upper <= lower):
        return None

    x0, y0 = lower.astype(int)
    x1, y1 = upper.astype(int)
    left, top, right, bottom = x0 - 160, y0 - 160, x1 + 160, y1 + 160
    dx, dy = max(0, -left), max(0, -top)
    padded = cv2.copyMakeBorder(frame, dy, max(0, bottom - height), dx,
                                max(0, right - width), cv2.BORDER_CONSTANT, value=(24, 24, 24))
    crop = padded[top + dy:bottom + dy, left + dx:right + dx].copy()
    color = (255, 0, 0) if side == "left" else (0, 0, 255)
    cv2.rectangle(crop, (x0 - left, y0 - top), (x1 - left, y1 - top), color, 3)
    cv2.putText(crop, f"LOCAL {side.upper()} HAND", (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return crop


def image_item(image):
    height, width = image.shape[:2]
    scale = 768 / max(height, width)
    if scale != 1:
        image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise ValueError("Could not encode VLM input image")
    url = "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")
    return {"type": "image_url", "image_url": {"url": url}}


def parse_fingers(payload):
    row = []
    for side in SIDES:
        hand = payload[side]
        role = hand["role"]
        if role not in ("active", "passive", "none", "uncertain"):
            raise ValueError("Invalid hand role")
        for finger in FINGERS:
            value = hand["fingers"][finger]
            if not isinstance(value, bool):
                raise ValueError("Finger contact must be boolean")
            row.append(role == "active" and value)
    return row


def parse_context(payload):
    if not isinstance(payload["target_object"], str) or not isinstance(payload["motion"], str):
        raise ValueError("Invalid target or motion description")
    if not isinstance(payload["intervals"], list):
        raise ValueError("Invalid contact intervals")
    return payload


def request_json(vlm, content, parse):
    from openai import APIError

    client, model = vlm
    failure = ""
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": content}],
            )
            text = response.choices[0].message.content
            if not isinstance(text, str):
                raise ValueError("Empty VLM response")
            return parse(json.loads(text[text.index("{"):text.rindex("}") + 1]))
        except APIError as error:
            failure = type(error).__name__
            if getattr(error, "status_code", None) in (400, 401, 403, 404):
                break
        except (IndexError, KeyError, TypeError, ValueError):
            failure = "invalid JSON response"
        if attempt < 2:
            time.sleep(2 * (attempt + 1))
    # Provider response bodies and headers must not get into logs or reports.
    raise RuntimeError(f"Contact VLM request failed ({failure}). Check the endpoint, model and credentials.") from None


def sample_frames(count, fps):
    samples = min(count, max(8, min(24, math.ceil(2 * (count - 1) / fps) + 1)))
    coarse = np.rint(np.linspace(0, count - 1, samples)).astype(int).tolist()
    stride = max(1, min(10, round(fps / 3))) if count < 50 else 10
    fine = list(range(0, count, stride))
    if fine[-1] != count - 1:
        fine.append(count - 1)
    return coarse, fine


def infer_contact_labels(preprocess_dir, smplx_model_path, vlm, output):
    """Run the evaluated coarse-context and local hand-contact stages."""
    meta = json.loads((preprocess_dir / "meta.json").read_text())
    count, fps = int(meta["num_frames"]), float(meta["fps"])
    if count < 1 or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid video frame count or frame rate")

    def frame(index):
        path = preprocess_dir / "frames" / f"{index:05d}.jpg"
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(f"Cannot read contact frame: {path}")
        return image

    def text_item(text):
        return {"type": "text", "text": text}

    coarse, fine = sample_frames(count, fps)
    boxes = dict(hand_boxes(preprocess_dir, smplx_model_path, count))
    content = [text_item((HERE / "hmr_global_prompt.txt").read_text())]
    for index in coarse:
        content.extend((text_item(f"Frame {index}, time {index / fps:.3f} seconds"), image_item(frame(index))))
    context = request_json(vlm, content, parse_context)
    prompt = (HERE / "hmr_local_prompt.txt").read_text()
    prompt += f"\n\nWhole-video assessment (fallible; local evidence takes priority): {json.dumps(context)}"
    labels = np.zeros((count, 10), dtype=bool)
    for i, target in enumerate(fine):
        previous = fine[max(0, i - 1)]
        following = fine[min(i + 1, len(fine) - 1)]
        content = [text_item(prompt)]
        for phase, index in (("PREVIOUS", previous), ("TARGET", target), ("NEXT", following)):
            image = frame(index)
            content.extend((text_item(f"{phase} frame {index}, time {index / fps:.3f} s: full scene"), image_item(image)))
            for side in SIDES:
                box = boxes[side][index]
                crop = hand_crop(image, box, side) if box is not None else None
                if crop is None:
                    content.append(text_item(f"{phase} {side} hand crop unavailable"))
                else:
                    content.extend((text_item(f"{phase} {side} hand crop"), image_item(crop)))
        end = fine[i + 1] if i + 1 < len(fine) else count
        labels[target:end] = request_json(vlm, content, parse_fingers)
    validate_contact_labels(labels, path=output, expected_num_frames=count)

    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as file:
        temporary = Path(file.name)
    try:
        np.savez_compressed(temporary, labels=labels)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output
