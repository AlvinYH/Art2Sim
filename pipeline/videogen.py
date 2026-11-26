"""Run an image-to-video backend independently of reconstruction."""

from pathlib import Path
import os
import subprocess
import sys
import tempfile


def generate_video(
    *, first_frame: Path, prompt: str, negative_prompt: str, output: Path, runner: Path | None, seed: int,
) -> Path:
    frame = first_frame.resolve(strict=True)
    if runner is None:
        h3 = Path(__file__).resolve().parents[1] / "scripts/minimax_h3_runner.py"
        command = [sys.executable, str(h3)]
    else:
        command = [str(runner.resolve(strict=True))]
    destination = output.resolve()
    if not frame.is_file() or not prompt.strip():
        raise ValueError("Provide a first-frame image and a non-empty prompt")
    if destination.suffix.lower() != ".mp4":
        raise ValueError("The output must be an .mp4 file")
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        generated = Path(temporary) / "generated.mp4"
        try:
            subprocess.run([
                *command, "--first-frame", str(frame), "--prompt", prompt,
                "--negative-prompt", negative_prompt, "--seed", str(seed), "--output", str(generated),
            ], check=True)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"Video generation failed with exit status {error.returncode}.") from error
        if not generated.is_file() or generated.stat().st_size == 0:
            raise RuntimeError("The image-to-video runner did not write an MP4")
        probe = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_type",
             "-of", "default=noprint_wrappers=1:nokey=1", str(generated)], text=True,
        )
        if probe.strip() != "video":
            raise ValueError("The image-to-video runner output contains no video stream")
        os.link(generated, destination)
    return destination
