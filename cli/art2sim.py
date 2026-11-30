"""Single-case Art2Sim command line."""

from __future__ import annotations

import argparse
import fcntl
import getpass
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
SMPLX_MODEL = ROOT / "ckpts/body_model/smplx/SMPLX_NEUTRAL.npz"


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)

    for command, help_text in (
        ("run", "Preprocess and reconstruct one downloaded case"),
        ("preprocess", "Prepare a downloaded reconstruction case"),
    ):
        stage = commands.add_parser(command, help=help_text)
        stage.add_argument("--case", required=True, type=Path)
        stage.add_argument("--work-dir", required=True, type=Path)
        stage.add_argument("--smplx-model", default=SMPLX_MODEL, type=Path)
        stage.add_argument("--device", default="cuda", help="CUDA device, for example cuda:1")
        stage.add_argument("--vlm-base-url", help="User-selected OpenAI-compatible API base URL")
        stage.add_argument("--vlm-model", help="Vision model for finger contact labeling")

    recon = commands.add_parser("recon", help="Reconstruct from a preprocessed case")
    recon.add_argument("--work-dir", required=True, type=Path)

    view = commands.add_parser("view", help="Open a reconstructed sequence in Viser")
    view.add_argument("--result", required=True, type=Path)
    view.add_argument("--asset", required=True, type=Path)
    view.add_argument("--smplx-model", required=True, type=Path)
    view.add_argument("--contact-region", type=Path)
    view.add_argument("--device", default="cpu")
    view.add_argument("--host", default="127.0.0.1")
    view.add_argument("--port", default=8080, type=int)

    video = commands.add_parser("videogen", help="Generate video from any first frame and prompt")
    video.add_argument("--first-frame", required=True, type=Path)
    prompt = video.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt")
    prompt.add_argument("--prompt-file", type=Path)
    video.add_argument("--negative-prompt", default="")
    video.add_argument("--output", required=True, type=Path)
    video.add_argument("--runner", type=Path,
                       help="Optional custom runner. Defaults to MiniMax H3.")
    video.add_argument("--seed", default=42, type=int)
    scene = commands.add_parser("sample-robocasa", help="Sample a kitchen, person placement, and camera")
    scene.add_argument("--human", required=True, type=Path, help="Textured, Y-up static GLB person")
    scene.add_argument("--work-dir", required=True, type=Path)
    scene.add_argument("--seed", default=42, type=int)
    scene.add_argument("--layout", type=int, choices=range(1, 61), metavar="ID", help="Layout ID (1–60); sampled when omitted")
    scene.add_argument("--style", type=int, choices=range(1, 61), metavar="ID", help="Style ID (1–60); sampled when omitted")
    scene.add_argument("--fixture", choices=("Microwave", "Fridge", "HingeCabinet", "Drawer"), default="Microwave")
    return cli


def main() -> None:
    cli = parser()
    args = cli.parse_args()
    try:
        if args.command == "sample-robocasa":
            from pipeline.videogen.robocasa import sample_scene

            print(sample_scene(args))
        elif args.command == "videogen":
            from pipeline.videogen import generate_video

            print(generate_video(
                first_frame=args.first_frame,
                prompt=args.prompt if args.prompt is not None else args.prompt_file.read_text(encoding="utf-8"),
                negative_prompt=args.negative_prompt,
                output=args.output, runner=args.runner, seed=args.seed,
            ))
        elif args.command == "view":
            from pipeline.utils.viser_utils import render_result

            viewer = render_result(
                args.result, object_source_uri=args.asset.resolve(), smplx_model_path=args.smplx_model.absolute(),
                contact_vertices_path=args.contact_region, host=args.host, port=args.port, device=args.device,
            )
            print(f"Open http://{args.host}:{args.port}", flush=True)
            viewer.run_forever()
        else:
            contact_vlm = None
            if args.command in {"preprocess", "run"} and (args.vlm_base_url or args.vlm_model):
                if not args.vlm_base_url or not args.vlm_model:
                    cli.error("Contact labeling needs both --vlm-base-url and --vlm-model.")
                url = urlsplit(args.vlm_base_url)
                if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password or url.query:
                    cli.error("Pass an HTTP(S) API base URL without credentials or query parameters.")
                if url.scheme == "http" and url.hostname not in ("localhost", "127.0.0.1", "::1"):
                    cli.error("Use HTTPS for a remote contact-labeling provider.")
                try:
                    from openai import OpenAI
                except ImportError:
                    cli.error("Install the optional VLM client with uv pip install openai.")
                key = os.environ.get("ART2SIM_VLM_API_KEY")
                if key is None:
                    key = getpass.getpass("Contact VLM API key: ")
                if not key.strip():
                    cli.error("Provide a contact VLM API key.")
                contact_vlm = (OpenAI(
                    base_url=args.vlm_base_url, api_key=key, max_retries=0, timeout=90,
                ), args.vlm_model)
                del key

            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            import torch

            from pipeline.reconstruction.case import configure_case
            from pipeline.hoi_reconstructor import run_reconstruction_preprocess, run_reconstruction_solver

            work_dir = args.work_dir.resolve()
            if args.command != "recon":
                work_dir.mkdir(parents=True, exist_ok=True)
            with (work_dir / ".art2sim.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise ValueError(f"Another process is using this work directory: {work_dir}") from error
                marker = work_dir / "case.json"
                prepare = args.command in {"preprocess", "run"}
                if prepare:
                    case, smplx_model, device = args.case.resolve(), args.smplx_model.absolute(), args.device
                    input_state = {
                        "case": os.path.relpath(case, work_dir),
                        "smplx_model": os.path.relpath(smplx_model, work_dir),
                        "device": device,
                    }
                    if marker.exists():
                        stored = json.loads(marker.read_text(encoding="utf-8"))
                        if any(stored[name] != value for name, value in input_state.items()):
                            raise ValueError(f"Work directory belongs to a different case or environment: {work_dir}")
                        prepare = not stored["ready"]
                        if not prepare and contact_vlm is not None:
                            raise ValueError("Use a fresh work directory to generate new contact labels.")
                else:
                    state = json.loads(marker.read_text(encoding="utf-8"))
                    if not state["ready"]:
                        raise ValueError(f"Preprocessing is incomplete: {work_dir}")
                    case = (work_dir / state["case"]).resolve()
                    smplx_model = (work_dir / state["smplx_model"]).absolute()
                    device = state["device"]

                # Upstream models that use an unindexed CUDA device must follow --device.
                torch.cuda.set_device(torch.device("cuda:0" if device == "cuda" else device))
                config, annotations, object_input = configure_case(
                    case, work_dir, smplx_model, device, require_annotations=prepare,
                    infer_contact=contact_vlm is not None,
                )
                if not prepare and args.command != "recon" and config["dataset"] == "d3dhoi":
                    from pipeline.hoi_reconstructor import _camera_gravity_complete

                    if not _camera_gravity_complete({"camera_dir": work_dir / "preprocess/camera"}, config):
                        raise ValueError("Cached D3D-HOI gravity frame is invalid or has changed. Use a fresh work directory.")
                if prepare:
                    if not marker.exists():
                        with marker.open("x", encoding="utf-8") as file:
                            json.dump({**input_state, "ready": False}, file, indent=2)
                    result = run_reconstruction_preprocess(
                        config, video_path=Path(config["observation"]["source_uri"]), output_dir=work_dir,
                        object_input=object_input, annotations=annotations, contact_vlm=contact_vlm,
                    )
                    temporary = marker.with_suffix(".tmp")
                    temporary.write_text(json.dumps({**input_state, "ready": True}, indent=2) + "\n", encoding="utf-8")
                    temporary.replace(marker)
                    print(result)
                if args.command in {"run", "recon"}:
                    result = run_reconstruction_solver(config, output_dir=work_dir, object_input=object_input)
                    print(result["result_path"])
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        cli.exit(1, f"Art2Sim: {error}\n")


if __name__ == "__main__":
    main()
