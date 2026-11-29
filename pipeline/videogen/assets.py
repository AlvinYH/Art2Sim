"""Download official kitchen assets or the CC0 example person for videogen."""

import argparse
from pathlib import Path
import os

os.environ.setdefault("MUJOCO_GL", "egl")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--kitchen", action="store_true")
    selection.add_argument("--human", action="store_true")
    parser.add_argument("--human-url", default="https://www.innerscene.com/api/library/amara-3d-person-standing-office-2a16c294/download")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[2] / "data/videogen/humans/amara.glb")
    args = parser.parse_args()
    if args.kitchen:
        from robocasa.scripts.download_kitchen_assets import DOWNLOAD_ASSET_REGISTRY, download_and_extract_zip

        for name in ("tex", "tex_generative", "fixtures_lw", "objs_lw"):
            download_and_extract_zip(**DOWNLOAD_ASSET_REGISTRY[name])
    else:
        import requests

        destination = args.output.resolve()
        if destination.exists():
            raise FileExistsError(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".download")
        try:
            with requests.get(args.human_url, stream=True, timeout=60) as response:
                response.raise_for_status()
                with temporary.open("wb") as file:
                    for chunk in response.iter_content(1024 * 1024):
                        file.write(chunk)
            with temporary.open("rb") as file:
                if file.read(4) != b"glTF":
                    raise ValueError("The human download is not a GLB file")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        print(destination)


if __name__ == "__main__":
    main()
