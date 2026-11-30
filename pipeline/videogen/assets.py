"""Download the official RoboCasa kitchen assets used by videogen."""

import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kitchen", action="store_true", required=True)
    parser.parse_args()

    from robocasa.scripts.download_kitchen_assets import DOWNLOAD_ASSET_REGISTRY, download_and_extract_zip

    for name in ("tex", "tex_generative", "fixtures_lw", "objs_lw"):
        download_and_extract_zip(**DOWNLOAD_ASSET_REGISTRY[name])


if __name__ == "__main__":
    main()
