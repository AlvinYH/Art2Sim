"""Convert the pinned official FL2VA DiT and video VAE for LightX2V.

Based on the public MiniMax H3 / LightX2V conversion recipe. Source weights are
preserved. Per-head QKV ordering, SwiGLU order and VAE latent statistics must
be retained together; renaming checkpoint keys alone is insufficient.
"""

import argparse
import json
from pathlib import Path
import sys
import tempfile

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "submodules/LightX2V"))


def convert_dit(model):
    from lightx2v.models.networks.minimax_h3.streamrender.weights import remap_streamrender_weight

    source, output = model / "transformer", model / "transformer_lightx2v"
    if output.exists():
        raise FileExistsError(output)
    index = json.loads((source / "model.safetensors.index.json").read_text())
    shards = sorted(set(index["weight_map"].values()))
    with tempfile.TemporaryDirectory(prefix=".dit-", dir=model) as temporary:
        work = Path(temporary)
        weight_map = {}
        for shard_number, shard in enumerate(shards, 1):
            tensors = {}
            with safe_open(source / shard, framework="pt", device="cpu") as archive:
                for name in archive.keys():
                    value = archive.get_tensor(name)
                    if name.endswith(".attn.qkv_proj.weight"):
                        if value.shape[0] != 3 * 56 * 128:
                            raise ValueError(f"Unexpected FL2VA QKV shape: {name} {value.shape}")
                        value = value.reshape(56, 3, 128, value.shape[1]).permute(1, 0, 2, 3).reshape(value.shape).contiguous()
                    converted = remap_streamrender_weight("dit." + name, value)
                    if tensors.keys() & converted.keys():
                        raise ValueError(f"Duplicate converted keys in {shard}")
                    tensors.update(converted)
            save_file(tensors, work / shard)
            weight_map.update({name: shard for name in tensors})
            print(f"DiT shard {shard_number}/{len(shards)}", flush=True)
        if len(weight_map) != len(index["weight_map"]) + 2 * 52 - 1:
            raise ValueError("Unexpected converted FL2VA tensor count")
        (work / "model.safetensors.index.json").write_text(json.dumps({
            "metadata": {"total_size": sum((work / shard).stat().st_size for shard in shards)},
            "weight_map": weight_map,
        }, indent=2) + "\n")
        work.replace(output)
    print(output, flush=True)


def convert_vae(model):
    source, output = model / "video_vae", model / "vae"
    if output.exists():
        raise FileExistsError(output)
    wrapper = json.loads((source / "config.json").read_text())
    config = json.loads((source / "source/config.json").read_text())
    vit = config["vit_decoder_kwargs"]
    native = {
        "_class_name": "MiniMaxH3VideoVAE", "_diffusers_version": config["_diffusers_version"],
        "latent_channels": wrapper["latent_channels"], "in_channels": config["in_channels"],
        "out_channels": config["out_ch"], "block_out_channels": [config["ch"] * n for n in config["ch_mult"]],
        "layers_per_block": config["num_res_blocks"], "spatial_downsample_factors": config["space_down"],
        "temporal_downsample_factors": config["time_down"], "spatial_padding_mode": config["padding_mode"],
        "decoder_num_layers": vit["num_layers"], "decoder_num_attention_heads": vit["heads"],
        "decoder_attention_head_dim": vit["dim_head"], "decoder_num_register_tokens": 4,
        "decoder_ffn_mult": 4, "decoder_rope_theta": vit["rope_theta"],
        "decoder_rope_dim_ratio": vit["rope_dim_ratio"], "clip_length": wrapper["vae_clip_length"],
        "token_drop": wrapper["vae_token_drop"], "latents_mean": wrapper["latents_mean"],
        "latents_std": wrapper["latents_std"],
    }
    tensors = {}
    with safe_open(source / "source/model.safetensors", framework="pt", device="cpu") as archive:
        for name in archive.keys():
            if name == "decoder.mask_token":
                continue
            value = archive.get_tensor(name)
            if ".attn.to_qkv." in name:
                if value.shape[0] != 3 * 32 * 64:
                    raise ValueError(f"Unexpected video VAE QKV shape: {name} {value.shape}")
                trailing = value.shape[1:]
                value = value.reshape(32, 3, 64, *trailing).permute(1, 0, 2, *range(3, 3 + len(trailing)))
                value = value.reshape(3 * 32 * 64, *trailing).contiguous()
                for projection, chunk in zip(("to_q", "to_k", "to_v"), value.chunk(3), strict=True):
                    tensors[name.replace("to_qkv", projection)] = chunk.contiguous()
                continue
            target = name
            if target.startswith("encoder.down."):
                target = target.replace("encoder.down.", "encoder.down_blocks.", 1)
                target = target.replace(".block.", ".resnets.", 1)
                target = target.replace(".downsample.", ".downsamplers.0.", 1)
                target = target.replace(".nin_shortcut.", ".conv_shortcut.", 1)
            for before, after in (("decoder.x_embedder.", "decoder.proj_in."),
                                  (".attn.to_out.", ".attn.to_out.0."),
                                  (".ff.w1.", ".ff.net.0.proj."), (".ff.w2.", ".ff.net.2.")):
                target = target.replace(before, after, 1)
            if ".ff.w1." in name:
                first, second = value.chunk(2)
                value = torch.cat((second, first))
            if target in tensors:
                raise ValueError(f"Duplicate video VAE key: {target}")
            tensors[target] = value.contiguous()
    if len(tensors) != 703:
        raise ValueError(f"Unexpected converted video VAE tensor count: {len(tensors)}")
    with tempfile.TemporaryDirectory(prefix=".vae-", dir=model) as temporary:
        work = Path(temporary)
        save_file(tensors, work / "model.safetensors")
        (work / "config.json").write_text(json.dumps(native, indent=2) + "\n")
        work.replace(output)
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "ckpts/minimax-h3/base/FL2VA")
    parser.add_argument("--part", choices=("dit", "vae", "all"), default="all")
    args = parser.parse_args()
    model = args.model_dir.resolve(strict=True)
    if args.part in ("dit", "all"):
        convert_dit(model)
    if args.part in ("vae", "all"):
        convert_vae(model)


if __name__ == "__main__":
    main()
