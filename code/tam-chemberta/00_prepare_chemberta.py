"""
00_prepare_chemberta.py  --  phase 1, step 0 (one-off)

Materializes a local, self-contained copy of the ChemBERTa encoder inside
cache/, so phase 1 needs no network and touches nothing outside this folder.

Why this step exists
--------------------
The cached DeepChem/ChemBERTa-77M-MTR snapshot on this machine ships only
`pytorch_model.bin`; the `model.safetensors` in the HF cache belongs to a
different revision that has no config or tokenizer with it. transformers 5.12.1
refuses to `torch.load` a.bin while torch is below 2.6 (CVE-2025-32434), so
`AutoModel.from_pretrained` fails outright:

    ValueError: Due to a serious vulnerability issue in `torch.load`...

The existing `code/training/run_chemberta.py` sidesteps this with
`use_safetensors=True`, which works only if the safetensors file can be fetched.
This script instead converts once, locally:

  1. read the.bin with `weights_only=True`, which is the actual mitigation the
     CVE is about (no arbitrary pickle execution; tensors only)
  2. keep the `roberta.*` encoder weights, drop the `regression.*` MTR head and
     the `norm_mean` / `norm_std` target-scaling buffers, none of which are used
     for frozen embeddings
  3. save encoder + tokenizer to cache/chemberta_local/ in safetensors format

After this, everything loads through the normal safetensors path.

  Run once:  python 00_prepare_chemberta.py
"""
import tam_config as cfg

import glob
import json
import os
import shutil

import torch
from transformers import AutoConfig, AutoTokenizer, RobertaModel

HUB = os.path.expanduser(
    "~/.cache/huggingface/hub/models--DeepChem--ChemBERTa-77M-MTR")


def header(t):
    print("\n" + "=" * 78)
    print(" ", t)
    print("=" * 78)


def find_snapshot():
    """The snapshot that actually carries config.json + pytorch_model.bin."""
    ref = os.path.join(HUB, "refs", "main")
    candidates = []
    if os.path.exists(ref):
        rev = open(ref).read().strip()
        candidates.append(os.path.join(HUB, "snapshots", rev))
    candidates += sorted(glob.glob(os.path.join(HUB, "snapshots", "*")))
    for c in candidates:
        if (os.path.exists(os.path.join(c, "config.json"))
                and os.path.exists(os.path.join(c, "pytorch_model.bin"))):
            return c
    raise SystemExit(
        "No cached snapshot with both config.json and pytorch_model.bin under\n"
        f"  {HUB}\n"
        "Run code/training/run_chemberta.py once with network access, or "
        "download the checkpoint manually.")


def main():
    header("Phase 1 step 0: local ChemBERTa encoder")

    if os.path.isdir(cfg.CHEMBERTA_LOCAL) and os.path.exists(
            os.path.join(cfg.CHEMBERTA_LOCAL, "model.safetensors")):
        print(f"  already present: {cfg.CHEMBERTA_LOCAL}")
        print("  delete that folder to rebuild. Nothing to do.")
        return

    snap = find_snapshot()
    print(f"  source snapshot : {snap}")
    arch = json.load(open(os.path.join(snap, "config.json"))).get("architectures")
    print(f"  architectures   : {arch}")

    header("Loading weights")
    # weights_only=True is the mitigation CVE-2025-32434 concerns. transformers
    # blanket-blocks.bin loading below torch 2.6; doing it explicitly here is
    # narrow, and this file is a checkpoint already on disk from DeepChem.
    sd = torch.load(os.path.join(snap, "pytorch_model.bin"),
                    map_location="cpu", weights_only=True)
    print(f"  tensors in checkpoint : {len(sd)}")

    enc = {k[len("roberta."):]: v for k, v in sd.items() if k.startswith("roberta.")}
    dropped = sorted(k for k in sd if not k.startswith("roberta."))
    print(f"  encoder tensors kept  : {len(enc)}")
    print(f"  dropped (not used for frozen embeddings): {len(dropped)}")
    for k in dropped:
        print(f"      {k}")

    header("Building the base encoder")
    config = AutoConfig.from_pretrained(snap)
    # add_pooling_layer=False: we mean-pool over the attention mask ourselves,
    # and an unused randomly-initialized pooler would be dead weight.
    model = RobertaModel(config, add_pooling_layer=False)
    missing, unexpected = model.load_state_dict(enc, strict=False)
    print(f"  hidden size : {config.hidden_size}")
    print(f"  parameters  : {sum(p.numel() for p in model.parameters()):,}")
    print(f"  missing keys    ({len(missing)}): {list(missing)[:6]}")
    print(f"  unexpected keys ({len(unexpected)}): {list(unexpected)[:6]}")

    # position_ids is a non-persistent buffer in current transformers; its
    # absence is expected. Any missing WEIGHT would not be.
    real_missing = [k for k in missing if not k.endswith("position_ids")]
    if real_missing:
        raise SystemExit(f"Encoder weights missing, refusing to continue: "
                         f"{real_missing[:10]}")

    header("Saving locally")
    os.makedirs(cfg.CHEMBERTA_LOCAL, exist_ok=True)
    model.save_pretrained(cfg.CHEMBERTA_LOCAL, safe_serialization=True)
    AutoTokenizer.from_pretrained(snap).save_pretrained(cfg.CHEMBERTA_LOCAL)

    # provenance, so the origin of these weights is never in doubt later
    with open(os.path.join(cfg.CHEMBERTA_LOCAL, "PROVENANCE.txt"), "w",
              encoding="utf-8") as fh:
        fh.write(
            "Encoder extracted from the local HuggingFace cache.\n"
            f"  checkpoint : {cfg.CHEMBERTA_MODEL}\n"
            f"  snapshot   : {snap}\n"
            f"  kept       : {len(enc)} roberta.* tensors\n"
            f"  dropped    : {', '.join(dropped)}\n"
            "  converted by 00_prepare_chemberta.py, safetensors format.\n"
            "  Frozen feature extractor only. No fine-tuning applied.\n")

    for f in sorted(os.listdir(cfg.CHEMBERTA_LOCAL)):
        size = os.path.getsize(os.path.join(cfg.CHEMBERTA_LOCAL, f))
        print(f"  {f:28s} {size/1e6:8.2f} MB")
    print(f"\n  wrote {cfg.CHEMBERTA_LOCAL}")
    print("  next: python 01_embed_chemberta.py")

    if shutil.which("nvidia-smi") is None:
        print("\n  note: nvidia-smi not on PATH; embedding will still run on CPU "
              "if CUDA is unavailable.")


if __name__ == "__main__":
    main()
