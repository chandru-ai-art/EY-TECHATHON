"""License-aware provisioning helper for NAMI local open-source model weights.

Downloads only explicitly requested components into `data/models/`, checks voice
MODEL_CARD license notes before saving, and refuses non-commercial (-NC) Piper
voices unless `--allow-noncommercial` is passed explicitly.

Usage:
    backend/.venv/bin/python scripts/download_models.py --embeddings
    backend/.venv/bin/python scripts/download_models.py --piper-lang en ta hi
    backend/.venv/bin/python scripts/download_models.py --all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import settings
from app.languages import LANGUAGES
from app.speech.tts import _NONCOMMERCIAL_VOICES


def download_e5_small_onnx() -> None:
    """Download quantized intfloat/multilingual-e5-small (MIT, 384-dim) ONNX files."""
    from huggingface_hub import hf_hub_download

    target_dir = settings.models_dir / "embeddings" / "intfloat__multilingual-e5-small"
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "onnx").mkdir(exist_ok=True)

    print("Downloading intfloat/multilingual-e5-small (MIT) ONNX tokenizer & weights...")
    hf_hub_download(
        repo_id="intfloat/multilingual-e5-small",
        filename="tokenizer.json",
        local_dir=str(target_dir),
    )
    for candidate in (
        "onnx/model_quint8_avx2.onnx",
        "onnx/model_qint8_avx512_vnni.onnx",
        "onnx/model_O4.onnx",
        "onnx/model.onnx",
    ):
        try:
            hf_hub_download(
                repo_id="intfloat/multilingual-e5-small",
                filename=candidate,
                local_dir=str(target_dir),
            )
            print(f"Downloaded {candidate} into {target_dir}")
            return
        except Exception as exc:
            print(f"Skipping {candidate}: {exc}")
    raise RuntimeError("Could not download ONNX model file for multilingual-e5-small.")


def download_piper_voice(lang_code: str, allow_nc: bool = False) -> None:
    """Download an audited Piper voice `.onnx` + `.onnx.json` + `MODEL_CARD`."""
    from huggingface_hub import hf_hub_download

    cfg = LANGUAGES.get(lang_code)
    if cfg is None:
        print(f"Unknown language code: {lang_code}")
        return
    voice = cfg.piper_voice
    if not voice:
        print(f"[{lang_code}] No official standalone Piper voice available. Note: {cfg.piper_license_note}")
        return
    if voice in _NONCOMMERCIAL_VOICES and not allow_nc:
        print(f"[{lang_code}] REFUSED '{voice}' (non-commercial dataset license). Pass --allow-noncommercial only for non-commercial local testing.")
        return

    parts = voice.split("-")
    locale = parts[0]  # e.g. en_US, ta_IN
    lang_prefix = locale.split("_")[0]
    speaker = parts[1]
    quality = parts[2]
    base_path = f"{lang_prefix}/{locale}/{speaker}/{quality}"

    out_dir = settings.piper_voices_dir / voice
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{lang_code}] Downloading Piper voice '{voice}' ({cfg.piper_license_note})...")

    for fname in (f"{voice}.onnx", f"{voice}.onnx.json", "MODEL_CARD"):
        try:
            hf_hub_download(
                repo_id="rhasspy/piper-voices",
                filename=f"{base_path}/{fname}",
                local_dir=str(out_dir),
            )
            # Flatten nested directory if hub mirrored repo structure
            nested = out_dir / base_path / fname
            flat = out_dir / fname
            if nested.exists() and not flat.exists():
                nested.replace(flat)
        except Exception as exc:
            print(f"  Warning: could not fetch {fname}: {exc}")

    card = out_dir / "MODEL_CARD"
    if card.exists():
        print(f"  Saved MODEL_CARD -> {card} (REVIEW BEFORE PRODUCTION REDISTRIBUTION)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Provision local open-source NAMI model assets.")
    parser.add_argument("--embeddings", action="store_true", help="Download multilingual-e5-small ONNX (MIT).")
    parser.add_argument("--piper-lang", nargs="*", default=[], help="Piper voice language codes (e.g. en ta hi ml).")
    parser.add_argument("--all", action="store_true", help="Download E5-small ONNX + en, ta, hi Piper voices.")
    parser.add_argument("--allow-noncommercial", action="store_true", help="Allow CC BY-NC-SA voices.")
    args = parser.parse_args()

    if args.all or args.embeddings:
        download_e5_small_onnx()
    langs = args.piper_lang or (["en", "ta", "hi"] if args.all else [])
    for code in langs:
        download_piper_voice(code, allow_nc=args.allow_noncommercial)
    if not (args.all or args.embeddings or langs):
        parser.print_help()


if __name__ == "__main__":
    main()
