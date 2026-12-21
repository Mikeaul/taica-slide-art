"""Download only the SD 1.5 and translation files needed by this project."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Requests normally uses its bundled CA list. On Windows, use the system trust
# store so standard enterprise/local CA certificates remain verified.
if sys.platform == "win32":
    try:
        import truststore
    except ImportError:
        pass
    else:
        truststore.inject_into_ssl()

from huggingface_hub import HfApi, snapshot_download


MODELS = {
    "sd15": {
        "repo_id": "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "local_dir": "sd15",
        "allow_patterns": [
            "model_index.json", "scheduler/*", "tokenizer/*", "feature_extractor/*",
            "unet/config.json", "unet/*.fp16.safetensors",
            "vae/config.json", "vae/*.fp16.safetensors",
            "text_encoder/config.json", "text_encoder/*.fp16.safetensors", "text_encoder/model.safetensors",
            "safety_checker/config.json", "safety_checker/*.fp16.safetensors",
        ],
    },
    "zh_en": {
        "repo_id": "Helsinki-NLP/opus-mt-zh-en",
        "local_dir": "zh_en",
        "allow_patterns": [
            "config.json", "generation_config.json", "pytorch_model.bin",
            "source.spm", "target.spm", "tokenizer_config.json", "vocab.json",
        ],
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description="下載專案所需的預訓練模型檔案")
    parser.add_argument("--models", nargs="+", choices=tuple(MODELS), default=list(MODELS))
    parser.add_argument("--output", type=Path, default=Path("models"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    api = HfApi()
    for name in args.models:
        model = MODELS[name]
        revision = api.model_info(model["repo_id"]).sha
        print(f"下載 {name}: {model['repo_id']} revision {revision}", flush=True)
        snapshot_download(
            repo_id=model["repo_id"], revision=revision,
            local_dir=args.output / model["local_dir"], allow_patterns=model["allow_patterns"],
        )
        manifest[name] = {"repo_id": model["repo_id"], "revision": revision, "local_dir": model["local_dir"]}
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("模型下載完成；請執行本機載入與離線測試。", flush=True)


if __name__ == "__main__":
    main()
