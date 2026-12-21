"""Run the pinned official LoRA trainer with local data and record provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def ensure_fresh_output(output: Path, log: Path) -> None:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("LoRA 輸出目錄已有資料，請使用 --output 指定新的空目錄，避免覆寫。")
    if log.exists():
        raise FileExistsError("訓練紀錄檔已存在，請使用 --log 指定新檔名，避免覆寫。")


def main() -> None:
    parser = argparse.ArgumentParser(description="以本機資料執行 SD 1.5 LoRA 微調")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--resolution", type=int, choices=(256, 512), default=512)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--keep-checkpoints", type=int, default=1,
                        help="保留多少個完整訓練檢查點；每個會占用大量空間")
    parser.add_argument("--output", type=Path, default=Path("models/lora/final"))
    parser.add_argument("--log", type=Path, default=Path("evidence/lora_training.log"))
    args = parser.parse_args()
    if args.steps <= 0 or args.gradient_accumulation <= 0 or args.keep_checkpoints <= 0:
        parser.error("步數及梯度累積次數必須為正整數。")
    os.chdir(ROOT)
    script = ROOT / "scripts/train_text_to_image_lora.py"
    data_manifest = ROOT / "data/lora/manifest.json"
    model_manifest = ROOT / "models/manifest.json"
    if not all(path.is_file() for path in (script, data_manifest, model_manifest, ROOT / "models/sd15/model_index.json")):
        raise FileNotFoundError("缺少官方訓練程式、資料集或基礎模型；請先完成準備步驟。")
    ensure_fresh_output(args.output, args.log)
    args.output.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, str(script),
        "--pretrained_model_name_or_path", str(ROOT / "models/sd15"), "--variant", "fp16",
        "--train_data_dir", str(ROOT / "data/lora/train"), "--image_column", "image", "--caption_column", "text",
        "--output_dir", str(args.output.resolve()), "--cache_dir", str(ROOT / ".cache/datasets"),
        "--resolution", str(args.resolution), "--center_crop", "--train_batch_size", "1",
        "--gradient_accumulation_steps", str(args.gradient_accumulation), "--gradient_checkpointing",
        "--max_train_steps", str(args.steps), "--learning_rate", "1e-4", "--rank", "4",
        "--checkpointing_steps", "100", "--checkpoints_total_limit", str(args.keep_checkpoints), "--seed", "42",
        "--mixed_precision", "fp16", "--report_to", "tensorboard",
    ]
    environment = os.environ.copy()
    environment.update({
        "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HOME": str(ROOT / ".cache/huggingface"),
    })
    metadata = {
        "status": "running", "started_utc": datetime.now(timezone.utc).isoformat(), "steps": args.steps,
        "resolution": args.resolution, "batch_size": 1, "gradient_accumulation": args.gradient_accumulation,
        "learning_rate": 1e-4, "rank": 4, "seed": 42, "mixed_precision": "fp16",
        "keep_checkpoints": args.keep_checkpoints,
        "base_model": json.loads(model_manifest.read_text(encoding="utf-8"))["sd15"],
        "dataset": json.loads(data_manifest.read_text(encoding="utf-8")),
        "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(), "command": command,
    }
    metadata_path = args.output / "run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    start = time.perf_counter()
    with args.log.open("w", encoding="utf-8", newline="\n") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace", bufsize=1)
        assert process.stdout is not None
        for line in process.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
        code = process.wait()
    metadata.update({"status": "completed" if code == 0 else "failed", "exit_code": code,
                     "elapsed_seconds": round(time.perf_counter() - start, 2),
                     "finished_utc": datetime.now(timezone.utc).isoformat()})
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
