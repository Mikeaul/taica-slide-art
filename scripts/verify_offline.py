"""Exercise both local models in an environment with restricted network access."""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))

from backend import MODE_LORA, MODE_SCRATCH, LocalImageEngine


def main() -> None:
    try:
        socket.getaddrinfo("huggingface.co", 443)
    except OSError as exc:
        dns_available = False
        dns_result = type(exc).__name__
    else:
        dns_available = True
        dns_result = "DNS resolved; network isolation was not established by this check"
    engine = LocalImageEngine(ROOT)
    translation = engine.prepare(MODE_LORA, "藍色海洋與海龜，右側留白", "中文")
    scratch = engine.generate(MODE_SCRATCH, "藍色 圓形 右側留白", "藍色 圓形 右側留白", 42, 10, 1.0, "方形 512 × 512")
    lora_prompt = "minimal blue geometric background with circles and space for a title"
    lora = engine.generate(MODE_LORA, lora_prompt, lora_prompt, 42, 10, 7.5, "方形 512 × 512")
    report = {
        "hf_offline": os.environ["HF_HUB_OFFLINE"] == "1",
        "external_dns_resolved": dns_available,
        "dns_check": dns_result,
        "translation": translation,
        "scratch_image": scratch[1].relative_to(ROOT).as_posix(),
        "scratch_metadata": scratch[3].relative_to(ROOT).as_posix(),
        "lora_image": lora[1].relative_to(ROOT).as_posix(),
        "lora_metadata": lora[3].relative_to(ROOT).as_posix(),
        "interpretation": "本機模型載入及生成測試；DNS 未解析時可作為受限網路環境的補充證據。",
    }
    path = ROOT / "evidence/offline_verification.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
