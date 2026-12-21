"""Local inference, translation, and provenance for both project modes."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import random
import threading
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import torch
from PIL import Image

from scratch.generate import generate as generate_scratch
from scratch.generate import load_model as load_scratch_model
from scratch.generate import save_output as save_scratch_output
from scratch.tokenizer import normalize_prompt
from vector_art.inference import generate as generate_vector
from vector_art.inference import load_model as load_vector_model
from vector_art.prompts import normalize_prompt as normalize_vector_prompt
from vector_art.prompts import parse_canonical as parse_vector_prompt
from vector_art.render import render_png, render_svg

ROOT = Path(__file__).resolve().parent
MODE_SCRATCH = "自製小模型（從零訓練）"
MODE_VECTOR = "自製向量模型（清晰圖示）"
MODE_LORA = "Stable Diffusion + 自訓 LoRA"
MODE_BASE = "Stable Diffusion 基礎模型（一般物件）"
MODES = (MODE_VECTOR, MODE_SCRATCH, MODE_LORA, MODE_BASE)
DIMENSIONS = {"方形 512 × 512": (512, 512), "橫式 768 × 432": (768, 432), "直式 432 × 768": (432, 768)}
VECTOR_DIMENSIONS = {
    "透明圖示 1024 × 1024": (1024, 1024, True, None),
    "簡報橫式 1920 × 1080": (1920, 1080, False, None),
    "海報直式 1080 × 1920": (1080, 1920, False, None),
    "A4 直式 2480 × 3508（300 DPI）": (2480, 3508, False, 300),
}


class LocalImageEngine:
    def __init__(self, root: Path = ROOT) -> None:
        self.root = root.resolve()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.lock = threading.RLock()
        self._scratch = None
        self._scratch_checkpoint = None
        self._scratch_path = None
        self._vector = None
        self._vector_checkpoint = None
        self._pipeline = None
        self._has_lora = False
        self._translator = None
        self._tokenizer = None
        self._converter = None

    def _release_images(self) -> None:
        self._scratch = None
        self._scratch_checkpoint = None
        self._scratch_path = None
        self._pipeline = None
        self._has_lora = False
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _scratch_file(self) -> Path:
        for directory in (self.root / "models/scratch/objects", self.root / "models/scratch/coarse", self.root / "models/scratch/word",
                          self.root / "models/scratch/velocity", self.root / "models/scratch/main"):
            candidates = sorted(directory.glob("checkpoint-*.pt"))
            if candidates:
                return candidates[-1]
        raise FileNotFoundError("找不到自訓小模型。請先執行 scratch.train 完成訓練。")

    def _load_scratch(self) -> tuple:
        path = self._scratch_file()
        if self._scratch is None or self._scratch_path != path:
            self._release_images()
            self._scratch, self._scratch_checkpoint = load_scratch_model(path, self.device)
            self._scratch_path = path
        return self._scratch, self._scratch_checkpoint, path

    def _load_vector(self) -> tuple:
        if self._pipeline is not None or self._scratch is not None:
            self._release_images()
        path = self.root / "models/vector/final.pt"
        if self._vector is None:
            self._vector, self._vector_checkpoint = load_vector_model(path)
        return self._vector, self._vector_checkpoint, path

    def _load_pipeline(self, with_lora: bool):
        base_dir = self.root / "models/sd15"
        if not (base_dir / "model_index.json").is_file():
            raise FileNotFoundError("找不到 Stable Diffusion 模型。請先執行 scripts.download_models。")
        lora_dir = self.root / "models/lora/final"
        if with_lora and not (lora_dir / "pytorch_lora_weights.safetensors").is_file():
            raise FileNotFoundError("尚未找到自行訓練的 LoRA 權重，請先完成 LoRA 訓練。")
        if self._pipeline is None:
            self._release_images()
            from diffusers import StableDiffusionPipeline

            dtype = torch.float16 if self.device.type == "cuda" else torch.float32
            self._pipeline = StableDiffusionPipeline.from_pretrained(
                str(base_dir), variant="fp16", torch_dtype=dtype, use_safetensors=True, local_files_only=True
            ).to(self.device)
            self._pipeline.set_progress_bar_config(disable=True)
            self._pipeline.enable_attention_slicing()
        if with_lora and not self._has_lora:
            # Diffusers cannot guess a filename while Hub offline mode is on.
            self._pipeline.load_lora_weights(
                str(lora_dir), weight_name="pytorch_lora_weights.safetensors", local_files_only=True
            )
            self._has_lora = True
        elif not with_lora and self._has_lora:
            self._pipeline.unload_lora_weights()
            self._has_lora = False
        return self._pipeline

    def translate(self, text: str) -> str:
        if not text.strip():
            raise ValueError("請先輸入圖片需求。")
        if len(text) > 200:
            raise ValueError("中文需求請縮短到 200 字以內。")
        with self.lock:
            if self._translator is None:
                from opencc import OpenCC
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

                directory = self.root / "models/zh_en"
                if not (directory / "config.json").is_file():
                    raise FileNotFoundError("找不到離線翻譯模型。請先執行 scripts.download_models。")
                self._converter = OpenCC("t2s")
                # On Windows, SentencePiece's native file loader may reject an
                # absolute path containing Chinese characters. The app starts
                # in the project root, so this short relative path stays ASCII.
                tokenizer_path = os.path.relpath(directory, Path.cwd())
                if not tokenizer_path.isascii():
                    raise ValueError("請從專案資料夾啟動程式，讓翻譯模型使用相對路徑。")
                self._tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
                self._translator = AutoModelForSeq2SeqLM.from_pretrained(str(directory), local_files_only=True).eval()
            normalized = self._converter.convert(text.strip())
            inputs = self._tokenizer(normalized, return_tensors="pt", truncation=False)
            if inputs["input_ids"].shape[1] > self._tokenizer.model_max_length:
                raise ValueError("輸入超過翻譯模型長度限制，請縮短。")
            with torch.inference_mode():
                output = self._translator.generate(**inputs, max_new_tokens=128)
            result = self._tokenizer.decode(output[0], skip_special_tokens=True).strip()
            if not result:
                raise RuntimeError("翻譯沒有輸出，請嘗試更簡短的描述。")
            return result

    def prepare(self, mode: str, text: str, language: str) -> str:
        if mode not in MODES:
            raise ValueError("請選擇有效的生成模式。")
        if mode == MODE_SCRATCH:
            return normalize_prompt(text)
        if mode == MODE_VECTOR:
            return normalize_vector_prompt(text)
        if not text.strip():
            raise ValueError("請輸入圖片需求。")
        if language == "中文":
            return self.translate(text)
        if language != "英文":
            raise ValueError("請選擇中文或英文。")
        return text.strip()

    def generate(self, mode: str, raw_prompt: str, prompt: str, seed: int | None, steps: int,
                 guidance: float, dimensions: str) -> tuple[Image.Image, Path, Path, Path, dict]:
        if mode not in MODES or not prompt.strip():
            raise ValueError("請先確認生成模式和實際提示詞。")
        if not 1 <= int(steps) <= 100:
            raise ValueError("生成步數必須介於 1 到 100。")
        if not 0 <= float(guidance) <= 12:
            raise ValueError("提示詞強度必須介於 0 到 12。")
        seed = random.SystemRandom().randrange(0, 2**31) if seed is None else int(seed)
        if not 0 <= seed < 2**31:
            raise ValueError("種子必須介於 0 到 2147483647。")
        started = time.perf_counter()
        with self.lock:
            if mode == MODE_VECTOR:
                if dimensions not in VECTOR_DIMENSIONS:
                    raise ValueError("請選擇向量模型支援的輸出尺寸。")
                color, subject, layout = parse_vector_prompt(prompt)
                model, checkpoint, checkpoint_path = self._load_vector()
                shapes = generate_vector(model, subject, seed)
                width, height, transparent, dpi = VECTOR_DIMENSIONS[dimensions]
                image = render_png(shapes, color, width, height, layout, transparent)
                svg = render_svg(shapes, color, width, height, layout, transparent)
                output_dir = self.root / "outputs/vector"
                output_dir.mkdir(parents=True, exist_ok=True)
                stem = f"{datetime.now():%Y%m%d_%H%M%S}_{seed}_{uuid4().hex[:8]}"
                png_path, svg_path, metadata_path = (output_dir / f"{stem}{suffix}" for suffix in (".png", ".svg", ".json"))
                if dpi:
                    image.save(png_path, format="PNG", dpi=(dpi, dpi))
                else:
                    image.save(png_path, format="PNG")
                svg_path.write_text(svg, encoding="utf-8")
                info = {
                    "mode": mode, "original_prompt": raw_prompt, "model_prompt": f"{color} {subject} {layout}",
                    "seed": seed, "native_size": [width, height], "transparent": transparent, "dpi": dpi,
                    "checkpoint": str(checkpoint_path.relative_to(self.root)), "training_step": checkpoint["step"],
                    "model_type": "from-scratch conditional vector primitive generator", "generated_primitive_count": len(shapes),
                    "layout_note": "Vector primitives are predicted by the neural model; palette and canvas composition use deterministic code.",
                    "device": "cpu", "elapsed_seconds": round(time.perf_counter() - started, 3),
                    "image": png_path.name, "svg": svg_path.name,
                }
                metadata_path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                preview = image.copy()
                preview.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
                return preview, png_path, svg_path, metadata_path, info
            if mode == MODE_SCRATCH:
                canonical = normalize_prompt(prompt)
                model, checkpoint, checkpoint_path = self._load_scratch()
                image = generate_scratch(model, checkpoint, canonical, seed, int(steps), self.device, float(guidance))
                info = {
                    "mode": mode, "original_prompt": raw_prompt, "model_prompt": canonical, "seed": seed,
                    "sampling_steps": int(steps), "guidance_scale": float(guidance),
                    "checkpoint": str(checkpoint_path.relative_to(self.root)), "training_step": checkpoint["step"],
                    "prediction_type": checkpoint.get("prediction_type", "epsilon"), "device": str(self.device),
                    "elapsed_seconds": round(time.perf_counter() - started, 3), "torch_version": str(torch.__version__),
                }
                native, enlarged, metadata = save_scratch_output(image, self.root / "outputs/scratch", info)
                return image.resize((512, 512), Image.Resampling.BICUBIC), native, enlarged, metadata, info

            if dimensions not in DIMENSIONS:
                raise ValueError("請選擇有效的圖片尺寸。")
            pipeline = self._load_pipeline(mode == MODE_LORA)
            input_ids = pipeline.tokenizer(prompt, truncation=False, add_special_tokens=True)["input_ids"]
            if len(input_ids) > pipeline.tokenizer.model_max_length:
                raise ValueError("英文提示詞超過模型長度限制，請縮短後重試。")
            width, height = DIMENSIONS[dimensions]
            generator = torch.Generator(device="cpu").manual_seed(seed)
            with torch.inference_mode():
                result = pipeline(
                    prompt=prompt.strip(), width=width, height=height,
                    num_inference_steps=int(steps), guidance_scale=float(guidance), generator=generator,
                )
            if result.nsfw_content_detected and result.nsfw_content_detected[0]:
                raise ValueError("圖片未通過模型的內容檢查，請修改需求後重試。")
            image = result.images[0]
            output_dir = self.root / "outputs/sd"
            output_dir.mkdir(parents=True, exist_ok=True)
            stem = f"{datetime.now():%Y%m%d_%H%M%S}_{seed}_{uuid4().hex[:8]}"
            png_path, metadata_path = output_dir / f"{stem}.png", output_dir / f"{stem}.json"
            manifest_file = self.root / "models/manifest.json"
            manifest = json.loads(manifest_file.read_text(encoding="utf-8")) if manifest_file.is_file() else {}
            info = {
                "mode": mode, "original_prompt": raw_prompt, "model_prompt": prompt.strip(), "seed": seed,
                "sampling_steps": int(steps), "guidance_scale": float(guidance), "native_size": [width, height],
                "base_model": manifest.get("sd15", {}), "device": str(self.device),
                "elapsed_seconds": round(time.perf_counter() - started, 3), "torch_version": str(torch.__version__),
                "image": png_path.name,
            }
            if mode == MODE_LORA:
                lora = self.root / "models/lora/final/pytorch_lora_weights.safetensors"
                info["lora"] = {"path": str(lora.relative_to(self.root)), "sha256": hashlib.sha256(lora.read_bytes()).hexdigest()}
            image.save(png_path, format="PNG")
            metadata_path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            return image, png_path, png_path, metadata_path, info
