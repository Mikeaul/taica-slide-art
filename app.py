"""Local Gradio interface for the scratch model and SD/LoRA comparison."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
# Apply offline settings before importing Hugging Face or Gradio.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))

import gradio as gr
import torch

from backend import DIMENSIONS, MODE_SCRATCH, MODE_VECTOR, MODES, VECTOR_DIMENSIONS, LocalImageEngine

engine = LocalImageEngine()


def prepare_prompt(mode: str, original: str, language: str):
    try:
        prepared = engine.prepare(mode, original, language)
    except (ValueError, OSError, RuntimeError) as exc:
        raise gr.Error(str(exc)) from exc
    snapshot = {"mode": mode, "original": original, "language": language}
    if mode in (MODE_SCRATCH, MODE_VECTOR):
        status = "已確認自訓模型的條件；可以生成。"
    elif language == "中文":
        status = "已完成本機翻譯。請確認英文是否符合需求，也可以直接修改下方英文。"
    else:
        status = "已準備英文提示詞；可以修改後生成。"
    return prepared, snapshot, status


def generate_image(mode: str, original: str, language: str, prepared: str, snapshot: dict | None,
                   random_seed: bool, seed: int, steps: int, guidance: float, dimensions: str):
    if not snapshot or snapshot != {"mode": mode, "original": original, "language": language}:
        raise gr.Error("需求、語言或模式已改變，請重新按「準備提示詞」。")
    if not random_seed and seed is None:
        raise gr.Error("請輸入固定種子，或勾選使用隨機種子。")
    try:
        image, native, enlarged, metadata, info = engine.generate(
            mode, original, prepared, None if random_seed else seed, steps, guidance, dimensions
        )
    except torch.cuda.OutOfMemoryError as exc:
        raise gr.Error("顯示記憶體不足。請關閉其他 GPU 程式、重新啟動工具，或選擇較小的圖片尺寸。") from exc
    except (ValueError, OSError, RuntimeError) as exc:
        raise gr.Error(str(exc)) from exc
    shape = " × ".join(str(value) for value in info["native_size"])
    size_label = "PNG 輸出尺寸" if mode == MODE_VECTOR else "原生尺寸"
    status = (
        f"**完成**｜模型：{info['mode']}｜種子：{info['seed']}｜{size_label}：{shape}"
        f"｜本次耗時：{info['elapsed_seconds']} 秒\n\n檔案已儲存在 `outputs` 資料夾；下方縮圖與大圖為同一次生成。"
    )
    if mode == MODE_SCRATCH:
        status += "\n\n自製模型原生輸出為 64 × 64；顯示圖是放大預覽。"
    elif mode == MODE_VECTOR:
        status += "\n\nPNG 由模型產生的向量圖形繪製；SVG 可縮放。版面與配色由程式套用。"
    shown = native if mode == MODE_VECTOR else enlarged
    svg = str(enlarged) if mode == MODE_VECTOR else None
    return image, [image], str(native), str(shown), str(metadata), status, svg


def switch_mode(mode: str):
    scratch = mode == MODE_SCRATCH
    vector = mode == MODE_VECTOR
    default_prompt = "藍色 相機 均衡分布" if vector else "藍色 杯子 右側留白" if scratch else "桌上有一個白色咖啡杯"
    guidance = 1.0 if scratch or vector else 7.5
    choices = list(VECTOR_DIMENSIONS) if vector else list(DIMENSIONS)
    return (default_prompt, "", None, gr.update(value=guidance, visible=not vector),
            gr.update(choices=choices, value=choices[0], visible=not scratch),
            "請先準備提示詞。", "尚未生成圖片。", None, [], None, gr.update(value=None, visible=not vector), None,
            gr.update(value=None, visible=vector), gr.update(visible=not vector))


def make_app() -> gr.Blocks:
    with gr.Blocks(title="簡報靈感圖", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# 簡報靈感圖\n"
            "在本機輸入需求、選擇模型並產生配圖。初次使用須先準備模型檔案；完成後可離線操作。"
        )
        with gr.Row():
            with gr.Column(scale=1):
                mode = gr.Radio(list(MODES), value=MODE_VECTOR, label="生成模式")
                gr.Markdown(
                    "**自製向量模型**：支援杯子、書本、盆栽、電腦、手機、燈泡、鉛筆、相機、雨傘、禮物、"
                    "時鐘、信封、音符、愛心、地球、雲朵、火箭、背包、齒輪、放大鏡。"
                    "顏色可選藍／綠／橘／紫／紅／灰；可指定左側留白、右側留白或均衡分布。"
                    "例：`藍色 相機 右側留白`。輸出 SVG 與透明圖示或簡報／海報 PNG。\n\n"
                    "**原自製擴散模型**：只支援原有的三種顏色、圖形與物件，輸出為 64 × 64。\n\n"
                    "**一般物件或寫實圖片**：選擇 Stable Diffusion 基礎模型，"
                    "例如輸入「桌上有一個白色咖啡杯」。"
                )
                original = gr.Textbox(value="藍色 相機 均衡分布", lines=3, label="圖片需求")
                language = gr.Radio(["中文", "英文"], value="中文", label="輸入語言（Stable Diffusion 模式）")
                prepare = gr.Button("準備提示詞", variant="secondary")
                prepared = gr.Textbox(lines=3, label="實際提示詞（可修改）")
                snapshot = gr.State(None)
                prep_status = gr.Markdown("請先準備提示詞。")
                dimensions = gr.Dropdown(list(VECTOR_DIMENSIONS), value="透明圖示 1024 × 1024", label="輸出尺寸")
                with gr.Accordion("進階設定", open=False):
                    random_seed = gr.Checkbox(value=True, label="使用隨機種子")
                    seed = gr.Number(value=42, precision=0, minimum=0, maximum=2**31 - 1, label="固定種子")
                    steps = gr.Slider(10, 100, value=30, step=1, label="生成步數", visible=False)
                    guidance = gr.Slider(0, 12, value=1, step=0.5, label="提示詞強度", visible=False)
                generate_button = gr.Button("生成圖片", variant="primary")
            with gr.Column(scale=1):
                result_status = gr.Markdown("尚未生成圖片。")
                result = gr.Image(label="生成結果", type="pil", height=420)
                thumbnails = gr.Gallery(label="本次生成縮圖", columns=4, height=150, object_fit="contain")
                with gr.Row():
                    native = gr.DownloadButton("下載原圖")
                    enlarged = gr.DownloadButton("下載顯示圖", visible=False)
                    metadata = gr.DownloadButton("下載生成參數")
                    svg = gr.DownloadButton("下載 SVG 向量圖", visible=True)
        mode.change(
            switch_mode, inputs=mode,
            outputs=[original, prepared, snapshot, guidance, dimensions, prep_status,
                     result_status, result, thumbnails, native, enlarged, metadata, svg, steps],
        )
        prepare.click(prepare_prompt, inputs=[mode, original, language], outputs=[prepared, snapshot, prep_status])
        generate_button.click(
            generate_image,
            inputs=[mode, original, language, prepared, snapshot, random_seed, seed, steps, guidance, dimensions],
            outputs=[result, thumbnails, native, enlarged, metadata, result_status, svg],
        )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="啟動本機文字轉圖片工具")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--browser", action="store_true", help="啟動後開啟本機瀏覽器")
    args = parser.parse_args()
    (ROOT / "outputs").mkdir(exist_ok=True)
    demo = make_app()
    demo.queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1", server_port=args.port, share=False, inbrowser=args.browser,
        allowed_paths=[str(ROOT / "outputs")], show_error=True,
    )


if __name__ == "__main__":
    main()
