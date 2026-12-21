# 需求規格與 GitHub 準備

本文件記錄目前的實作範圍與驗收證據，供完成期末簡報和日後整理 GitHub 專案使用。原課程要求與較早規劃見[專案完整規劃與實作方案](專案完整規劃與實作方案.md)，操作步驟見 [README](README.md)。

## 專案目標

提供本機工具，讓使用者以中文條件產生可用於簡報及海報的扁平物件圖示。專案保留自行訓練擴散模型與 Stable Diffusion／LoRA 的實驗，並明確區分它們與自行訓練的向量模型。

## 功能與驗收

| 項目 | 需求與目前結果 | 證據或界線 |
| --- | --- | --- |
| 自製物件模型 | 已從隨機權重訓練條件向量模型，共 600,272 個參數，訓練 3,000 步。 | [模型程式](vector_art/model.py)、[訓練紀錄](models/vector/training_log.jsonl)、[權重](models/vector/final.pt)。 |
| 物件類別 | 目前支援杯子、書本、盆栽、電腦、手機、燈泡、鉛筆、相機、雨傘、禮物、時鐘、信封、音符、愛心、地球、雲朵、火箭、背包、齒輪、放大鏡。 | 每次輸入一類物件；不支援的描述會回報錯誤，不會假裝理解。[40 張抽樣圖](evidence/vector_model_samples_v2/contact_sheet.png) |
| 顏色與留白 | 支援藍、綠、橘、紫、紅、灰六種主題，以及左側留白、右側留白、均衡分布。未指定時使用藍色及均衡分布。 | 圖形幾何和色彩角色由模型預測；實際色碼及位置排版由程式決定。不同 seed 主要改變少量位置與大小。 |
| 高解析透明圖示 | 可輸出 1024 × 1024 透明 PNG 及 SVG。 | [透明 PNG](evidence/vector_exports_v2/icon_camera.png)、[對應 SVG](evidence/vector_exports_v2/icon_camera.svg)。SVG 是模型輸出的圖形所組成的向量檔；PNG 從向量重新繪製，不是 64 × 64 插值放大。 |
| 簡報與海報 | 提供 1920 × 1080 橫式簡報、1080 × 1920 直式海報，及 2480 × 3508、300 DPI 中繼資料的 A4 直式 PNG；皆可下載對應 SVG。 | [簡報範例](evidence/vector_exports_v2/slide_camera.png)、[海報範例](evidence/vector_exports_v2/poster_gift.png)、[A4 範例](evidence/vector_exports_v2/a4_plant.png)、[輸出檢查](evidence/vector_output_validation.json)。版面保留空間，不會自動產生文案。實際印刷仍受紙張、色彩與印表機設定影響。 |
| 介面與追溯 | Gradio 本機介面提供模式選擇、提示詞、尺寸、seed、PNG／SVG／參數下載及縮圖。 | 預設只監聽 `127.0.0.1`；同一次生成的提示詞、seed、權重及檔案記於 JSON。 |
| 安裝重現 | 已在本機建立新的 Windows、Python 3.12 CPU 虛擬環境，安裝 `requirements-vector.txt`，完成相依性檢查、13 項向量／介面測試、介面建立與 1024 × 1024 PNG 生成。 | [乾淨環境紀錄](evidence/vector_clean_environment_test.json)。首次安裝需網路；其他作業系統未驗證。 |
| 原模型與微調 | 保留 64 × 64 自製擴散模型、Stable Diffusion 1.5 基礎模型及自訓 LoRA 模式。 | 限制與來源分別列於[實作結果](實作結果與期末需求對照.md)；不能把 Stable Diffusion 基礎模型稱作從零自製。 |

## 資料與評估方法

向量模型的資料由本專案撰寫的 20 組原創幾何繪圖程式建立，再加入位置與尺寸變化。資料共 **11,200 筆**：訓練 8,000 筆、驗證 1,600 筆、測試 1,600 筆；各切分使用不同 seed，檔案雜湊、數量和座標檢查均已通過。[資料清單](evidence/vector_dataset_manifest.json)；[驗證紀錄](evidence/vector_dataset_validation.json)。

測試集與訓練集雖使用不同 seed，仍源自相同的 20 個手寫物件程式。因此測試主要衡量**已知類別在新位置和尺寸變化下的重建能力**，不能證明模型能畫未見過的物件或自由理解描述。最終測試的圖形種類、填色角色與描邊角色在此資料上的預測均吻合；座標平均絕對誤差約 0.00182（標準化座標）。這不是實際使用者滿意度或開放世界辨識率。[完整數值](models/vector/metrics.json)

曾先修正資料座標越界及書本圖形；之後介面測試發現燈泡主色不明顯，又修正訓練資料並重新從零訓練。舊資料與權重保留在本機封存目錄，不作為目前介面使用的最終模型。

## 期末需求對照

- 已有模型說明、原創資料、訓練紀錄、生成原圖、介面及 PNG／SVG 檢查結果，可用來製作期末簡報。
- [簡報 PDF](output/期末專案/TAICA_簡報靈感圖.pdf)第 6 至 9 頁配對原圖與同次操作畫面，第 12 頁收錄 Codex 對話的匯出頁截圖。
- [本機填寫頁](output/期末專案/填寫心得與影片連結.html)可加入作者的心得與首頁 YouTube 網址。影片及旁白內容見 [Demo 影片腳本](output/期末專案/Demo影片腳本.md)。
- `127.0.0.1` 僅供本機操作；GitHub 程式碼或錄影可以展示結果，但不會自動成為可供老師遠端使用的網站。

## 儲存庫內容

- `data/` 收錄向量、幾何背景、三種物件與 LoRA 四份正式資料集。資料建立及驗證腳本在 `scripts/`。
- `models/` 收錄自製向量模型、擴散模型的幾何版與物件版權重、LoRA 微調權重及訓練設定。第三方 SD 1.5 與中英翻譯模型可依 [README](README.md) 的指令下載。
- `evidence/` 收錄評估、訓練紀錄與圖例。`outputs/` 保留報告引用的歷史輸出，`output/期末專案/` 收錄正式簡報、示範影片、逐字稿與對照素材。

虛擬環境、快取、重複的中途訓練檔與原始課程文件保留在本機。可查看[檔案範圍檢查](evidence/github_ignore_check.json)及[已移除本機路徑的 LoRA 訓練紀錄](evidence/lora_training_public.log)。

`scripts/train_text_to_image_lora.py` 保留上游 Diffusers 的 Apache 2.0 授權標頭。基礎模型與翻譯模型的來源和版本見 [models/manifest.json](models/manifest.json)。
