# 簡報靈感圖

**[觀看 YouTube Demo（2 分 31 秒）](https://youtu.be/HG7bKUSzLaE)**

[期末簡報 PDF](output/期末專案/TAICA_簡報靈感圖.pdf) · [影片腳本](output/期末專案/Demo影片腳本.md) · [模型訓練與實測結果](實作結果與期末需求對照.md)

這個專案提供本機物件圖示與文生圖介面，包含三種訓練成果和一個基礎模型模式：

- **自製向量模型**：以原創程式化向量資料，從隨機權重訓練的小型條件模型。能產生 20 種扁平物件的向量圖形，匯出 SVG、透明 PNG、簡報或海報 PNG；主色與版面由程式依條件套用。[生成範例](evidence/vector_model_samples_v2/contact_sheet.png)
- **原自製擴散模型**：用專案自行產生的圖文資料，從隨機權重訓練文字條件 U-Net 和擴散模型，再擴充資料續訓。支援藍色、綠色、橘色；圓形、三角形、線條、杯子、書本、盆栽；左側留白、右側留白、均衡分布。
- **Stable Diffusion + 自訓 LoRA**：以 Stable Diffusion 1.5 為基礎，用專案自行產生的幾何背景圖片微調 LoRA。它是預訓練模型的附加權重，並非從零訓練的完整模型。
- **Stable Diffusion 基礎模型**：可生成一般物件、寫實圖片，也可比較載入 LoRA 前後的效果。中文需求可由本機翻譯模型轉成英文，並由使用者修改。

自製向量模型是**限定 20 類物件的扁平圖示模型**，不是開放式、寫實文生圖。它預測形狀、座標與顏色角色，版面及調色盤則由程式套用；不同 seed 主要造成少量位置和大小變化。SVG 可縮放，PNG 依選定尺寸重新繪製，並非把 64 × 64 圖片放大。版面不會自動加入標題，需自行在簡報或海報軟體排版。

原自製擴散模型的原生輸出只有 64 × 64，放大圖不會增加真實細節，物件可能模糊，且無法穩定控制所有形狀和留白。生成其他物件或較清楚的寫實圖片時，可選擇 Stable Diffusion 基礎模型，但它並非自行從零訓練。[實際生成範例](evidence/general_objects/contact_sheet.png)中左圖除杯子外還出現了額外物件，可見輸出不保證完全符合提示。LoRA 的訓練資料是程式產生的簡單幾何背景，不能說成以真實照片或廣泛插畫資料訓練。

## 直接啟動

目前專案資料夾已有虛擬環境及模型檔案時，雙擊 `啟動介面.cmd`，或在專案資料夾執行：

```powershell
.\.venv\Scripts\python.exe .\app.py --browser
```

瀏覽器開啟 `http://127.0.0.1:7860`。介面只監聽本機，沒有公開分享網址。停止程式可關閉執行視窗或在該視窗按 `Ctrl+C`。

若工具已經在執行，直接開啟上述網址即可；不必再次執行啟動檔，避免埠號被占用。

此機的 `.venv` 目前使用 Codex 隨附的 Python 3.12 建立；如果該執行環境被移除或更新，請改用自行安裝的 64 位元 Python 3.12 依下方步驟重建虛擬環境。不要刪除尚需保留的原有環境或模型。

首次安裝、只使用自製向量模式時，可以建立環境並安裝較精簡的相依套件：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-vector.txt
.\.venv\Scripts\python.exe .\app.py --browser
```

需要 `models/vector/final.pt` 權重；本專案的 `.gitignore` 不會排除這個約 2.4 MB 的自訓權重。安裝套件需要網路；權重與套件備妥後，向量模式在本機運行，不需下載 Stable Diffusion。精簡依賴已在本機新建的 Windows、Python 3.12 CPU 環境安裝，並完成向量／介面測試與實際輸出；其他作業系統尚未驗證。[乾淨環境測試](evidence/vector_clean_environment_test.json)

## 使用方式

1. 選擇「自製向量模型」，輸入例如 `紫色 相機 右側留白`；只填 `相機` 時預設藍色與均衡分布。可用物件完整列表顯示在介面中；不支援的條件會提示錯誤。
2. 按「準備提示詞」，檢查標準化條件。Stable Diffusion 模式可選中文或英文，中文會在本機翻譯。
3. 檢查並視需要修改實際提示詞；若修改原始需求或切換模式，請重新按「準備提示詞」。
4. 選擇尺寸及其他參數，按「生成圖片」。畫面顯示模型、結果、同次縮圖和實際 seed。
5. 向量模式可下載 PNG、SVG 與 JSON。透明圖示 PNG 為 1024 × 1024；簡報為 1920 × 1080；直式海報為 1080 × 1920；A4 直式為 2480 × 3508 並寫入 300 DPI。SVG 保留向量形狀，可在支援 SVG 的軟體縮放。原自製擴散模式仍提供 64 × 64 原圖及 512 × 512 插值放大圖。

結果依模型、seed 和運算環境而異。中文翻譯對方向與專有名詞可能不準，請確認英文提示詞；生成圖中的正式文字建議使用簡報軟體另外加入。

## 環境與模型準備

若要使用 Stable Diffusion、LoRA、原自製擴散模型或完整訓練流程，可使用完整依賴。此專案的 GPU 起始環境為 Windows、Python 3.12、NVIDIA GPU 和 CUDA 12.8 版 PyTorch；不同電腦需重新確認驅動、CUDA 和記憶體是否相容。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m scripts.download_models
```

`requirements.txt` 指定 CUDA 12.8 版 PyTorch 套件來源。儲存庫已包含向量模型、擴散模型與 LoRA 的自訓權重。使用 Stable Diffusion 或中文翻譯時，請執行上面的下載指令取得第三方基礎模型與翻譯模型。下載器會記錄模型版本，第一次下載需要數 GB 空間。

## 資料、訓練與測試

四份正式資料集已放在 `data/`。使用現有資料時只需執行以下驗證指令。

```powershell
.\.venv\Scripts\python.exe -m scripts.validate_vector_dataset
.\.venv\Scripts\python.exe -m scripts.validate_dataset
.\.venv\Scripts\python.exe -m scripts.validate_object_dataset
.\.venv\Scripts\python.exe -m scripts.validate_lora_dataset
```

若要重建資料，請在另一份空白資料目錄操作。下列建立指令會拒絕覆寫既有資料。

```powershell
.\.venv\Scripts\python.exe -m scripts.create_vector_dataset
.\.venv\Scripts\python.exe -m scripts.validate_vector_dataset
.\.venv\Scripts\python.exe -m scripts.create_dataset
.\.venv\Scripts\python.exe -m scripts.validate_dataset
.\.venv\Scripts\python.exe -m scripts.create_object_dataset
.\.venv\Scripts\python.exe -m scripts.validate_object_dataset
.\.venv\Scripts\python.exe -m scripts.create_lora_dataset
.\.venv\Scripts\python.exe -m scripts.validate_lora_dataset
```

向量模型的 11,200 筆資料由 20 種原創繪圖程式與隨機幾何變化產生；訓練、驗證、測試分別為 8,000、1,600、1,600 筆。各切分使用不同 seed，但來自相同的 20 個物件繪圖程式，測試結果不能證明對未見物件的泛化。從頭重訓時請選新的空目錄：

```powershell
.\.venv\Scripts\python.exe -m scripts.train_vector --output models/vector_new --device auto
.\.venv\Scripts\python.exe -m scripts.evaluate_vector --checkpoint models/vector_new/final.pt --output evidence/vector_eval_new
```

目前介面讀取 `models/vector/final.pt`；新訓練的權重不會自動取代既有權重。程式化範本、訓練與測試設計詳見[需求規格與 GitHub 準備](需求規格與GitHub準備.md)。

自製小模型的第一階段訓練與低頻調整指令：

```powershell
.\.venv\Scripts\python.exe -m scratch.train --output models/scratch/word --max-steps 6000 --batch-size 16 --mixed-precision --prediction-type v_prediction --conditioning-dropout 0.1 --save-every 1000 --validate-every 500
.\.venv\Scripts\python.exe -m scratch.train --resume models/scratch/word/checkpoint-006000.pt --output models/scratch/coarse --max-steps 10000 --batch-size 16 --mixed-precision --prediction-type v_prediction --conditioning-dropout 0.1 --coarse-weight 4 --save-every 1000 --validate-every 500
```

訓練會產生 checkpoint 和 JSONL loss 紀錄。續訓時可指定 `--resume` 指向對應 checkpoint，並將 `--max-steps` 設為比已完成步數更大的目標；續訓的資料順序不保證逐批相同。
為避免覆寫既有結果，重新訓練時請改用新的 `--output`；從其他目錄的 checkpoint 續訓也需使用新的空輸出目錄。

本次在舊版（尚無物件詞元）的 10,000 步 checkpoint 上加入物件資料續訓，並保留原幾何資料。擴充詞彙時會保留舊權重與詞元編號，但因向量大小改變而重設 optimizer 和 scaler：

```powershell
.\.venv\Scripts\python.exe -m scratch.train --data data/scratch --additional-data data/objects --output models/scratch/objects --resume models/scratch/coarse/checkpoint-010000.pt --expand-vocabulary --max-steps 20000 --batch-size 16 --learning-rate 0.0001 --mixed-precision --device cuda --prediction-type v_prediction --coarse-weight 4 --conditioning-dropout 0.1 --save-every 2000 --validate-every 1000
```

此命令是本次實際執行的記錄，現有輸出目錄不可覆寫。若從頭使用目前程式重訓，詞彙表已包含物件詞元，續訓時應省略 `--expand-vocabulary`；並為所有新結果指定空目錄。

準備好 `models/sd15`、`data/lora/train` 以及 `scripts/train_text_to_image_lora.py` 後，可執行：

```powershell
.\.venv\Scripts\python.exe -m scripts.train_lora --steps 400 --gradient-accumulation 1 --resolution 512
```

官方 LoRA 腳本來自 Diffusers 0.33.1，保留其原始 Apache 2.0 授權標頭。訓練會使用本機檔案，將權重、checkpoint、參數與記錄保存至專案資料夾。重新訓練時請以 `--output` 和 `--log` 指定新的空目錄及新紀錄檔，避免覆寫。新訓練預設只保留最新一個完整 checkpoint；可用 `--keep-checkpoints` 調整，每個完整 checkpoint 會占約 1.6 GiB。若 GPU 記憶體不足，可先關閉其他 GPU 程式，再嘗試 `--resolution 256`；不同設定需要重新記錄和評估。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m scripts.evaluate_scratch --checkpoint models/scratch/objects/checkpoint-020000.pt --output evidence/scratch_eval_new --prompt '藍色 杯子 右側留白' --prompt '綠色 書本 左側留白' --prompt '橘色 盆栽 均衡分布'
.\.venv\Scripts\python.exe -m scripts.evaluate_lora
.\.venv\Scripts\python.exe -m scripts.plot_training
.\.venv\Scripts\python.exe -m scripts.plot_object_training
```

自製模型抽樣腳本也會拒絕覆寫非空輸出目錄，重複測試請改用新的 `--output`。`evidence/` 保存資料集檢查、圖片對照和訓練紀錄；`outputs/` 保存介面產生的原圖、顯示圖與參數。自製模型的低 loss 不等於生成品質已達要求；LoRA 對照的像素差也不等於效果較好，兩者都需要人工查看。實際結果及課程要求的完成狀態見 [實作結果與期末需求對照](實作結果與期末需求對照.md)。

## 期末提交

期末簡報首頁附有 YouTube 示範影片連結，第 6 至 9 頁並列操作介面縮圖與生成原圖，第 12 頁說明 AI 協助範圍與設計心得。詳見 [AI 使用紀錄](AI使用紀錄.md)。

儲存庫的檔案範圍、重現方式與第三方模型說明見[需求規格與 GitHub 準備](需求規格與GitHub準備.md)。
