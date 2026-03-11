# 生產線瑕疵紙杯智慧辨識系統 — Paper Cup Defect Detection

> **利用 GAN 資料增強解決小樣本問題，提升 YOLO 目標偵測準確率**

---

## 專案簡介

在實際工廠生產線中，紙杯瑕疵（例如底部脫模孔洞）的樣本數量往往極為稀少，導致直接訓練 YOLO 模型時準確率不足。本專案的核心想法是：

1. **以 StyleGAN2-ADA 生成合成缺陷圖像**，擴充訓練資料集。
2. **將真實圖像與 GAN 生成的假圖混合**，重新訓練 YOLO 偵測模型。
3. **建立兩階段推論流程**：先從影片中篩選出含缺陷的幀，再對篩選後的幀做精確缺陷標示與計數。

實驗結果顯示，加入 GAN 資料增強後，模型偵測準確率有顯著提升（詳見 `YOLO/` 目錄下的結果對比圖）。

---

## 整體流程架構

### GAN 資料增強流程

```
少量真實缺陷圖片
    │
    ▼
StyleGAN2-ADA 訓練
    │
    ▼
生成大量合成缺陷圖片 (假圖)
    │
    ▼
真實圖片 + 合成假圖 → 混合資料集
    │
    ▼
重新訓練 YOLO 模型 → 準確率提升
```

### YOLO影像辨識流程
```
生產線影片
    │
    ▼
[Step 1] YOLO 初篩模型 (step1_video_filter.py)
    │  ── 偵測每一幀中的 good / hole 數量
    │  ── 篩選出「含缺陷」的幀並儲存為圖片
    ▼
篩選後的缺陷圖片集
    │
    ▼
[Step 2] YOLO 精確偵測模型 (step2_precise_detection.py)
    │  ── 僅偵測 hole 類別
    │  ── 繪製 Bounding Box 並標記缺陷數量
    ▼
標記完成的輸出圖片
```
---

## 目錄結構

```
Paper_Cup_Defect_Detection/
├── YOLO/
│   ├── step1_model/                # Step 1 YOLO 模型資料集 (真實 + 假圖, 152 張)
│   │   ├── data.yaml               # 類別設定: good, hole
│   │   ├── train/ valid/ test/     # 訓練 / 驗證 / 測試集
│   │   └── README.roboflow.txt
│   ├── step2_model/                # Step 2 YOLO 模型資料集 (真實 + 假圖, 333 張)
│   │   ├── data.yaml               # 類別設定: hole
│   │   ├── train/ valid/ test/     # 訓練 / 驗證 / 測試集
│   │   └── README.roboflow.txt
│   ├── 假圖原大小/                  # StyleGAN2-ADA 生成的合成缺陷圖片
│   ├── 脫模圖/                      # 原始真實脫模缺陷圖片
│   ├── step1_video_filter.py       # Step 1 推論腳本：影片初篩
│   ├── step2_precise_detection.py  # Step 2 推論腳本：精確缺陷偵測
│   ├── 有資料增強的結果.jpg          # 加入 GAN 增強後的偵測結果
│   └── 沒資料增強的結果.jpg          # 未使用資料增強的偵測結果
│
└── stylegan2-ada-pytorch/
    └── stylegan2-ada-pytorch/      # StyleGAN2-ADA 原始碼 (NVIDIA)
        ├── train.py                # GAN 訓練腳本
        ├── generate.py             # 圖片生成腳本
        ├── dataset_tool.py         # 資料集轉換工具
        └── ...
```

---

## 使用技術

| 技術 | 用途 |
|------|------|
| [YOLOv8 (Ultralytics)](https://github.com/ultralytics/ultralytics) | 目標偵測模型 |
| [StyleGAN2-ADA (NVIDIA)](https://github.com/NVlabs/stylegan2-ada-pytorch) | GAN 資料增強 |
| [Roboflow](https://roboflow.com) | 資料集管理與標注 |
| OpenCV | 影像讀取與輸出 |
| PyTorch | 深度學習框架 |

---

## 資料集說明

### Step 1 模型資料集（`step1_model/`）
- **類別**：`good`（正常）、`hole`（孔洞缺陷）
- **圖片數量**：152 張（含 GAN 生成的合成圖）
- **來源**：[Roboflow — take-off-new-5-fake-4 v1](https://universe.roboflow.com/yolov8-dhdox/take-off-new-5-fake-4/dataset/1)
- **授權**：CC BY 4.0

### Step 2 模型資料集（`step2_model/`）
- **類別**：`hole`（孔洞缺陷）
- **圖片數量**：333 張（含 GAN 生成的合成圖）
- **來源**：[Roboflow — take-off-fake-3plus v2](https://universe.roboflow.com/yolov8-dhdox/take-off-fake-3plus/dataset/2)
- **授權**：CC BY 4.0

---

## 環境需求

```
Python >= 3.8
PyTorch >= 1.9 (建議搭配 CUDA)
ultralytics
opencv-python
numpy
```

安裝依賴：

```bash
pip install ultralytics opencv-python numpy torch torchvision
```

StyleGAN2-ADA 額外需求請參考 `stylegan2-ada-pytorch/stylegan2-ada-pytorch/` 目錄下的原始說明文件。

---

## 快速開始

### Step 1：從影片中篩選含缺陷的幀

```bash
python YOLO/step1_video_filter.py
```

> **注意**：請先修改腳本中的模型路徑（`model = YOLO("...")`)、影片來源路徑（`source="..."`)，以及輸出目錄（`output_dir`）。

腳本邏輯：
- 讀取生產線影片，逐幀推論
- 當偵測到的 `good` + `hole` 數量加總等於 24，且 `hole` 數 < 24 時，將該幀存為圖片

### Step 2：對篩選後的圖片進行精確缺陷偵測

```bash
python YOLO/step2_precise_detection.py
```

> **注意**：請先修改腳本中的模型路徑、輸入來源路徑，以及輸出目錄。

腳本邏輯：
- 讀取 Step 1 篩選出的圖片
- 偵測 `hole` 類別並繪製 Bounding Box
- 在圖片上標記孔洞數量後存檔

---

## GAN 資料增強（StyleGAN2-ADA）

### 資料集準備

```bash
python stylegan2-ada-pytorch/stylegan2-ada-pytorch/dataset_tool.py \
    --source=<真實缺陷圖片資料夾> \
    --dest=<輸出 .zip 資料集路徑>
```

### 訓練 GAN

```bash
python stylegan2-ada-pytorch/stylegan2-ada-pytorch/train.py \
    --outdir=<模型輸出路徑> \
    --data=<資料集 .zip 路徑> \
    --gpus=1
```

### 生成合成圖片

```bash
python stylegan2-ada-pytorch/stylegan2-ada-pytorch/generate.py \
    --outdir=<合成圖輸出路徑> \
    --trunc=0.7 \
    --seeds=0-99 \
    --network=<訓練好的 .pkl 模型路徑>
```

生成的合成圖片即可混入真實資料集，重新用 Roboflow 或手動標注後訓練 YOLO。

---

## 實驗結果

| 條件 | 偵測效果 |
|------|---------|
| 無資料增強（原始少量真實圖片） | 準確率較低，容易漏偵或誤判 |
| 有 GAN 資料增強（混合真實 + 假圖） | 準確率顯著提升 |

結果對比圖：
- `YOLO/沒資料增強的結果.jpg` — 未使用 GAN 增強的偵測結果
- `YOLO/有資料增強的結果.jpg` — 使用 GAN 增強後的偵測結果

---

## 授權

- **本專案程式碼**：MIT License
- **StyleGAN2-ADA**：[Nvidia Source Code License](stylegan2-ada-pytorch/stylegan2-ada-pytorch/LICENSE.txt)
- **資料集**：CC BY 4.0（詳見各資料集目錄下的 README）
