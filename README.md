# RSNA 腰椎退化兩階段分類模型（Two-Stage Lumbar Spine Degenerative Classification）

本專案採用**兩階段（Two-Stage）深度學習管線**，針對腰椎矢狀面（Sagittal）MRI 影像進行脊椎節段定位與五種病灶的嚴重度三級分級預測（`Normal/Mild`、`Moderate`、`Severe`）。

本文件提供**無需訓練原始碼即可完整復現推論結果**的「零模糊地帶」技術規格，涵蓋網路層結構與鍵名（`state_dict` keys）、前處理數學定義、裁切邊界處理、張量維度對應以及雙模型機率融合規則。

---

## 1. 權重檔案總覽與儲存格式

三個模型權重檔皆為 PyTorch 純參數字典（透過 `torch.save(model.state_dict(), path)` 儲存），載入時無需解包外層 `checkpoint` 字典（若遇分散式前綴 `module.` 可直接剔除）。

| 階段 | 對應權重檔名 | 任務目標 | 骨幹與架構核心 | 推論定位與特性 |
| :--- | :--- | :--- | :--- | :--- |
| **階段一（定位）** | `model_one_V2.pth` | 偵測 5 個腰椎節段位置（`L1/L2` \~ `L5/S1`） | Faster R-CNN (`ResNet50-FPN`) | 輸出 6 類（背景 `0` + 5 節段 `1~5`）邊界框與信心分數 |
| **階段二（分類 V1）** | `model_two_V1.pth` | 單一脊椎節段 5 種病灶嚴重度分類 | `ResNet34` + Multi-head | 緊密裁切視野（`CROP_RATIO = 0.16`），多數類與整體準確率表現穩健 |
| **階段二（分類 V2）** | `model_two_V2.pth` | 單一脊椎節段 5 種病灶嚴重度分類 | `ResNet34` + Multi-head | 較寬裁切視野（`CROP_RATIO = 0.20`），納入周圍解剖結構，強化 `Moderate` 召回率 |

> **推薦推論策略**：將 `model_two_V1.pth` 與 `model_two_V2.pth` 各自輸出的機率分布以 **`0.50 : 0.50`** 進行加權平均（Soft Voting），可同時發揮兩種裁切尺度的互補優勢，使整體準確率與綜合指標達到最佳平衡。

---

## 2. 網路架構與 `state_dict` 鍵名精確規格

為確保載入 `.pth` 時 `load_state_dict(strict=True)` 完全吻合，模型初始化必須嚴格遵守以下層級命名與維度定義：

### 2.1 階段一模型架構（`model_one_V2.pth`）

* **基礎架構**：`torchvision.models.detection.fasterrcnn_resnet50_fpn`（推論初始化時無需下載預訓練權重，直接載入 `.pth`）。
* **分類頭替換**：取得 `roi_heads.box_predictor.cls_score.in_features` 後，將 `roi_heads.box_predictor` 替換為 `FastRCNNPredictor(in_features, num_classes=6)`。
* **輸出字典鍵值**：推論模式（`model.eval()`）下輸入張量列表 `[Tensor(3, H, W)]`，回傳包含 `boxes`（形狀 `[N, 4]`，格式 `[x1, y1, x2, y2]`）、`labels`（形狀 `[N]`，整數 `1~5`）與 `scores`（形狀 `[N]`，浮點數 `0~1`）的字典。

### 2.2 階段二模型架構（`model_two_V1.pth` 與 `model_two_V2.pth`）

兩者架構完全一致，自訂類別內的屬性命名（決定 `state_dict` 鍵名前綴）如下：

1. **骨幹屬性 (`self.backbone`)**：
   * 實例化 `torchvision.models.resnet34`。
   * 讀取原始 `backbone.fc.in_features`（固定為 `512`），隨後將 `backbone.fc` 替換為 `nn.Identity()`。
2. **分類頭屬性 (`self.head`)**：
   * 定義為 `nn.Sequential`，依序包含兩層：
     * 索引 `0`：`nn.Dropout(p=0.3)`
     * 索引 `1`：`nn.Linear(in_features=512, out_features=15)`（即 `num_conditions=5 * num_severities=3`）
3. **前向傳播與輸出形狀**：
   * 輸入形狀：`(Batch, 3, 128, 128)`。
   * 經過 `self.backbone` 取得 `(Batch, 512)` 特徵向量，再經過 `self.head` 得到 `(Batch, 15)` 原始 logits，最後執行 `view(-1, 5, 3)` 輸出三維張量 **`(Batch, 5, 3)`**。

---

## 3. 前處理與裁切演算法（推論核心規範）

階段一與階段二採用**不同的灰階強度正規化邏輯**，推論時切勿混用：

### 3.1 階段一影像前處理（輸入 `model_one_V2.pth`）

1. **灰階讀取**：讀取 DICOM（取 `pixel_array`）或一般影像檔並轉為單通道 `float32` 陣列 $I$。
2. **全圖 Min-Max 正規化**：

   $$
   I_{\text{norm}} = \begin{cases} \frac{I - \min(I)}{\max(I) - \min(I)} \times 255.0 & \text{if } \max(I) > \min(I) \\ 0 & \text{otherwise} \end{cases}
   $$
3. **張量轉換**：轉為 `uint8` 並複製為 3 通道 `RGB`，經 `ToTensor()` 縮放至 $[0.0, 1.0]$ 區間（**嚴禁**套用 ImageNet Mean/Std 標準化）。

### 3.2 階段一後處理與座標提取

1. 過濾條件：僅保留 `label` $\in \{1, 2, 3, 4, 5\}$ 且 `score` $\ge 0.50$ 的預測框。
2. 節段去重：若同一張切面對同一脊椎節段（相同 `label`）產生多個候選框，僅保留 `score` 最高者。
3. 中心點計算：計算保留框的幾何中心傳遞給階段二：

   $$
   cx = \frac{x_1 + x_2}{2.0}, \quad cy = \frac{y_1 + y_2}{2.0}
   $$

### 3.3 階段二影像前處理與雙尺度裁切（輸入 `model_two_V1` / `V2`）

1. **原始像素校正（若讀取 `.dcm` 檔）**：
   * 套用斜率與截距：$I = I \times \text{RescaleSlope} + \text{RescaleIntercept}$（預設斜率 `1.0`、截距 `0.0`）。
2. **百分位數視窗正規化（抑制極端亮點雜訊）**：
   * 計算全圖第 1 百分位數 $P_1$ 與第 99 百分位數 $P_{99}$。
   * 若 $P_{99} > P_1$，將像素值裁切（Clip）於 $[P_1, P_{99}]$ 後線性映射至 $[0, 255]$；否則退回全圖 Min-Max 正規化。
   * 若 DICOM 標籤 `PhotometricInterpretation == "MONOCHROME1"`，執行像素反轉：$I_{\text{norm}} = 255.0 - I_{\text{norm}}$。
   * 轉為 `uint8` 並轉換為 3 通道 `RGB` 影像（記原始寬高為 $W, H$）。
3. **等比例中心裁切與黑邊填充（Zero-Padding）**：
   * 針對階段一傳入的中心點 $(cx, cy)$，依不同模型設定計算正方形裁切框邊長 $S$：
     * **`model_two_V1.pth` (`CROP_RATIO = 0.16`)**：$S = \max(16.0, \min(W, H) \times 0.16)$
     * **`model_two_V2.pth` (`CROP_RATIO = 0.20`)**：$S = \max(16.0, \min(W, H) \times 0.20)$
   * 計算裁切邊界：$x_1 = \text{round}(cx - S/2)$、$y_1 = \text{round}(cy - S/2)$、$x_2 = \text{round}(cx + S/2)$、$y_2 = \text{round}(cy + S/2)$。
   * **越界處理**：若 $(x_1, y_1, x_2, y_2)$ 超出 $[0, W] \times [0, H]$ 範圍，必須先在原圖四周填充純黑像素（`fill = 0`）並同步平移座標後再進行裁切，確保長寬比不變形。
4. **尺寸縮放與 ImageNet 標準化**：
   * 使用雙線性插值（`BILINEAR`）將裁切圖縮放至 **`128 × 128`**。
   * 轉為 $[0.0, 1.0]$ 浮點張量後，逐通道套用 ImageNet 標準化：`mean = [0.485, 0.456, 0.406]`、`std = [0.229, 0.224, 0.225]`。
   * **嚴禁操作**：推論時**不可**使用水平翻轉（Horizontal Flip TTA），否則會導致左右側病灶標籤（`left_*` 與 `right_*`）顛倒。

---

## 4. 標籤與張量索引對照表

### 4.1 階段一：脊椎節段類別 ID

| 預測類別 ID | 對應脊椎節段 | 說明 |
| :---: | :---: | :--- |
| `0` | Background | 背景（推論時忽略） |
| `1` | `L1/L2` | 第一與第二腰椎間盤節段 |
| `2` | `L2/L3` | 第二與第三腰椎間盤節段 |
| `3` | `L3/L4` | 第三與第四腰椎間盤節段 |
| `4` | `L4/L5` | 第四與第五腰椎間盤節段 |
| `5` | `L5/S1` | 第五腰椎與第一薦椎間盤節段 |

### 4.2 階段二：輸出張量 `(Batch, 5, 3)` 索引定義

* **第一軸（維度大小 `5`，對應五種病灶條件）**：

| 索引 | 英文欄位前綴 | 醫學病灶名稱 |
| :---: | :--- | :--- |
| `0` | `spinal_canal_stenosis` | 椎管狹窄 |
| `1` | `left_neural_foraminal_narrowing` | 左側神經孔狹窄 |
| `2` | `right_neural_foraminal_narrowing` | 右側神經孔狹窄 |
| `3` | `left_subarticular_stenosis` | 左側關節突下狹窄 |
| `4` | `right_subarticular_stenosis` | 右側關節突下狹窄 |

* **第二軸（維度大小 `3`，對應嚴重程度分級）**：

| 索引 | 嚴重度標籤 | 臨床分級意義 |
| :---: | :--- | :--- |
| `0` | `Normal/Mild` | 正常或輕度退化 |
| `1` | `Moderate` | 中度退化 |
| `2` | `Severe` | 重度退化 |

---

## 5. 雙模型機率融合（Ensemble）計算規則

針對同一個偵測到的脊椎節段中心點 $(cx, cy)$：

1. 將 `crop_ratio=0.16` 影像輸入 `model_two_V1.pth` 得到 logits $Z_{V1} \in \mathbb{R}^{5 \times 3}$，沿最後一軸（嚴重度維度）計算 Softmax 機率：$P_{V1} = \text{Softmax}(Z_{V1}, \text{dim}=-1)$。
2. 將 `crop_ratio=0.20` 影像輸入 `model_two_V2.pth` 得到 logits $Z_{V2} \in \mathbb{R}^{5 \times 3}$，同樣沿最後一軸計算 Softmax 機率：$P_{V2} = \text{Softmax}(Z_{V2}, \text{dim}=-1)$。
3. 執行等權重機率融合：

   $$
   P_{\text{ensemble}} = 0.50 \times P_{V1} + 0.50 \times P_{V2}
   $$
4. 對 $P_{\text{ensemble}}$ 沿最後一軸取最大值索引（`argmax`），即為該節段 5 種病灶的最終預測類別（`0`、`1` 或 `2`）。

---

## 6. 訓練超參數與實驗設計紀錄（供模型溯源參考）

以下參數為訓練階段所用配置，推論階段無需設定，僅供技術報告與實驗復現參考：

| 參數項目 | `model_one_V2.pth` | `model_two_V1.pth` | `model_two_V2.pth` |
| :--- | :--- | :--- | :--- |
| **任務與骨幹** | Faster R-CNN (`ResNet50-FPN`) | `ResNet34` Multi-head | `ResNet34` Multi-head |
| **裁切 / 框尺寸** | 標註中心向外擴展 `24 px`（`48×48` 框） | `CROP_RATIO = 0.16`（輸出 `128×128`） | `CROP_RATIO = 0.20`（輸出 `128×128`） |
| **資料切分與種子** | 全量切片依 `(study, series, instance)` 群組化 | 依 `study_id` 80% / 20% 切分（`SEED = 42`） | 依 `study_id` 80% / 20% 切分（`SEED = 42`） |
| **資料增強（僅訓練）** | 無額外幾何翻轉 | 中心抖動 `±12%` 半徑、亮度/對比 `±10%` | 中心抖動 `±14%` 半徑、亮度/對比 `±10%` |
| **損失函數** | Faster R-CNN 預設多任務 Loss | 平方根反比加權 `CrossEntropyLoss` | 平方根反比加權 `CrossEntropyLoss` |
| **優化器與學習率** | `AdamW`（`lr=1e-4`, `wd=5e-4`） | `AdamW`（統一 `lr=3e-4`, `wd=1e-2`） | `AdamW`（`Backbone=8e-5`, `Head=3e-4`, `wd=1e-2`） |
| **學習率排程** | `StepLR`（`step_size=2`, `gamma=0.5`） | `1 epoch Warmup + Cosine`（`min_lr=1e-6`） | `1 epoch Warmup + Cosine`（`min_lr=1e-6`） |
| **訓練週期與選模** | `Batch=4`, `5 Epochs` | `Batch=32`, `12 Epochs`（最低 `Val Loss`） | `Batch=32`, 最多 `30 Epochs`（`PATIENCE=4`，最高綜合 `Score`） |

---

## 7. 基準評估數據（320 張驗證切面 / 560 個 GT 節段點）

* **階段一（`model_one_V2.pth`，命中容許半徑 `36 px`）**：
  * `Precision`: `0.7343` | `Recall`: `0.9179` | `F1`: `0.8159` | 命中平均誤差: `3.78 px`（中位數 `2.05 px`）
* **階段二分類表現（E2E 命中節段 / Oracle GT 純分類）**：
  * `M2_V1`（`crop=0.16`）：E2E `Acc = 0.7875`, `MacroRec = 0.6551`, `Score = 0.7478` | Oracle `Acc = 0.7925`
  * `M2_V2`（`crop=0.20`）：E2E `Acc = 0.7820`, `MacroRec = 0.6617`, `Score = 0.7459` | Oracle `Acc = 0.7936`
  * **`0.50 V1 + 0.50 V2` 機率融合**：E2E `Acc = 0.7970`, `MacroRec = 0.6742`, `Score = 0.7602` | Oracle `Acc = 0.8091`（嚴格全管線含漏檢 `Acc = 0.7310`, `Score = 0.7017`）
