# PCB 薄板發熱模擬 — PINO 開發規劃書

本文件記錄以 NVIDIA PhysicsNeMo PINO（Physics-Informed FNO）建立 PCB 發熱模型的完整規劃：物理建模、資料管線、訓練策略、輸出規劃，以及後續導入實驗資料的路線。選型依據見 [survey.md](survey.md)（方案 2：PINO）。

程式碼位於 [heattransfer_sim/](../heattransfer_sim/)，執行環境為 `nvcr.io/nvidia/physicsnemo/physicsnemo:25.06` container（[run_docker.sh](../run_docker.sh)，repo 掛載於 `/workspace`）。

---

## 一、目標與方法

以一塊方形薄板（假想 PCB）為對象，訓練一個算子網路學習：

```
操作條件（板尺寸、晶片布局功耗、環境溫度、氣流速度） → 全板溫度場 T(x, y)
```

訓練完成後，改變任何模擬參數皆**不需重新訓練**，一次前向傳播（毫秒級）即可輸出整張溫度場，取代秒級～分鐘級的傳統數值求解，支撐大量 what-if 布局／功耗掃描。

## 二、物理模型

2D 穩態薄板熱傳（fin equation），雙面對流 + 輻射散熱、板邊絕熱：

```
k_eff · t · ∇²θ − 2h(x,y)·θ + q'' = 0,    θ = T − T_amb
h(x,y) = h_conv + h_rad(x,y)
```

| 符號 | 意義 | 預設值 |
| --- | --- | --- |
| `k_eff` | PCB 等效面內導熱係數 | 15 W/(m·K)（FR4 + 銅箔） |
| `t` | 板厚 | 1.6 mm |
| `h_conv` | 對流換熱係數 | 由氣流速度經關聯式換算 |
| `h_rad` | 輻射等效換熱係數（空間分布） | ε = 0.9，於局部溫度線性化 |
| `q''` | 功率密度圖 | 由晶片布局 rasterize |

**氣流速度 → h_conv 的換算**採平板平均 Nu 關聯式：

- 層流（Re < 5×10⁵）：`Nu = 0.664·Re^0.5·Pr^(1/3)`
- 混合／湍流：`Nu = (0.037·Re^0.8 − 871)·Pr^(1/3)`
- 下限：自然對流 h = 5 W/(m²·K)（風速為 0 時接手）

**輻射散熱**：q_rad = εσ(Ts⁴ − Ta⁴) 在局部表面溫度線性化為 `h_rad = εσ(Ts+Ta)(Ts²+Ta²)`。在典型工作溫度（板面 ~80 °C、環境 25 °C）h_rad ≈ 6–7 W/(m²·K)，與低速強制對流同量級，不可忽略。因 h_rad 依賴未知溫度，FD 求解採 Picard 定點迭代（解 → 更新 h_rad 圖 → 再解，3 次收斂至 mK 級）；**推論時透過網路本身做同樣的定點迭代**（預測 θ → 更新 h 通道 → 再預測，2–3 次前向傳播仍為毫秒級）。10 W 範例 case 加入輻射後最高溫由 97.6 °C 降至 83.1 °C。

物理常數與正規化基準（`Q_REF`、`H_REF`、`L_REF`、`THETA_REF`、`GRID_N=128`）統一定義於 [heat_solver.py](../heattransfer_sim/script/heat_solver.py)，所有腳本共用，保證一致性。

## 三、四個模擬參數如何進入模型

| 使用者參數 | 進入模型的方式 |
| --- | --- |
| 板尺寸 `lx, ly` | 正規化後 broadcast 成常數輸入通道；PDE residual 的網格間距 dx = lx/(N−1) 也隨之縮放 |
| 發熱功率 `power` | 依晶片布局 rasterize 成功率密度圖 q''（FNO 的核心輸入「圖像」） |
| 氣流速度 `airflow` | 經 Nu 關聯式換算成 h_conv，與 h_rad 合成 h(x,y) 通道 |
| 環境溫度 `tamb` | **不作為直接輸入**：只透過 h_rad 的線性化間接進入 h 通道；輸出時 T = T_amb + θ 加回 |

網路 I/O：輸入 `(B, 4, 128, 128)` = 正規化 `[q'', h(x,y), lx, ly]`；輸出 `(B, 1, 128, 128)` = 正規化溫升 θ。physics loss 中的 h 直接取自輸入通道，與 FD ground truth 求解的方程完全一致。

## 四、管線與腳本

```
1. generate_pcb_cad.py    參數化生成 STL + pcb_layout.json（CAD 與熱模型共用同一布局定義）
2. generate_dataset.py    隨機取樣參數空間 → FD（Picard 含輻射）求解 ground truth → HDF5
3. train_pino.py          PhysicsNeMo FNO + data loss + PDE residual loss
4. infer.py               給定四參數（+ 可選 --emissivity）→ 網路定點迭代 2–3 次 → PNG / NPZ / CSV / VTK / JSON
```

### 訓練資料生成（`generate_dataset.py`）

每個樣本隨機抽一組條件：板尺寸 0.08–0.25 m、總功率 1–30 W（Dirichlet 分配給 1–4 顆隨機位置/大小的晶片）、環境溫度 15–45 °C、風速 0–5 m/s。隨機布局迫使網路學習「任意位置熱源如何擴散」的通用規律，而非背下固定布局——這是改布局不需重訓的關鍵。

Ground truth 為**有限差分數值解**（非解析解）：128×128 網格、五點差分、鏡像 ghost node 處理絕熱邊界，`scipy.sparse.linalg.spsolve` 求解 16,384 個未知數；外層以 Picard 迭代更新輻射 h_rad 圖（3 次收斂至 mK 級）。已驗證：功率沉積精確、穩態能量守恆（含輻射）誤差 <1%、FD 解代入 physics residual 為機器精度零、`emissivity=0` 時與純對流模型完全一致。

到了真實 PCB（3D、多層、複雜幾何），這一步替換為 Ansys/Flotherm 導出的模擬結果，管線其他部分不變。

### HDF5 資料結構（`data/*.hdf5`）

| dataset | shape | 內容 |
| --- | --- | --- |
| `invar` | (N, 4, 128, 128) | 正規化輸入通道 [q'', h(x,y), lx, ly]；h 為對流 + 輻射線性化的空間分布圖 |
| `outvar` | (N, 1, 128, 128) | 正規化溫升 θ/θ_ref |
| `params` | (N, 6) | 物理量 [lx, ly, thickness, k_eff, h_mean, t_ambient]；residual 的尺度重建用（h 本身取自 invar 通道，h_mean 僅供記錄） |
| attrs | — | 正規化常數 q_ref / h_ref / l_ref / theta_ref |

### 訓練（`train_pino.py`）

- 模型：`physicsnemo.models.fno.FNO`（4 層 spectral layers、16 modes、latent 32），結構仿官方 `darcy_physics_informed` 範例
- Loss：`loss_data (MSE) + physics_weight × loss_pde (L1)`
  - `loss_pde` 以有限差分在網路輸出上計算 `k·t·∇²θ − 2h(x,y)·θ + q''` 的殘差（逐樣本 dx/dy，因板尺寸可變；h 取自輸入通道，含輻射），除以 Q_REF 使其 O(1)
- Adam + ExponentialLR，每 epoch 存 checkpoint 與驗證圖（truth / prediction / error 三聯圖）

### 執行指令（container 內，`/workspace` 下）

```bash
python heattransfer_sim/script/generate_pcb_cad.py
python heattransfer_sim/script/generate_dataset.py --n-train 512 --n-val 64
python heattransfer_sim/script/train_pino.py --max-epochs 100
python heattransfer_sim/script/infer.py --name demo --lx 0.15 --ly 0.15 \
    --power 10 --tamb 25 --airflow 1.0 \
    --layout heattransfer_sim/cad/pcb_layout.json --compare-fd
```

建議先以小規模（`--n-train 64 --max-epochs 5`）跑通整條管線再放大。

> **注意**：物理模型變更（如 2026-07 加入輻射散熱）等同改了方程，舊資料集與舊 checkpoint 不可沿用，必須重新生成資料並重新訓練；FD 求解器與 physics loss 由 `heat_solver.py` 單一來源定義，兩者自動保持一致。

## 五、資料輸出規劃

```
heattransfer_sim/
├── cad/                        # CAD：pcb.stl + pcb_layout.json
├── data/                       # 訓練資料：train.hdf5 / validation.hdf5
├── outputs/
│   ├── checkpoints/            # physicsnemo checkpoint（.mdlus，可續訓/部署）
│   └── plots/                  # 每 epoch 驗證三聯圖
└── results/<case-name>/        # 每個 what-if case 一個資料夾
    ├── temperature.png         # 溫度場熱圖（°C，物理座標軸）
    ├── temperature.npz         # T、θ、q''、x/y 原始陣列（後處理用）
    ├── temperature.csv         # (x, y, T) 平面表格
    ├── temperature.vtk         # Legacy VTK（ParaView 直接開）
    └── case.json               # 輸入參數 + 摘要（max T、熱點座標、--compare-fd 時附 FD 誤差）
```

## 六、實驗資料導入規劃

網路不在乎答案來自 FD 或量測，整理成同樣的 `(輸入通道, 溫度場)` 配對即可混入訓練：

**資料形態與前處理**

- **紅外熱像儀（全場）**：影像對齊板框 → resample 到 128×128 → 減 T_amb 得 θ → 正規化後直接沿用現有 HDF5 格式，訓練腳本零修改。
- **熱電偶（稀疏點）**：HDF5 增加 `mask` dataset（有量測的像素為 1），data loss 改 masked MSE：`((pred − outvar)² · mask).sum() / mask.sum()`。FD 樣本 mask 全 1，兩種資料可混在同一 dataloader。
- **Metadata 必須齊全**：當次總功耗、各元件功率分配、環境溫度、風速——缺任一項就無法重建輸入通道，該筆資料作廢。

**訓練策略**

1. **預訓練 + 微調**，而非直接混訓：實驗資料通常僅數十筆，會被數百筆 FD 資料淹沒。先以 FD 資料訓練至收斂，再以實驗資料低 LR 微調（或給實驗樣本較高 loss 權重）。
2. **Physics loss 與實驗資料的衝突是有意義的訊號**：簡化 PDE 仍未涵蓋接觸熱阻、非均勻銅箔、晶片本體熱阻等效應（輻射已於 2026-07 納入模型），實驗資料不會完全滿足方程。處理方式：實驗樣本調低或關閉 physics weight，physics loss 僅對 FD 樣本全額生效（作為插值區域的正則化）。若微調後網路系統性偏離 FD 解，該偏差即指出簡化模型失真處（最常見為 h 與 k_eff 估偏，可順勢做參數校正）。

**待實作項目**：`train_pino.py` 的 mask 支援與微調模式（載入 checkpoint、低 LR、逐樣本 physics weight）；`import_experiment.py`（熱像儀 CSV/影像 → HDF5）。

## 七、後續擴充路線

1. **批次 what-if 掃描**：迴圈呼叫 `infer.py` 掃功率×風速組合，彙整各 case 的 `case.json` 成 max-T 對照表（設計裕度分析）。
2. **零樣本超解析度**：FNO 具解析度不變性，推論時輸入可 rasterize 到 256×256 以上直接得到更細溫度場。
3. **升級 3D／多層**：頂/底層功耗改為兩通道，或改用 3D FNO；幾何複雜化（不規則外形、開孔、散熱片）則轉向 MeshGraphNet（survey.md 方案 1），ground truth 改由 CAE 軟體提供。
4. **降低資料依賴**：資料生成成本高時可調高 `--physics-weight`、減少樣本數，往純 PINO 靠攏。
