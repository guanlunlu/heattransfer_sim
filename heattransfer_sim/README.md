# PCB 薄板發熱模型 — PhysicsNeMo PINO 模擬

以一塊方形薄板（假想 PCB）為對象，用 PINO（Physics-Informed FNO）學習
「操作條件 → 全板溫度場」的算子映射。訓練完成後，改變任何模擬參數都
**不需重新訓練**，一次前向傳播（毫秒級）即可得到整張溫度場。

## 模擬參數（使用者輸入）

| 參數 | 說明 | 進入模型的方式 |
| --- | --- | --- |
| 板尺寸 `lx, ly` | 板長寬 [m] | 常數通道（正規化後 broadcast 成整張圖） |
| 發熱功率 `power` | 總功耗 [W]，依晶片布局分配 | 功率密度圖 q'' 通道（核心輸入） |
| 環境溫度 `tamb` | [°C] | 不直接進網路：僅透過輻射線性化影響 h 通道，輸出時 T = T_amb + θ |
| 氣流流速 `airflow` | [m/s] | 換算成 h_conv，與 h_rad 合成空間分布的 h(x,y) 通道 |

## 物理模型

2D 穩態薄板熱傳（fin equation），雙面對流 + 輻射散熱、板邊絕熱：

```
k_eff · t · ∇²θ − 2h(x,y)·θ + q'' = 0,   θ = T − T_amb
h(x,y) = h_conv + h_rad(x,y)
```

- `h_conv` 由氣流速度經平板 Nu 關聯式（層流 0.664·Re^0.5·Pr^(1/3)，混合流 0.037·Re^0.8−871）換算，並以自然對流 h=5 W/m²K 為下限。
- `h_rad` 為表面輻射在局部溫度線性化的等效係數 `ε·σ·(Ts+Ta)(Ts²+Ta²)`（預設 ε=0.9，熱點處較強）。因 h_rad 依賴未知溫度，求解採 Picard 定點迭代（解 → 更新 h_rad → 再解，3 次收斂）；推論時同樣透過網路本身迭代。
- 物理常數與正規化基準統一定義在 [script/heat_solver.py](script/heat_solver.py)。

## 使用流程（在 physicsnemo:25.06 container 內，`/workspace` 下執行）

```bash
# 0. 進入 container
./run_docker.sh

# 1. 生成範例 CAD（STL + 布局 JSON）
python heattransfer_sim/script/generate_pcb_cad.py

# 2. 生成訓練資料（隨機取樣參數 → FD 求解 ground truth → HDF5）
python heattransfer_sim/script/generate_dataset.py --n-train 512 --n-val 64

# 3. 訓練 PINO（data loss + PDE residual loss）
python heattransfer_sim/script/train_pino.py --max-epochs 100

# 4. 推論：給定四個模擬參數（可加 --emissivity），網路定點迭代 2-3 次輸出整張溫度場
python heattransfer_sim/script/infer.py --name demo \
    --lx 0.15 --ly 0.15 --power 10 --tamb 25 --airflow 1.0 \
    --layout heattransfer_sim/cad/pcb_layout.json --compare-fd
```

## 目錄與資料輸出規劃

```
heattransfer_sim/
├── script/                     # 所有腳本
├── cad/                        # CAD 輸出
│   ├── pcb.stl                 #   板+晶片幾何（可導入 CAD/切片檢視）
│   └── pcb_layout.json         #   布局參數（infer.py 直接讀取，保證幾何一致）
├── data/                       # 訓練資料（HDF5）
│   ├── train.hdf5              #   invar (N,4,128,128) / outvar (N,1,128,128) / params (N,6)
│   └── validation.hdf5         #   attrs 內含正規化常數 q_ref/h_ref/l_ref/theta_ref
├── outputs/                    # 訓練產物
│   ├── checkpoints/            #   physicsnemo save_checkpoint（.mdlus，可續訓/部署）
│   └── plots/                  #   每 epoch 驗證圖（truth / prediction / error）
└── results/<case-name>/        # 推論輸出（每個 what-if case 一個資料夾）
    ├── temperature.png         #   溫度場熱圖（°C，物理座標軸）
    ├── temperature.npz         #   T、θ、q''、x/y 座標原始陣列（後處理用）
    ├── temperature.csv         #   (x, y, T) 平面表格（Excel 可開）
    ├── temperature.vtk         #   Legacy VTK，ParaView 直接開
    └── case.json               #   輸入參數 + 摘要（max T、熱點座標、與 FD 誤差）
```

### HDF5 資料結構（`data/*.hdf5`）

| dataset | shape | 內容 |
| --- | --- | --- |
| `invar` | (N, 4, 128, 128) | 正規化輸入通道 [q'', h, lx, ly] |
| `outvar` | (N, 1, 128, 128) | 正規化溫升 θ/θ_ref |
| `params` | (N, 6) | 物理量 [lx, ly, thickness, k_eff, h, t_ambient]（訓練時算 PDE residual 用） |

## 後續擴充路線

1. **批次 what-if 掃描**：迴圈呼叫 `infer.py` 不同功率/風速組合，彙整各 case 的 `case.json` 成一張 max-T 對照表（設計裕度分析）。
2. **零樣本超解析度**：FNO 具解析度不變性，推論時可將輸入 rasterize 到 256×256 以上直接得到更細的溫度場。
3. **升級到多層/3D**：把單層 q'' 改成頂/底層兩通道，或改用 3D FNO；幾何再複雜（不規則外形、開孔）則轉向 MeshGraphNet（見 [../documentation/survey.md](../documentation/survey.md) 方案 1）。
4. **降低資料依賴**：目前 data + physics 混合訓練；資料生成成本高時可調高 `--physics-weight`、減少樣本數，往純 PINO 靠攏。
