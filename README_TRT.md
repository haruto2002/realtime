# P2PNet TensorRT 仕様

P2PNet 群衆カウントモデルを TensorRT FP16 で推論するパイプラインの仕様書です。

## 概要

```
[uint8 BGR frame]
    → GPU前処理 (resize + normalize)
    → TensorRT engine (VGG16_bn + slim FPN + heads + softmax)
    → GPU後処理 (threshold + 座標スケール)
    → np.ndarray (N, 3)  [x, y, score]
```

PyTorch 版 (`processor.detector.p2pnet.P2PNetDetector`) と同じ前後処理・同じ検出結果を目指す設計です。

## 環境要件

| 項目 | 要件 |
|---|---|
| GPU | CUDA 対応 NVIDIA GPU（検証: RTX A6000） |
| TensorRT | `tensorrt-cu12==10.13.*`（CUDA 12 系ドライバ向け） |
| PyTorch | 2.12 + cu126 |
| TRT API | TensorRT >= 8.5（name-based I/O API / `execute_async_v3`） |
| pycuda | **不要**（torch CUDA tensor を I/O バッファに使用） |

インストール（GPU マシン上）:

```bash
uv pip install tensorrt-cu12==10.13.*
```

## ファイル構成

| ファイル | 役割 |
|---|---|
| `export_p2pnet_onnx.py` | PyTorch → ONNX 変換 |
| `build_p2pnet_engine.py` | ONNX → TRT engine ビルド |
| `processor/detector/p2pnet_trt.py` | 推論クラス `P2PNetTRTDetector` |
| `processor/modules/detector/p2pnet/network/p2pnet.py` | モデル本体 + `forward_inference` |
| `weights/p2pnet/cutout.pth` | 学習済み重み |
| `weights/p2pnet/cutout_8k.onnx` | 8K 用 ONNX |
| `weights/p2pnet/cutout_8k.engine` | 8K 用 TRT engine |
| `debug_trt.py` | スモークテスト / ベンチ |
| `validate_trt.py` | PyTorch vs TRT 精度比較 |
| `bench_p2pnet_trt.py` | 段階別ベンチマーク |

## モデルグラフ仕様（ONNX / TRT）

### 固定形状（resolution-locked）

engine は **export 時の解像度専用** です。別解像度を使う場合は ONNX + engine の作り直しが必要です。

### 解像度の決め方

```python
resize_h = img_size[0] // 128 * 128
resize_w = img_size[1] // 128 * 128
```

例（8K）:

- 入力フレーム: `(4320, 7680)` H×W
- モデル入力: `(4224, 7680)` — 128 の倍数に切り下げ

### I/O テンソル

| 名前 | shape | dtype | 内容 |
|---|---|---|---|
| `input` | `(1, 3, H, W)` | float32 | ImageNet 正規化済み RGB |
| `scores` | `(1, N)` | float32 | 人物クラス確率（softmax 済み） |
| `points` | `(1, N, 2)` | float32 | リサイズ空間での (x, y) |

8K の場合: `N = 2,027,520`（stride 8, row=2, line=2 → アンカー 4 点/セル）

### グラフ内最適化

TRT グラフに含まれる最適化:

1. **FPN dead branch 削除** (`forward_inference`)
   - P3 分支（`P3_1`, `P3_2` 等）をスキップ
   - P5_2 をスキップ（P4 計算に不要）
   - head が使う P4 のみ計算

2. **アンカー点の bake**
   - export 時に `(1, N, 2)` を定数として焼き込み
   - 推論時の numpy 再生成なし

3. **softmax をグラフ内で実行**
   - 出力 `scores` は `[..., 1]`（人物クラス）の確率

**グラフ外**（Python/GPU 後処理）:

- threshold フィルタ
- 座標の raw image 空間へのスケール

## ビルド手順

### 1. ONNX export

```bash
uv run python export_p2pnet_onnx.py \
    --cfg processor/modules/detector/p2pnet/conf/p2p.yaml \
    --weight weights/p2pnet/cutout.pth \
    --img-size 4320 7680 \
    --out weights/p2pnet/cutout_8k.onnx \
    --device cpu
```

> 8K の FP32 トレースは GPU メモリ不足になりやすいため `--device cpu` を推奨します。

### 2. TRT engine ビルド

```bash
uv run python build_p2pnet_engine.py \
    --onnx weights/p2pnet/cutout_8k.onnx \
    --engine weights/p2pnet/cutout_8k.engine \
    --fp16 \
    --workspace-gb 16
```

- FP16 有効
- ビルド時間: 8K で約 7〜8 分
- engine サイズ: 約 46 MB

## 推論 API

```python
from processor.detector.p2pnet_trt import P2PNetTRTDetector

detector = P2PNetTRTDetector(
    engine_path="weights/p2pnet/cutout_8k.engine",
    device="cuda:0",
    threshold=0.5,
    img_size=[4320, 7680],  # export 時と同じ raw 解像度
)

dets = detector.infer(frame)  # frame: np.uint8 BGR (H, W, 3)
# dets: (N, 3) float32 — [x, y, score] in raw image coords
```

### 前処理（GPU）

1. `uint8 HWC BGR` → GPU 転送
2. BGR → RGB
3. `F.interpolate(mode="area")` で `resize_size` にリサイズ
4. ImageNet 正規化（mean/std）

### 推論（TRT）

- torch CUDA tensor を I/O バッファとして使用
- `execute_async_v3` + 専用 CUDA stream

### 後処理（GPU → CPU）

1. `scores > threshold` でフィルタ（約 200 万点 → 数十〜数百点）
2. 座標を raw image サイズにスケール
3. 生存点のみ CPU に転送

## 性能（8K / RTX A6000 / FP16）

| 段階 | 時間 |
|---|---|
| 前処理 | ~44 ms |
| TRT 推論 | ~207 ms |
| 後処理 | ~0.2 ms |
| **合計** | **~251 ms（約 4.0 FPS）** |

参考比較（同条件 8K）:

| 経路 | 合計 |
|---|---|
| PyTorch FP16（最適化前） | ~686 ms |
| PyTorch FP16（前処理 GPU 化後） | ~327 ms |
| **TRT FP16（B 最適化）** | **~251 ms** |

## 精度

8K 実画像（`hd_demo.jpg` を 8K に upscale）での検証:

| 指標 | 結果 |
|---|---|
| 検出数 | PyTorch 43 = TRT 43 |
| 位置一致（3px 以内） | 40/43（93%） |
| 差分の原因 | FP16 丸め誤差 |

## 制約・注意事項

1. **解像度固定**: `img_size` を変えたら ONNX + engine を再ビルド
2. **batch size = 1 固定**
3. **重みファイル**: `cutout.pth` + `p2p.yaml`（vgg16_bn, row=2, line=2）
4. **入力フレームサイズ**: `img_size` と一致させる（8K engine に 8K フレームを渡す）
5. **学習用 `forward()` は変更なし**: TRT 用は `forward_inference()` のみ slim 化
6. **TopK グラフ内フィルタは不採用**: 200 万点 TopK は TRT 上で逆に遅くなるため、threshold は後処理で実施

## 再ビルドが必要なケース

| 変更内容 | 再ビルド |
|---|---|
| カメラ解像度の変更 | 必要 |
| 重みファイル（`.pth`）の更新 | 必要 |
| threshold 変更 | **不要**（`P2PNetTRTDetector(threshold=...)` で変更可） |
| FP32 engine が必要 | `--fp16` なしで rebuild |

## クイックスタート

```bash
# 1. export
uv run python export_p2pnet_onnx.py \
    --img-size 4320 7680 \
    --out weights/p2pnet/cutout_8k.onnx --device cpu

# 2. build
uv run python build_p2pnet_engine.py --fp16 --workspace-gb 16

# 3. 検証
uv run python validate_trt.py --img-size 4320 7680

# 4. ベンチ
uv run python debug_trt.py
```


#memo

uv run validate_trt.py --engine weights/p2pnet/cutout_8k.engine

uv run validate_trt.py --engine weights/p2pnet/cutout_8k_fused.engine

uv run validate_trt.py --engine weights/p2pnet/cutout_8k_int8.engine
