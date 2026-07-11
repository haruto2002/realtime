# 混雑状況把握システム（マルチカメラ、リアルタイム）

## 環境構築

uv venv --system-site-packages

## 実行方法 
### Terminal1(brocker):
インストール

```
sudo apt update
sudo apt install -y mosquitto mosquitto-clients

sudo tee /etc/mosquitto/conf.d/default.conf > /dev/null << 'EOF'
listener 1883
allow_anonymous true
EOF

sudo systemctl enable mosquitto
sudo systemctl restart mosquitto

sudo ss -ltnp | grep 1883
# 0.0.0.0:1883 が出ればOK
```

```
mosquitto -v
```
or
```
mosquitto -v -c mosquitto.conf
```
edge.yamlとaggregation.yamlで broker_host: 192.168.0.100 に指定　＋　mosquitto.confも合わせる

### Terminal2(subscriber): 
```
uv run python run.py --cfg pipeline/config/edge.yaml
```
※複数PCから叩く想定

### Terminal3(publisher)
```
uv run python run.py --cfg pipeline_jetson/config/edge.yaml
```

## 概要

複数カメラの映像をリアルタイムに解析し、群衆の混雑状況を1枚のマップ上に統合表示するシステム。
処理は2段階に分かれており、MQTT（mosquitto ブローカ）を介して連携する。

- **エッジ側（カメラごとのPC）**: 各カメラ映像を読み込み、人物検出 → 追跡（MOT）を行い、
  検出した各物体の位置・IDを MQTT で配信する。
- **集約側（集約PC）**: 全カメラの配信結果を購読・時刻同期し、共通マップ上に軌跡・混雑度
  （リスクスコア）ヒートマップ・グラフ・注目領域を描画してダッシュボード表示する。

処理パイプラインは Hydra / OmegaConf による設定ファイル（YAML）で組み立てられ、
`run.py` に設定ファイルを渡すだけで起動できる（設定内の `_target_` でクラスを差し替え可能）。

### データの流れ

エッジ側はフレームIDとタイムスタンプ付きで物体リストを JSON 化して `camera/<camera_id>` トピックへ publish し、
集約側は `camera/+` を購読してタイムスタンプ単位で全カメラ分が揃ったら可視化する。

### ディレクトリ構造と役割

```
realtime/
├── run.py                  エントリポイント。--cfg で渡した YAML を instantiate して app.run()
├── pyproject.toml          依存パッケージ・プロジェクト定義（uv 管理）
├── pipeline/               アプリ全体のオーケストレーション層
│   ├── edge_app.py         エッジ側アプリ。reader/worker/displayer/publisher を起動・停止
│   ├── aggregation_app.py  集約側アプリ。subscriber/displayer を起動・停止
│   ├── config/
│   │   ├── edge.yaml        エッジ側パイプライン構成（入力ソース・検出器・追跡器・配信先など）
│   │   └── aggregation.yaml 集約側パイプライン構成（購読・同期・ダッシュボード設定）
│   └── components/
│       ├── edge/           エッジ側の各処理コンポーネント
│       │   ├── reader.py     FFmpeg で RTSP/動画を読み込みフレームをキューに供給
│       │   ├── processor.py  MotProcessor: 検出→追跡→描画→配信を回すワーカ
│       │   ├── publisher.py  追跡結果を MQTT へ publish
│       │   ├── displayer.py  処理結果フレームの表示・FPS 計測
│       │   └── timer.py      各処理段のタイムスタンプ記録・集計（性能計測）
│       └── aggregation/    集約側の各処理コンポーネント
│           ├── subscriber.py 各カメラの結果を MQTT 購読しタイムスタンプでバッファリング
│           └── displayer.py  全カメラ分が揃ったフレームを時刻同期して Dashboard へ渡し描画
│
├── processor/              検出・追跡アルゴリズムの実装層（pipeline から利用される）
│   ├── components.py       Detector / Tracker ラッパ（分割推論・結果マージ・描画の共通I/F）
│   ├── detector/           検出器の実装
│   │   ├── p2pnet.py        P2PNet（点群ベースの群衆人数カウント/位置推定）
│   │   ├── yolo26.py        YOLO（バウンディングボックス検出）
│   │   └── deimv2.py        DEIMv2（DETR系検出器）
│   ├── tracker/            追跡器の実装
│   │   ├── point_bytetrack.py 点ベースの ByteTrack（P2PNet 出力向け）
│   │   └── bytetrack.py       通常の ByteTrack（bbox 向け）
│   ├── modules/           上記検出/追跡の外部実装本体（DEIMv2, p2pnet, bytetrack 等）
│   └── config/            検出器・追跡器ごとの設定 YAML
│
├── vis_tool/               集約側の可視化（ダッシュボード）ツール
│   ├── dashboard.py        Dashboard: 軌跡/リスクヒートマップ/グラフ/注目領域を統合生成
│   ├── components/
│   │   ├── trajectory.py    マップ座標変換・軌跡描画（MapDisplayer / MapConfig）
│   │   ├── risk.py          混雑リスクスコア（CrowdRiskScore）の算出
│   │   ├── risk_vis.py      リスクスコアのヒートマップ描画
│   │   ├── focus.py         注目領域（混雑ホットスポット）の選定・描画
│   │   ├── graph.py         時系列グラフ生成
│   │   └── utils.py         トラックデータ整形・マップ設定読み込み
│   └── map_data/           会場マップ画像・場所ごとの座標変換設定・描画スタイル
│
├── weights/                学習済みモデルの重み（p2pnet / yolo26 / deimv2）
├── samples/                動作確認用のサンプル映像・画像・ラベル
├── received_synced_data/   集約側で受信・時刻同期済みのデータ（JSON、オフライン再生用）
└── tmp/                    ダッシュボードの出力画像など一時生成物
```

## TRT化

4K input

```
uv run python trt_scripts/export_p2pnet_onnx.py --img-size 2160 3840 --fuse-preprocess --out weights/p2pnet/cutout_4k_fused.onnx --device cpu

uv run python trt_scripts/build_p2pnet_engine.py \
    --onnx weights/p2pnet/cutout_4k_fused.onnx \
    --engine weights/p2pnet/cutout_4k_fused.engine \
    --fp16 \
    --workspace-gb 16

uv run python trt_scripts/bench_p2pnet_trt.py --engine weights/p2pnet/cutout_4k_fused.engine --input_img_size 2160 3840

uv run python trt_scripts/bench_p2pnet_ckpt.py --input_img_size 2160 3840
```

FHD input
```
uv run python trt_scripts/export_p2pnet_onnx.py --img-size 1080 1920 --fuse-preprocess --out weights/p2pnet/cutout_fhd_fused.onnx --device cpu

uv run python trt_scripts/build_p2pnet_engine.py \
    --onnx weights/p2pnet/cutout_fhd_fused.onnx \
    --engine weights/p2pnet/cutout_fhd_fused.engine \
    --fp16 \
    --workspace-gb 16

uv run python trt_scripts/bench_p2pnet_trt.py --engine weights/p2pnet/cutout_fhd_fused.engine --input_img_size 1080 1920

uv run python trt_scripts/bench_p2pnet_ckpt.py --input_img_size 1080 1920
```

## GStreamerでもカメラ接続確認
カメラ設定を確認　-> <ユーザー名>:<パスワード>@<IPアドレス>:554
例）soirt:Aist-Rwdc@192.168.0.11:554 の場合
```
gst-launch-1.0 -v \
  rtspsrc location='rtsp://soirt:Aist-Rwdc@192.168.0.11:554/ONVIF/MediaInput?profile=def_profile1' \
  protocols=tcp latency=0 ! \
  rtph265depay ! h265parse ! nvv4l2decoder ! \
  nvvidconv ! xvimagesink sync=false
```