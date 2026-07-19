# miru2026

横浜花火 8K マルチカメラ向けの **edge → sync → visualize** パイプライン。

リポジトリルート (`realtime/`) を cwd にして実行する。

```text
edge (per camera)  →  sync (run_sync)  →  visualize (run_vis)
     edge_results/         data/tmp_synced/      data/tmp_vis/
```

カメラ place: `Kokusaibashi` / `WorldPorters` / `Chosha` / `Akarenga`

---

## ディレクトリ

| パス | 役割 |
|------|------|
| `run_edge.py` | 1 カメラの検出・追跡 |
| `run_sync.py` | 複数カメラ結果の時刻同期 JSON 作成 |
| `run_vis.py` | 可視化オーケストレータ（parts → dashboard → video） |
| `config/edge/` | edge 用 Hydra/YAML |
| `config/sync/` | `run_sync.py` 用パイプライン設定 |
| `config/visualize/` | `run_vis.py` 用パイプライン設定 |
| `vis_tool/` | 可視化実装と描画スタイル YAML |
| `vis_tool/config/` | agg / edge_vis / dashboard の見た目設定 |
| `scripts/edge/` | SLURM / bash 起動スクリプト |
| `scripts/sync/` | 同期起動スクリプト |
| `scripts/visualize/` | 可視化起動スクリプト |
| `data/tmp_synced/` | 同期済み JSON（`{unix_ts}.json`） |
| `data/tmp_vis/` | 可視化出力（`frames/` + `video.mp4`） |
| `edge_results/` | `run_edge` の生出力・ログ |
| `timestamp_data/` | place ごとのフレーム時刻対応 |

---

## 1. Edge

1 カメラ分の処理:

```bash
sbatch miru2026/scripts/edge/run_edge.sh Kokusaibashi
# または
bash miru2026/scripts/edge/run_edge.sh Kokusaibashi
```

2 GPU で 2 place 並列:

```bash
sbatch miru2026/scripts/edge/run_edge_on_two_gpu.sh Kokusaibashi WorldPorters
```

中身はおおよそ次のとおり（設定は `config/edge/edge_trt.yaml`）:

```bash
uv run python miru2026/run_edge.py \
  --cfg miru2026/config/edge/edge_trt.yaml \
  --video_dir /tsukuba-nas0/member/data/firework/yokohama/2025_0804_Yokohama/8K/${place} \
  --results_save_dir miru2026/edge_results/${place} \
  --log_save_path miru2026/edge_results/${place}.log
```

進捗確認: `miru2026/edge_results/check_progress.sh`

---

## 2. Sync（時刻同期）

設定ファイル駆動。既定は [`config/sync/tmp.yaml`](config/sync/tmp.yaml)。

```bash
sbatch miru2026/scripts/sync/run_sync.sh
# または
bash miru2026/scripts/sync/run_sync.sh
# または
uv run python miru2026/run_sync.py --config miru2026/config/sync/tmp.yaml
```

各 place の edge 結果と `timestamp_dir/{place}.json` から、指定時間帯を揃えた JSON を `output_dir`（既定 `data/tmp_synced/`）に書く。

| キー | 意味 |
|------|------|
| `edge_result_root_dir` | place ごとの edge 結果ルート |
| `timestamp_dir` | place ごとの時刻 JSON |
| `start_timestamp` / `end_timestamp` | 同期範囲（`YYYY-MM-DD HH:MM:SS`） |
| `sync_freq_sec` | 同期間隔（秒） |
| `buffer_num` | 軌跡バッファ長 |
| `output_dir` | 出力先 |
| `remove_existing_output` | `true` なら既存 `output_dir` を削除してから書き込み |
| `num_workers` | 索引・フレームパースのプロセス数（`null` で `os.cpu_count()`） |
| `compact_json` | `true` なら indent なし JSON（`run_sync_faster.py`） |
| `places` | 対象カメラ名リスト |
| `video_root` | 元動画ルート（`{video_root}/{place}/*.MOV`） |

高速版（索引 + 必要窓のみパース + place 並列）:

```bash
uv run python miru2026/run_sync_faster.py --config miru2026/config/sync/tmp.yaml
```


各 JSON は place キーごとに `video_path` / `frame_num` / `frames` を持つ。ある時刻に欠ける place があってもファイルは書かれる（可視化側でプレースホルダー補完）。

---

## 3. Visualize

設定ファイル駆動。既定は [`config/visualize/tmp.yaml`](config/visualize/tmp.yaml)。

```bash
sbatch miru2026/scripts/visualize/run_vis.sh
# または
bash miru2026/scripts/visualize/run_vis.sh
# または
uv run python miru2026/run_vis.py --config miru2026/config/visualize/tmp.yaml
```

### 処理の流れ

1. **edge parts** — sync ポインタから `edge_{place}` を保存  
2. **agg parts** — `trajectory_base` / `heatmap_base_*` / `crs_*.npy` / `metrics.json`（timestamp 並列可）  
3. **graph parts** — metrics 系列から `graph_{place}`（時系列直列）  
4. **focus parts** — crs 累積から `trajectory_img` / `heatmap_img_*` / `topXX`  
5. **dashboard** — parts を 1 枚の `frames/{ts}/dashboard.jpg` に合成  
6. **video** — dashboard 列から `video.mp4` を作成  

`edge_parts_generation` または `agg_parts_generation` が true のときだけ、再実行前に `save_root_dir/frames` をクリアする（graph/focus 単独再実行を壊さない）。

### パイプライン設定（`config/visualize/*.yaml`）

| キー | 意味 |
|------|------|
| `edge_parts_generation` / `agg_parts_generation` / `graph_parts_generation` / `focus_parts_generation` / `dashboard_generation` / `video_generation` | 各段の ON/OFF |
| `synced_data_dir` | 同期データディレクトリ |
| `save_root_dir` | 可視化出力ルート |
| `agg_config_path` | 軌跡・リスク・focus など |
| `edge_config_path` | カメラ画像上の描画 |
| `dashboard_config_path` | ダッシュボードレイアウト |
| `num_samples` | 先頭 N 件のみ（`null` で全件） |
| `edge_parts_workers` / `agg_parts_workers` | 並列ワーカー数 |
| `video.fps` / `video.scale` | 動画出力 |

### 描画スタイル（`vis_tool/config/`）

| ファイル | 内容 |
|----------|------|
| `agg_vis_config.yaml` | map・リスク・heatmap・focus（`top_k` / `update_frequency` など） |
| `edge_vis_config.yaml` | edge 画像の scale・線幅 |
| `dashboard_config.yaml` | gap・`edge_h`・左右レイアウト・`top_k` |

focus の topK は **現フレームに存在する place** だけを候補にする（欠損 place は選択対象外）。

段階だけ個別に回す場合:

```bash
uv run python miru2026/vis_tool/vis_create_edge_parts.py --num_samples 10
uv run python miru2026/vis_tool/vis_create_agg_parts.py --num_samples 10
uv run python miru2026/vis_tool/vis_create_graph_parts.py --num_samples 10
uv run python miru2026/vis_tool/vis_create_focus_parts.py --num_samples 10
uv run python miru2026/vis_tool/vis_create_dashboard.py
uv run python miru2026/vis_tool/vis_create_video.py
```

---

## ログ

SLURM の標準出力は `job_logs/`（リポジトリルート配下）。
