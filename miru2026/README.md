# miru2026

横浜花火 8K マルチカメラ向けの **edge → sync → visualize** パイプライン。

リポジトリルート (`realtime/`) を cwd にして実行する。

```text
edge (per camera)  →  sync (run_agg)  →  visualize (run_vis)
     edge_results/         data/tmp_synced/      data/tmp_vis/
```

カメラ place: `Kokusaibashi` / `WorldPorters` / `Chosha` / `Akarenga`

---

## ディレクトリ

| パス | 役割 |
|------|------|
| `run_edge.py` | 1 カメラの検出・追跡 |
| `run_agg.py` | 複数カメラ結果の時刻同期 JSON 作成 |
| `run_vis.py` | 可視化オーケストレータ（parts → dashboard → video） |
| `config/edge/` | edge 用 Hydra/YAML |
| `config/visualize/` | `run_vis.py` 用パイプライン設定 |
| `vis_tool/` | 可視化実装と描画スタイル YAML |
| `vis_tool/config/` | agg / edge_vis / dashboard の見た目設定 |
| `scripts/edge/` | SLURM / bash 起動スクリプト |
| `scripts/visualize/` | 可視化起動スクリプト |
| `data/edge/` | sync 入力用の edge 結果（`run_agg` が参照） |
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

## 2. Aggregate（時刻同期）

`run_agg.py` が `data/edge/{place}` と `timestamp_data/{place}.json` から、指定時間帯を 1 秒間隔で揃えた JSON を `data/tmp_synced/` に書く。

```bash
uv run python miru2026/run_agg.py
```

時間帯・入出力は現状スクリプト先頭の定数で指定する（CLI なし）:

- `start_timestamp` / `end_timestamp` / `sync_freq_sec`
- `edge_result_root_dir`（既定 `miru2026/data/edge`）
- `output_dir`（既定 `miru2026/data/tmp_synced`）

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

1. **parts** — synced JSON から `trajectory` / `heatmap` / `graph` / `edge` / `topK` を `frames/{ts}/parts/` に保存  
2. **dashboard** — parts を 1 枚の `frames/{ts}/dashboard.jpg` に合成  
3. **video** — dashboard 列から `video.mp4` を作成  

`parts_generation: true` のとき、再実行前に `save_root_dir/frames` をクリアする（古い時刻の混入防止）。

### パイプライン設定（`config/visualize/*.yaml`）

| キー | 意味 |
|------|------|
| `parts_generation` / `dashboard_generation` / `video_generation` | 各段の ON/OFF |
| `synced_data_dir` | 同期 JSON ディレクトリ |
| `save_root_dir` | 可視化出力ルート |
| `agg_config_path` | 軌跡・リスク・focus など |
| `edge_config_path` | カメラ画像上の描画 |
| `dashboard_config_path` | ダッシュボードレイアウト |
| `num_samples` | 先頭 N 件のみ（`null` で全件） |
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
uv run python miru2026/vis_tool/vis_create_parts.py --num_samples 10
uv run python miru2026/vis_tool/vis_create_dashboard.py
uv run python miru2026/vis_tool/vis_create_video.py
```

---

## ログ

SLURM の標準出力は `job_logs/`（リポジトリルート配下）。
