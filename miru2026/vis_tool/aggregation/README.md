# Aggregation 可視化モジュール

同期済みマルチカメラ軌跡データから、全体マップ軌跡・危険度ヒートマップ・注目領域・人数/リスク時系列グラフを生成する。

呼び出し元: [`vis_tool/vis_create_agg_parts.py`](../vis_create_agg_parts.py) の `AggPartsGenerator`。設定は [`vis_tool/config/agg_vis_config.yaml`](../config/agg_vis_config.yaml)。

---

## ディレクトリ構成

```text
aggregation/
├── agg_vis_generator.py      # エントリ・パイプライン統合
├── components/
│   ├── utils.py              # 地図設定・軌跡前処理
│   ├── trajectory.py         # 軌跡描画
│   ├── risk.py               # Crowd Risk Score 計算
│   ├── risk_vis.py           # ヒートマップ描画
│   ├── focus.py              # 注目領域の選択・描画
│   └── graph.py              # 人数・リスクの時系列グラフ
└── map_data/
    └── yokohama_2020508/     # 全体地図・ホモグラフィ・領域ポリゴン
```

---

## 処理パイプライン概要

`AggPartsGenerator.generate_parts(data, timestamp)` が 1 タイムスタンプ分を処理する。

```text
synced JSON (place → frames)
        │
        ▼
[1] TrackPreparer          画像座標 → 全体地図座標、領域フィルタ
        │
        ├──────────────────┬──────────────────┐
        ▼                  ▼                  ▼
[2] 軌跡描画            [3] 危険度計算      （人数カウント）
 MapDisplayer         CrowdRiskScore
        │                  │
        │                  ▼
        │             [4] ヒートマップ
        │              HeatmapDisplayer
        │                  │
        ▼                  ▼
[5] GraphGenerator.update / generate_graph_imgs
        │
        ▼
[6] 注目領域（累積リスク → Top-K 選択 → 矩形・パッチ描画）
 FocusAreaSelector / FocusAreaDrawer
        │
        ▼
出力: trajectory_img, heatmap_img_dict, focus_area_outputs, graph_img_dict
```

### 入力

| 形式 | 構造 |
|------|------|
| 新 synced 形式 | `{place: {video_path, frame_num, frames: [...]}}` |
| 旧 list 形式 | `{place: [frame_dict, ...]}` |

`frames`（または list）の各要素はおおよそ次の形を想定する。

```json
{
  "objects": {
    "point": [{"id": 1, "x": ..., "y": ...}, ...],
    "bbox": [{"id": 1, "x1": ..., "y1": ..., "x2": ..., "y2": ...}, ...]
  }
}
```

### 出力

| 戻り値 | 内容 |
|--------|------|
| `trajectory_img` | 全体地図上の軌跡＋注目領域枠 |
| `heatmap_img_dict` | place ごとのヒートマップ（枠付き） |
| `focus_area_outputs` | `[(place, patch_img, score), ...]` Top-K 拡大パッチ |
| `graph_img_dict` | place ごとの人数・リスク時系列グラフ |

---

## 1. 設定読込 (`agg_vis_generator.py`)

`load_agg_vis_config` が YAML を `AggVisConfig` に変換する。

| セクション | 主な項目 | 役割 |
|------------|----------|------|
| ルート | `places`, `map_img_file`, `map_config_dir` | 対象地点・全体地図・地点設定 |
| `map_draw_style` | `scale`, `point_style`, `box_style`, `map_border_style` | 全体軌跡の描画スタイル |
| `risk` | `grid_size`, `vec_span`, `R`, `mode` | CRS グリッド・速度窓・ガウシアン半径・モード |
| `heatmap` | `max_score`, `min_score`, `resize_method` | ヒートマップ正規化・拡大方法 |
| `focus` | `rect_h/w`, `top_k`, `margin_scale`, `iou_thresh`, `update_frequency`, … | 注目領域の選択・描画 |

`focus.colors` の長さは `focus.top_k` と一致必須。

---

## 2. 軌跡前処理 (`components/utils.py`)

### `MapConfig`

地点ごとの地図配置とホモグラフィ。

| フィールド | 意味 |
|------------|------|
| `path2homography_matrix` | 画像座標 → BEV 座標の 3×3 行列 |
| `original_map_size` | 元地図サイズ `[W, H]` |
| `all_map_left_top_coor` | 全体地図上での左上オフセット |
| `scale` | BEV → 全体地図への縮小率 |

`to_map_coords(points)`: ホモグラフィ投影後に `scale` とオフセットを適用し、全体地図座標へ変換する。

### `TrackPreparer`

1. **現行 ID の抽出** — 最新フレームに存在する `point` / `bbox` の ID のみ残す（消えたトラックは描かない）。
2. **時系列の組み立て** — 各フレームから該当 ID の座標を積み上げる。bbox は中心点 `( (x1+x2)/2, (y1+y2)/2 )` を使う。
3. **地図座標変換** — `MapConfig.to_map_coords`。
4. **領域フィルタ**（任意） — `ground_region.txt` のポリゴン外の点を除去。ポリゴン内点が 1 つも無いトラックは削除。

出力形:

```text
{
  place: {
    "point": {track_id: ndarray(N, 2)},
    "bbox":  {track_id: ndarray(N, 2)}
  }
}
```

---

## 3. 軌跡描画 (`components/trajectory.py`)

### `MapDisplayer`

- 全体地図 `all_map.jpg` を `map_draw_style.scale` で拡大したキャンバスに描画。
- place ごとに `draw_tracks` を適用。
- `map_border_style.draw` が true なら地点矩形枠を描く。
- `crop_places` で各地点矩形を切り出し、ヒートマップ背景に使う。

### `draw_tracks`

| 対象 | 描画内容 |
|------|----------|
| point | 過去点は小さい円（trail）、最新点は大きい円（head） |
| bbox | 過去は trail 円、最新は移動方向に回転した矩形 |

色は `label_id` から決定論的に生成（`get_color`）。`roi_origin` 指定時は注目パッチ用に相対座標で描く。

---

## 4. 危険度計算 (`components/risk.py`) — Crowd Risk Score

`CrowdRiskScore` が地点ごとのグリッド上リスクマップを計算する。

### ベクトル生成 (`generate_vec_data` / `get_vec`)

各トラックについて、末尾 `vec_span` フレーム分の変位から速度ベクトルを作る。

- 位置: 最新点 `end_point`
- 速度: `(end - start) / (使用フレーム数)`

### グリッドスコア (`calc_map_score`)

各地図を `grid_size` で格子化し、各セル中心について半径 `R * 3` 内のトラックを集め、モードに応じたスコアを入れる。

| mode | 式の概要 |
|------|----------|
| `crs` | `-div × local_density` |
| `crs+` | `-div × local_density × opposing_crowd_presence` |
| `crs++`（既定） | 対向群衆密度を div 計算に組み込んだ `-div × local_density` |

**構成要素**

- **local_density** — セル中心まわりのガウシアンカーネル密度（帯域 `R`）
- **div** — セル中心から見て「内側向き」になるよう符号を反転した速度成分の距離減衰和（収束が大きいほど負 → スコアは正）
- **opposing_crowd_presence** — 左右密度積 + 上下密度積（対向の群衆がいるほど大きい）

結果は `np.clip(..., 0, None)` で非負にクリップされる。

---

## 5. ヒートマップ描画 (`components/risk_vis.py`)

`HeatmapDisplayer.draw_heatmap(back_img, crs_map)`:

1. `[min_score, max_score]` でクリップして 0–1 正規化
2. JET カラーマップ適用
3. 背景画像サイズへリサイズ（`nearest` / `linear`）
4. 背景軌跡画像と 0.5 / 0.5 でブレンド

ベクトル矢印描画 (`draw_vec`) は実装済みだが、現行パイプラインでは未使用。

---

## 6. 時系列グラフ (`components/graph.py`)

### `GraphGenerator`（本番利用）

`update(timestamp, num_people_dict, crs_map_dict)` で履歴を蓄積し、`generate_graph_imgs()` で place ごとに画像を返す。

| 系列 | 軸 | 値 |
|------|----|-----|
| Number of People | 左 | ポリゴンフィルタ後の point トラック数 |
| Risk Score | 右 | そのフレームの CRS マップ合計 `sum(crs_map)` |

1920×1080、二重軸折れ線。`NumPeopleGraphGenerator` は人数のみの旧ユーティリティ。

---

## 7. 注目領域 (`components/focus.py`)

### 更新タイミング

`AggPartsGenerator` 側でフレームごとに CRS を累積し、`update_frequency` ごと（`current_frame_num % freq == 1`）に Top-K を再計算する。再計算後、累積マップはクリア。現フレームに存在しない place の候補・選択結果は除外する。

### `FocusAreaSelector.select_topk`

入力は place ごとの **累積リスクマップ**（`heatmap_dict: {place: 2D ndarray}`）。セル値は CRS を `update_frequency` フレーム分足し合わせたもの。地図サイズ（グリッド形状）は place ごとに異なってよい。

出力は最大 `K`（`focus.top_k`）個の `FocusAreaCandidate(place, y, x, score)`。`(y, x)` は **リスクマップ上の矩形 top-left（グリッド座標）**、`score` はその矩形内のセル値合計。

#### 1. 候補矩形とマージン

注目のコア矩形サイズはグリッド単位で `(rect_h, rect_w)`（既定 5×5）。  
表示時は `margin_scale`（既定 1.5）で拡げた枠を描くため、候補生成でも同じマージンを考慮する。

```text
margin_size = (rect * margin_scale - rect) // 2   # 各辺
表示矩形 = [x - mx, y - my] .. [x + rect_w + mx, y + rect_h + my]
```

**マージン込みの表示矩形がマップ `[0,W)×[0,H)` に収まる top-left だけ**を候補にする（はみ出す位置は最初から評価しない）。

#### 2. Integral image による矩形和

各 place の累積マップ `heatmap` について:

1. 先頭に 0 パディングした 2D 累積和 `S`（integral image）を作る
2. 有効 top-left 範囲 `(y0..y1, x0..x1)` 上の全位置で、コア矩形 `(rect_h, rect_w)` の和を O(1)/位置で一括計算 → `rect_sums`
3. `rect_sums` の各要素が「その top-left を置いたときのスコア」

これにより全候補をナイーブな二重ループなしで列挙できる。マップが矩形＋マージンより小さい place は候補ゼロでスキップ。

#### 3. 全 place をまたいだスコア降順ソート

place ごとに得られた `(y, x, score)` を `FocusAreaCandidate` として **1 本のリストに結合**し、`score` 降順でソートする。  
つまり「どのカメラか」より先に「累積リスクが高い矩形か」で順位が付く。

#### 4. 同一サイズ矩形の IoU NMS（最大 K 個）

ソート済みリストを先頭から見て、既選との IoU が `iou_thresh` 以下なら採用、超えたら棄却。`K` 個で打ち切り。

- 矩形はすべて同じ `(rect_h, rect_w)` なので、IoU は top-left 差分だけで計算（`_iou_same_size`）
- `iou_thresh: 0.0`（既定）は「少しでも重なれば抑制」に近い（交差が正なら IoU > 0）
- `suppress_across_places: false`（既定）: **同じ place 同士だけ** NMS。別 place の高スコア矩形は互いに消さない → Top-K に複数 place が混ざりやすい
- `true`: place を跨いでも NMS → 地図上で近い領域が別カメラでも片方に寄る

最終的に残ったリストがダッシュボード右列の `top01..top0K` および軌跡／ヒートマップ上の枠に使われる。

### `FocusAreaDrawer`

| メソッド | 内容 |
|----------|------|
| `draw_focus_areas_on_all_place` | 全体軌跡画像に枠を描き、各地点の拡大パッチを生成 |
| `draw_focus_areas_on_each_place` | place ヒートマップ上に枠を描画 |
| `render_focus_patch` | 全体地図から ROI を切り出し、`focus.draw_style` で軌跡を描き直した拡大画像を返す（単なるクロップではない） |

枠色は `focus.colors[i]`（ランク順）。矩形は `margin_scale` で表示用に拡張される。グリッド座標 → 画像座標への変換は `grid_size` と `back_img_scale`（全体地図の `map_draw_style.scale`）を使う。

---

## 地図データ (`map_data/`)

例: `yokohama_2020508/`

| パス | 内容 |
|------|------|
| `all_map.jpg` | 複数地点を配置した全体地図 |
| `map_config/{Place}.yaml` | 各地点のホモグラフィパス・サイズ・オフセット・scale |
| `homography/*.txt` | 3×3 ホモグラフィ行列 |
| `ground_region.txt` | 有効領域ポリゴン（CSV: `x,y` 頂点列） |

地点例: `WorldPorters`, `Akarenga`, `Chosha`, `Kokusaibashi`。

---

## 主要パラメータ早見表

設定ファイル: `vis_tool/config/agg_vis_config.yaml`

| パラメータ | 既定（例） | 影響箇所 |
|------------|------------|----------|
| `risk.grid_size` | 5 | CRS 格子・注目領域座標変換 |
| `risk.vec_span` | 10 | 速度ベクトルの時間窓 |
| `risk.R` | 10 | ガウシアン密度の帯域 |
| `risk.mode` | `crs++` | リスク式 |
| `heatmap.max_score` | `1e-5` | ヒートマップ飽和 |
| `focus.rect_h/w` | 5 | 注目矩形（グリッド単位） |
| `focus.top_k` | 3 | 注目領域数 |
| `focus.margin_scale` | 1.5 | 表示・候補制約用マージン |
| `focus.update_frequency` | 3 | 注目領域の更新間隔（フレーム） |
| `map_draw_style.scale` | 10 | 全体地図の表示倍率 |

---

## 関連モジュール

- オーケストレーション: `miru2026/run_vis.py` → edge / agg / graph / focus parts
- Edge 側可視化: `vis_tool/edge/`
- ダッシュボード合成: `vis_tool/` 配下の dashboard 関連
