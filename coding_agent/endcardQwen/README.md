# 森の動物エンドカード

YouTube 動画のエンドカード裏用。**ふくろう / アライグマ / ペンギン**が低い草の地面に並び、
120 BPM の音楽に合わせて 2 小節ヘッドバンギング → 右下方向へゆっくり一回転前転 → 正面を向いて
右手を上げ、プラカードを掲げる 10 秒ループ映像を Python (Pillow + FFmpeg) でレンダリングします。

```
0.00 ─ 4.00  ヘッドバンギング（120 BPM・4拍子・2小節／「左・左・右・右」×2 を同期）
             ※強拍で大きくせん断＋縦スクワッシュ、拍位置で強弱（グルーヴ）
4.00 ─ 6.00  回転（4拍子＝1小節）: 予備動作から**急激に**360°回転 → 着地 → プラカード提示
6.00 ─ 10.00 ホールド（2小節）: プラカードを掲げたまま**左手でバイバイ（2 Hz・3 匹同期）**
             ※この間、**落ち葉（紅葉・カエデ・イチョウ）**が手前にひらひら（5.8s から出現、末尾でフェードアウト）

全体 = 5 小節（10 秒）  構成: HVB 2 小節 + 回転 1 小節 + バイバイ 2 小節
```

| キャラ | 位置 | プラカード |
|---|---|---|
| ふくろう | 画面左 | 歯みがけよ。 |
| アライグマ（2 頭身） | 画面中央・手前（大きめ） | 風呂入れよ。 |
| ペンギン（2 頭身・丸っこい） | 画面右 | チャンネル登録 |

## セットアップ

```powershell
C:\miniforge3\Scripts\conda.exe install -n anim -y -c conda-forge pip pillow numpy imageio imageio-ffmpeg
```

`imageio-ffmpeg` が FFmpeg の実行ファイルを同梱するので、FFmpeg の単体導入は不要です。

## 使い方

```powershell
$PY = "C:\miniforge3\envs\anim\python.exe"

# 主要コマだけを出力して構成を確認（速い）
& $PY -m endcard.render --stills
& $PY tools\contact_sheet.py            # out/contact_sheet.png にコンタクトシート

# ★ 推奨: 直接生成（PNG 経由せずメモリから高速に動画化 / 5 小節=10 秒）
& $PY -m endcard.render --direct --codec libsvtav1 --crf 34 --preset 6 --jobs 8 --gif
#   → out/endcard_1080p_av1.mp4（AV1 10 秒）と out/preview.gif
& $PY -m endcard.render --direct --codec libx264 --crf 17 --preset slow --jobs 8   # H.264 投稿用
& $PY -m endcard.render --direct --codec libsvtav1 --crf 34 --preset 6 --loops 2   # 2 ループ(20 秒)

# 従来法（連番 PNG を作ってから再エンコード / 透過 ProRes も可）
& $PY -m endcard.render --gif --alpha --jobs 8
& $PY -m endcard.render --skip-frames --no-video --hq --loops 2 `
    --codec libx265   --crf 30 --preset slow     # H.265
```

### 出力

| ファイル | 内容 |
|---|---|
| `out/endcard_1080p_av1.mp4` | **AV1（SVT-AV1）・10 秒**。`--direct` で生成（PNG 経由なし） |
| `out/endcard_1080p.mp4` | H.264・背景あり。そのまま投稿動画に使える |
| `out/endcard_1080p_x2_h265.mp4` | **2 回ループ（20 秒）/ H.265・CRF 30**。`-tag:v hvc1` 付き |
| `out/endcard_1080p_x2_av1.mp4` | **2 回ループ（20 秒）/ AV1（SVT-AV1）・CRF 34** |
| `out/endcard_alpha.mov` | ProRes 4444 透過。編集ソフトで別背景に重ねられる（従来法 `--alpha`） |
| `out/preview.gif` | 640px・15fps の確認用ループ（不透明） |
| `out/stills/` | `--stills` 時のキーフレーム |
| `frames/` | 連番 PNG（**透過 RGBA**、従来法のみ）。MP4 / GIF 化時に背景を合成 |
| `assets_export/` | `--export` 時のレイヤー素材（背景・キャラ・プラカード） |

### 動画生成の2方式

- **`--direct`（推奨・高速）**: フレームをメモリ上で合成し、並列描画のまま FFmpeg エンコーダへ
  直接ストリームする。連番 PNG の書き出し/読み戻しが無いので速い。GIF も同じ描画結果から生成。
- **従来法（PNG 経由）**: `frames/` に連番 RGBA PNG を書き、`encode_*` で読み直して動画化。
  透過 ProRes（`--alpha`）や `--skip-frames` による再エンコードははこちらを使う。

### 高圧縮 2 ループ版の実測

| ファイル | コデック設定 | 平均ビットレート | 元画像との差分（t=5.00） |
|---|---|---|---|
| `endcard_1080p_x2_h265.mp4` | libx265 CRF 30 / slow | 863 kbps | 平均絶対差分 2.04 / 255 |
| `endcard_1080p_x2_av1.mp4` | libsvtav1 CRF 34 / preset 4 | 1.30 Mbps | 平均絶対差分 1.66 / 255 |

どちらも 1920×1080 / 30fps / yuv420p / `+faststart`、20.0 秒。10 秒を H.264 で作ると大きいので、**H.265 / AV1 で大きく削減**できます。画質確認は `tools/quality_diff.py` を使います。

> 10 秒ループ（ヘッドバンギング → 前転 → ホールド）を 2 回つないでいるため、10.0 秒地点でヘッドバンギングの頭に戻ります。

### オプション

| 引数 | 意味 |
|---|---|
| `--stills` | 8 コマだけ出力して終了 |
| `--gif` | GIF プレビューを追加 |
| `--alpha` | 透過動画も生成（連番 PNG も RGBA になる） |
| `--hq` | ループ再生した高圧縮 MP4（H.265 / AV1）を追加生成 |
| `--loops N` | `--hq` のループ回数（既定 2） |
| `--codec` | `--hq` のエンコーダ。`libx265`（既定）または `libsvtav1` |
| `--crf N` | `--hq` の圧縮率。大きいほど高圧縮（H.265: 28〜32 / AV1: 32〜36 が目安） |
| `--preset` | `--hq` の画質/速度。x265 は `slow` 等の語、SVT-AV1 は `0`〜`13` |
| `--export` | `assets_export/` にレイヤー素材を書き出す |
| `--jobs N` | 並列ワーカー数（既定 1。16 スレッド機なら 8 推奨） |
| `--duration` / `--fps` | 尺・フレームレートの上書き |

## コード構成

```
endcard/
  config.py       解像度・タイミング・キャラ配置・配色（まずここを触る）
  timeline.py     イージングと時刻→姿勢パラメータの変換
  characters.py   キャラ描画（足元原点のローカル座標）と回転用スプライト生成
  background.py   森の地面。`build_layers()` で base(後景)/fg(前景草)/vig に分割
  leaves.py       落ち葉レイヤー（紅葉/カエデ/イチョウ・バイバイ区間・時刻の決定論的関数）
  placard.py      木製プラカード + 日本語テキスト（自動フィット）
  render.py       フレーム合成・並列レンダリング・動画化（`--direct` で PNG 経由せず直接ストリーム）
tools/
  contact_sheet.py  キーフレームのコンタクトシート作成
  check_alpha.py    透過が抜けていないかの簡易チェック（out/check_alpha.png 生成）
  check_bounds.py   キャラやプラカードが画面外に切れていないかを境界箱で検証
  wave_check.py     指定時刻のフレームを出力してバイバイの揺れを確認
  crop.py           画像の一部を切り出して拡大（顔まわりの確認用）
  check_sync.py     3 匹のバイバイが同期しているかを数値で確認
  quality_diff.py   2 枚の画像の差分統計（エンコード画質の確認用）
preview.html        ブラウザでループ再生・透過プレビュー```

### 主な調整ポイント（`endcard/config.py`）

- `CHARACTERS` … `x, y`（足元位置）/ `height`（大きさ）/ `delay`（動作のずれ）/ `placard`（文字）
- `T_IDLE_END` `ROLL_TIME` `SETTLE_TIME` `RAISE_TIME` … タイミング（イントロ後に続く）
- **イントロ／ヘッドバンギング**（`config.py`）
  - `BPM` `BEATS_PER_MEASURE` `BANG_MEASURES` … テンポと小節数（既定 120 / 4 / 2 → 4 秒）
  - `BANG_PATTERN` … 拍ごとの首の向き `-1=左 / +1=右`（既定 `左・左・右・右`×2）
  - `BANG_ACCENT` … 小節内の拍位置に対する強弱（頭が最も強い定番グルーヴ）
  - `BANG_SHEAR` … 最大せん断量（足元支点で上部が横へズレる＝ペーパーマリオ風リーン）
  - `BANG_SQUASH` … インパクト時の縦縮み（面積保存で `sq_x = 1/sq_y` の分だけ横へ膨らむ）
  - `BANG_LOOK` `BANG_BLINK` `BANG_BOUNCE` … 顔の向き／目の細め／バウンドの強さ
  - `CHARACTERS[].bang_gain` … キャラ別の振りの強さ（個性的なノリにする）
- `WAVE_HZ` … プラカード提示中の左手バイバイの周波数（既定 2.0）。位相は全キャラ共通の時刻基準なので 3 匹揃って揺れる
- **落ち葉：紅葉・カエデ・イチョウ**（バイバイ区間）
  - `LEAF_START` … 落ち始める時刻（既定 5.8s。回転の終り頃から）
  - `LEAF_COUNT` … 葉の数（既定 60。増やすと「もっと多め」に）
  - 葉の大きさ・色は `endcard/leaves.py` の `_params()`（既定サイズは前作の約 2 倍）
  - `LEAF_FADE_IN` / `LEAF_FADE_OUT` … 出現・消滅のフェード秒数
  - 形状は `endcard/leaves.py` の `SHAPES = ("momiji","kaede","icho")`（もみじの多裂 / 楓の掌状5裂 / 銀杏の扇形）。色は `LEAF_PALETTE`（イチョウは黄金色系 `_ICHO_COLORS` に寄せる）。落下速度・横揺れ・めくれ・回転は葉番号から決定論的に生成
  - **重なり順**: 動画は `render.render_rgb()` で「後景 → 落ち葉 → 前景草 → キャラ/プラカード → ヴィネット」の順に合成。落ち葉は動物・前景の草・プラカードの**後ろ**を通過する
- `CHARACTERS[].placard_post` … 支柱の長さ。板の高さをキャラ間でずらして重なりを防ぐ
- `WIDTH HEIGHT FPS DURATION` … 出力仕様
- `SS` … スーパーサンプリング倍度（2 のままが推奨）
- `PLACARD_FONT` … 日本語フォント（既定: BIZ UDGothic Bold）
- 目のハイライト（白目部分）の大きさ … `characters._eye()` の `hi_scale`（ふくろうは 0.5）
- ふくろうの顔のクリーム色の楕円（顔盤） … `characters._draw_owl()` の `fr`（X 軸半径、既定 `0.225 * H`）と `fr_y`（Y 軸半径 = `fr * 0.85`）。`fr_y` を下げるほど頭頂部の茶色が増える。中心は **左目・右目・くちばしの三角形の重心** を自動計算し、お腹と同じ色でフチなし塗りつぶし
- ふくろうの目の周りの黒線 … 同関数の「目の周りの黒線」ループ。`blob(..., 0.084 * H, 0.089 * H, belly, line, lw * 0.55)` の `line` が縁、`0.084 / 0.089` が円の大きさ
- レイヤー順（ふくろう）: 茶色の体・腹 → 顔の円 → 胸のうろこ → 耳の房 → **目の周りの黒線** → 目 → くちばし

草の量・形は `endcard/background.py` の `_ground()`（地面と足元の短い草）と `_clumps()` / `_clump()`（前景の丸い草）で調整します。

| 定数・箇所 | 意味 |
|---|---|
| `_clumps()` の `(cx, cy, r)` 一覧 | **前景の丸い草の株**。`r` が半径（動物の身長 268〜300px の約 2 倍 = 半径 300px 前後）。`cy` を画面外（1100 前後）に置いて上半分だけ見せる。株同士は間隔 420px 程度で重なる |
| `_clump()` の `n = max(8, int(r / 24))` | 縁の「ふくらみ（_scallop_）」の数。増えるほどギザギザに |
| `_clump()` の `ow` | 黒い輪郭の太さ（`OUTLINE`） |
| `PAL_CLUMP` | 株の緑（濃淡 3 調は自動生成） |
| 中景ループの `range(5200)` と `y` 範囲 | 動物の足元の短い草。上端は `794 + 0..22` でクランプしているので体には被らない |
| 前景の高い草 | **意図的に置いていない**（丸い株で覆われない領域は地面を見せる） |

## 手描きイラストに差し替える

現状のキャラはコードで描いたベクター風イラストです。同じ動きのまま手描き素材に差し替えるには、
`endcard/characters.py` の `_draw_owl` / `_draw_raccoon` / `_draw_penguin` を、
**足元中心を原点（上方向が -y）、身長 = `height`** の座標系で描く PNG 読み込みに置き換えます。
回転・スクワッシュ・腕上げは `render.py` 側が既に適用しているので、
「正面やや右向きで立った状態の透過 PNG」を用意するだけで動きます。

腕上げだけ別レイヤーにしたい場合は、`arm_raise` の値で腕の画像を差し替えてください。

## Rive に流用する場合

`--export` で出る `assets_export/` のレイヤー素材（背景 / 待機ポーズ / 腕上げポーズ / プラカード）を
Rive エディタにインポートすると、同じ構成をインタラクティブな `.riv` にできます。
`.riv` の作成は Rive エディタ（GUI）で行う必要があるため、このリポジトリでは生成しません。

## YouTube での使い方

1. `out/endcard_1080p.mp4` をエンドカード裏映像として本編末尾に合成する。
2. YouTube のエンドスクリーン（関連動画 / チャンネル登録ボタン）は投稿設定で後から重ねる。
   プラカードの「チャンネル登録」は演出なので、実ボタンは右側 20% あたりに置くと干渉しにくいです。
