# MobileI2V Console — 完全オフライン Android 版

[hustvl/MobileI2V](https://github.com/hustvl/MobileI2V) の画像→動画モデルを、Galaxy S21（Snapdragon 888 / RAM 8GB / ARM64）上で **ネットワークを一切使わず** 動かすための .NET MAUI アプリと、モデル変換・検証パイプラインです。

- 推論は端末内の ONNX Runtime（CPU / NNAPI）のみ。アプリには `INTERNET` 権限がありません（CI で APK を検査）。
- モデル重みのダウンロードは **GitHub Actions でのビルド時だけ**（Hugging Face から）。外部 API・クラウド推論・自前 VPS は使いません。
- 未検証の箇所は「[検証状況](#検証状況)」に明記しています。

---

## 目次

1. [公式実装との差異（調査結果）](#公式実装との差異調査結果)
2. [現在のパイプライン](#現在のパイプライン)
3. [検証状況](#検証状況)
4. [GitHub Actions](#github-actions)
5. [スマホへの導入手順（APK + モデル）](#スマホへの導入手順apk--モデル)
6. [アプリの設定項目](#アプリの設定項目)
7. [RAM と速度の目安](#ram-と速度の目安)
8. [ローカルでの変換・検証](#ローカルでの変換検証)
9. [リポジトリ構成](#リポジトリ構成)

---

## 公式実装との差異（調査結果）

照合元: `hustvl/MobileI2V` @ `0063740`（`scripts/inference_i2v.py`, `diffusion/model/nets/mobiledit.py`, `diffusion/flow_euler_sampler.py`, `configs/mobilei2v_config/MobileI2V_300M_img512.yaml`, 公式の端末向け実装 `deployment/coreml/*`, `deployment/ios/MobileI2V/VideoPipeline.swift`）。

| 項目 | 旧 Android 移植版 | 公式実装 | 本版 |
|---|---|---|---|
| VAE | 4ch・空間 1/8 の画像 VAE を想定（512×512 → 4×64×64）、4ch を 128ch に「タイル複製」 | LTX-Video VAE: **128ch、空間 1/32、時間 1/8**、`scaling_factor = 1.0` | 公式どおり。エンコーダは LTX-Video VAE、デコーダは公式の Turbo-VAED-LTX |
| 潜在テンソル形状 | `[1,128,17,64,64]`（17 潜在フレーム） | `[1,128,3,23,40]`（17 フレーム = 潜在 3 フレーム、720p は 736×1280 にパディング） | 公式どおり。フレーム数 = 8×(潜在T−1)+1 |
| サンプラー | 「DDIM」風の独自式、alpha/sigma は根拠のない固定値、timestep 999/499 (int64) | Flow matching（速度予測）+ `FlowMatchEulerDiscreteScheduler(shift=3.0)`、既定 30 ステップ。各ステップ後に**先頭潜在フレームを画像潜在で上書き**。`cond_mask` で先頭フレームの timestep を 0 に | 公式どおり（diffusers と数値照合）。iOS デモの 2 ステップ蒸留スケジュール `[1000,760]` も選択可 |
| flow_score（動きの強さ） | なし | モデル入力。`test.sh` は 2.0 | 入力として実装（既定 2.0） |
| テキスト条件付け | Qwen2-0.5B（~2GB）に **UTF-8 バイト列をトークン ID として**入力、出力は UNet に渡されていない | 公開ハイブリッドモデルは **cross-attention を持たない**（`SanaBlock_cross` の cross_attn がコメントアウト）。プロンプトは出力に影響しない。CFG 4.5 も cond=uncond 扱いで無効 | テキストエンコーダを削除（RAM ~2GB 削減）、CFG も省略（計算半減）。CI で「y を変えても出力が同一」「CFG 付き公式サンプラーと一致」を数値確認 |
| デコーダ | 1 フレームずつ別々に「4×64×64 → 1280×720」 | Turbo-VAED（3D、全フレーム一括）`[1,128,3,23,40] → [1,3,17,736,1280]`、上端 720 行に切り出し | 公式どおり |
| モデル入手先 | `huggingface.co/hustvl/MobileI2V/resolve/main/vae_encoder.onnx` 等 — **存在しない**（HF にあるのは `hybrid_371.pth` のみ） | — | HTTP ダウンロードを削除。CI で変換した ONNX を端末にコピー or APK 同梱 |
| `Resources/Raw/models` の読込 | アセットは `models/xxx.onnx`（Windows ビルドでは `models\xxx.onnx`）なのにルートの `xxx.onnx` を開いていた。manifest も `models\\...` | — | `LogicalName="models/%(Filename)%(Extension)"` に固定、`models/` プレフィックスで読込・内部ストレージへ展開 |
| 変換スクリプト | Qwen2 と 4ch VAE 前提。`model_cache/hybrid_371.pth` は 135 バイトの LFS ポインタで実重みではない | — | 公式コードを直接 import して変換（後述）。全グラフを ORT で実行して PyTorch と比較 |
| その他の不具合 | `PageBackgroundColor` 未定義（起動時 XAML 例外）、MediaElement に ImageSource をバインド、H.264 入力の色形式が TI 専用値・U/V 逆、`OpenSans` フォント未同梱 | — | 修正 |

### 公式コードに当てた変更（エクスポート用パッチ）

公式の PyTorch コードは 3×23×40（17 フレーム・720p）以外の形状で動かないハードコードがあるため、**公式モジュールを import したうえで**、次の差し替えだけを行っています（`scripts/convert/mobilei2v_onnx/official.py` の `PATCHES`）。

1. `Mobiledit.forward` のトークン数 `2760` 固定 → `T*H*W`
2. `LiteLA` の RoPE 格子を N からの表引き → 実際の (T,H,W)
3. 全体注意 2 層の RoPE 格子 3×23×40 固定 → 実際の (T,H,W)
4. 注意重みの `.half()` を削除（CPU で fp32 推論するため）
5. GLUMBConv の 1×1 Conv を同じ重みの Linear で表現（int8 量子化を効かせるため、数学的に同一）
6. 使われないキャプション経路を省略

RoPE の補間係数は公式と同じ (1, 1.4375, 2.5) を全解像度で使用（公式 `LiteLA` の挙動と同じ）。
3×23×40 では「パッチ版 == 公式 forward」を CI で数値確認します。

### 解像度とフレーム数

モデルは潜在空間で 32 の倍数を要求するため、公式の 720p（736 で計算して 720 に切り出し）と同じ方式です。

| プリセット | 計算解像度 | 出力解像度 | 潜在 (h×w) |
|---|---|---|---|
| 256p | 256×448 | 256×448 | 8×14 |
| 360p | 384×640 | 360×640 | 12×20 |
| 480p | 480×864 | 480×864 | 15×27 |
| 720p | 736×1280 | 720×1280 | 23×40（公式の学習解像度） |

縦長（portrait）は幅と高さを入れ替えたものです。

フレーム数は **9 と 17 のみ**（VAE の制約で 1+8k、公開モデルの学習は 17 フレーム）。9 フレーム（潜在 2 フレーム）は学習範囲外の短縮版で、品質は未評価です。25 フレーム以上は学習時の潜在長を超えるため提供していません。720p 以外の解像度も学習解像度外です（公式コード自体が 720p 前提）。

---

## 現在のパイプライン

```
画像 ─SkiaSharp でリサイズ(cover/stretch)→ [-1,1]
  └ VAE エンコーダ (LTX)      [1,3,1,H,W] → 平均/標準偏差 [1,128,1,h,w] → 事後分布からサンプル
ノイズ [1,128,T,h,w]（SplitMix64+Box-Muller、Python と同一系列）、先頭フレーム ← 画像潜在
  └ Transformer (MobileI2V hybrid, 270M)  × N ステップ  x ← x + (σ[i+1]−σ[i])·v, 先頭フレーム再上書き
  └ Turbo-VAED デコーダ       [1,128,T,h,w] → [1,3,F,H,W] → 上端/左端で切り出し
  └ MediaCodec H.264 → MP4（17 fps）
```

各段のモデルは 1 つずつ読み込み、次の段の前に解放します（ピーク RAM ≒ 最大の 1 モデル + その中間テンソル）。
同じアルゴリズムが C#（`src/MobileI2V.Core/I2VPipeline.cs`）と Python（`scripts/convert/run_pipeline.py`）にあり、CI で両者の出力フレームを比較します。

---

## 検証状況

**正直な現状**: このブランチのコードを書いた環境では Hugging Face への接続・PyTorch・.NET SDK が使えなかったため、**実モデルでの変換・推論・APK ビルドはまだ一度も実行されていません**。それらはすべて GitHub Actions のワークフローとして用意してあり、最初の実行で初めて検証されます。

| 内容 | 状態 |
|---|---|
| 乱数系列（Python ベクトル版 == C# と同じ逐次アルゴリズム）、スケジュール値、uint8 丸め、動画検証スクリプト | 作成環境で実行済み（合成データ） |
| 公式重みの ONNX 変換、各グラフの ORT vs PyTorch 比較（PSNR ≥ 40dB） | CI `convert` ジョブで実施 — **未実行** |
| パッチ版 transformer == 公式 forward（3×23×40）、テキスト非依存、公式サンプラー(CFG 付き)との一致、ONNX ループとの一致、torch↔ONNX の end-to-end 一致 | CI `validate_official.py` — **未実行** |
| 実画像（公式デモ動画の 1 フレーム目）から 256p〜720p・9/17 フレーム・fp32/int8・縦横の動画生成と検証（フレーム数・解像度・先頭フレームの入力一致・動きの有無・破綻フレームなし） | CI `run_video_tests.sh` — **未実行** |
| C# パイプライン（Linux 上）と Python の出力一致（PSNR ≥ 40dB） | CI `parity` ジョブ — **未実行** |
| ARM64 APK のビルド、`arm64-v8a` の ORT ライブラリ同梱、INTERNET 権限なし | CI `apk` ジョブ — **未実行** |
| **Galaxy S21 実機**での動作・速度・RAM・NNAPI・MediaCodec エンコード | **未検証**（CI では ARM64 実機/エミュレータを動かせないため） |
| 生成品質（主観評価）、int8 量子化による画質劣化の許容性 | **未評価**（CI は数値と自動チェックのみ。int8 の PSNR は manifest の `export_report` に記録） |
| `hybrid_371.pth` が 2 ステップ蒸留済みか | **不明**。公式 HF に説明なし。既定は公式 `test.sh` と同じ flow_euler 30 ステップ。`distilled2` は iOS デモの設定で、このチェックポイントで品質が出るかは未確認 |

実機で確認すべき点は「[RAM と速度の目安](#ram-と速度の目安)」も参照してください。

---

## GitHub Actions

`.github/workflows/android.yml`（`workflow_dispatch` / push / PR）

| ジョブ | 内容 | 成果物 |
|---|---|---|
| `convert` | 公式リポジトリ（固定コミット）と重みを取得 → ONNX 変換・int8 量子化 → 公式実装との照合 → 実画像から動画生成・自動検証 | `validation-and-videos`（検証 JSON・mp4・サマリ）、`mobilei2v-models-int8`（端末用）、`mobilei2v-models-full`（fp32 含む） |
| `parity` | C# パイプラインを Linux で実行し、Python 出力と比較。Core の単体テスト | `csharp-parity` |
| `apk` | MAUI Android、Release、`android-arm64` の APK（デバッグ鍵で署名） | `MobileI2V-android-arm64-apk` |
| `apk-bundled` | `bundle_models=true` のとき、int8 モデルを同梱した APK | `MobileI2V-android-arm64-apk-with-models` |

実行方法: GitHub の **Actions → convert-validate-build → Run workflow**。入力でプリセット・フレーム数・生成テスト内容を変えられます。`convert` は 2〜4 時間程度かかる見込みです（GitHub ホストランナー、CPU のみ、未計測）。

注意:
- 成果物のモデルは数 GB あります。非公開リポジトリでは Actions のストレージ容量を消費します。
- モデル重みのライセンス（MobileI2V / Turbo-VAED / LTX-Video VAE）は各配布元で確認してください。成果物を公開配布する前に特に注意が必要です。

---

## スマホへの導入手順（APK + モデル）

### 1. 成果物を入手

Actions の実行結果ページから次をダウンロードして展開します。

- `MobileI2V-android-arm64-apk` → `com.mobilei2v.console-Signed.apk`
- `mobilei2v-models-int8` → `models_manifest.json`, `*.onnx`, `*.bin`

### 2. APK をインストール

**PC + USB（推奨）**

1. S21 で「設定 → 端末情報 → ソフトウェア情報 → ビルド番号」を 7 回タップして開発者向けオプションを有効化
2. 「設定 → 開発者向けオプション → USB デバッグ」をオン
3. PC に [Android SDK Platform-Tools](https://developer.android.com/tools/releases/platform-tools) を入れて USB 接続し、端末側で接続を許可
4. インストール:
   ```bash
   adb install -r com.mobilei2v.console-Signed.apk
   ```

**PC なし**: APK を端末に転送し、ファイルアプリ（マイファイル）から開いて「この提供元のアプリを許可」を有効にしてインストール。

> デバッグ鍵での署名のため、Play プロテクトの警告が出る場合があります。以前の版を別の鍵で入れていた場合は一度アンインストールしてください。

### 3. モデルを配置

アプリを一度起動して閉じたあと（専用フォルダが作られます）:

```bash
adb shell mkdir -p /sdcard/Android/data/com.mobilei2v.console/files/models
adb push mobilei2v-models-int8/. /sdcard/Android/data/com.mobilei2v.console/files/models/
```

アプリ画面の「Model folder」にも同じパスが表示されます。Android 11 以降はファイルアプリから `Android/data` に書き込めないことが多いため、`adb push` を使ってください。PC がない場合は `apk-bundled` の APK（モデル同梱、初回起動時に内部ストレージへ展開）を使います。

容量を減らしたい場合は、必要なプリセットだけにできます:

```bash
python scripts/convert/make_bundle.py --src mobilei2v-models-full --dst small \
    --presets 256p,360p --frames 17 --precision int8
```

### 4. 生成

1. 「Re-check models」で `Models ready` になることを確認
2. Gallery / Camera で画像を選択
3. まずは **360p / 17 frames / flow_euler 30 steps / cpu / auto(int8)** を推奨
4. Generate → 完了後「View Result」で再生、Share / Save（`Movies/MobileI2V`）

機内モードでも動作する設計です（アプリに INTERNET 権限がないため、通信は OS レベルで不可能）。

---

## アプリの設定項目

| 設定 | 値 | 説明 |
|---|---|---|
| Resolution | 256p / 360p / 480p / 720p | モデルセットに含まれるものだけ表示 |
| Frames | 9 / 17 | 17 が学習時の長さ |
| Orientation | auto / landscape / portrait | auto は画像の縦横比で選択 |
| Fit | cover / stretch | cover = 拡大して中央切り抜き、stretch = 公式スクリプト同様の単純リサイズ |
| Sampler | flow_euler / distilled2 | flow_euler = 公式（ステップ数可変、既定 30）、distilled2 = iOS デモの 2 ステップ |
| Flow score | 0〜5 | 動きの強さ条件（公式 2.0） |
| Backend | cpu / nnapi / nnapi-fp16 | NNAPI は失敗時に自動で CPU にフォールバック（ログに記録） |
| Precision | auto / int8 / fp32 | auto = CPU なら int8、NNAPI なら fp32（NNAPI は動的量子化演算を実行できないため） |
| Seed | 整数 | 同じ設定・同じシードなら同じ動画 |

生成画面の下部に、各モデルが実際にどのバックエンドで動いたかと所要時間が表示されます。

---

## RAM と速度の目安

**実機では未計測**です。以下は重みサイズからの見積もりと設計上の対策です。

- Transformer: 約 2.7 億パラメータ。fp32 約 1.07GB、int8 約 0.3GB 前後（量子化対象は MatMul）。
- 段ごとに 1 モデルだけ読み込み、`EnableCpuMemArena=false` と `use_device_allocator_for_initializers` で解放されたメモリを OS に返すよう設定。重みはページ境界に揃えた外部データ（mmap 可能な配置）。
- AndroidManifest で `largeHeap=true`。
- 720p はデコーダの中間テンソルが大きく（概算で 1GB 超）、全体注意層も 2760×2760×16 の注意行列（約 0.5GB）を作るため、8GB 端末ではメモリ不足の可能性があります。**最初は 360p/480p で試してください。**
- NNAPI: Android 15 で非推奨。Snapdragon 888 で transformer 全体が NPU/GPU に載るかは未確認で、CPU より遅くなる場合もあります。

---

## ローカルでの変換・検証

Python 3.11、CPU のみで動きます（RAM 16GB 以上推奨、720p を含めると数時間）。

```bash
git clone https://github.com/hustvl/MobileI2V official && git -C official checkout 0063740743d06a60796242e650d7df8ba0a1b920
pip install -r scripts/convert/requirements.txt
python - <<'EOF'
from huggingface_hub import hf_hub_download, snapshot_download
hf_hub_download("hustvl/MobileI2V", "hybrid_371.pth", local_dir="weights")
hf_hub_download("hustvl/Turbo-VAED", "Turbo-VAED-LTX.pth", local_dir="weights")
snapshot_download("Lightricks/LTX-Video", allow_patterns=["vae/*"], local_dir="weights/ltx")
EOF
python scripts/convert/export_all.py --official-repo official --transformer weights/hybrid_371.pth \
    --ltx-vae weights/ltx/vae --turbo-vaed weights/Turbo-VAED-LTX.pth \
    --presets 256p,360p --frames 17 --output out/models
python scripts/convert/validate_official.py --official-repo official --transformer weights/hybrid_371.pth \
    --ltx-vae weights/ltx/vae --turbo-vaed weights/Turbo-VAED-LTX.pth --models out/models \
    --image your.jpg --report out/validation.json
python scripts/convert/run_pipeline.py --models out/models --image your.jpg --preset 360p --precision int8 --out out/run
python scripts/convert/verify_video.py out/run/video.mp4 --frames 17 --width 640 --height 360 \
    --input-rgb out/run/input.rgb --input-size 384x640
```

C# 版を PC で同じ入力に対して動かす:

```bash
dotnet run --project tools/MobileI2V.Cli -c Release -- --models out/models --raw-input out/run/input.rgb \
    --preset 360p --frames 17 --precision int8 --steps 30 --seed 42 --out out/cs
python scripts/convert/compare_frames.py out/cs/frames.rgb out/run/frames.rgb
```

---

## リポジトリ構成

```
.github/workflows/android.yml        変換・検証・APK ビルド
scripts/convert/
  export_all.py                      公式重み → ONNX（共有重み .bin、int8）
  validate_official.py               公式実装との数値照合
  run_pipeline.py                    Python 版パイプライン（動画生成）
  verify_video.py / compare_frames.py
  make_bundle.py                     端末用サブセット作成
  mobilei2v_onnx/spec.py             形状・プリセット・乱数・スケジュール（C# と同一）
  mobilei2v_onnx/official.py         公式モデル読込とエクスポート用パッチ
  mobilei2v_onnx/vae.py              LTX エンコーダ / 公式 Turbo-VAED デコーダ
scripts/ci/run_video_tests.sh
src/MobileI2V.Core/                  プラットフォーム非依存の推論コア（C#）
src/MobileI2VConsole/                MAUI Android アプリ
tools/MobileI2V.Cli/                 CI 用の C# 実行ハーネス
tests/MobileI2V.Core.Tests/          Core の単体テスト
```

旧版の `scripts/convert/convert_*.py`、Qwen2 関連、ノートブック、Android 向けテストプロジェクトは、前提が公式実装と合わないため削除しました。
