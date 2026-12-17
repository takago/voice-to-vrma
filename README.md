# voice-to-vrma v0.4.1

音声による動作指示をVRMアニメーション（VRMA）に変換する独立CLI・Pythonライブラリです．ASRとLLMはOpenAI互換API，動作生成は [VRM-Motion-API](https://github.com/takago/VRM-Motion-API) を利用します．クライアント側のGPUは不要です．音声のリズムから身振りを推定するものではありません．

```
音声ファイル / マイク → ASR → LLM（英語の動作記述）→ VRM-Motion-API → VRMA
                         ↑ マイク時はSilero VADで発声区間を切り出す
```

## インストール（Linux）

Python 3.10以上（マイク用依存の対応を考慮し3.11/3.12推奨），稼働中のASR・LLM・VRM-Motion-APIを用意してください．

```bash
sudo apt install python3-venv libportaudio2 ca-certificates
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
pip install -e '.[mic,test]'
cp -n config.example.yaml config.yaml
chmod 600 config.yaml
```

ファイル入力のみなら `pip install -e .` で十分です．マイク用extraはSileroのONNX版を使いますが，公式PythonラッパーがPyTorchにも依存するためインストール容量は大きくなり得ます．GPUは使用しません．Windowsではファイル入力，VAD録音，時間指定録音を想定していますが実機未確認です．

## API設定

`config.yaml` の3つの `base_url` と `model` を実環境に合わせます．URLは `/v1` までを指定します．ASR・LLMは同一ゲートウェイでも別サーバでも構いません．APIキーは `config.yaml` に直接記述できます．環境変数の設定は不要です．

```yaml
asr:
  base_url: https://asr.example.org/v1
  api_key: "ASR用のキー"
  model: whisper
llm:
  base_url: https://llm.example.org/v1
  api_key: "LLM用のキー"
  model: gemma4
motion:
  base_url: https://motion.example.org/v1
  api_key: "VRM-Motion-API用のキー"
  model: ardy
```

空欄または未指定の `api_key` は，対応する `ASR_API_KEY`，`LLM_API_KEY`，`MOTION_API_KEY` にフォールバックします．設定ファイルに空でないキーがあれば，環境変数より優先します．設定内の `${NAME}` も従来どおり展開されます（未設定時はエラー）．URL・モデルについては従来どおり `*_BASE_URL`，`*_MODEL` の環境変数が優先されます．無認証サーバではキーを空にし，対応する環境変数も解除してください．`reasoning_effort` に未対応のLLMでは YAML の値を `null` にします．`json_mode` は対応LLMでのみ有効化してください．

`config.yaml` は平文の秘密情報を含むため，`chmod 600 config.yaml` でアクセスを制限し，Gitへコミットしないでください（配布版の `.gitignore` で除外済み）．

## TLS証明書

v0.4.1以降は Python の `ssl.create_default_context()` を用いてOSの既定の信頼ストアを使用します．Ubuntu／Linux Mintでは通常 `/etc/ssl/certs/ca-certificates.crt` 等のシステムCAを利用します．通常は `SSL_CERT_FILE` の指定は不要です．必要に応じて `SSL_CERT_FILE` / `SSL_CERT_DIR` による上書きも可能です．証明書とホスト名の検証は有効のままです．外部からHTTPクライアントを注入する場合は，そのクライアントのTLS設定が適用されます．

独自CAを使用する場合はOSの信頼ストアへ登録してください．

## 使い方

```bash
# ファイル入力（音声形式はASRサーバに依存）
voice-to-vrma -c config.yaml input.wav -o wave.vrma
# 日本語認識を指定し，動作時間を上書き
voice-to-vrma -c config.yaml input.mp3 --language ja --duration 5 --steps 4 -o wave.vrma
# マイクから1発声を自動取得
voice-to-vrma -c config.yaml --mic -o wave.vrma
# マイクを常時監視し，順番に独立したVRMAを生成
voice-to-vrma -c config.yaml --mic --continuous --stream -o motion.vrma
# SSEの中間関節トラックをJSONLに保存
voice-to-vrma -c config.yaml input.wav --stream --events events.jsonl -o wave.vrma
# 手動録音（Linux端末でEnterを2回）
voice-to-vrma -c config.yaml --mic --ptt -o wave.vrma
# 5秒の固定録音
voice-to-vrma -c config.yaml --mic --record-seconds 5 -o wave.vrma
```

マイク一覧は `python -m sounddevice` で確認し，`--device 2` 等を指定できます．16kHzモノラルを直接開けない機器では，OS側で対応デバイスを選んでください（内部リサンプリングは未実装）．

ASRテキスト，英語プロンプト，各APIの経過時間を標準エラーに表示します．LLMは動作の指示を判定し，無関係な発話では生成をスキップします．判定は確率的なため誤判定があり得ます．`command_only: false` は指示以外の動作記述も変換するようLLMに指示します．音声中の時間指定は1回の生成に適用されますが，CLIの `--duration` が優先されます．上限60秒．Stepsは現行公開APIの1〜10，既定4です．

## VAD

16kHz，PCM16，モノラル，512サンプル（32ms）フレーム．Silero VADをONNXで実行します．Pre-roll 1000ms（32KB）をリングバッファに保持し，発声検出時点から最大1秒前を付加します．Post-roll 200msは無音600msの内側に含まれます．最小発声250ms，最大発声30秒（検出開始から）．検出判定は32ms単位，切り出しはサンプル単位です．前回の送信済み区間を次のPre-rollに混ぜません．最大長で区切る場合も同様です．

連続モードはマイク/VAD，ASR・LLM，モーション生成の3段を並行実行し，生成順を保持します．待機キューは有限で，満杯なら新しい発声を破棄して通知します．録音デバイスのオーバーフロー時は停止します．Ctrl+Cで停止し，処理中のHTTP通信はキャンセルします（サーバ側の計算停止を保証しません）．出力は `motion-0001.vrma` 等で，欠番はスキップ/失敗に対応します．既存の同名出力を上書きします．音声の自動再生・VRM表示は行いません．AEC，ノイズ抑制，VoxLockは未実装です．

## ストリーミングと連続生成

`--stream` はVRM-Motion-APIの `stream:true` を利用し，SSEのmeta/chunk/finalをイベントとして通知します．chunkは関節トラックで，独立して再生できるVRMAではありません．finalの `vrma_base64` を復号し，[DONE] を確認してからVRMAを保存します．通信が中断された場合は完成品を保存しません．`--continuous` は発声を連続受付するモードで，生成結果の姿勢を自動で連結するものではありません．バックエンド固有の `continuous`，`segments`，`initialPose`，`targetPose`，`waypoints`，`low_latency` は `motion.extra` から透過指定できます（実サーバでの検証が必要）．

ASR/LLMは一時的なネットワークエラーや429/5xx等で最大2回再試行します．モーション生成は重複生成を防ぐため自動再試行しません．イベントログには発話内容やVRMAデータが含まれるため共有に注意してください．音声は指定ASRに，文字起こしは指定LLMに送信します．TLS検証はシステムCAを使用し，有効のままです．

## Pythonライブラリ

```python
import asyncio
from voice_to_vrma import VoiceToVRMA

async def main():
    async with VoiceToVRMA.from_config('config.yaml') as pipeline:
        result = await pipeline.generate('input.wav', stream=True,
            on_event=lambda e: print(e.type))
        print(result.transcript, result.prompt, result.timings)
        if not result.skipped:
            result.save('output.vrma')

asyncio.run(main())
```

統合時には `prepare(audio_bytes, filename='voice.wav')` でASR・LLMだけを実行し，`render(plan)` で生成できます．`VoiceToVRMA(config, motion_backend=adapter)` に非同期アダプタを渡すことで既存の生成処理を内部呼び出しに変更できます．アダプタの形式は `async def adapter(payload, emit): ...; return vrma_bytes`．`await emit('motion.chunk', chunk)` 等で途中経過を通知できます．サーバ側でマイクを開く必要はありません．

## テスト

```bash
pip install -e '.[test]'
python -m pytest -q
python -m voice_to_vrma --help
```

モックAPIと合成PCMによるテストを収録しています．実サーバの接続確認は上記ファイル入力・マイク入力のコマンドで行ってください．公開READMEに基づく実装で，実サーバの応答・音声認識品質・マイク実機は未検証です．

MIT License．依存ライブラリ・バックエンド・モデルにはそれぞれのライセンスが適用されます．

## v0.5.0 — 共通姿勢セッション

`VoiceToVRMA.generate()` および `render()` は任意の `session_id`，`initial_pose`，`target_pose` を受け付けます．VRM-Motion-Engine v0.11.0に引き渡し，音声認識・指示抽出後の生成で開始姿勢を共有します．`motion.extra.session_id` を設定した既存の連続SDK処理でも利用可能です．セッションはクライアント側の姿勢WebSocketで維持してください．
