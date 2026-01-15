# 🎬 VideoQualityCutter Web

動画の不要部分（ブレ・雑音）を自動検出・削除するWebアプリ

## 🚀 Streamlit Cloudへのデプロイ手順

### 1. GitHubリポジトリを作成

1. [GitHub](https://github.com) にログイン
2. 「New repository」をクリック
3. リポジトリ名を入力（例: `video-quality-cutter`）
4. 「Create repository」をクリック

### 2. ファイルをアップロード

以下の3ファイルをリポジトリにアップロード:

- `app.py` - メインアプリ
- `requirements.txt` - Pythonパッケージ
- `packages.txt` - システムパッケージ（FFmpeg）

### 3. Streamlit Cloudでデプロイ

1. [Streamlit Cloud](https://share.streamlit.io) にアクセス
2. 「New app」をクリック
3. GitHubアカウントを連携
4. リポジトリを選択
5. Main file: `app.py` を選択
6. 「Deploy!」をクリック

### 4. 完了！

数分でデプロイが完了し、URLが発行されます。

---

## 💻 ローカルで実行

```bash
# 依存パッケージインストール
pip install -r requirements.txt

# FFmpegインストール
# macOS: brew install ffmpeg
# Ubuntu: sudo apt install ffmpeg

# 実行
streamlit run app.py
```

ブラウザで `http://localhost:8501` が開きます。

---

## 📁 ファイル構成

```
video-quality-cutter-web/
├── app.py              # メインアプリ
├── requirements.txt    # Pythonパッケージ
├── packages.txt        # システムパッケージ
└── README.md           # このファイル
```

---

## 🔧 技術スタック

- **フレームワーク**: Streamlit
- **映像分析**: OpenCV（ラプラシアン分散法 + FFT）
- **音声分析**: librosa（SNR + ZCR）
- **動画処理**: FFmpeg

---

## 📝 ライセンス

MIT License
