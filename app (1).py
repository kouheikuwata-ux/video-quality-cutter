"""
🎬 VideoQualityCutter - Streamlit Web App
動画の不要部分（ブレ・雑音）を自動検出・削除
"""

import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import subprocess
import shutil
import json
import zipfile
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional, Tuple
import base64

# librosaはオプショナル
try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False


# ==================== 分析エンジン ====================

@dataclass
class SegmentInfo:
    index: int
    start_time: float
    end_time: float
    duration: float
    blur_score: float
    noise_score: float
    total_score: float
    status: str
    file_path: Optional[str] = None


class BlurDetector:
    @staticmethod
    def detect_laplacian(frame: np.ndarray) -> float:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        variance = laplacian.var()
        score = min(100, (variance / 500) * 100)
        return score
    
    @staticmethod
    def detect_fft(frame: np.ndarray) -> float:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        magnitude = 20 * np.log(np.abs(fshift) + 1)
        rows, cols = gray.shape
        crow, ccol = rows // 2, cols // 2
        mask = np.ones((rows, cols), np.uint8)
        r = min(60, rows // 4, cols // 4)
        mask[crow-r:crow+r, ccol-r:ccol+r] = 0
        high_freq = np.sum(magnitude * mask)
        total = np.sum(magnitude)
        ratio = high_freq / total if total > 0 else 0
        score = min(100, ratio * 150)
        return score
    
    def analyze_segment(self, video_path: str, sample_count: int = 5) -> float:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return 0.0
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames == 0:
            cap.release()
            return 0.0
        
        interval = max(1, total_frames // sample_count)
        scores = []
        
        for i in range(sample_count):
            frame_pos = min(i * interval, total_frames - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_pos)
            ret, frame = cap.read()
            
            if ret and frame is not None:
                lap_score = self.detect_laplacian(frame)
                fft_score = self.detect_fft(frame)
                scores.append((lap_score + fft_score) / 2)
        
        cap.release()
        return np.mean(scores) if scores else 0.0


class AudioAnalyzer:
    def analyze_segment(self, audio_path: str) -> float:
        if not LIBROSA_AVAILABLE:
            return 50.0
        
        try:
            y, sr = librosa.load(audio_path, sr=22050, duration=30)
            if len(y) == 0:
                return 50.0
            
            rms = librosa.feature.rms(y=y)[0]
            zcr = librosa.feature.zero_crossing_rate(y)[0]
            
            noise_floor = np.percentile(rms, 10) + 1e-10
            signal_level = np.percentile(rms, 90) + 1e-10
            snr_estimate = 20 * np.log10(signal_level / noise_floor)
            
            zcr_score = min(100, np.mean(zcr) * 500)
            snr_score = max(0, 100 - (snr_estimate * 2))
            noise_score = (zcr_score * 0.4 + snr_score * 0.6)
            
            return min(100, max(0, noise_score))
        except:
            return 50.0


class VideoProcessor:
    def __init__(self):
        self.blur_detector = BlurDetector()
        self.audio_analyzer = AudioAnalyzer()
    
    def get_duration(self, video_path: str) -> float:
        try:
            result = subprocess.run(
                ['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                 '-of', 'default=noprint_wrappers=1:nokey=1', video_path],
                capture_output=True, text=True
            )
            return float(result.stdout.strip())
        except:
            return 0.0
    
    def split_segment(self, input_path: str, output_path: str, start_time: float, duration: float) -> bool:
        try:
            cmd = ['ffmpeg', '-y', '-v', 'error', '-ss', str(start_time),
                   '-i', input_path, '-t', str(duration), '-c', 'copy', output_path]
            result = subprocess.run(cmd, capture_output=True)
            return result.returncode == 0
        except:
            return False
    
    def extract_audio(self, video_path: str, audio_path: str) -> bool:
        try:
            cmd = ['ffmpeg', '-y', '-v', 'error', '-i', video_path,
                   '-vn', '-acodec', 'pcm_s16le', '-ar', '22050', '-ac', '1', audio_path]
            result = subprocess.run(cmd, capture_output=True)
            return result.returncode == 0
        except:
            return False
    
    def merge_segments(self, segment_paths: List[str], output_path: str) -> bool:
        if not segment_paths:
            return False
        
        try:
            with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
                for path in segment_paths:
                    f.write(f"file '{path}'\n")
                list_path = f.name
            
            cmd = ['ffmpeg', '-y', '-v', 'error', '-f', 'concat', '-safe', '0',
                   '-i', list_path, '-c', 'copy', output_path]
            result = subprocess.run(cmd, capture_output=True)
            os.unlink(list_path)
            return result.returncode == 0
        except:
            return False
    
    def calculate_score(self, blur_score: float, noise_score: float, blur_weight: float = 0.6) -> Tuple[float, str]:
        video_quality = blur_score
        audio_quality = 100 - noise_score
        total_score = video_quality * blur_weight + audio_quality * (1 - blur_weight)
        
        if total_score >= 60:
            status = 'keep'
        elif total_score >= 35:
            status = 'review'
        else:
            status = 'delete'
        
        return (total_score, status)


def format_time(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def process_video(input_path: str, segment_duration: float, progress_bar, status_text) -> dict:
    """動画を処理してセグメント分析"""
    processor = VideoProcessor()
    
    # 動画情報取得
    total_duration = processor.get_duration(input_path)
    if total_duration == 0:
        raise ValueError("動画の長さを取得できませんでした")
    
    segment_count = int(np.ceil(total_duration / segment_duration))
    
    # 一時ディレクトリ作成
    temp_dir = tempfile.mkdtemp()
    segments = []
    
    try:
        for i in range(segment_count):
            start_time = i * segment_duration
            duration = min(segment_duration, total_duration - start_time)
            
            # 進捗更新
            progress = (i + 1) / segment_count
            progress_bar.progress(progress)
            status_text.text(f"分析中... {i+1}/{segment_count} ({format_time(start_time)})")
            
            # セグメント切り出し
            segment_path = os.path.join(temp_dir, f'segment_{i:04d}.mp4')
            if not processor.split_segment(input_path, segment_path, start_time, duration):
                continue
            
            # ブレ検知
            blur_score = processor.blur_detector.analyze_segment(segment_path)
            
            # 音声分析
            audio_path = os.path.join(temp_dir, f'audio_{i:04d}.wav')
            noise_score = 50.0
            if processor.extract_audio(segment_path, audio_path):
                noise_score = processor.audio_analyzer.analyze_segment(audio_path)
                if os.path.exists(audio_path):
                    os.unlink(audio_path)
            
            # 総合スコア
            total_score, status = processor.calculate_score(blur_score, noise_score)
            
            segment = SegmentInfo(
                index=i,
                start_time=start_time,
                end_time=start_time + duration,
                duration=duration,
                blur_score=blur_score,
                noise_score=noise_score,
                total_score=total_score,
                status=status,
                file_path=segment_path
            )
            segments.append(segment)
        
        # 結果集計
        keep_segments = [s for s in segments if s.status == 'keep']
        review_segments = [s for s in segments if s.status == 'review']
        delete_segments = [s for s in segments if s.status == 'delete']
        
        # 保持セグメントを結合
        output_path = None
        keep_paths = [s.file_path for s in keep_segments if s.file_path]
        if keep_paths:
            output_path = os.path.join(temp_dir, 'output_clean.mp4')
            processor.merge_segments(keep_paths, output_path)
        
        output_duration = sum(s.duration for s in keep_segments)
        
        return {
            'total_duration': total_duration,
            'output_duration': output_duration,
            'segment_count': segment_count,
            'keep_count': len(keep_segments),
            'review_count': len(review_segments),
            'delete_count': len(delete_segments),
            'segments': segments,
            'output_path': output_path,
            'temp_dir': temp_dir
        }
        
    except Exception as e:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise e


# ==================== Streamlit UI ====================

st.set_page_config(
    page_title="🎬 VideoQualityCutter",
    page_icon="🎬",
    layout="wide"
)

# カスタムCSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        padding: 1rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .status-keep {
        color: #28a745;
        font-weight: bold;
    }
    .status-review {
        color: #ffc107;
        font-weight: bold;
    }
    .status-delete {
        color: #dc3545;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# ヘッダー
st.markdown('<div class="main-header">🎬 VideoQualityCutter</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">動画の不要部分（ブレ・雑音）を自動検出・削除</div>', unsafe_allow_html=True)

# FFmpegチェック
try:
    subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
except:
    st.error("⚠️ FFmpegがインストールされていません。先にFFmpegをインストールしてください。")
    st.stop()

# サイドバー設定
with st.sidebar:
    st.header("⚙️ 設定")
    
    segment_duration = st.slider(
        "セグメント長（秒）",
        min_value=5,
        max_value=30,
        value=10,
        step=5,
        help="動画を何秒単位で分析するか"
    )
    
    st.divider()
    
    st.markdown("### 📊 判定基準")
    st.markdown("""
    | スコア | 判定 |
    |--------|------|
    | 60-100 | ✅ 保持 |
    | 35-59 | ⚠️ 要確認 |
    | 0-34 | ❌ 削除 |
    """)
    
    st.divider()
    
    st.markdown("### ℹ️ 情報")
    st.markdown(f"- 音声分析: {'✅ 有効' if LIBROSA_AVAILABLE else '❌ 無効'}")
    st.markdown("- 処理: 100%ローカル")

# メインエリア
uploaded_file = st.file_uploader(
    "🎬 動画をアップロード",
    type=['mp4', 'mov', 'avi', 'mkv', 'webm'],
    help="MP4, MOV, AVI, MKV, WebM形式に対応"
)

if uploaded_file is not None:
    # 一時ファイルに保存
    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
        tmp_file.write(uploaded_file.read())
        input_path = tmp_file.name
    
    st.success(f"✅ アップロード完了: {uploaded_file.name}")
    
    # プレビュー
    col1, col2 = st.columns([2, 1])
    with col1:
        st.video(input_path)
    
    with col2:
        processor = VideoProcessor()
        duration = processor.get_duration(input_path)
        st.metric("動画の長さ", format_time(duration))
        st.metric("セグメント数", f"{int(np.ceil(duration / segment_duration))} 個")
    
    # 処理開始ボタン
    if st.button("🚀 処理開始", type="primary", use_container_width=True):
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            result = process_video(input_path, segment_duration, progress_bar, status_text)
            
            status_text.text("✅ 分析完了!")
            
            # 結果表示
            st.divider()
            st.header("📊 分析結果")
            
            # メトリクス
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("元の長さ", format_time(result['total_duration']))
            with col2:
                st.metric("処理後", format_time(result['output_duration']), 
                         delta=f"-{format_time(result['total_duration'] - result['output_duration'])}")
            with col3:
                reduction = (1 - result['output_duration'] / result['total_duration']) * 100
                st.metric("削減率", f"{reduction:.1f}%")
            with col4:
                st.metric("セグメント", f"{result['segment_count']} 個")
            
            # 内訳
            st.divider()
            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown(f"### ✅ 保持: {result['keep_count']} 件")
            with col2:
                st.markdown(f"### ⚠️ 要確認: {result['review_count']} 件")
            with col3:
                st.markdown(f"### ❌ 削除: {result['delete_count']} 件")
            
            # プログレスバー風の表示
            total = result['segment_count']
            if total > 0:
                keep_pct = result['keep_count'] / total
                review_pct = result['review_count'] / total
                delete_pct = result['delete_count'] / total
                
                st.markdown(f"""
                <div style="display: flex; height: 30px; border-radius: 5px; overflow: hidden;">
                    <div style="width: {keep_pct*100}%; background: #28a745;"></div>
                    <div style="width: {review_pct*100}%; background: #ffc107;"></div>
                    <div style="width: {delete_pct*100}%; background: #dc3545;"></div>
                </div>
                """, unsafe_allow_html=True)
            
            # セグメント詳細
            st.divider()
            st.header("📋 セグメント詳細")
            
            segment_data = []
            for s in result['segments']:
                status_icon = {'keep': '✅', 'review': '⚠️', 'delete': '❌'}[s.status]
                segment_data.append({
                    'セグメント': f"#{s.index}",
                    '時間': f"{format_time(s.start_time)} - {format_time(s.end_time)}",
                    'ブレ': f"{s.blur_score:.1f}",
                    '雑音': f"{s.noise_score:.1f}",
                    '総合': f"{s.total_score:.1f}",
                    '判定': f"{status_icon} {s.status}"
                })
            
            st.dataframe(segment_data, use_container_width=True)
            
            # ダウンロード
            if result['output_path'] and os.path.exists(result['output_path']):
                st.divider()
                st.header("📥 ダウンロード")
                
                with open(result['output_path'], 'rb') as f:
                    video_bytes = f.read()
                
                output_name = Path(uploaded_file.name).stem + "_clean.mp4"
                
                st.download_button(
                    label="🎬 処理済み動画をダウンロード",
                    data=video_bytes,
                    file_name=output_name,
                    mime="video/mp4",
                    type="primary",
                    use_container_width=True
                )
                
                st.video(result['output_path'])
            
            # クリーンアップ
            if 'temp_dir' in result:
                shutil.rmtree(result['temp_dir'], ignore_errors=True)
                
        except Exception as e:
            st.error(f"❌ エラー: {str(e)}")
        
        finally:
            if os.path.exists(input_path):
                os.unlink(input_path)

else:
    # 未アップロード時の説明
    st.info("👆 動画ファイルをアップロードしてください")
    
    with st.expander("📖 使い方"):
        st.markdown("""
        ### 使い方
        
        1. **動画をアップロード** - 上のエリアに動画をドラッグ&ドロップ
        2. **設定を調整**（任意）- サイドバーでセグメント長を変更
        3. **処理開始** - ボタンをクリック
        4. **結果確認** - 分析結果を確認
        5. **ダウンロード** - 処理済み動画をダウンロード
        
        ### 分析内容
        
        - **ブレ検知**: ラプラシアン分散法 + FFT解析
        - **雑音検知**: SNR推定 + Zero Crossing Rate
        
        ### 対応フォーマット
        
        MP4, MOV, AVI, MKV, WebM
        """)
    
    with st.expander("🔧 ローカルセットアップ"):
        st.markdown("""
        ### ローカルで実行する場合
        
        ```bash
        # 1. 依存パッケージインストール
        pip install streamlit opencv-python numpy librosa
        
        # 2. FFmpegインストール
        # macOS: brew install ffmpeg
        # Ubuntu: sudo apt install ffmpeg
        
        # 3. 実行
        streamlit run app.py
        ```
        """)

# フッター
st.divider()
st.markdown("""
<div style="text-align: center; color: #666; font-size: 0.8rem;">
    🎬 VideoQualityCutter - 動画品質分析・自動カットツール<br>
    100%ローカル処理 | クラウドAPI不要 | 無料
</div>
""", unsafe_allow_html=True)
