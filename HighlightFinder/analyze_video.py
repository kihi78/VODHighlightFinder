# 動画、音声を組み合わせて「盛り上がっていそうなシーン」を検出し、スコア順にトップ10を抽出するプログラム
# ※このコードでは「盛り上がっている」の定義があまりよろしくない

# 以下の外部ライブラリをいくつかインストールが必要
# pip install opencv-python numpy moviepy scipy scikit-learn librosa


# ffmpegのインストール

# windowsの場合は、https://ffmpeg.org/download.html からダウンロードし、PATHを通す

# macの場合は、Homebrewを使ってインストールすることができる
# brew install ffmpeg


# 動画ファイルのダウンロード
# pip install yt-dlp
# yt-dlp -o "output.mp4" "https://intern2025.cloud.play.jp/talkevent/index.m3u8"

# 音声ファイルの抽出
# ffmpeg -i output.mp4 -vn -acodec pcm_s16le -ar 44100 -ac 1 audio.wav

import cv2
import numpy as np
from moviepy.editor import VideoFileClip
from scipy.signal import find_peaks
from sklearn.preprocessing import MinMaxScaler
import librosa
import json


VIDEO_FILE_PATH = "../media/output.mp4" # 1つにまとめた動画
AUDIO_FILE_PATH = "../media/audio.wav" # 音声のみ
PROCESS_FPS = 5 # 処理するフレームレート
RESIZE_WIDTH = 320 # リサイズの幅

def analyze_video_excitement(video_path, audio_path):
    print("動画を読み込み中")
    try:
        with VideoFileClip(video_path) as video:
            duration = video.duration
            fps = video.fps
    except Exception as e:
        print(f"エラー：動画ファイルから情報を取得できませんでした。：{e}")
        return []
    
    frame_interval = int(fps / PROCESS_FPS)
    
    print("音声を解析中")
    try:
        y, sr = librosa.load(audio_path, sr=PROCESS_FPS)
    except Exception as e:
        print(f"エラー：音声ファイルが読み込めませんでした。：{e}")
        return []

    frame_length = 2048
    hop_length = 512
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    
    num_video_frames = int(duration * PROCESS_FPS)
    audio_scores = np.interp(
        np.linspace(0, 1, num_video_frames),
        np.linspace(0, 1, len(rms)),
        rms
    )

    print("映像を解析中")
    cap = cv2.VideoCapture(video_path)
    prev_frame = None
    motion_scores = []
    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        if frame_count % frame_interval == 0:
            small_frame = cv2.resize(frame, (RESIZE_WIDTH, int(RESIZE_WIDTH * frame.shape[0] / frame.shape[1])))
            gray_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
            if prev_frame is not None:
                diff = cv2.absdiff(prev_frame, gray_frame)
                motion_scores.append(np.mean(diff))
            prev_frame = gray_frame
        frame_count += 1
    cap.release()

    print("スコアの統合とピークを検出中")
    min_length = min(len(motion_scores), len(audio_scores))
    motion_scores = np.array(motion_scores[:min_length])
    audio_scores = np.array(audio_scores[:min_length])
    
    CHUNK_SIZE_SECONDS = 300  # 300秒ごとに区切る、正規化とピーク検出
    CHUNK_SIZE_FRAMES = CHUNK_SIZE_SECONDS * PROCESS_FPS
    all_peaks = []
    
    combined_score_raw = (motion_scores * 0.4) + (audio_scores * 0.6) # 重み付けのみ

    for i in range(0, len(combined_score_raw), CHUNK_SIZE_FRAMES):
        chunk = combined_score_raw[i:i + CHUNK_SIZE_FRAMES]
        if len(chunk) < 10: # 小さすぎるチャンクはスキップ
            continue

        scaler = MinMaxScaler()
        chunk_normalized = scaler.fit_transform(chunk.reshape(-1, 1)).flatten() # チャンク内で正規化

        peaks, _ = find_peaks(chunk_normalized, height=0.4, distance=10 * PROCESS_FPS) # チャンク内でピークを検出

        for p in peaks:
            global_index = i + p
            all_peaks.append((global_index, chunk_normalized[p])) # 全体のフレームインデックスに変換して保存
            
    all_peaks.sort(key=lambda x: x[1], reverse=True) # ピークをスコアでソート
    top_10_peaks = all_peaks[:10]
    
    top_scenes = []
    for index, score in top_10_peaks:
        timestamp = index / PROCESS_FPS
        top_scenes.append((timestamp, score))
        
    return top_scenes

if __name__ == '__main__':
    top_10 = analyze_video_excitement(VIDEO_FILE_PATH, AUDIO_FILE_PATH) 
    
    if top_10:
        print("トップ10")
        highlights_for_json = []

        for i, (timestamp, score) in enumerate(top_10):
            minutes = int(timestamp // 60)
            seconds = int(timestamp % 60)
            print(f"{i+1}位：{minutes:02d}分{seconds:02d}秒")

            highlights_for_json.append({
                "time": timestamp,
                "label": f"{minutes:02d}分{seconds:02d}秒"
            })
            
        try:
            with open("highlights.json", "w", encoding="utf-8") as f:
                json.dump(highlights_for_json, f, ensure_ascii=False, indent=2)
            print("結果を保存")
        except Exception as e:
            print(f"保存エラー：{e}")
