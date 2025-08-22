# 動画と字幕（VTT）、音声を組み合わせて「盛り上がっていそうなシーン」を検出し、スコア順にトップ10を抽出するプログラム
# このコードを実行する度にスコアは変わるが、毎回ほとんどのシーンで「盛り上がっている」ような様子がみられる。

# 以下の外部ライブラリをいくつかインストールが必要
# pip install numpy librosa webvtt-py transformers torch scikit-learn scipy moviepy requests


# 補足
# torchは環境によって最適なインストールが異なり、

# cpuのみなら
# pip install torch

# cuda 11.8対応gpuがある場合
# pip install torch --index-url https://download.pytorch.org/whl/cu118


# ffmpegのインストール

# windowsの場合は、https://ffmpeg.org/download.html からダウンロードし、PATHを通す

# macの場合は、Homebrewを使ってインストールすることができる
# brew install ffmpeg


# 動画ファイルのダウンロード
# pip install yt-dlp
# yt-dlp -o "output.mp4" "https://intern2025.cloud.play.jp/talkevent/index.m3u8"

# 音声ファイルの抽出
# ffmpeg -i output.mp4 -vn -acodec pcm_s16le -ar 44100 -ac 1 audio.wav

import numpy as np
import librosa
import json
import webvtt
from transformers import BertJapaneseTokenizer, BertModel
import torch
from sklearn.preprocessing import MinMaxScaler
from scipy.signal import find_peaks
from scipy.spatial.distance import cosine
from moviepy.editor import VideoFileClip
from io import StringIO
import requests


AUDIO_FILE_PATH = "../media/audio.wav" # 抽出した音声ファイル
VTT_FILE_URL = "https://intern2025.cloud.play.jp/talkevent/subtitles.vtt" # 字幕ファイル
VIDEO_FILE_PATH = "../media/output.mp4" # 結合した動画ファイル
CHUNK_DURATION_SECONDS = 15 # 動画を何秒ごとに区切るか
MODEL_NAME = "sonoisa/sentence-bert-base-ja-mean-tokens-v2" # 日本語BERTモデル（hugging faceから）


class SentenceBertJapanese: # 日本語BERTモデルを使って文章をベクトル化
# embeddings（数値ベクトル）に変換すると、意味の比較などができる。

    def __init__(self, model_name_or_path, device=None):
        self.tokenizer = BertJapaneseTokenizer.from_pretrained(model_name_or_path)
        self.model = BertModel.from_pretrained(model_name_or_path)
        self.model.eval()

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model.to(device)

    def _mean_pooling(self, model_output, attention_mask):
        token_embeddings = model_output[0]
        mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float() # BERTの出力を平均化して文ベクトルを作る
        return torch.sum(token_embeddings * mask, 1) / torch.clamp(mask.sum(1), min=1e-9) # attention_maskで不要な部分を無視する

    @torch.no_grad()
    def encode(self, sentences, batch_size=8): # 複数の文をまとめてベクトル化
        all_embeddings = []
        for i in range(0, len(sentences), batch_size):
            batch = sentences[i:i + batch_size]
            encoded = self.tokenizer.batch_encode_plus(
                batch, padding="longest", truncation=True, return_tensors="pt"
            ).to(self.device)
            output = self.model(**encoded)
            sentence_embeddings = self._mean_pooling(output, encoded["attention_mask"]).to("cpu")
            all_embeddings.extend(sentence_embeddings)
        return torch.stack(all_embeddings).numpy()

def analyze_excitement_from_text_and_audio(video_path, audio_path, vtt_url, model):
    # 動画、音声、字幕を組み合わせて「盛り上がりシーン」を推定する

    # 字幕：意味の変化（話題の切り替わり）
    # 音声：声の大きさ（盛り上がり）
    # 文字数：発話の密度

    # これらを組み合わせてスコア化し、トップ10を抽出する。

    try:
        with VideoFileClip(video_path) as video:
            duration = video.duration # 動画の長さを取得
    except Exception as e:
        print(f"動画の読み込みに失敗しました: {e}")
        return []

    audio_y, audio_sr = librosa.load(audio_path, sr=4000) # 音声の読み込み（4kHzにリサンプリング）

    try:
        response = requests.get(vtt_url)
        response.raise_for_status()
        vtt = webvtt.read_buffer(StringIO(response.text)) # 字幕の読み込み
    except Exception as e:
        print(f"字幕ファイルの読み込みに失敗しました: {e}")
        return []

    num_chunks = int(np.ceil(duration / CHUNK_DURATION_SECONDS)) # 動画をチャンクに分割
    chunks_text = [""] * num_chunks
    for caption in vtt:
        chunk_index = int(caption.start_in_seconds // CHUNK_DURATION_SECONDS)
        if chunk_index < num_chunks:
            chunks_text[chunk_index] += caption.text + " "

    text_for_embedding = [text if text.strip() else "無音" for text in chunks_text] # 字幕テキストをベクトル化
    embeddings = model.encode(text_for_embedding, batch_size=8)

    # 発話の密度（文字数）
    speech_density_scores = np.array([len(text) for text in chunks_text])

    # 話題の変化（隣接チャンク間のベクトル類似度）
    topic_change_scores = np.zeros(num_chunks)
    for i in range(num_chunks - 1):
        topic_change_scores[i] = cosine(embeddings[i], embeddings[i + 1])

    # 声の大きさ
    audio_volume_scores = np.zeros(num_chunks)
    total_samples = len(audio_y)
    samples_per_chunk = total_samples // num_chunks
    for i in range(num_chunks):
        start = i * samples_per_chunk
        end = start + samples_per_chunk
        chunk_audio = audio_y[start:end]
        if len(chunk_audio) > 0:
            audio_volume_scores[i] = np.sqrt(np.mean(chunk_audio**2))

    # スコアを正規化して統合
    scaler = MinMaxScaler()
    sds_norm = scaler.fit_transform(speech_density_scores.reshape(-1, 1)).flatten()
    tcs_norm = scaler.fit_transform(topic_change_scores.reshape(-1, 1)).flatten()
    avs_norm = scaler.fit_transform(audio_volume_scores.reshape(-1, 1)).flatten()

    combined_score = (sds_norm * 0.4) + (tcs_norm * 0.5) + (avs_norm * 0.2)

    # ピーク検出（盛り上がりの山を見つける）
    peaks, _ = find_peaks(combined_score, height=0.4, distance=2)

    # 上位10シーンを抽出
    top_10_peaks = sorted(peaks, key=lambda p: combined_score[p], reverse=True)[:10]
    top_scenes = []
    for p in top_10_peaks:
        timestamp = p * CHUNK_DURATION_SECONDS + (CHUNK_DURATION_SECONDS / 2)
        score = combined_score[p]
        top_scenes.append((timestamp, score))

    # スコア順に並べて返す
    return sorted(top_scenes, key=lambda x: x[1], reverse=True)


if __name__ == "__main__":
    print("モデルを読み込み中") # 初回はダウンロードに時間がかかる
    model_instance = SentenceBertJapanese(MODEL_NAME)

    results = analyze_excitement_from_text_and_audio(
        VIDEO_FILE_PATH, AUDIO_FILE_PATH, VTT_FILE_URL, model_instance
    )

    if results:
        highlights_for_json = []
        print("盛り上がりシーン TOP10")
        for i, (timestamp, score) in enumerate(results):
            minutes = int(timestamp // 60)
            seconds = int(timestamp % 60)
            print(f"{i+1}位: {minutes:02d}:{seconds:02d} (スコア: {score:.3f})")
            highlights_for_json.append(
                {"time": timestamp, "label": f"{minutes:02d}分{seconds:02d}秒"}
            )

        try:
            with open("highlights.json", "w", encoding="utf-8") as f:
                json.dump(highlights_for_json, f, ensure_ascii=False, indent=2)
            print("解析結果をjsonに保存しました。")
        except Exception as e:
            print(f"結果保存時にエラー: {e}")
