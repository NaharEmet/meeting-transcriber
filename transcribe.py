#!/usr/bin/env python3
import os
import sys
import json
import subprocess
import argparse
import tempfile
from pathlib import Path

import assemblyai as aai
from dotenv import load_dotenv
from tqdm import tqdm

PROFILES_DIR = os.path.join(os.path.expanduser("~"), ".whisperx", "profiles")
CLIP_DURATION = 10.0
SPEAKER_MATCH_THRESHOLD = 0.85


def select_file():
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        title="Select a video/audio file",
        filetypes=[
            ("Media files", "*.mov *.mp4 *.avi *.mkv *.webm *.mp3 *.wav *.m4a"),
            ("All files", "*.*"),
        ],
    )
    root.destroy()

    if not file_path:
        print("No file selected.")
        sys.exit(1)

    return file_path


def select_model_and_speakers():
    import tkinter as tk
    from tkinter import ttk

    result = {"model": None, "speakers": 0}

    def on_select(model):
        try:
            result["speakers"] = int(speaker_var.get())
        except ValueError:
            result["speakers"] = 0
        result["model"] = model
        root.destroy()

    root = tk.Tk()
    root.title("Transcription Settings")
    root.geometry("420x340")
    root.resizable(False, False)

    tk.Label(root, text="Choose transcription model:", font=("Arial", 13, "bold")).pack(pady=(20, 5))

    frame = tk.Frame(root)
    frame.pack(pady=10)

    tk.Button(
        frame, text="Universal-3 Pro  (recommended)",
        command=lambda: on_select("universal-3-pro"),
        width=35, height=2, font=("Arial", 11),
    ).pack(pady=4)
    tk.Label(frame, text="$0.21/hr  —  Highest accuracy, best for English",
             font=("Arial", 9), fg="gray").pack()

    tk.Button(
        frame, text="Universal-2",
        command=lambda: on_select("universal-2"),
        width=35, height=2, font=("Arial", 11),
    ).pack(pady=4)
    tk.Label(frame, text="$0.15/hr  —  99 languages, good fallback",
             font=("Arial", 9), fg="gray").pack()

    tk.Label(root, text="Expected speakers (0 = auto):", font=("Arial", 11)).pack(pady=(15, 0))
    speaker_var = tk.StringVar(value="3")
    spinbox = ttk.Spinbox(root, from_=0, to=10, textvariable=speaker_var, width=5, font=("Arial", 12))
    spinbox.pack(pady=(5, 0))

    root.mainloop()

    if result["model"] is None:
        print("No model selected.")
        sys.exit(1)

    return result["model"], result["speakers"]


def extract_audio(input_path: str, output_path: str) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", input_path],
        capture_output=True, text=True,
    )
    try:
        duration = float(result.stdout.strip())
    except ValueError:
        duration = 0.0

    cmd = [
        "ffmpeg", "-i", input_path,
        "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
        "-y", output_path,
    ]

    with tqdm(total=100, desc="Extracting audio", unit="%",
              bar_format="{l_bar}{bar}| {desc}: {n}% [{elapsed}]") as pbar:
        process = subprocess.Popen(cmd, stderr=subprocess.PIPE, universal_newlines=True)
        for line in process.stderr:
            if "time=" in line and duration > 0:
                try:
                    time_part = line.split("time=")[1].split()[0]
                    h, m, s = time_part.split(":")
                    cur = int(h) * 3600 + int(m) * 60 + float(s)
                    pbar.n = min(99, int((cur / duration) * 100))
                    pbar.refresh()
                except (ValueError, IndexError):
                    pass
        process.wait()
        pbar.n = 100
        pbar.refresh()
        pbar.close()

    return duration


def load_profiles():
    if not os.path.isdir(PROFILES_DIR):
        return {}
    profiles = {}
    for fname in sorted(os.listdir(PROFILES_DIR)):
        if fname.endswith(".wav"):
            name = fname[:-4]
            profiles[name] = os.path.join(PROFILES_DIR, fname)
    return profiles


def save_profile(name: str, audio_path: str, start_sec: float):
    os.makedirs(PROFILES_DIR, exist_ok=True)
    out_path = os.path.join(PROFILES_DIR, f"{name}.wav")
    subprocess.run([
        "ffmpeg", "-y", "-i", audio_path,
        "-ss", str(start_sec), "-t", str(CLIP_DURATION),
        "-ar", "16000", "-ac", "1", out_path,
    ], capture_output=True)
    return out_path


def _mfcc_vector(wav_path):
    import librosa
    import numpy as np

    y, sr = librosa.load(wav_path, sr=16000)
    if len(y) == 0:
        return None
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, fmin=80, fmax=7800)
    return mfcc.mean(axis=1)


def identify_speakers(transcript, audio_path):
    profiles = load_profiles()
    if not profiles:
        return {}

    import numpy as np

    print("Computing MFCC profiles for known speaker(s)...")
    profile_vecs = {}
    for name, path in profiles.items():
        vec = _mfcc_vector(path)
        if vec is not None:
            profile_vecs[name] = vec

    if not profile_vecs:
        return {}

    first_utterances = {}
    for utt in transcript.utterances:
        if utt.speaker not in first_utterances:
            first_utterances[utt.speaker] = utt

    mapping = {}
    for speaker in sorted(first_utterances.keys()):
        utt = first_utterances[speaker]
        start_sec = utt.start / 1000

        clip = os.path.join(tempfile.gettempdir(), f"whisperx_match_{speaker}.wav")
        subprocess.run([
            "ffmpeg", "-y", "-i", audio_path,
            "-ss", str(start_sec), "-t", str(CLIP_DURATION),
            "-ar", "16000", "-ac", "1", clip,
        ], capture_output=True)

        vec = _mfcc_vector(clip)
        os.unlink(clip)

        if vec is None:
            continue

        best_name = None
        best_score = -1.0
        for pname, pvec in profile_vecs.items():
            sim = float(np.dot(vec, pvec) / (np.linalg.norm(vec) * np.linalg.norm(pvec)))
            if sim > best_score:
                best_score = sim
                best_name = pname

        if best_score >= SPEAKER_MATCH_THRESHOLD:
            mapping[speaker] = best_name
            print(f"  ✓ Speaker {speaker} → {best_name}  ({best_score:.2f})")

    if mapping:
        print()

    return mapping


def map_speaker_names(transcript, audio_path, known_mapping):
    import tkinter as tk
    from tkinter import simpledialog

    first_utterances = {}
    for utt in transcript.utterances:
        if utt.speaker not in first_utterances:
            first_utterances[utt.speaker] = utt

    mapping = dict(known_mapping)
    for speaker in sorted(first_utterances.keys()):
        if speaker in mapping:
            continue

        utt = first_utterances[speaker]
        start_sec = utt.start / 1000
        clip_path = os.path.join(tempfile.gettempdir(), f"whisperx_{speaker}.wav")
        subprocess.run([
            "ffmpeg", "-y", "-i", audio_path,
            "-ss", str(start_sec), "-t", str(CLIP_DURATION),
            "-ar", "16000", "-ac", "1", clip_path,
        ], capture_output=True)

        print(f"\nPlaying 10s clip for Speaker {speaker}...")
        subprocess.run(["ffplay", "-nodisp", "-autoexit", clip_path],
                       capture_output=True)

        root = tk.Tk()
        root.withdraw()
        name = simpledialog.askstring("Name Speaker",
            f"Enter name for Speaker {speaker}:")
        root.destroy()

        label = name.strip() if name and name.strip() else f"SPEAKER_{speaker}"
        mapping[speaker] = label
        save_profile(label, audio_path, start_sec)
        os.unlink(clip_path)

    return mapping


def transcribe(audio_path: str, model_name: str, speakers_expected: int = 0) -> aai.Transcript:
    config = aai.TranscriptionConfig(
        speech_models=[model_name],
        speaker_labels=True,
        speakers_expected=speakers_expected if speakers_expected > 0 else None,
    )

    transcriber = aai.Transcriber(config=config)
    print(f"\nTranscribing with {model_name}...")
    with tqdm(total=1, desc="Transcribing", bar_format="{l_bar}{bar}| {elapsed}") as pbar:
        transcript = transcriber.transcribe(audio_path)
        pbar.update(1)

    return transcript


def write_output(transcript, input_path: str, output_path: str,
                 duration: float, model_name: str, speaker_names: dict):
    segments = []
    speakers = set()

    for utt in transcript.utterances:
        speaker = speaker_names.get(utt.speaker, f"SPEAKER_{utt.speaker}")
        speakers.add(speaker)
        segments.append({
            "start": round(utt.start / 1000, 2),
            "end": round(utt.end / 1000, 2),
            "text": utt.text,
            "speaker": speaker,
        })

    output = {
        "file": Path(input_path).name,
        "duration_sec": round(duration, 2),
        "model": model_name,
        "speakers": sorted(speakers),
        "segments": segments,
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nDone  ->  {output_path}")
    print(f"          Speakers: {len(speakers)}  |  Segments: {len(segments)}  |  Duration: {duration:.0f}s")
    if transcript.status == aai.TranscriptStatus.error:
        print(f"          Error: {transcript.error}")


def main():
    load_dotenv()

    api_key = os.getenv("ASSEMBLYAI_API_KEY")
    if not api_key:
        print("ASSEMBLYAI_API_KEY not found in .env")
        sys.exit(1)

    aai.settings.api_key = api_key

    parser = argparse.ArgumentParser(description="Transcribe media with speaker labels via AssemblyAI")
    parser.add_argument("file", nargs="?", help="Path to media file (opens dialog if omitted)")
    args = parser.parse_args()

    input_path = args.file if args.file else select_file()

    if not os.path.exists(input_path):
        print(f"File not found: {input_path}")
        sys.exit(1)

    model_name, speakers_expected = select_model_and_speakers()

    temp_wav = Path(input_path).with_suffix(".wav")
    try:
        duration = extract_audio(input_path, str(temp_wav))

        transcript = transcribe(str(temp_wav), model_name, speakers_expected)

        auto_mapping = identify_speakers(transcript, str(temp_wav))
        speaker_names = map_speaker_names(transcript, str(temp_wav), auto_mapping)

        output_path = Path(input_path).with_suffix(".json")
        write_output(transcript, input_path, str(output_path), duration, model_name, speaker_names)
    finally:
        if temp_wav.exists():
            temp_wav.unlink()


if __name__ == "__main__":
    main()
