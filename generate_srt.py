from faster_whisper import WhisperModel
import sys

def format_timestamp(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

def generate_srt(video_path, output_path, language="he"):
    print(f"Loading model (large-v3)...")
    model = WhisperModel("medium", device="cuda", compute_type="float16")

    print(f"Transcribing {video_path} (language: {language})...")
    segments, info = model.transcribe(video_path, language=language, beam_size=5)
    print(f"Detected language: {info.language} (probability: {info.language_probability:.2f})")

    import sys, io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    with open(output_path, "w", encoding="utf-8") as f:
        for i, segment in enumerate(segments, 1):
            start = format_timestamp(segment.start)
            end = format_timestamp(segment.end)
            f.write(f"{i}\n{start} --> {end}\n{segment.text.strip()}\n\n")
            print(f"[{start} --> {end}] {segment.text.strip()}")

    print(f"\nDone! Saved to {output_path}")

if __name__ == "__main__":
    video = sys.argv[1] if len(sys.argv) > 1 else r"d:\aladin.avi"
    output = sys.argv[2] if len(sys.argv) > 2 else video.rsplit(".", 1)[0] + ".srt"
    generate_srt(video, output)
