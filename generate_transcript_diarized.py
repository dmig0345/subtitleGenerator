from faster_whisper import WhisperModel
from pyannote.audio import Pipeline
import sys
import os
import argparse


def get_speaker_for_segment(seg_start, seg_end, diarization):
    """Find the speaker with the most overlap for a given time segment."""
    best_speaker = "UNKNOWN"
    best_overlap = 0.0
    for turn, _, speaker in diarization.speaker_diarization.itertracks(yield_label=True):
        overlap_start = max(seg_start, turn.start)
        overlap_end = min(seg_end, turn.end)
        overlap = max(0.0, overlap_end - overlap_start)
        if overlap > best_overlap:
            best_overlap = overlap
            best_speaker = speaker
    return best_speaker


def convert_to_wav(audio_path):
    """Convert audio to WAV format for pyannote compatibility."""
    import subprocess
    import tempfile
    wav_path = os.path.join(tempfile.gettempdir(), "diarize_input.wav")
    print(f"Converting {os.path.basename(audio_path)} to WAV for diarization...")
    subprocess.run(
        ["ffmpeg", "-y", "-i", audio_path, "-ar", "16000", "-ac", "1", wav_path],
        check=True, capture_output=True,
    )
    return wav_path


def generate_diarized_transcript(audio_path, output_path, language="he", hf_token=None, min_speakers=None, max_speakers=None):
    hf_token = hf_token or os.environ.get("HF_TOKEN")
    if not hf_token:
        print("Error: Hugging Face token required. Set HF_TOKEN env var or pass --hf-token.")
        print("Get your token at https://huggingface.co/settings/tokens")
        print("You must also accept the model terms at https://huggingface.co/pyannote/speaker-diarization-3.1")
        sys.exit(1)

    # Convert to WAV for reliable diarization (m4a/compressed formats can cause sample count mismatches)
    wav_path = convert_to_wav(audio_path)

    # Step 1: Speaker diarization
    print("Loading diarization pipeline...")
    diarization_pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1", token=hf_token
    )
    import torch
    diarization_pipeline.to(torch.device("cuda"))

    diarize_kwargs = {}
    if min_speakers is not None:
        diarize_kwargs["min_speakers"] = min_speakers
    if max_speakers is not None:
        diarize_kwargs["max_speakers"] = max_speakers

    print(f"Running speaker diarization on {audio_path}...")
    diarization = diarization_pipeline(wav_path, **diarize_kwargs)

    speakers = set(label for _, _, label in diarization.speaker_diarization.itertracks(yield_label=True))
    print(f"Detected {len(speakers)} speakers: {', '.join(sorted(speakers))}")

    # Step 2: Transcription
    print("Loading Whisper model (large-v3)...")
    model = WhisperModel("large-v3", device="cuda", compute_type="float16")

    # Get audio duration for progress tracking
    import av as _av
    with _av.open(audio_path) as container:
        duration = float(container.duration) / 1_000_000  # microseconds to seconds
    print(f"Audio duration: {duration:.1f}s ({duration/60:.1f} min)")

    print(f"Transcribing (language: {language})...")
    segments, info = model.transcribe(audio_path, language=language, beam_size=5)
    print(f"Detected language: {info.language} (probability: {info.language_probability:.2f})")

    # Step 3: Merge - assign speakers to transcription segments
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

    lines = []
    last_pct = -1
    for segment in segments:
        pct = int(segment.end / duration * 100) if duration > 0 else 0
        pct = min(pct, 100)
        if pct >= last_pct + 5:
            print(f"  Transcribing... {pct}%", flush=True)
            last_pct = pct
        speaker = get_speaker_for_segment(segment.start, segment.end, diarization)
        text = segment.text.strip()
        lines.append((speaker, text))

    # Merge consecutive segments from the same speaker
    merged = []
    for speaker, text in lines:
        if merged and merged[-1][0] == speaker:
            merged[-1] = (speaker, merged[-1][1] + " " + text)
        else:
            merged.append((speaker, text))

    with open(output_path, "w", encoding="utf-8") as f:
        for speaker, text in merged:
            line = f"{speaker}: {text}"
            f.write(line + "\n\n")
            print(line)

    print(f"\nDone! Saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Transcribe audio with speaker diarization")
    parser.add_argument("audio", nargs="?", default=r"d:\aladin.avi", help="Path to audio file")
    parser.add_argument("output", nargs="?", default=None, help="Output text file path")
    parser.add_argument("language", nargs="?", default="he", help="Language code (default: he)")
    parser.add_argument("--hf-token", default=None, help="Hugging Face access token")
    parser.add_argument("--min-speakers", type=int, default=None, help="Minimum number of speakers")
    parser.add_argument("--max-speakers", type=int, default=None, help="Maximum number of speakers")
    args = parser.parse_args()

    output = args.output or args.audio.rsplit(".", 1)[0] + "_diarized.txt"
    generate_diarized_transcript(args.audio, output, args.language, args.hf_token, args.min_speakers, args.max_speakers)
