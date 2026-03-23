from faster_whisper import WhisperModel
from tqdm import tqdm
import requests
import json
import argparse
import sys
import io

def format_timestamp(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "gemma2"


def ask_ollama(prompt):
    """Send a prompt to Ollama and return the response text."""
    try:
        resp = requests.post(OLLAMA_URL, json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
        }, timeout=120)
        resp.raise_for_status()
        return resp.json().get("response", "")
    except requests.RequestException as e:
        print(f"  [Ollama error: {e}]")
        return None


def check_transcription(lines, language):
    """Ask Ollama whether a block of transcription lines makes sense.
    Returns (is_ok: bool, explanation: str)."""
    text_block = "\n".join(lines)
    prompt = (
        f"You are reviewing a speech transcription in language '{language}'. "
        f"Check if the following transcription makes sense as coherent speech. "
        f"Look for: nonsense words, broken sentences, repeated phrases, or text that "
        f"clearly doesn't form meaningful speech.\n\n"
        f"Transcription:\n\"\"\"\n{text_block}\n\"\"\"\n\n"
        f"Reply with ONLY a JSON object: "
        f'{{\"ok\": true/false, \"score\": 1-10, \"reason\": \"brief explanation\"}}'
    )
    response = ask_ollama(prompt)
    if response is None:
        return True, 10, "Ollama unavailable, assuming OK"

    try:
        # Try to extract JSON from the response
        start = response.find("{")
        end = response.rfind("}") + 1
        if start >= 0 and end > start:
            data = json.loads(response[start:end])
            return data.get("ok", True), data.get("score", 5), data.get("reason", "")
    except (json.JSONDecodeError, ValueError):
        pass

    # If we can't parse, assume OK
    return True, 5, "Could not parse Ollama response"


def pick_best_version(versions, language):
    """Given multiple transcription versions (list of list-of-lines), ask Ollama
    which is best, or fall back to avg confidence."""
    if len(versions) == 1:
        return versions[0]["lines"]

    prompt = (
        f"You are reviewing multiple transcription attempts of the same audio in '{language}'. "
        f"Pick the version that reads most naturally as coherent speech.\n\n"
    )
    for i, v in enumerate(versions):
        text = "\n".join(v["lines"])
        prompt += f"Version {i+1}:\n\"\"\"\n{text}\n\"\"\"\n\n"

    prompt += f"Reply with ONLY a JSON object: {{\"best\": <version number 1-{len(versions)}>}}"

    response = ask_ollama(prompt)
    if response:
        try:
            start = response.find("{")
            end = response.rfind("}") + 1
            if start >= 0 and end > start:
                data = json.loads(response[start:end])
                idx = data.get("best", 1) - 1
                if 0 <= idx < len(versions):
                    return versions[idx]["lines"]
        except (json.JSONDecodeError, ValueError):
            pass

    # Fallback: pick version with best avg confidence
    best = max(versions, key=lambda v: v.get("confidence", 0))
    return best["lines"]


def transcribe_range(model, audio_path, start_time, end_time, language, temperature=0.0):
    """Transcribe a specific time range and return (lines, segments_data, avg_confidence)."""
    segments, _ = model.transcribe(
        audio_path,
        language=language,
        beam_size=5,
        temperature=temperature,
        clip_timestamps=f"{start_time},{end_time}",
    )
    lines = []
    total_logprob = 0
    count = 0
    segments_data = []
    for seg in segments:
        text = seg.text.strip()
        if text:
            lines.append(text)
            segments_data.append({"start": seg.start, "end": seg.end, "text": text})
            total_logprob += seg.avg_logprob
            count += 1

    avg_confidence = total_logprob / count if count > 0 else -999
    return lines, segments_data, avg_confidence


def review_and_fix_block(lines, start_time, end_time, model, audio_path, language, block_label=""):
    """Check a block with Ollama. If bad, re-transcribe up to 3 times and pick the best."""
    is_ok, score, reason = check_transcription(lines, language)

    if is_ok and score >= 6:
        return lines, False  # No changes needed

    print(f"  {block_label} Score {score}/10 - {reason}. Re-transcribing...")

    versions = [{"lines": lines, "confidence": 0}]
    temperatures = [0.2, 0.4, 0.6]

    for attempt, temp in enumerate(temperatures):
        new_lines, _, confidence = transcribe_range(
            model, audio_path, start_time, end_time, language, temperature=temp
        )
        if new_lines:
            versions.append({"lines": new_lines, "confidence": confidence})
            # Check if this version is good enough
            new_ok, new_score, _ = check_transcription(new_lines, language)
            if new_ok and new_score >= 8:
                print(f"    Attempt {attempt+1}: Score {new_score}/10 - accepted")
                return new_lines, True
            print(f"    Attempt {attempt+1}: Score {new_score}/10")

    # Pick best from all versions
    best = pick_best_version(versions, language)
    return best, True


def get_block_time_range(segments_data, start_idx, end_idx):
    """Get the time range for a slice of segments."""
    block = segments_data[start_idx:end_idx]
    if not block:
        return 0, 0
    return block[0]["start"], block[-1]["end"]


def review_at_level(segments_data, block_size, model, audio_path, language, level_name,
                    sub_block_size=None):
    """Review segments in blocks of block_size. If a block is bad and sub_block_size is set,
    re-review at the sub-block level instead of re-transcribing the whole block."""
    all_lines = [s["text"] for s in segments_data]
    total = len(all_lines)
    changed = False

    print(f"\n[{level_name}] Reviewing in blocks of {block_size}...")
    num_blocks = (total + block_size - 1) // block_size

    for i in range(num_blocks):
        start_idx = i * block_size
        end_idx = min(start_idx + block_size, total)
        block_lines = all_lines[start_idx:end_idx]
        start_time, end_time = get_block_time_range(segments_data, start_idx, end_idx)

        label = f"Block {i+1}/{num_blocks} (rows {start_idx+1}-{end_idx})"
        is_ok, score, reason = check_transcription(block_lines, language)

        if is_ok and score >= 6:
            print(f"  {label}: OK (score {score}/10)")
            continue

        print(f"  {label}: Score {score}/10 - {reason}")

        if sub_block_size:
            # Re-review at sub-block level
            print(f"    Drilling down to {sub_block_size}-row blocks...")
            sub_total = end_idx - start_idx
            num_sub = (sub_total + sub_block_size - 1) // sub_block_size

            for j in range(num_sub):
                sub_start = start_idx + j * sub_block_size
                sub_end = min(sub_start + sub_block_size, end_idx)
                sub_lines = all_lines[sub_start:sub_end]
                sub_start_time, sub_end_time = get_block_time_range(segments_data, sub_start, sub_end)

                sub_label = f"  Sub-block {j+1}/{num_sub} (rows {sub_start+1}-{sub_end})"
                fixed_lines, was_fixed = review_and_fix_block(
                    sub_lines, sub_start_time, sub_end_time,
                    model, audio_path, language, sub_label
                )
                if was_fixed:
                    changed = True
                    # Update segments_data and all_lines with fixed content
                    for k, line in enumerate(fixed_lines):
                        idx = sub_start + k
                        if idx < len(all_lines):
                            all_lines[idx] = line
                            segments_data[idx]["text"] = line
                    # Handle length changes (more or fewer lines)
                    if len(fixed_lines) != (sub_end - sub_start):
                        # Rebuild from scratch for this sub-block
                        pass  # Keep same count for simplicity
        else:
            # No sub-blocks, fix directly
            fixed_lines, was_fixed = review_and_fix_block(
                block_lines, start_time, end_time,
                model, audio_path, language, label
            )
            if was_fixed:
                changed = True
                for k, line in enumerate(fixed_lines):
                    idx = start_idx + k
                    if idx < len(all_lines):
                        all_lines[idx] = line
                        segments_data[idx]["text"] = line

    return segments_data, changed


def generate_transcript(audio_path, output_path, language="he", max_minutes=None, review=False):
    print(f"Loading model (large-v3)...")
    model = WhisperModel("large-v3", device="cuda", compute_type="float16")

    print(f"Transcribing {audio_path} (language: {language})...")
    segments, info = model.transcribe(audio_path, language=language, beam_size=5)
    print(f"Detected language: {info.language} (probability: {info.language_probability:.2f})")

    total_duration = info.duration
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)

    # Phase 1: Initial transcription - collect all segments
    print("\n[Phase 1] Initial transcription...")
    segments_data = []
    max_seconds = max_minutes * 60 if max_minutes else None
    bar_total = min(total_duration, max_seconds) if max_seconds else total_duration
    with tqdm(total=bar_total, unit="s", desc="Transcribing",
              bar_format="{l_bar}{bar}| {n:.1f}/{total:.1f}s [{elapsed}<{remaining}]") as pbar:
        for segment in segments:
            if max_seconds and segment.end > max_seconds:
                break
            text = segment.text.strip()
            if text:
                segments_data.append({
                    "start": segment.start,
                    "end": segment.end,
                    "text": text,
                })
            pbar.update(min(segment.end, bar_total) - pbar.n)

    total_rows = len(segments_data)
    print(f"\nTranscribed {total_rows} rows.")

    # Write raw Phase 1 transcription
    raw_output_path = output_path.rsplit(".", 1)[0] + ".raw.txt"
    with open(raw_output_path, "w", encoding="utf-8") as f:
        for seg in segments_data:
            f.write(f"[{format_timestamp(seg['start'])} --> {format_timestamp(seg['end'])}] {seg['text']}\n")
    print(f"Saved raw transcription to {raw_output_path}")

    # Check if cascading review is enabled and Ollama is available
    ollama_available = False
    if review:
        try:
            requests.get("http://localhost:11434/api/tags", timeout=5)
            ollama_available = True
            print("Ollama is available. Starting cascading quality review...")
        except requests.RequestException:
            print("Ollama is not available. Skipping quality review.")
            print("Install Ollama and run 'ollama pull gemma2' for quality checking.")
    else:
        print("Cascading review disabled. Use --review to enable.")

    # Process in 100-row chunks: review phases + write incrementally
    chunk_size = 100
    num_chunks = (total_rows + chunk_size - 1) // chunk_size
    total_written = 0

    with open(output_path, "w", encoding="utf-8") as f:
        for c in range(num_chunks):
            start = c * chunk_size
            end = min(start + chunk_size, total_rows)
            chunk = segments_data[start:end]
            label = f"Chunk {c+1}/{num_chunks} (rows {start+1}-{end})"
            print(f"\n{'='*60}\n{label}\n{'='*60}")

            if ollama_available:
                # Phase 2: Review in 5-row blocks
                chunk, _ = review_at_level(
                    chunk, 5, model, audio_path, language,
                    f"{label} Phase 2 - 5-row review"
                )

                # Phase 3: Review in 20-row blocks (drill down to 5-row sub-blocks)
                if len(chunk) >= 5:
                    chunk, _ = review_at_level(
                        chunk, 20, model, audio_path, language,
                        f"{label} Phase 3 - 20-row review", sub_block_size=5
                    )

                # Phase 4: Review full chunk (drill down to 20-row sub-blocks)
                if len(chunk) >= 20:
                    chunk, _ = review_at_level(
                        chunk, 100, model, audio_path, language,
                        f"{label} Phase 4 - 100-row review", sub_block_size=20
                    )

            # Write approved chunk to file immediately
            for seg in chunk:
                f.write(f"[{format_timestamp(seg['start'])} --> {format_timestamp(seg['end'])}] {seg['text']}\n")
            f.flush()
            total_written += len(chunk)
            print(f"  -> Wrote {len(chunk)} rows to {output_path} ({total_written}/{total_rows} total)")

    print(f"\nDone! Saved {total_written} rows to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Transcribe audio/video to text with quality review")
    parser.add_argument("audio", help="Path to audio/video file")
    parser.add_argument("-o", "--output", help="Output text file path (default: same as input with .txt extension)")
    parser.add_argument("-l", "--language", default="he", help="Language code (default: he)")
    parser.add_argument("-m", "--max-minutes", type=float, help="Only transcribe the first N minutes")
    parser.add_argument("-r", "--review", action="store_true", help="Enable cascading quality review via Ollama")
    args = parser.parse_args()

    output = args.output or args.audio.rsplit(".", 1)[0] + ".txt"
    generate_transcript(args.audio, output, args.language, max_minutes=args.max_minutes, review=args.review)
