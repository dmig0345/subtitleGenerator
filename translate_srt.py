import re
import sys
import time
from deep_translator import GoogleTranslator

def parse_srt(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()
    blocks = re.split(r"\n\n+", content.strip())
    entries = []
    for block in blocks:
        lines = block.strip().split("\n")
        if len(lines) >= 3:
            index = lines[0]
            timestamp = lines[1]
            text = "\n".join(lines[2:])
            entries.append((index, timestamp, text))
    return entries

def translate_srt(input_path, output_path, src="iw", dest="en", batch_size=40):
    entries = parse_srt(input_path)
    print(f"Parsed {len(entries)} subtitle entries")
    translator = GoogleTranslator(source=src, target=dest)

    # Batch translate for efficiency
    texts = [e[2] for e in entries]
    translated = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        combined = "\n||\n".join(batch)
        try:
            result = translator.translate(combined)
            parts = result.split("\n||\n") if result else [""] * len(batch)
            # If split didn't work well, try alternate separators
            if len(parts) != len(batch):
                parts = result.split("||")
            if len(parts) != len(batch):
                # Fall back to one-by-one
                parts = []
                for t in batch:
                    try:
                        parts.append(translator.translate(t) or "")
                        time.sleep(0.1)
                    except:
                        parts.append("")
            translated.extend([p.strip() for p in parts])
        except Exception as ex:
            print(f"  Batch error at {i}, falling back to one-by-one: {ex}")
            for t in batch:
                try:
                    translated.append(translator.translate(t) or "")
                    time.sleep(0.1)
                except:
                    translated.append("")
        progress = min(i + batch_size, len(texts))
        print(f"  Translated {progress}/{len(texts)}")
        time.sleep(0.2)

    with open(output_path, "w", encoding="utf-8") as f:
        for (index, timestamp, _), trans in zip(entries, translated):
            f.write(f"{index}\n{timestamp}\n{trans}\n\n")

    print(f"Done! Saved to {output_path}")

if __name__ == "__main__":
    inp = sys.argv[1] if len(sys.argv) > 1 else r"d:\aladin_heb.srt"
    out = sys.argv[2] if len(sys.argv) > 2 else r"d:\aladin_eng.srt"
    translate_srt(inp, out)
