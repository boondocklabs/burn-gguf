"""Score transcribe-bench JSON lines against Nano tests/samples.json."""

import json
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def normalize(text):
    text = unicodedata.normalize("NFC", text.casefold())
    return "".join(c for c in text if not unicodedata.category(c).startswith("P")).split()


def edits(ref, hyp):
    previous = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, start=1):
        row = [i]
        for j, b in enumerate(hyp, start=1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j - 1] + (a != b)))
        previous = row
    return previous[-1]


def score(samples, runs):
    passes = sorted(runs)
    if not passes or any(set(runs[p]) != set(samples) for p in passes):
        raise ValueError("Expected full timed passes over the manifest")
    seconds = [sum(r["elapsed_s"] for r in runs[p].values()) for p in passes]
    audio = sum(r["audio_s"] for r in runs[passes[0]].values())
    chars = char_errors = words = word_errors = 0
    times = []
    for p in passes:
        for key, sample in samples.items():
            r = runs[p][key]
            times.append(r["elapsed_s"])
            ref = normalize(sample["reference"])
            hyp = normalize(r["text"])
            chars += len("".join(ref))
            char_errors += edits("".join(ref), "".join(hyp))
            if sample["language"] not in ("zh", "ja"):
                words += len(ref)
                word_errors += edits(ref, hyp)
    print(f"Audio {audio:.2f}s, pass times {seconds}")
    print(f"Throughput {audio / mean(seconds):.3f}x real time, median clip {median(times):.3f}s")
    print(f"CER {char_errors}/{chars} = {char_errors / chars:.3%}")
    print(f"WER excluding zh and ja {word_errors}/{words} = {word_errors / words:.3%}")


def main(manifest, results):
    samples = {s["sample_id"]: s for s in json.loads(Path(manifest).read_text())["samples"]}
    models = defaultdict(lambda: defaultdict(dict))
    for line in Path(results).read_text().splitlines():
        row = json.loads(line)
        if row["pass"] == 0:
            continue
        run = models[row["model"]][row["pass"]]
        if row["sample"] in run:
            raise ValueError("Duplicate sample in timed pass")
        run[row["sample"]] = row
    if len(models) != 2:
        raise ValueError("Expected two models")
    for model, runs in models.items():
        print(model)
        score(samples, runs)


if __name__ == "__main__":
    main(*sys.argv[1:])
