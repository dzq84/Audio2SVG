"""Build actual decoded-SVG / target-Mel / waveform triples."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import random

import numpy as np

from .audio import read_pcm16, mel_from_pcm16, write_wav
from .codec import BANDS, FORMAT, HOP, SAMPLE_RATE, decode_mel, encode_mel

SPLITS = ("train", "validation", "heldout")


def _convert(job):
    source, relative, destination, split, width, tolerance = job
    pcm = read_pcm16(source)
    if not len(pcm):
        return []
    frames = (len(pcm) + HOP - 1) // HOP
    last = max(frames - width, 0)
    starts = list(range(0, last + 1, width))
    if starts[-1] < last:
        starts.append(last)
    records = []
    for start in starts:
        begin = HOP * start
        samples = pcm[begin : begin + HOP * width]
        aligned = np.pad(samples, (0, width * HOP - len(samples)))
        mel = mel_from_pcm16(aligned)
        then = perf_counter()
        svg, primitives = encode_mel(mel, tolerance=tolerance)
        svg_seconds = perf_counter() - then
        coarse = decode_mel(svg)
        loc = Path("pairs") / split / relative.parts[0] / f"{source.stem}-{start:05d}"
        output = destination / loc
        output.mkdir(parents=True)
        (output / "audio.svg").write_text(svg, encoding="utf-8")
        np.save(output / "mel.npy", mel)
        np.save(output / "svg_mel.npy", coarse)
        write_wav(output / "audio.wav", aligned)
        records.append({
            "id": f"{source.stem}-{start:05d}",
            "speaker": relative.parts[0], "source": relative.as_posix(), "split": split,
            "start_frame": start, "frames": int(mel.shape[-1]),
            "valid_samples": int(len(samples)), "svg_bytes": len(svg.encode()),
            "curves": primitives["Q"], "lines": primitives["L"], "svg_seconds": svg_seconds,
            "svg": (loc / "audio.svg").as_posix(), "mel": (loc / "mel.npy").as_posix(),
            "wav": (loc / "audio.wav").as_posix(), "svg_mel": (loc / "svg_mel.npy").as_posix(),
        })
    return records


def _pack(root, rows, split, frames):
    records = [row for row in rows if row["split"] == split]
    directory = root / split
    directory.mkdir()
    shape = (len(records), BANDS, frames)
    target = np.lib.format.open_memmap(directory / "target.npy", mode="w+", dtype=np.float32, shape=shape)
    coarse = np.lib.format.open_memmap(directory / "condition.npy", mode="w+", dtype=np.float32, shape=shape)
    for index, row in enumerate(records):
        target[index] = np.load(root / row["mel"], allow_pickle=False)
        coarse[index] = np.load(root / row["svg_mel"], allow_pickle=False)
        row["array_index"] = index
    target.flush()
    coarse.flush()


def prepare(source, output, frames=128, workers=16, tolerance=.36, seed=731):
    started = perf_counter()
    source, output = source.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    files = sorted(source.glob("*/*/*.wav"))
    speakers = sorted({p.relative_to(source).parts[0] for p in files})
    if len(speakers) < 5:
        raise ValueError("Provide the LibriTTS test-clean directory, containing speaker/chapter/WAV files.")
    if not 8 <= frames <= 512 or workers < 1:
        raise ValueError("Use 8–512 frames and at least one worker.")
    random.Random(seed).shuffle(speakers)
    hold = max(1, round(len(speakers) * .10))
    by_split = {"heldout": speakers[:hold], "validation": speakers[hold:2 * hold],
                "train": speakers[2 * hold:]}
    assignment = {speaker: split for split, group in by_split.items() for speaker in group}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="audio-code-build-", dir=output.parent) as temp:
        build = Path(temp) / "prepared"
        build.mkdir()
        jobs = [(path, path.relative_to(source), build,
                 assignment[path.relative_to(source).parts[0]], frames, tolerance) for path in files]
        rows = []
        print(json.dumps({"utterances": len(files), "speakers": {k: len(v) for k, v in by_split.items()},
                          "frames": frames, "workers": workers}), flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for index, result in enumerate(pool.map(_convert, jobs), 1):
                rows.extend(result)
                if index % 250 == 0 or index == len(files):
                    print(json.dumps({"prepared_utterances": index, "pairs": len(rows),
                                      "elapsed_s": round(perf_counter()-started, 2)}), flush=True)
        if set(Counter(row["split"] for row in rows)) != set(SPLITS):
            raise ValueError("One of the speaker splits has no audio pairs.")
        for split in SPLITS:
            _pack(build, rows, split, frames)
        with (build / "pairs.jsonl").open("w", encoding="utf-8") as index:
            for row in rows:
                index.write(json.dumps(row, separators=(",", ":")) + "\n")
        summary = {"dataset": "LibriTTS test-clean", "license": "CC BY 4.0",
                   "codec": FORMAT, "sample_rate": SAMPLE_RATE, "hop": HOP, "frames": frames,
                   "speaker_split_seed": seed, "speakers": by_split, "source_utterances": len(files),
                   "records": dict(Counter(row["split"] for row in rows)),
                   "valid_audio_hours": sum(row["valid_samples"] for row in rows) / SAMPLE_RATE / 3600,
                   "svg_bytes_median": float(np.median([row["svg_bytes"] for row in rows])),
                   "svg_seconds_median": float(np.median([row["svg_seconds"] for row in rows])),
                   "tolerance": tolerance, "build_seconds": perf_counter() - started}
        (build / "dataset.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        build.rename(output)
    print(json.dumps(summary), flush=True)
