"""Render one Audio2SVG demo with its source and direct reconstruction."""
import argparse
import json
from pathlib import Path

import cairosvg
import numpy as np

from audio_code.audio import load_vocoder, mel_from_pcm16, read_pcm16, vocode, write_wav
from audio_code.codec import HOP, SAMPLE_RATE, decode_mel, encode_mel, statistics


def make_demo(source, output, vocoder, *, start=0., duration=None):
    pcm = read_pcm16(source)
    if start < 0 or (duration is not None and duration <= 0):
        raise ValueError("Use a nonnegative start and positive duration.")
    first = round(start * SAMPLE_RATE)
    last = len(pcm) if duration is None else first + round(duration * SAMPLE_RATE)
    content = pcm[first:last]
    if not len(content):
        raise ValueError("The selected audio clip is empty.")
    aligned = np.pad(content, (0, (-len(content)) % HOP))
    target = mel_from_pcm16(aligned)
    svg, counts = encode_mel(target)
    coarse = decode_mel(svg)
    output.mkdir(parents=True, exist_ok=True)
    (output / "audio.svg").write_text(svg, encoding="utf-8")
    (output / "rendered.png").write_bytes(
        cairosvg.svg2png(bytestring=svg.encode(), output_width=644, output_height=400)
    )
    write_wav(output / "original.wav", content)
    write_wav(output / "decoded.wav", vocode(vocoder, coarse, len(content)))
    np.save(output / "mel.npy", target)
    np.save(output / "decoded_mel.npy", coarse)
    return {"duration_seconds": len(content) / SAMPLE_RATE, "frames": target.shape[1],
            "svg_bytes": len(svg.encode()), "curves": counts["Q"],
            "direct_mae_db": statistics(target, coarse)["mae_db"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bigvgan", type=Path)
    parser.add_argument("--vocoder", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--start", type=float, default=0.)
    parser.add_argument("--duration", type=float)
    args = parser.parse_args()
    model = load_vocoder(args.bigvgan, args.vocoder, args.device)
    report = make_demo(args.source, args.output, model, start=args.start, duration=args.duration)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
