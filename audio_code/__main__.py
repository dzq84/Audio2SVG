"""Audio2SVG command line for geometric encoding and decoding."""
import argparse
from pathlib import Path

import numpy as np

from .codec import HOP, decode_mel, encode_mel


def main():
    parser = argparse.ArgumentParser(prog="audio2svg")
    commands = parser.add_subparsers(dest="command", required=True)
    encode = commands.add_parser("encode", help="Encode audio or a natural-log Mel array into SVG.")
    encode.add_argument("input", type=Path)
    encode.add_argument("svg", type=Path)
    encode.add_argument("--mel", type=Path, help="Save the input Mel array.")
    encode.add_argument("--wav", type=Path, help="Save aligned audio when encoding a WAV.")
    encode.add_argument("--tolerance", type=float, default=.36)

    decode = commands.add_parser("decode", help="Read visible SVG geometry back into Mel.")
    decode.add_argument("svg", type=Path)
    decode.add_argument("mel", type=Path)
    decode.add_argument("--device", default="cpu")
    decode.add_argument("--wav", type=Path, help="Also synthesize waveform with BigVGAN.")
    decode.add_argument("--bigvgan", type=Path, help="Path to the official BigVGAN checkout.")
    decode.add_argument("--vocoder", type=Path, help="Path to local compatible BigVGAN weights.")

    prep = commands.add_parser("prepare", help="Create aligned LibriTTS SVG, Mel and WAV tuples.")
    prep.add_argument("source", type=Path)
    prep.add_argument("dataset", type=Path)
    prep.add_argument("--frames", type=int, default=128)
    prep.add_argument("--workers", type=int, default=16)
    prep.add_argument("--tolerance", type=float, default=.36)
    prep.add_argument("--seed", type=int, default=731)

    args = parser.parse_args()
    if args.command == "encode":
        if args.input.suffix.lower() == ".npy":
            if args.wav:
                parser.error("--wav requires an audio input.")
            values = np.load(args.input, allow_pickle=False)
        else:
            from .audio import mel_from_pcm16, read_pcm16, write_wav
            pcm = read_pcm16(args.input)
            if not len(pcm):
                parser.error("The input audio is empty.")
            pcm = np.pad(pcm, (0, (-len(pcm)) % HOP))
            values = mel_from_pcm16(pcm)
        svg, shape_counts = encode_mel(values, tolerance=args.tolerance)
        args.svg.write_text(svg, encoding="utf-8")
        if args.mel:
            np.save(args.mel, values)
        if args.wav:
            write_wav(args.wav, pcm)
        print(f"{args.svg} · {values.shape[-1]} frames · {shape_counts['Q']} quadratic curves")
    elif args.command == "decode":
        mel = decode_mel(args.svg.read_bytes())
        np.save(args.mel, mel)
        if args.wav:
            from .audio import load_vocoder, vocode, write_wav
            model = load_vocoder(args.bigvgan, args.vocoder, args.device)
            write_wav(args.wav, vocode(model, mel))
    else:
        from .data import prepare
        prepare(args.source, args.dataset, args.frames, args.workers, args.tolerance, args.seed)


if __name__ == "__main__":
    main()
