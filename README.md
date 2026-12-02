# <img src="assets/logo.svg" width="30" alt="" /> Audio2SVG

**Encode audio as editable SVG spectrograms. Decode the paths back to Mel or WAV.**

Audio2SVG traces equal-energy regions in a log-Mel spectrogram and fits their boundaries with lines and quadratic Bézier curves. Each region is an SVG path.

*“Features? Ask your agent.”*

[Project page and interactive demos](https://dzq84.github.io/Audio2SVG/) · [Agent-authored audio samples](https://dzq84.github.io/Audio2SVG/demos/agent-samples/)

<img src="assets/contours-s1.svg" alt="SVG contour spectrogram for a 1.49-second speech excerpt, shown in the codec’s original fill colors" width="820" />

**Figure 1.** SVG spectrogram of a 1.49 s LibriTTS speech excerpt. Fill colors encode quantized log-Mel energy.

[SVG source](demos/s1/audio.svg.txt) · [Original SVG](demos/s1/audio.svg)

## Flow Matching results

The baseline renders the SVG and samples its palette to recover a coarse Mel. A conditional residual Flow Matching model, built on the [F5-TTS DiT](https://github.com/SWivid/F5-TTS), refines that Mel using the SVG readback as its only conditioning input. Both WAV reconstructions use the same BigVGAN vocoder.

**Table 1.** Mean absolute error in log-Mel energy on 2,696 clips from four held-out LibriTTS speakers.

| Mel MAE ↓ | Direct SVG readback | + Flow Matching | Reduction |
| --- | ---: | ---: | ---: |
| All bins | 3.24 dB | **2.87 dB** | 11.4% |
| Active bins | 3.63 dB | **2.66 dB** | 26.6% |

The evaluation uses an internal speaker-disjoint split of LibriTTS `test-clean`. Active bins are within 40 dB of the reference clip’s peak. The model trained for 32 epochs and uses eight Heun integration steps at inference. [Evaluation data](results/flow-evaluation.json)

<img src="assets/flow-comparison.png" alt="Reference log-Mel, direct SVG readback, and Flow-refined Mel for the same speech excerpt, on one decibel scale" width="960" />

**Figure 2.** Reference, SVG readback, and Flow-refined log-Mel spectrograms for the excerpt in Figure 1, plotted on the same dB scale.

### Listening comparison

| Original | SVG baseline | SVG + Flow Matching |
| :--- | :--- | :--- |
| [WAV](demos/s1/original.wav) | [WAV](demos/s1/decoded.wav) | [WAV](demos/s1/flow.wav) |

The reported gains are for Mel reconstruction on speech. The quick-start commands use direct SVG decoding.

## Quick start

Install Python 3.10+ and Cairo, then run:

```bash
pip install -e .
audio2svg encode input.wav audio.svg --mel target.npy
audio2svg decode audio.svg reconstructed.npy
```

For WAV synthesis, install the vocoder extra and use a [BigVGAN](https://github.com/NVIDIA/BigVGAN) checkout:

```bash
pip install -e '.[vocoder]'
audio2svg decode audio.svg reconstructed.npy --wav reconstructed.wav --bigvgan /path/to/BigVGAN
```

The compatible BigVGAN weights download on first use. For local weights, use `--vocoder /path/to/weights`. To build aligned, speaker-disjoint SVG / Mel / WAV pairs, run `audio2svg prepare /path/to/LibriTTS/test-clean dataset`.

## Demo files

Each demo includes formatted SVG source. The three LibriTTS excerpts also include Flow Matching reconstructions.

| Example | Dataset | Original | SVG baseline | SVG + Flow Matching | SVG source |
| --- | --- | --- | --- | --- | --- |
| Speech excerpt 1 | LibriTTS test-clean | [Listen](demos/s1/original.wav) | [Listen](demos/s1/decoded.wav) | [Listen](demos/s1/flow.wav) | [View code](demos/s1/audio.svg.txt) |
| Speech excerpt 2 | LibriTTS test-clean | [Listen](demos/s2/original.wav) | [Listen](demos/s2/decoded.wav) | [Listen](demos/s2/flow.wav) | [View code](demos/s2/audio.svg.txt) |
| Speech excerpt 3 | LibriTTS test-clean | [Listen](demos/s3/original.wav) | [Listen](demos/s3/decoded.wav) | [Listen](demos/s3/flow.wav) | [View code](demos/s3/audio.svg.txt) |
| Pigeon coo | AudioSet · ASCC | [Listen](demos/a1/original.wav) | [Listen](demos/a1/decoded.wav) | — | [View code](demos/a1/audio.svg.txt) |
| Husky growl | AudioSet · ASCC | [Listen](demos/a2/original.wav) | [Listen](demos/a2/decoded.wav) | — | [View code](demos/a2/audio.svg.txt) |
| Harbor wind | AudioSet · ASCC | [Listen](demos/a3/original.wav) | [Listen](demos/a3/decoded.wav) | — | [View code](demos/a3/audio.svg.txt) |

[Audio sources and licenses](demos/ATTRIBUTION.md) · [Demo metadata](demos/manifest.json)

## Citation

If you use Audio2SVG, please cite it as software. [Citation metadata](CITATION.cff)

```bibtex
@software{dai2026audio2svg,
  title   = {{Audio2SVG}},
  author  = {Dai, Zheqi and He, Haolin and Kong, Qiuqiang},
  year    = {2026},
  version = {0.1.0}
}
```

## License

Audio2SVG code is available under the [MIT License](LICENSE). The demo audio and its derived assets follow the terms in [Demo attributions](demos/ATTRIBUTION.md).
