# References

<!-- agent-hint
covers: the papers and datasets behind the methods that phoonnx runs or trains, and the weight licences of some engines
source: phoonnx/engines/, phoonnx/audio_fx.py, phoonnx_train/, docs/phonemizers.md
generated: no
verify: .venv/bin/python -I -c "import re,sys; p=open('docs/references.md').read(); l=re.findall(r'\[arXiv:([0-9.]+)\]\(https://arxiv.org/abs/([0-9.]+)\)',p); sys.exit(not l or any(a!=b for a,b in l) or len(l)!=len(set(l)))"
see: engines.md, vocoders.md, phonemizers.md
-->

This page lists the sources of the methods and datasets that phoonnx uses, and the weight licences of some engines.

## Acoustic models

| Method | Source |
|---|---|
| VITS | Kim, Kong and Son, 2021. `Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech`. ICML. [arXiv:2106.06103](https://arxiv.org/abs/2106.06103) |
| YourTTS | Casanova et al., 2021. `YourTTS: Towards Zero-Shot Multi-Speaker TTS and Zero-Shot Voice Conversion for everyone`. [arXiv:2112.02418](https://arxiv.org/abs/2112.02418) |
| SpeedySpeech | Vainer and Dušek, 2020. `SpeedySpeech: Efficient Neural Speech Synthesis`. [arXiv:2008.03802](https://arxiv.org/abs/2008.03802) |
| PL-BERT (StyleTTS 2 text encoder) | Li et al., 2023. `Phoneme-Level BERT for Enhanced Prosody of Text-to-Speech with Grapheme Predictions`. [arXiv:2301.08810](https://arxiv.org/abs/2301.08810) |
| Pocket TTS | Rouard et al., 2025. `Continuous Audio Language Models`. [arXiv:2509.06926](https://arxiv.org/abs/2509.06926) |
| Spark-TTS | Wang et al., 2025. `Spark-TTS: An Efficient LLM-Based Text-to-Speech Model with Single-Stream Decoupled Speech Tokens`. [arXiv:2503.01710](https://arxiv.org/abs/2503.01710) |
| OmniVoice | Zhu et al., 2026. `OmniVoice: Towards Omnilingual Zero-Shot Text-to-Speech with Diffusion Language Models`. [arXiv:2604.00688](https://arxiv.org/abs/2604.00688) |
| Parler-TTS method (Indic Parler-TTS) | Lyth and King, 2024. `Natural language guidance of high-fidelity text-to-speech with synthetic annotations`. [arXiv:2402.01912](https://arxiv.org/abs/2402.01912) |

## Vocoders and codecs

| Method | Source |
|---|---|
| HiFi-GAN | Kong, Kim and Bae, 2020. `HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis`. NeurIPS 2020. [arXiv:2010.05646](https://arxiv.org/abs/2010.05646) |
| MelGAN | Kumar et al., 2019. `MelGAN: Generative Adversarial Networks for Conditional Waveform Synthesis`. NeurIPS 2019. [arXiv:1910.06711](https://arxiv.org/abs/1910.06711) |
| Vocos | Siuzdak, 2023. `Vocos: Closing the gap between time-domain and Fourier-based neural vocoders for high-quality audio synthesis`. ICLR 2024. [arXiv:2306.00814](https://arxiv.org/abs/2306.00814) |
| WaveNeXt | Okamoto et al., 2023. `WaveNeXt: ConvNeXt-Based Fast Neural Vocoder Without ISTFT layer`. ASRU. [doi:10.1109/ASRU57964.2023.10389765](https://doi.org/10.1109/ASRU57964.2023.10389765) |
| iSTFTNet (Kokoro) | Kaneko et al., 2022. `iSTFTNet: Fast and Lightweight Mel-Spectrogram Vocoder Incorporating Inverse Short-Time Fourier Transform`. [arXiv:2203.02395](https://arxiv.org/abs/2203.02395) |
| Griffin-Lim | Griffin and Lim, 1984. `Signal estimation from modified short-time Fourier transform`. IEEE Transactions on Acoustics, Speech, and Signal Processing. |
| SNAC | Siuzdak, Grötschla and Lanzendörfer, 2024. `SNAC: Multi-Scale Neural Audio Codec`. [arXiv:2410.14411](https://arxiv.org/abs/2410.14411) |
| Mimi | Défossez et al., 2024. `Moshi: a speech-text foundation model for real-time dialogue`. [arXiv:2410.00037](https://arxiv.org/abs/2410.00037) |

## Signal processing and evaluation

| Method | Source |
|---|---|
| WORLD | Morise, Yokomori and Ozawa, 2016. `WORLD: A Vocoder-Based High-Quality Speech Synthesis System for Real-Time Applications`. IEICE Transactions on Information and Systems E99-D(7). |
| pYIN | Mauch and Dixon, 2014. `PYIN: A fundamental frequency estimator using probabilistic threshold distributions`. ICASSP. |
| WSOLA | Verhelst and Roelands, 1993. `An overlap-add technique based on waveform similarity (WSOLA) for high quality time-scale modification of speech`. ICASSP. |
| UTMOS | Saeki et al., 2022. `UTMOS: UTokyo-SaruLab System for VoiceMOS Challenge 2022`. [arXiv:2204.02152](https://arxiv.org/abs/2204.02152) |

## Datasets

| Dataset | Source |
|---|---|
| CML-TTS | Oliveira et al., 2023. `CML-TTS: A Multilingual Dataset for Speech Synthesis in Low-Resource Languages`. [arXiv:2306.10097](https://arxiv.org/abs/2306.10097) |
| LJ Speech | Ito and Johnson, 2017. [`The LJ Speech Dataset`](https://keithito.com/LJ-Speech-Dataset/). |

## Phonemizer backends

[Phonemizers](phonemizers.md) shows which voices use each backend.

| Backend | Source |
|---|---|
| Epitran | Mortensen, Dalmia and Littell, 2018. [`Epitran: Precision G2P for Many Languages`](https://aclanthology.org/L18-1429/). LREC 2018. |
| ByT5 | Xue et al., 2021. `ByT5: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models`. [arXiv:2105.13626](https://arxiv.org/abs/2105.13626) |
| Transphone | Li et al., 2022. [`Zero-shot Learning for Grapheme to Phoneme Conversion with Language Ensemble`](https://aclanthology.org/2022.findings-acl.166/). Findings of ACL 2022. |
| g2pW | Chen et al., 2022. `g2pW: A Conditional Weighted Softmax BERT for Polyphone Disambiguation in Mandarin`. [arXiv:2203.10430](https://arxiv.org/abs/2203.10430) |
| g2pM | Park and Lee, 2020. `g2pM: A Neural Grapheme-to-Phoneme Conversion Package for Mandarin Chinese Based on a New Open Benchmark Dataset`. [arXiv:2004.03136](https://arxiv.org/abs/2004.03136) |
| Phonikud | Kolani et al., 2025. `Phonikud: Overcoming Phonetic Underspecification for Hebrew Text-To-Speech`. [arXiv:2506.12311](https://arxiv.org/abs/2506.12311) |

## Weight licences

The licence of the code does not cover the weights. Each row gives what the model card of the upstream weights states.

| Engine | Upstream model card | Weight licence |
|---|---|---|
| ZipVoice | [`k2-fsa/ZipVoice`](https://huggingface.co/k2-fsa/ZipVoice) | CC BY-NC (the code is Apache-2.0) |
| Chatterbox | [`ResembleAI/chatterbox`](https://huggingface.co/ResembleAI/chatterbox) | MIT |
| Shami | [`Tushe/shami-tts`](https://huggingface.co/Tushe/shami-tts) | CC BY-NC 4.0 |
| Llasa | [`HKUSTAudio/Llasa-1B`](https://huggingface.co/HKUSTAudio/Llasa-1B) | CC BY-NC 4.0 |
| Magpie | [`nvidia/magpie_tts_multilingual_357m`](https://huggingface.co/nvidia/magpie_tts_multilingual_357m) | [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license) |

---

[← Python API](api.md) · [Home](index.md)
