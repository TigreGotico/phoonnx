# phoonnx as an OVOS TTS server, batteries included.
#
# Bakes in every optional dependency (all language phonemizers + voice cloning),
# the espeak-ng binary, and a pre-filled voice index so the server starts cleanly
# on an empty cache (see issue #98).
FROM python:3.11-slim

# System deps: espeak-ng (phonemization), libsndfile1 (soundfile, for cloning
# reference audio), ffmpeg (pydub encodes the non-WAV response formats of the
# vendor-compat routers through it), git/build tooling for any source wheels.
RUN apt-get update && apt-get install -y --no-install-recommends \
        espeak-ng \
        libsndfile1 \
        ffmpeg \
        git \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . /app

# phoonnx + all optional deps + the OVOS TTS server.
# - uv, not pip, resolves this set. pip ends in `error: resolution-too-deep` on
#   `.[all]` together with ovos-tts-server.
# - CPU-only torch first (misaki/spacy pull it transitively) so the multi-GB CUDA
#   wheels never land in this CPU-inference image.
#   torch<2.16: torch 2.16 removes torch.jit.script, which curated-transformers
#   (misaki[en] through spacy) calls at import; see the en extra in pyproject.toml.
# - setuptools<81 keeps ovos-plugin-manager's pkg_resources usage working.
RUN pip install --no-cache-dir uv \
    && uv pip install --system --no-cache "torch<2.16" --index-url https://download.pytorch.org/whl/cpu \
    && uv pip install --system --no-cache "setuptools<81" ".[all]" \
        "ovos-tts-server[mcp]>=1.14.1a2" \
    && (python -m spacy download en_core_web_sm || true) \
    && (python -m unidic download || true)

# Fail the build when the English misaki frontend cannot import or phonemize.
RUN python -c "from misaki import en; ps, _ = en.G2P(trf=False, british=False, fallback=None)('Hello world, this is a test.'); assert ps.strip(), ps; print(ps)"

RUN useradd -m -u 1000 ovos
USER ovos

# Pre-fill the voice index so the server doesn't choke on a cold cache (issue #98).
RUN phoonnx-voices update-cache || true

EXPOSE 9666

# --cache persists synthesized audio across restarts. The selected voice (and any
# cloning settings) are configured via mycroft.conf — see docs/docker.md.
# The entrypoint optionally prefetches voice weights (PHOONNX_PREFETCH_VOICES)
# before exec'ing the server — see docs/deployment.md.
ENTRYPOINT ["/app/docker-entrypoint.sh"]
