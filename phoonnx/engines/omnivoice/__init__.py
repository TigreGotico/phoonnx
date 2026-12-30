"""The OmniVoice engine.

``adapter`` is the phoonnx adapter. The other modules come from
`k2-fsa/OmniVoice <https://github.com/k2-fsa/OmniVoice>`_ (Apache-2.0). ``audio`` is
written again on numpy, without torch and torchaudio. ``text`` returns lists, not torch tensors:

``duration``  the rule that sets how many audio frames to generate. OmniVoice is not
              autoregressive, so the output length is set before decoding starts.
``text``      reference and target text joining, non-verbal tags, punctuation.
``audio``     sinc resampling, silence gating (with pydub when it is installed), fade and pad.
``lang_map``  the language names and IDs of the ``<|lang_start|>`` prompt slot.
"""
from phoonnx.engines.omnivoice.adapter import OmniVoiceAdapter

__all__ = ["OmniVoiceAdapter"]
