"""Both StyleTTS2 decoders keep the parameter names and shapes that a checkpoint stores.

A checkpoint of a decoder loads by parameter name. A block that moves between
modules must not rename a parameter or change its shape.
"""
import hashlib

import pytest
import torch

from phoonnx_train.styletts2.Modules import hifigan, istftnet, vocoder_blocks

DIM_IN = 32
STYLE_DIM = 16

DECODERS = {
    "istftnet": (istftnet.Decoder, dict(
        resblock_kernel_sizes=[3],
        upsample_rates=[10, 6],
        upsample_initial_channel=512,
        resblock_dilation_sizes=[[1, 3, 5]],
        upsample_kernel_sizes=[20, 12],
        gen_istft_n_fft=20,
        gen_istft_hop_size=5,
    )),
    "hifigan": (hifigan.Decoder, dict(
        resblock_kernel_sizes=[3, 7, 11],
        upsample_rates=[10, 5, 3, 2],
        upsample_initial_channel=512,
        resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        upsample_kernel_sizes=[20, 10, 6, 4],
    )),
}


# sha256 over the sorted "name shape" lines of the state dict, and the parameter count.
EXPECTED = {
    "istftnet": ("5e4be665536f367a67a78ca052d201a2b37c82fde69384a93aa0ef8f2c9d5ba1", 231),
    "hifigan": ("c402e97a3d53f16a9cee380cf0b9fc29e04fb227380b910251ec14474e2b9bc8", 678),
}


def layout(name):
    cls, kwargs = DECODERS[name]
    state = cls(dim_in=DIM_IN, style_dim=STYLE_DIM, dim_out=80, **kwargs).state_dict()
    lines = "\n".join(f"{key} {tuple(state[key].shape)}" for key in sorted(state))
    return hashlib.sha256(lines.encode()).hexdigest(), len(state)


@pytest.mark.parametrize("name", DECODERS)
def test_a_decoder_keeps_its_parameter_names_and_shapes(name):
    assert layout(name) == EXPECTED[name]


def test_a_decoder_runs():
    for name, (cls, kwargs) in DECODERS.items():
        decoder = cls(dim_in=DIM_IN, style_dim=STYLE_DIM, dim_out=80, **kwargs).eval()
        with torch.no_grad():
            audio = decoder(torch.randn(1, DIM_IN, 8), torch.rand(1, 16) * 200 + 50, torch.randn(1, 16),
                            torch.randn(1, STYLE_DIM))
        assert audio.shape[0] == 1 and audio.shape[-1] > 0 and bool(torch.isfinite(audio).all()), name


def test_both_decoders_use_the_same_blocks():
    for name in ("AdaIN1d", "AdaINResBlock1", "SineGen", "SourceModuleHnNSF", "AdainResBlk1d", "UpSample1d"):
        assert getattr(hifigan, name) is getattr(istftnet, name) is getattr(vocoder_blocks, name)


if __name__ == "__main__":
    for name in DECODERS:
        print(name, *layout(name))
