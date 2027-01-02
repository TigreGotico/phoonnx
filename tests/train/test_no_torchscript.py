"""torch 2.16 removes torch.jit.script, torch.jit.trace, torch.jit.load and
torch.jit.save (pytorch#203621). phoonnx_train and the conversion scripts must
import and export without them."""
import io
import re
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ort = pytest.importorskip("onnxruntime")

ROOT = Path(__file__).resolve().parent.parent.parent
REMOVED = re.compile(r"@torch\.jit\.(script|trace)\b|torch\.jit\.(script|trace|load|save)\(")


def test_no_removed_torchscript_calls():
    """No source file calls a TorchScript entry point that torch 2.16 removed.
    Comments that name them do not count."""
    hits = []
    for folder in ("phoonnx", "phoonnx_train", "scripts"):
        for path in (ROOT / folder).rglob("*.py"):
            for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                code = line.split("#", 1)[0]
                if REMOVED.search(code):
                    hits.append(f"{path.relative_to(ROOT)}:{n}: {line.strip()}")
    assert not hits, "\n".join(hits)


def test_fused_add_tanh_sigmoid_multiply():
    from phoonnx_train.vits.commons import fused_add_tanh_sigmoid_multiply

    a, b = torch.randn(2, 8, 5), torch.randn(2, 8, 5)
    out = fused_add_tanh_sigmoid_multiply(a, b, torch.IntTensor([4]))
    s = a + b
    torch.testing.assert_close(out, torch.tanh(s[:, :4]) * torch.sigmoid(s[:, 4:]))


def _reference_pe(module, T):
    """The encodings as upstream ZipVoice writes them, by slice assignment."""
    import math

    x = torch.arange(-(T - 1), T).to(torch.float32).unsqueeze(1)
    freqs = 1 + torch.arange(module.embed_dim // 2)
    c = module.embed_dim ** 0.5
    x_compressed = c * x.sign() * ((x.abs() + c).log() - math.log(c))
    x_atan = (x_compressed / (module.length_factor * module.embed_dim / (2.0 * math.pi))).atan()
    pe = torch.zeros(x.shape[0], module.embed_dim)
    pe[:, 0::2] = (x_atan * freqs).cos()
    pe[:, 1::2] = (x_atan * freqs).sin()
    pe[:, -1] = 1.0
    return pe


def test_compact_rel_positional_encoding_matches_upstream():
    from phoonnx_train.zipvoice.zipformer import CompactRelPositionalEncoding

    module = CompactRelPositionalEncoding(16, dropout_rate=0.0, max_len=10).eval()
    torch.testing.assert_close(module.pe, _reference_pe(module, 10))
    module(torch.randn(25, 1, 16))  # longer than the cache: extends it
    torch.testing.assert_close(module.pe, _reference_pe(module, 25))


@pytest.mark.parametrize("left_context_len", [0, 3])
def test_onnx_positional_encoding_equals_cached_module(left_context_len):
    from phoonnx_train.zipvoice.scaling_converter import convert_scaled_to_non_scaled
    from phoonnx_train.zipvoice.zipformer import (CompactRelPositionalEncoding,
                                                  CompactRelPositionalEncodingOnnx)

    cached = CompactRelPositionalEncoding(16, dropout_rate=0.0, max_len=50).eval()
    holder = torch.nn.Sequential(CompactRelPositionalEncoding(16, dropout_rate=0.0, max_len=50))
    convert_scaled_to_non_scaled(holder, inplace=True, is_onnx=True)
    assert type(holder[0]) is CompactRelPositionalEncodingOnnx
    for T in (1, 7, 30):
        x = torch.randn(T, 1, 16)
        torch.testing.assert_close(holder[0].eval()(x, left_context_len),
                                   cached(x, left_context_len))


def test_onnx_positional_encoding_exports_with_dynamic_length():
    """A graph exported at one length gives the right encodings at other
    lengths, also lengths above the max_len of the module."""
    from phoonnx_train.torch_compat import onnx_export_kwargs
    from phoonnx_train.zipvoice.zipformer import (CompactRelPositionalEncoding,
                                                  CompactRelPositionalEncodingOnnx)

    class Encoder(torch.nn.Module):
        """Calls the module with one argument, as the zipformer encoder does."""

        def __init__(self):
            super().__init__()
            self.encoder_pos = CompactRelPositionalEncodingOnnx(16, dropout_rate=0.0, max_len=20)

        def forward(self, x):
            return self.encoder_pos(x)

    buf = io.BytesIO()
    torch.onnx.export(Encoder().eval(), (torch.randn(10, 1, 16),), buf, input_names=["x"],
                      output_names=["pos_emb"], dynamic_axes={"x": {0: "T"}, "pos_emb": {1: "P"}},
                      opset_version=17, **onnx_export_kwargs())
    session = ort.InferenceSession(buf.getvalue(), providers=["CPUExecutionProvider"])
    reference = CompactRelPositionalEncoding(16, dropout_rate=0.0, max_len=20).eval()
    for T in (3, 10, 64):
        x = torch.randn(T, 1, 16)
        (got,) = session.run(None, {"x": x.numpy()})
        np.testing.assert_allclose(got, reference(x).numpy(), rtol=1e-5, atol=1e-5)
