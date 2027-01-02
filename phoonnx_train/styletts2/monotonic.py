"""The validity mask of the StyleTTS2 alignment."""
import torch


def mask_from_lens(sim: torch.Tensor, in_lens: torch.Tensor, out_lens: torch.Tensor) -> torch.Tensor:
    """Validity mask [B, T_in, T_out] from per-utterance lengths."""
    b, t_in, t_out = sim.shape
    in_mask = torch.arange(t_in, device=sim.device)[None, :] < in_lens[:, None]
    out_mask = torch.arange(t_out, device=sim.device)[None, :] < out_lens[:, None]
    return (in_mask[:, :, None] & out_mask[:, None, :]).to(sim.dtype)
