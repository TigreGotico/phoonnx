"""What every example template uses."""
from typing import Dict


class UnsupportedExample(ValueError):
    """The config or graph has a shape that no example template covers."""


def hub(file: Dict[str, str], repo_id: str) -> str:
    """The hf_hub_download call of one file: ``repo`` names the voice's repo in the example."""
    source = "repo" if file["repo"] == repo_id else f'"{file["repo"]}"'
    return f'hf_hub_download({source}, "{file["file"]}")'


def write_wav(rate: str) -> str:
    """The lines that write ``audio`` (float samples) to output.wav; ``rate`` is a literal or an expression."""
    return "\n".join([
        'with wave.open("output.wav", "wb") as wav:',
        "    wav.setnchannels(1)",
        "    wav.setsampwidth(2)",
        f"    wav.setframerate({rate})",
        "    wav.writeframes((np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16).tobytes())"])
