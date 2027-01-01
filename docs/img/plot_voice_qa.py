"""Plot the WER of the plugin path per voice. Run from the repository root."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_voice_table import figure_data, read_results  # noqa: E402
from plot_style import save  # noqa: E402


def draw(fig, theme, rows):
    ax = fig.subplots()
    langs = [r["lang"] for r in rows][::-1]
    wers = [r["wer"] for r in rows][::-1]
    ys = range(len(rows))
    ax.barh(ys, wers, color=theme["series"][0], height=0.6)
    for y, r in zip(ys, rows[::-1]):
        ax.plot([r["limit"]] * 2, [y - 0.4, y + 0.4], color=theme["series"][1], linewidth=2)
        ax.text(r["wer"] + 0.01, y, f"{r['wer']:.2f}", va="center", color=theme["text"], fontsize=9)
    ax.set_yticks(list(ys), langs)
    ax.set_xlim(0, max(0.55, max(wers) + 0.1))
    ax.set_xlabel("WER, plugin path (orange mark: pass limit)")
    ax.grid(axis="y", visible=False)


if __name__ == "__main__":
    save("docs/img/voice-qa-wer", draw, figure_data(read_results()["plugin"]), height=4.2)
