"""Each training page that loads weights from others links to the checkpoint warning."""
from pathlib import Path

import pytest

TRAINING = Path(__file__).resolve().parent.parent.parent / "docs/training"


@pytest.mark.parametrize("page", ["engines/rapido.md", "engines/mosstts.md", "phonevits.md"])
def test_a_page_that_loads_weights_from_others_links_to_the_warning(page):
    assert "training.md#resuming-and-fine-tuning" in (TRAINING / page).read_text(encoding="utf-8")
