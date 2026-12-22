import os

import pytest
import torch


@pytest.mark.xfail(strict=True, reason="phoonnx#1500")
@pytest.mark.skipif(os.environ.get("GITHUB_ACTIONS") != "true",
                    reason="only the CI runners must have the CPU build of torch")
def test_ci_has_the_cpu_build_of_torch():
    # The CUDA build adds 3 GB of downloads to a job that has a time limit and no GPU.
    assert torch.version.cuda is None
