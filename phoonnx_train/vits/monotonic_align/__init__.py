from phoonnx_train import alignment_search


def maximum_path(neg_cent, mask):
    """Monotonic alignment search.

    neg_cent: [b, t_t, t_s]
    mask: [b, t_t, t_s]
    """
    # frames before tokens; the shared search takes [b, t_s, t_t]
    return alignment_search.maximum_path(
        neg_cent.transpose(1, 2), mask.transpose(1, 2)
    ).transpose(1, 2)
