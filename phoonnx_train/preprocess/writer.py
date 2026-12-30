"""Write dataset.jsonl and config.json."""
import dataclasses
import json
import logging
from pathlib import Path
from typing import Any, Optional, Tuple, Union

from phoonnx_train.dataset_loaders import Utterance

_LOGGER = logging.getLogger("preprocess")


# Path fields of a dataset.jsonl row that hold cache files, such as an engine
# step's d-vector. audio_path has its own override.
_CACHE_PATH_FIELDS: Tuple[str, ...] = tuple(
    field.name for field in dataclasses.fields(Utterance)
    if field.type == Optional[Path] and field.name != "audio_path")


class PathEncoder(json.JSONEncoder):
    """JSON encoder for Path objects."""

    def default(self, o: Any) -> Union[str, Any]:
        """
        Converts Path objects to strings for serialization.

        Args:
            o: The object to serialize.

        Returns:
            The serialized string representation or the default JSON serialization.
        """
        if isinstance(o, Path):
            return str(o)
        return super().default(o)
