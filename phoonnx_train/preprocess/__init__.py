"""Turn datasets into the ``config.json``, ``dataset.jsonl`` and audio cache that training reads."""
from phoonnx_train.preprocess.command import (DEFAULT_SPECIAL_PHONEME_ID_MAP, MAX_PHONEMES, JoinableQueue,
                                              PathEncoder, PreprocessorConfig, Queue, Utterance, _read_jsonl,
                                              _read_metrics_sidecar, _row_key, _utt_key, _voice_phonemizer,
                                              _write_metrics_sidecar,
                                              batched, build_frontend, build_row_frontend, cli, next_result,
                                              phonemize_worker, phonemizer_identity, phonemizer_registry,
                                              phonevits_fields, phonevits_symbols, row_language,
                                              tokenizer_reading)
