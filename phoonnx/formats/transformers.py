"""transformers exports, a config with its ``vocab``."""
from phoonnx.formats.base import ConfigLoader, LoadedFields, LoadRequest
from phoonnx.tokenizer import TTSTokenizer, Vocabulary, DEFAULT_BLANK_TOKEN


class TransformersLoader(ConfigLoader):
    """Models exported from transformers, identified by a companion ``vocab``.

    A ``tokenizer_config`` names the language the vocabulary was built for,
    which pins ``lang_code``.
    """

    @classmethod
    def detect(cls, request: LoadRequest) -> bool:
        return bool(request.vocab)

    @classmethod
    def load(cls, request: LoadRequest) -> LoadedFields:
        config, tok_cfg = request.config, request.tokenizer_config
        add_blank = True
        lang_code = request.lang_code
        pinned = set()
        if tok_cfg:
            add_blank = tok_cfg.get("add_blank", add_blank)
            if tok_cfg.get("language"):
                lang_code = tok_cfg["language"]
                pinned = {"lang_code"}
        # transformers' VitsTokenizer inserts token id 0 between tokens, whatever
        # its pad_token is; a <pad> with another id is outside what the model saw.
        config["blank"] = next((token for token, idx in request.vocab.items() if idx == 0),
                               config.get("blank", DEFAULT_BLANK_TOKEN))

        tokenizer = TTSTokenizer(
            Vocabulary(char2idx=request.vocab, blank=config["blank"]),
            add_blank_char=add_blank,
            add_blank_word=False,
            use_eos_bos=False,
            blank_at_end=add_blank,
            blank_at_start=add_blank,
        )
        return LoadedFields(
            tokenizer=tokenizer,
            lang_code=lang_code,
            phoneme_type=request.phoneme_type,
            alphabet=request.alphabet,
            pinned=frozenset(pinned),
        )
