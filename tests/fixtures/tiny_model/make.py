"""Make the tiny encoder used by the tests: random weights, the real architecture, a small tokenizer.

    uv run python tests/fixtures/tiny_model/make.py

It needs no download. Run it again only to change the fixture, and commit what it writes.
"""

from pathlib import Path

import torch
from tokenizers import (
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    processors,
    trainers,
)
from transformers import ModernBertConfig, ModernBertModel, PreTrainedTokenizerFast

HERE = Path(__file__).parent
SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
SAMPLE = [
    "The Company entered into a material definitive agreement with the lenders on March 3, 2021.",
    "Net revenue for the quarter was $1.2 billion, an increase of 5% compared to the prior year.",
    "The Board of Directors appointed a new Chief Financial Officer, effective immediately.",
    "Shareholders voted on the election of directors at the annual meeting of stockholders.",
    "The Company issued a press release announcing its financial results for the fourth quarter.",
    "The bylaws were amended and restated to change the fiscal year end of the registrant.",
    "The acquisition was completed for total cash consideration of approximately $450 million.",
    "The notes bear interest at a rate of 4.25% per year and mature on June 15, 2029.",
]


def make_tokenizer() -> PreTrainedTokenizerFast:
    """Byte-level pairs like the real tokenizer, so any text can be written and read back."""
    tokenizer = Tokenizer(models.BPE())
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=600,
        special_tokens=SPECIAL,
        initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet()),
        show_progress=False,
    )
    tokenizer.train_from_iterator(SAMPLE, trainer)
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B [SEP]",
        special_tokens=[(token, tokenizer.token_to_id(token)) for token in ("[CLS]", "[SEP]")],
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
        model_max_length=8192,
        model_input_names=["input_ids", "attention_mask"],
    )


def make_model(tokenizer: PreTrainedTokenizerFast) -> ModernBertModel:
    torch.manual_seed(0)
    config = ModernBertConfig(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=2,
        global_attn_every_n_layers=2,
        pad_token_id=tokenizer.pad_token_id,
        cls_token_id=tokenizer.cls_token_id,
        sep_token_id=tokenizer.sep_token_id,
        bos_token_id=tokenizer.cls_token_id,
        eos_token_id=tokenizer.sep_token_id,
    )
    return ModernBertModel(config)


if __name__ == "__main__":
    tokenizer = make_tokenizer()
    tokenizer.save_pretrained(HERE)
    make_model(tokenizer).save_pretrained(HERE)
    for path in sorted(HERE.iterdir()):
        print(f"{path.stat().st_size:>9,}  {path.name}")
