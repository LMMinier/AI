import torch

from src.apps.transformers_runtime import prepare_generation_batch


class _DummyBatch(dict):
    def to(self, _device):
        return self


class _DummyTokenizer:
    def __init__(self):
        self.truncation_side = "right"
        self.model_max_length = 12
        self.eos_token = "<eos>"
        self.eos_token_id = 0

    def __call__(self, text, return_tensors="pt", padding=False, truncation=False, max_length=None):
        tokens = list(range(len(text.split())))
        if truncation and max_length is not None and len(tokens) > max_length:
            if self.truncation_side == "left":
                tokens = tokens[-max_length:]
            else:
                tokens = tokens[:max_length]
        attention = [1] * len(tokens)
        return _DummyBatch(
            {
                "input_ids": torch.tensor([tokens], dtype=torch.long),
                "attention_mask": torch.tensor([attention], dtype=torch.long),
            }
        )


class _DummyConfig:
    max_position_embeddings = 12


def test_prepare_generation_batch_left_truncates_to_fit_context():
    tokenizer = _DummyTokenizer()

    batch, meta = prepare_generation_batch(
        tokenizer,
        "0 1 2 3 4 5 6 7 8 9 10 11 12 13 14",
        config=_DummyConfig(),
        max_new_tokens=4,
    )

    assert tokenizer.truncation_side == "right"
    assert meta["context_window"] == 12
    assert meta["max_new_tokens"] == 4
    assert meta["input_token_limit"] == 8
    assert meta["input_tokens"] == 8
    assert batch["input_ids"].tolist()[0] == [7, 8, 9, 10, 11, 12, 13, 14]
