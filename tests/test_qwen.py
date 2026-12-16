"""Optional offline integration test with a randomly initialized Qwen3 block."""

import contextlib
import io
import json
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from evaluation.compare import compare
from experiments import qwen


@unittest.skipUnless(find_spec("transformers"), "requires requirements-qwen.txt")
class QwenTests(unittest.TestCase):
    def test_train_export_reload_and_compare(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

        torch.manual_seed(42)
        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        initial = root / "base"
        vocab = ["[UNK]", "[EOS]", "Answer", "What", "is", "+", "-", ":", "Here", *"0123456789"]
        raw = Tokenizer(WordLevel({w: i for i, w in enumerate(vocab)}, unk_token="[UNK]"))
        raw.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=raw, eos_token="[EOS]", unk_token="[UNK]"
        )
        tokenizer.save_pretrained(initial)
        config = Qwen3Config(
            vocab_size=len(tokenizer),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            eos_token_id=1,
            bos_token_id=1,
            tie_word_embeddings=False,
        )
        Qwen3ForCausalLM(config).save_pretrained(initial)

        def run(stage, model):
            cmd = [
                "qwen",
                stage,
                "--model",
                str(model),
                "--device",
                "cpu",
                "--data",
                "arithmetic",
                "--max-tokens",
                "3",
                "--test-size",
                "2",
                "--output",
                str(root / stage),
            ]
            if stage != "eval":
                cmd.extend(["--steps", "1", "--save-model"])
            with patch.object(sys, "argv", cmd), contextlib.redirect_stdout(io.StringIO()):
                qwen.main()
            return json.loads((root / stage / "run.json").read_text())

        run("sft", initial)
        run("lora", initial)
        run("grpo", root / "sft/model")
        dpo = run("dpo", root / "grpo/model")
        simpo = run("simpo", root / "grpo/model")
        self.assertEqual(dpo["checkpoint"], simpo["checkpoint"])
        self.assertIn("parent_run_sha256", simpo["checkpoint"])
        self.assertEqual(run("eval", root / "simpo/model")["evaluation"], simpo["evaluation"])
        self.assertEqual(
            (root / "simpo/scores.jsonl").read_bytes(),
            (root / "eval/scores.jsonl").read_bytes(),
        )
        self.assertIn(
            "Accuracy", compare(root / "simpo/scores.jsonl", root / "dpo/scores.jsonl")
        )
