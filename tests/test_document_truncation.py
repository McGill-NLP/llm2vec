import unittest
from types import SimpleNamespace

from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from llm2vec import LLM2Vec


class DocumentTruncationTest(unittest.TestCase):
    def setUp(self):
        # Split Chinese characters individually and keep English words together.
        backend = Tokenizer(
            models.WordLevel({"[UNK]": 0, "[PAD]": 1}, unk_token="[UNK]")
        )
        backend.normalizer = normalizers.BertNormalizer()
        backend.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend,
            pad_token="[PAD]",
            unk_token="[UNK]",
            clean_up_tokenization_spaces=False,
        )
        self.encoder = LLM2Vec(
            SimpleNamespace(config=None), tokenizer, doc_max_length=3
        )

    def test_truncate_unspaced_document_without_dropping_it(self):
        self.assertEqual(
            self.encoder._convert_to_str("query", "春夏秋冬"),
            "query !@#$%^&*()春夏秋",
        )

    def test_document_budget_equal_to_max_length(self):
        self.encoder.max_length = self.encoder.doc_max_length
        self.assertEqual(
            self.encoder._convert_to_str("", "春夏秋冬" * 100),
            "!@#$%^&*()春夏秋",
        )

    def test_word_boundaries_and_empty_documents(self):
        self.assertEqual(
            self.encoder._convert_to_str("", "one two three four"),
            "!@#$%^&*()one two three",
        )
        self.assertEqual(self.encoder._convert_to_str("query", ""), "query !@#$%^&*()")
        self.encoder.doc_max_length = 0
        self.assertEqual(
            self.encoder._convert_to_str("query", "春夏秋冬"),
            "query !@#$%^&*()",
        )
