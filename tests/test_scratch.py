"""Small behavioral checks for the custom text-conditioned model."""

from __future__ import annotations

import unittest

import torch

from scratch.diffusion import Diffusion
from scratch.model import TextConditionedUNet
from scratch.tokenizer import encode, make_vocabulary, normalize_prompt
from scratch.train import load_expanded_vocabulary


class PromptTests(unittest.TestCase):
    def test_valid_prompt_is_normalized(self) -> None:
        self.assertEqual(normalize_prompt("請畫一張藍色圓形、右側留白的簡報背景"), "藍色 圓形 右側留白")

    def test_unsupported_content_is_not_silently_ignored(self) -> None:
        with self.assertRaises(ValueError):
            normalize_prompt("藍色圓形右側留白加上海龜")

    def test_conflicting_or_missing_conditions_are_rejected(self) -> None:
        for prompt in ("藍色綠色圓形右側留白", "藍色右側留白", ""):
            with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                normalize_prompt(prompt)

    def test_training_vocab_covers_supported_prompt(self) -> None:
        vocab = make_vocabulary()
        encoded = encode("綠色 三角形 左側留白", vocab)
        self.assertEqual(len(encoded), 24)
        self.assertNotIn(vocab["<unk>"], encoded)

    def test_object_aliases_are_normalized_and_encoded(self) -> None:
        vocab = make_vocabulary()
        for text, expected in (("藍色咖啡杯右側留白", "藍色 杯子 右側留白"),
                               ("綠色书籍左側留白", "綠色 書本 左側留白"),
                               ("橘色盆栽植物均衡分布", "橘色 盆栽 均衡分布")):
            with self.subTest(text=text):
                self.assertEqual(normalize_prompt(text), expected)
                self.assertNotIn(vocab["<unk>"], encode(expected, vocab))

    def test_old_vocabulary_indices_do_not_change(self) -> None:
        vocab = make_vocabulary()
        self.assertEqual([vocab[item] for item in ("<pad>", "<unk>", "<null>", "藍色", "綠色", "橘色",
                                                   "圓形", "三角形", "線條", "左側留白", "右側留白", "均衡分布")],
                         list(range(12)))


class ModelTests(unittest.TestCase):
    def test_expansion_preserves_original_weights_and_rejects_reindexed_tokens(self) -> None:
        vocabulary = make_vocabulary()
        old_vocab = {token: index for token, index in vocabulary.items() if index < 12}
        old = TextConditionedUNet(len(old_vocab), width=8, text_width=32)
        new = TextConditionedUNet(len(vocabulary), width=8, text_width=32)
        original_new_embeddings = new.token_embedding.weight.detach().clone()
        checkpoint = {"vocabulary": old_vocab, "model_config": old.config, "model_state": old.state_dict()}
        load_expanded_vocabulary(new, checkpoint, vocabulary)
        self.assertTrue(torch.equal(new.token_embedding.weight[:12], old.token_embedding.weight))
        self.assertTrue(torch.equal(new.token_embedding.weight[12:], original_new_embeddings[12:]))
        self.assertTrue(torch.equal(new.input.weight, old.input.weight))
        invalid = dict(vocabulary)
        invalid["藍色"], invalid["綠色"] = invalid["綠色"], invalid["藍色"]
        with self.assertRaises(ValueError):
            load_expanded_vocabulary(new, checkpoint, invalid)

    def test_forward_and_backward_are_finite(self) -> None:
        vocab = make_vocabulary()
        model = TextConditionedUNet(len(vocab), width=8, text_width=32)
        images = torch.randn(1, 3, 64, 64)
        tokens = torch.tensor([encode("藍色 圓形 右側留白", vocab)])
        predicted = model(images, torch.tensor([10]), tokens)
        self.assertEqual(tuple(predicted.shape), tuple(images.shape))
        predicted.square().mean().backward()
        self.assertTrue(torch.isfinite(predicted).all())
        self.assertIsNotNone(model.token_embedding.weight.grad)

    def test_diffusion_add_noise_keeps_shape(self) -> None:
        schedule = Diffusion(torch.device("cpu"))
        x = torch.randn(2, 3, 64, 64)
        result = schedule.add_noise(x, torch.randn_like(x), torch.tensor([0, 999]))
        self.assertEqual(tuple(result.shape), tuple(x.shape))
        self.assertTrue(torch.isfinite(result).all())

    def test_velocity_target_can_reconstruct_clean_image(self) -> None:
        schedule = Diffusion(torch.device("cpu"), prediction_type="v_prediction")
        clean, noise = torch.randn(2, 3, 8, 8), torch.randn(2, 3, 8, 8)
        times = torch.tensor([50, 900])
        noisy = schedule.add_noise(clean, noise, times)
        velocity = schedule.target(clean, noise, times)
        reconstructed = schedule.predict_clean(noisy, velocity, times)
        self.assertTrue(torch.allclose(reconstructed, clean, atol=1e-5))

    def test_sampling_seed_is_repeatable(self) -> None:
        class ZeroPredictor(torch.nn.Module):
            def forward(self, image, timesteps, token_ids):
                return torch.zeros_like(image)

        schedule = Diffusion(torch.device("cpu"), train_timesteps=10, prediction_type="v_prediction")
        tokens = torch.tensor([[1, 0]])
        first = schedule.sample(ZeroPredictor(), tokens, seed=42, steps=3)
        second = schedule.sample(ZeroPredictor(), tokens, seed=42, steps=3)
        self.assertTrue(torch.equal(first, second))


if __name__ == "__main__":
    unittest.main()
