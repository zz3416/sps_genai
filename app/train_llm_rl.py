"""Post-train the Module 9 GPT-2 model with a format-following RL reward.

The structure follows the instructor's Module 11 practical: a Policy samples
actions, compute_loss implements the policy-gradient loss, and train_one_epoch
collects complete episodes before one optimizer update.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .llm_service import (
    RESPONSE_PREFIX,
    RESPONSE_SUFFIX,
    preferred_model_source,
)


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEFAULT_PROMPTS = [
    "What is reinforcement learning?",
    "How does a neural network learn?",
    "What is the difference between training and inference?",
    "Why is a reward function important?",
    "What does a language model predict?",
    "What is policy gradient?",
    "How can overfitting be reduced?",
    "Why do machine learning models need data?",
    "What is the purpose of an optimizer?",
    "How is text converted into tokens?",
    "What does fine-tuning mean?",
    "What is an episode in reinforcement learning?",
]


def load_prompts(prompts_file: str | None) -> list[str]:
    """Load an optional JSON list of questions or use the included examples."""
    if prompts_file is None:
        return DEFAULT_PROMPTS
    values = json.loads(Path(prompts_file).read_text(encoding="utf-8"))
    if not isinstance(values, list) or not all(
        isinstance(value, str) and value.strip() for value in values
    ):
        raise ValueError("The prompts file must contain a JSON list of strings")
    return [value.strip() for value in values]


def format_reward(completion: str) -> float:
    """Return a shaped terminal reward for the requested answer format."""
    text = completion.strip()
    reward = 0.0

    if text.startswith(RESPONSE_PREFIX):
        reward += 3.0
    else:
        reward -= 1.0

    if text.endswith(RESPONSE_SUFFIX):
        reward += 3.0
    else:
        reward -= 1.0

    word_count = len(text.split())
    reward += 0.5 if 8 <= word_count <= 100 else -0.5
    return reward


class Policy:
    """Policy-gradient trainer adapted from the Module 11 practical."""

    def __init__(
        self,
        model,
        tokenizer,
        optimizer,
        batch_size: int,
        max_new_tokens: int,
        device: torch.device,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.optimizer = optimizer
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens
        self.device = device

    def _model_prompt(self, question: str) -> str:
        return (
            "Answer the question. Start your response exactly with "
            f"'{RESPONSE_PREFIX}' and end it exactly with "
            f"'{RESPONSE_SUFFIX}'\nQuestion: {question}\nAnswer:"
        )

    def get_action(self, observation: str) -> tuple[str, torch.Tensor]:
        """Sample one full response and return its differentiable log probability."""
        encoded = self.tokenizer(
            self._model_prompt(observation),
            return_tensors="pt",
            truncation=True,
            max_length=384,
        ).to(self.device)
        prompt_length = encoded["input_ids"].shape[1]

        with torch.no_grad():
            sampled_ids = self.model.generate(
                **encoded,
                max_new_tokens=self.max_new_tokens,
                do_sample=True,
                temperature=0.9,
                top_p=0.95,
                repetition_penalty=1.1,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        completion_ids = sampled_ids[:, prompt_length:]
        completion = self.tokenizer.decode(
            completion_ids[0],
            skip_special_tokens=True,
        ).strip()

        attention_mask = torch.ones_like(sampled_ids)
        logits = self.model(
            input_ids=sampled_ids,
            attention_mask=attention_mask,
        ).logits[:, :-1, :]
        labels = sampled_ids[:, 1:]
        token_log_probabilities = torch.log_softmax(logits, dim=-1).gather(
            -1,
            labels.unsqueeze(-1),
        ).squeeze(-1)
        generated_log_probabilities = token_log_probabilities[
            :, prompt_length - 1:
        ]
        response_log_probability = generated_log_probabilities.mean()
        return completion, response_log_probability

    def compute_loss(
        self,
        log_probabilities: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """Policy-gradient loss copied from the Module 11 algorithm."""
        return -(log_probabilities * weights).mean()

    def train_one_epoch(self, prompts: list[str]) -> tuple[float, list[float]]:
        """Collect a batch of response episodes and perform one policy update."""
        batch_log_probabilities = []
        batch_returns = []

        for observation in random.sample(prompts, self.batch_size):
            action, log_probability = self.get_action(observation)
            episode_return = format_reward(action)
            batch_log_probabilities.append(log_probability)
            batch_returns.append(episode_return)

        log_probability_tensor = torch.stack(batch_log_probabilities)
        weights = torch.as_tensor(
            batch_returns,
            dtype=torch.float32,
            device=self.device,
        )
        loss = self.compute_loss(log_probability_tensor, weights)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        return loss.item(), batch_returns


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=preferred_model_source())
    parser.add_argument("--prompts-file")
    parser.add_argument("--output-dir", default="models/gpt2_format_rl")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = select_device()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device)
    model.train()

    prompts = load_prompts(args.prompts_file)
    if len(prompts) < args.batch_size:
        raise ValueError("Not enough usable prompts for the selected batch size")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    policy = Policy(
        model=model,
        tokenizer=tokenizer,
        optimizer=optimizer,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        device=device,
    )

    reward_history = []
    for epoch in range(args.epochs):
        loss, batch_returns = policy.train_one_epoch(prompts)
        mean_return = sum(batch_returns) / len(batch_returns)
        reward_history.append(mean_return)
        print(
            f"epoch: {epoch + 1:3d} \t loss: {loss:.3f} "
            f"\t return: {mean_return:.3f}"
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    (output_dir / "rl_training_history.json").write_text(
        json.dumps(reward_history, indent=2),
        encoding="utf-8",
    )
    print(f"Saved RL post-trained model to {output_dir}")


if __name__ == "__main__":
    main()
