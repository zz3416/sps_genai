"""Fine-tune GPT-2 for question answering as required by Module 9."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from .llm_service import BASE_MODEL


DEFAULT_QA_EXAMPLES = [
    {
        "question": "What is reinforcement learning?",
        "answer": "It is a method where an agent learns from rewards received after taking actions.",
    },
    {
        "question": "What is a reward function?",
        "answer": "It assigns a numeric score that tells an agent how desirable an outcome is.",
    },
    {
        "question": "What does a language model predict?",
        "answer": "A language model predicts the probability of the next token given earlier tokens.",
    },
    {
        "question": "What is fine-tuning?",
        "answer": "Fine-tuning continues training a pretrained model on data for a specific task.",
    },
    {
        "question": "What is an episode in reinforcement learning?",
        "answer": "An episode is one complete interaction from an initial state to a terminal state.",
    },
    {
        "question": "What is an optimizer?",
        "answer": "An optimizer updates model parameters to reduce the training loss.",
    },
]


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_examples(examples_file: str | None) -> list[dict[str, str]]:
    if examples_file is None:
        return DEFAULT_QA_EXAMPLES
    examples = json.loads(Path(examples_file).read_text(encoding="utf-8"))
    if not isinstance(examples, list) or not all(
        isinstance(example, dict)
        and isinstance(example.get("question"), str)
        and isinstance(example.get("answer"), str)
        for example in examples
    ):
        raise ValueError(
            "The examples file must be a JSON list of question/answer objects"
        )
    return examples


class QuestionAnswerDataset(Dataset):
    def __init__(self, examples, tokenizer, max_length: int):
        texts = [
            f"Question: {item['question'].strip()}\nAnswer: {item['answer'].strip()}"
            for item in examples
        ]
        self.encodings = tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

    def __len__(self):
        return self.encodings["input_ids"].shape[0]

    def __getitem__(self, index):
        input_ids = self.encodings["input_ids"][index]
        attention_mask = self.encodings["attention_mask"][index]
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--examples-file")
    parser.add_argument("--output-dir", default="models/gpt2_qa")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    return parser.parse_args()


def main():
    args = parse_args()
    device = select_device()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device)

    dataset = QuestionAnswerDataset(
        load_examples(args.examples_file),
        tokenizer,
        args.max_length,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    model.train()
    for epoch in range(args.epochs):
        total_loss = 0.0
        for batch in loader:
            batch = {name: tensor.to(device) for name, tensor in batch.items()}
            loss = model(**batch).loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(
            f"epoch: {epoch + 1:3d} \t "
            f"loss: {total_loss / len(loader):.3f}"
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Saved Module 9 question-answering model to {output_dir}")


if __name__ == "__main__":
    main()
