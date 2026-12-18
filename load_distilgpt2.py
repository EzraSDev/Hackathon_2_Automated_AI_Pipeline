"""Load DistilGPT2 without training or fine-tuning."""

from typing import cast
import torch
from transformers import GPT2LMHeadModel


MODEL_NAME = "distilgpt2"


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = cast(torch.nn.Module, GPT2LMHeadModel.from_pretrained(MODEL_NAME))
    model.to(device)
    model.eval()

    print(f"Model: {MODEL_NAME}")
    print(f"Device: {device}")
    print("Status: DistilGPT2 loaded successfully")


if __name__ == "__main__":
    main()