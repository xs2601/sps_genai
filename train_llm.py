
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from tqdm import tqdm

torch.manual_seed(42)

MODEL_ID = "openai-community/gpt2"
SAVE_PATH = "checkpoints/gpt2-squad"

N_TRAIN = 100
MAX_LEN = 256
BATCH_SIZE = 2
EPOCHS = 1
LR = 5e-5

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(MODEL_ID).to(device)


def build_prompt(context, question):
    return f"Context: {context}\nQuestion: {question}\nAnswer:"


def encode_example(row):
    prompt = build_prompt(row["context"], row["question"])
    answer = row["answers"]["text"][0]

    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    answer_ids = tokenizer.encode(
        " " + answer, add_special_tokens=False
    ) + [tokenizer.eos_token_id]

    if len(prompt_ids) + len(answer_ids) > MAX_LEN:
        return None

    input_ids = prompt_ids + answer_ids
    labels = [-100] * len(prompt_ids) + answer_ids

    padding = MAX_LEN - len(input_ids)

    return {
        "input_ids": torch.tensor(
            input_ids + [tokenizer.pad_token_id] * padding
        ),
        "attention_mask": torch.tensor(
            [1] * len(input_ids) + [0] * padding
        ),
        "labels": torch.tensor(
            labels + [-100] * padding
        )
    }


# Prepare SQuAD training data
dataset = load_dataset("rajpurkar/squad", split="train")
dataset = dataset.shuffle(seed=42)

train_data = []

for row in dataset:
    example = encode_example(row)

    if example is not None:
        train_data.append(example)

    if len(train_data) == N_TRAIN:
        break

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True
)

optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

print(f"Device: {device}")
print(f"Training examples: {len(train_data)}")

# Fine-tune GPT-2
model.train()

for epoch in range(EPOCHS):
    total_loss = 0

    progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}")

    for batch in progress:
        batch = {k: v.to(device) for k, v in batch.items()}

        optimizer.zero_grad()

        outputs = model(**batch)
        loss = outputs.loss

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        progress.set_postfix(loss=loss.item())

    print(f"Average loss: {total_loss / len(train_loader):.4f}")

model.save_pretrained(SAVE_PATH)
tokenizer.save_pretrained(SAVE_PATH)

print(f"Model saved to {SAVE_PATH}")
