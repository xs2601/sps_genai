
import json
import re
import torch
import torch.nn.functional as F

from collections import Counter
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from tqdm import tqdm


torch.manual_seed(42)

MODEL_PATH = "checkpoints/gpt2-squad"
SAVE_PATH = "checkpoints/gpt2-squad-rl"

N_TRAIN = 150
N_TEST = 30
MAX_NEW_TOKENS = 16
LR = 2e-5

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH).to(device)

tokenizer.pad_token = tokenizer.eos_token
model.eval()

optimizer = torch.optim.AdamW(model.parameters(), lr=LR)


def build_prompt(context, question):
    return f"Context: {context}\nQuestion: {question}\nAnswer:"


def answer_score(response, answer):
    predicted = re.findall(r"\w+", response.lower())
    expected = re.findall(r"\w+", answer.lower())

    if not predicted or not expected:
        return 0.0

    common = Counter(predicted) & Counter(expected)
    matches = sum(common.values())

    if matches == 0:
        return 0.0

    precision = matches / len(predicted)
    recall = matches / len(expected)

    return 2 * precision * recall / (precision + recall)


def reward_function(response, answer):
    response = response.strip()

    if not response:
        return -4.0

    word_count = len(response.split())

    if word_count == 2:
        reward = 4.0
    else:
        reward = -min(abs(word_count - 2), 3)

    reward += 2.0 * answer_score(response, answer)

    return reward


def format_correct(response):
    return len(response.strip().split()) == 2


def generate_response(prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        sequence = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            top_k=0,
            top_p=1.0,
            temperature=1.0,
            pad_token_id=tokenizer.eos_token_id
        )

    prompt_length = inputs["input_ids"].shape[1]
    generated_ids = sequence[0, prompt_length:]

    response = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True
    ).strip()

    return sequence, prompt_length, response


def prepare_examples(dataset, n):
    examples = []

    for row in dataset:
        prompt = build_prompt(row["context"], row["question"])
        answer = row["answers"]["text"][0]

        if len(answer.split()) != 2:
            continue

        if len(tokenizer.encode(prompt)) <= 230:
            examples.append({
                "prompt": prompt,
                "answer": answer
            })

        if len(examples) == n:
            break

    return examples


def evaluate(examples, label):
    torch.manual_seed(123)

    rewards = []
    format_scores = []
    answer_scores = []
    results = []

    print(f"\n--- {label} ---")

    for i, example in enumerate(examples):
        _, _, response = generate_response(example["prompt"])

        reward = reward_function(response, example["answer"])
        correct_format = format_correct(response)
        correctness = answer_score(response, example["answer"])

        rewards.append(reward)
        format_scores.append(correct_format)
        answer_scores.append(correctness)

        results.append({
            "expected": example["answer"],
            "response": response,
            "reward": reward,
            "correct_format": correct_format,
            "answer_score": correctness
        })

        if i < 5:
            print(f"Expected: {example['answer']}")
            print(f"Generated: {response}")
            print(f"Reward: {reward:.2f}\n")

    summary = {
        "average_reward": sum(rewards) / len(rewards),
        "format_success_rate": sum(format_scores) / len(format_scores),
        "average_answer_score": sum(answer_scores) / len(answer_scores)
    }

    print(f"Average reward: {summary['average_reward']:.4f}")
    print(f"Format success: {summary['format_success_rate']:.1%}")
    print(f"Average answer score: {summary['average_answer_score']:.4f}")

    return {"summary": summary, "examples": results}


# Prepare training and evaluation data
dataset = load_dataset("rajpurkar/squad")

train_data = dataset["train"].shuffle(seed=42)
train_data = train_data.select(range(1000, 3000))

test_data = dataset["validation"].shuffle(seed=42)

train_examples = prepare_examples(train_data, N_TRAIN)
test_examples = prepare_examples(test_data, N_TEST)

print(f"Device: {device}")
print(f"Training examples: {len(train_examples)}")
print(f"Evaluation examples: {len(test_examples)}")
print("Target format: exactly two words")


# Evaluate the model before RL training
before = evaluate(test_examples, "Before RL Training")

torch.manual_seed(42)
reward_history = []

print("\nStarting reinforcement learning training")

progress = tqdm(train_examples)

for example in progress:
    sequence, prompt_length, response = generate_response(
        example["prompt"]
    )

    reward = reward_function(response, example["answer"])

    # Compute log probabilities of generated tokens
    logits = model(
        input_ids=sequence,
        use_cache=False
    ).logits

    generated_logits = logits[:, prompt_length - 1:-1, :]
    generated_tokens = sequence[:, prompt_length:]

    log_probs = F.log_softmax(generated_logits, dim=-1)

    token_log_probs = log_probs.gather(
        -1, generated_tokens.unsqueeze(-1)
    ).squeeze(-1)

    # Policy gradient loss
    advantage = reward - 1.0
    loss = -(token_log_probs.sum() * advantage)

    optimizer.zero_grad()
    loss.backward()

    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

    optimizer.step()

    reward_history.append(reward)

    progress.set_postfix(
        reward=round(reward, 2),
        avg_reward=round(
            sum(reward_history[-10:]) /
            len(reward_history[-10:]), 2
        )
    )


# Evaluate the model after RL training
after = evaluate(test_examples, "After RL Training")


# Save the post-trained model
model.save_pretrained(SAVE_PATH)
tokenizer.save_pretrained(SAVE_PATH)

with open("rl_results.json", "w", encoding="utf-8") as f:
    json.dump({
        "target_format": "Exactly two words",
        "training_examples": len(train_examples),
        "evaluation_examples": len(test_examples),
        "before": before,
        "after": after,
        "training_rewards": reward_history
    }, f, indent=4)

print(f"\nModel saved to {SAVE_PATH}")
print("Results saved to rl_results.json")
