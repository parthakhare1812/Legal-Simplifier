from unsloth import FastLanguageModel
import torch
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments

# 1. Model Selection (Llama 3 8B is excellent for reasoning)
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/llama-3-8b-bnb-4bit",
    max_seq_length = 4096, # Increased for long legal clauses
    load_in_4bit = True,
)

# 2. Add LoRA Adapters
model = FastLanguageModel.get_peft_model(
    model,
    r = 32, # Higher rank for complex logical structures
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha = 32,
    lora_dropout = 0.05,
    bias = "none",
)

# 3. The "Legal-to-Plain" Prompt Template
prompt_style = """Below is a dense legal clause. Your task is to extract the core meaning and rewrite it in plain English that a high school student could understand.

### Legal Clause:
{}

### Core Entities & Obligations:
{}

### Plain English Summary:
{}"""

def formatting_prompts_func(examples):
    # This assumes your JSONL has 'clause', 'analysis', and 'summary'
    texts = []
    for c, a, s in zip(examples["clause"], examples["analysis"], examples["summary"]):
        text = prompt_style.format(c, a, s)
        texts.append(text)
    return { "text" : texts, }

# 4. Load Dataset
dataset = load_dataset("json", data_files="data/processed/legal_pairs.jsonl", split="train")
dataset = dataset.map(formatting_prompts_func, batched = True)

# 5. Training (Using a lower learning rate for precision)
trainer = SFTTrainer(
    model = model,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = 4096,
    args = TrainingArguments(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        max_steps = 100,
        learning_rate = 5e-5, # Slower learning for logic-heavy tasks
        logging_steps = 1,
        output_dir = "models/legal-simplifier-v1",
    ),
)

trainer.train()