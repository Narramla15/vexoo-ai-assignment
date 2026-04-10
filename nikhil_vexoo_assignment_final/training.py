from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
import torch

dataset = load_dataset("gsm8k", "main")

train_data = dataset["train"].select(range(3000))
test_data = dataset["test"].select(range(1000))

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")

def preprocess(example):
    return tokenizer(example["question"], truncation=True, padding="max_length")

train_data = train_data.map(preprocess)

lora_config = LoraConfig(r=8, lora_alpha=16, target_modules=["c_attn"])
model = get_peft_model(model, lora_config)

optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)

model.train()
for epoch in range(1):
    for batch in train_data:
        inputs = torch.tensor(batch["input_ids"]).unsqueeze(0)
        outputs = model(inputs, labels=inputs)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

print("Training complete")
