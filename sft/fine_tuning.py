from unsloth import FastModel
import torch

# ============= load model ============

model, tokenizer = FastModel.from_pretrained(
    model_name="unsloth/Qwen3-4B-Instruct-2507",
    max_seq_length=2048,
    load_in_4bit=False,
    load_in_8bit=False,
    full_finetuning=False,
    dtype=torch.bfloat16,
    )
 
# =========== add LoRA =============    
    
model = FastModel.get_peft_model(
    model,
    r=32,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj"
    ],
    lora_alpha = 32,
    lora_dropout = 0,
    bias = 'none',
    use_gradient_checkpointing = "unsloth",
    random_state = 3407,
    use_rslora = False,
    loftq_config = None,    
)

# ========== load chat template ==========

from unsloth.chat_templates import get_chat_template

tokenizer = get_chat_template(
    tokenizer,
    chat_template="qwen3-instruct"
)

# ========== load dataset ==========

from datasets import Dataset
import json

ds_dict_list = []
with open("./generated_answers/merged_dataset.json", "r") as f:
    for line in f:
        ds_dict_list.append(json.loads(line))

origin_ds = Dataset.from_list(ds_dict_list)

train_ds = origin_ds

print(f"train ds len: {len(train_ds)}")

def formatting_prompts_fn(examples):

    prompt = examples["prompt"]
    
    assistant = prompt["assistant"]
    user = prompt["user"]

    convos = []
    
    convos.append({"role": "user", "content": user})
    convos.append({"role": "assistant", "content": assistant})   

    text = tokenizer.apply_chat_template(convos, tokenize = False, add_generation_prompt = False)

    return {'text': text, }

train_ds = train_ds.map(formatting_prompts_fn)


# ========== training ==========
from trl import SFTTrainer, SFTConfig

trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset=train_ds,
    eval_dataset=None,
    args = SFTConfig(
        output_dir="/data2/fyb/qwen3-finetuned-v4",
        dataset_text_field="text",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_steps=5,
        num_train_epochs=1,
        learning_rate=2e-5,
        logging_steps=1,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=3407,
        report_to="wandb",
    )
)

from unsloth.chat_templates import train_on_responses_only

trainer = train_on_responses_only(
    trainer,
    instruction_part = "<|im_start|>user\n",
    response_part = "<|im_start|>assistant\n",
)

print(f"example of train ds in trainer: {tokenizer.decode(trainer.train_dataset[0]['input_ids'])}\n")


print(f"example of masked out train ds in trainer: {tokenizer.decode([tokenizer.pad_token_id if x == -100 else x for x in trainer.train_dataset[0]['labels']]).replace(tokenizer.pad_token, ' ')}")

trainer_stats = trainer.train()

# ========== save model ==========
trainer.save_model()
model.save_pretrained("/data2/fyb/qwen3-finetuned-v4/trained_lora_model")
tokenizer.save_pretrained("/data2/fyb/qwen3-finetuned-v4/pretrained_tokenizer")