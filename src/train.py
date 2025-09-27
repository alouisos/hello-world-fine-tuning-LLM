import os, json, argparse
from typing import Dict, Any, List, Optional
import torch
from datasets import load_dataset, Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    PreTrainedTokenizerBase,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from dataclasses import dataclass

def env_bool(name: str, default: bool) -> bool:
    v = os.getenv(name, str(default)).lower()
    return v in ("1","true","yes","y","on")

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dry_run", action="store_true", help="Load and exit (sanity check)")
    p.add_argument("--resume", type=str, default=None, help="Resume from checkpoint/adapter dir")
    return p.parse_args()

# --------- Data helpers ---------
def build_prompt(example: Dict[str, Any]) -> str:
    instr = (example.get("instruction") or "").strip()
    inp   = (example.get("input") or "").strip()
    out   = (example.get("output") or "").strip()
    # Supervised template
    if instr or inp or out:
        return f"[INST] {instr}\n{inp} [/INST]\n{out}" if inp else f"[INST] {instr} [/INST]\n{out}"
    if "text" in example:
        return example["text"]
    raise ValueError("Row missing fields (instruction/input/output or text).")

def from_hf_dataset(name: str, split: str) -> Dataset:
    ds = load_dataset(name, split=split)
    if all(k in ds.column_names for k in ("instruction","input","output")):
        texts = [build_prompt(r) for r in ds]
    elif "text" in ds.column_names:
        texts = [r["text"] for r in ds]
    else:
        raise ValueError(f"Unsupported dataset schema: {ds.column_names}")
    return Dataset.from_dict({"text": texts})

# --------- Collator that masks prompts (labels=-100 before [/INST]) ---------
def _find_subsequence(seq: List[int], subseq: List[int]) -> Optional[int]:
    if not subseq or len(subseq) > len(seq):
        return None
    first = subseq[0]
    idx = 0
    L = len(seq); M = len(subseq)
    while True:
        try:
            i = seq.index(first, idx)
        except ValueError:
            return None
        if seq[i:i+M] == subseq:
            return i
        idx = i + 1
        if idx >= L:
            return None

@dataclass
class SupervisedDataCollator:
    tokenizer: PreTrainedTokenizerBase
    closing_tag_ids: List[int]  # token ids for "[/INST]"

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        # pad to longest in batch
        batch = self.tokenizer.pad(
            features,
            padding=True,
            return_tensors="pt",
        )
        input_ids = batch["input_ids"]
        labels = input_ids.clone()
        # mask all tokens up to and including the first occurrence of [/INST]
        for i in range(input_ids.size(0)):
            ids = input_ids[i].tolist()
            pos = _find_subsequence(ids, self.closing_tag_ids)
            if pos is not None:
                end = pos + len(self.closing_tag_ids)
                # Only mask actual (non-padding) tokens
                pad_mask = batch["attention_mask"][i]
                for j in range(0, min(end, input_ids.size(1))):
                    if pad_mask[j].item() == 1:
                        labels[i, j] = -100
        batch["labels"] = labels
        return batch

def main():
    args = get_args()

    # ---- Config from .env (with safe defaults) ----
    model_name   = os.getenv("MODEL_NAME", "mistralai/Mistral-7B-Instruct-v0.3")
    dataset_name = os.getenv("DATASET_NAME", "yahma/alpaca-cleaned")
    data_split   = os.getenv("DATA_SPLIT", "train")
    out_dir      = os.getenv("OUTPUT_DIR", "outputs/mistral7b-alpaca-qlora")
    seq_len      = int(os.getenv("SEQ_LEN", "4096"))

    num_epochs   = float(os.getenv("NUM_EPOCHS", "1"))
    max_steps    = int(os.getenv("MAX_STEPS", "100"))  # keep numeric; Transformers ignores if <=0
    per_device_batch = int(os.getenv("PER_DEVICE_BATCH", "1"))
    grad_accum   = int(os.getenv("GRAD_ACCUM_STEPS", "8"))
    lr           = float(os.getenv("LEARNING_RATE", "2e-4"))
    warmup_ratio = float(os.getenv("WARMUP_RATIO", "0.03"))
    weight_decay = float(os.getenv("WEIGHT_DECAY", "0.0"))
    log_steps    = int(os.getenv("LOG_STEPS", "5"))
    save_steps   = int(os.getenv("SAVE_STEPS", "100"))
    eval_steps   = int(os.getenv("EVAL_STEPS", "0"))
    seed         = int(os.getenv("SEED", "42"))
    bf16         = env_bool("BF16", True)
    fp16         = env_bool("FP16", False)
    hf_token     = os.getenv("HF_TOKEN", None)

    lora_r            = int(os.getenv("LORA_R", "16"))
    lora_alpha        = int(os.getenv("LORA_ALPHA", "32"))
    lora_dropout      = float(os.getenv("LORA_DROPOUT", "0.05"))
    target_modules_raw= os.getenv("TARGET_MODULES", "all-linear")

    print(f"Model: {model_name}")
    print(f"Dataset: {dataset_name} split={data_split}")
    print(f"Output dir: {out_dir}")

    # ---- Build text dataset and tokenize ----
    ds_text = from_hf_dataset(dataset_name, data_split)
    print(f"Samples loaded: {len(ds_text)}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, token=hf_token, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize_fn(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=seq_len,
            padding=False,   # dynamic pad in collator
        )

    ds_tok = ds_text.map(tokenize_fn, batched=True, remove_columns=["text"])

    # ---- 4-bit base model + QLoRA ----
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else (torch.float16 if fp16 else torch.float32),
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        token=hf_token,           # replaces deprecated use_auth_token
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)

    target_modules = None if target_modules_raw == "all-linear" else [
        t.strip() for t in target_modules_raw.split(",") if t.strip()
    ]
    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, peft_config)

    # ---- Trainer config (keep both fields numeric to avoid NoneType errors) ----
    training_args = TrainingArguments(
        output_dir=out_dir,
        num_train_epochs=num_epochs,          # keep numeric
        max_steps=max_steps,                  # if >0 it will take precedence
        per_device_train_batch_size=per_device_batch,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        logging_steps=log_steps,
        save_steps=save_steps,
        eval_steps=eval_steps if eval_steps > 0 else None,
        bf16=bf16,
        fp16=fp16,
        report_to=["tensorboard"],
        logging_dir="logs",
        save_total_limit=2,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        seed=seed,
    )

    # collator that masks everything before closing "[/INST]" tag
    closing_ids = tokenizer.encode("[/INST]", add_special_tokens=False)
    data_collator = SupervisedDataCollator(tokenizer=tokenizer, closing_tag_ids=closing_ids)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds_tok,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    if args.dry_run:
        print("Dry run complete (model & tokenized dataset loaded).")
        return

    trainer.train(resume_from_checkpoint=args.resume)
    trainer.model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"Training complete. Adapters saved to: {out_dir}")

if __name__ == "__main__":
    main()
