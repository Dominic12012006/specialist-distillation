"""LoRA training loop for the A1 pilot (Kaggle GPU only).

Design choices (all deliberate):
* custom loop instead of ``Trainer``: the loss mask comes from our own
  rendering, token-averaged over assistant tokens only, and the resume logic
  is under our control (library arguments change between versions);
* deterministic data order: the full schedule of micro-batches is a pure
  function of (seed, n_examples, epochs, micro_batch), so resuming from
  optimizer step k continues with exactly the batches a clean run would see;
* checkpoints are written to a temp directory and atomically renamed, so a
  kill mid-save never corrupts the latest checkpoint.

Heavy imports (torch, transformers, peft) are inside functions so the pure
helpers below can be unit-tested on a CPU-only laptop.
"""

import json
import math
import os
import random
import shutil
import time

from a1.chatdata import IGNORE_INDEX, render_with_mask


# --------------------------------------------------------------------------
# pure helpers (unit-tested)
# --------------------------------------------------------------------------
def epoch_order(n_items, epoch, seed):
    order = list(range(n_items))
    random.Random(seed * 1_000_003 + epoch).shuffle(order)
    return order


def build_schedule(n_items, epochs, micro_batch, seed):
    """All micro-batches (lists of example indices) for the whole run."""
    schedule = []
    for epoch in range(epochs):
        order = epoch_order(n_items, epoch, seed)
        for start in range(0, n_items, micro_batch):
            schedule.append((epoch, order[start:start + micro_batch]))
    return schedule


def n_optimizer_steps(schedule_len, grad_accum):
    return math.ceil(schedule_len / grad_accum)


def lr_factor(step, total_steps, warmup_ratio=0.03, min_ratio=0.1):
    """Linear warmup then cosine decay to ``min_ratio`` of the peak LR."""
    warmup = max(1, int(total_steps * warmup_ratio))
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def supervised_token_count(labels):
    """Number of positions that contribute to the shifted LM loss."""
    return sum(1 for label in labels[1:] if label != IGNORE_INDEX)


def encode_examples(examples, tokenizer, max_len):
    """Render + mask all examples. Returns (encoded, dropped_ledger)."""
    encoded, dropped = [], []
    for example in examples:
        rendered = render_with_mask(tokenizer, example["messages"], example.get("tools"), max_len)
        if rendered["too_long"]:
            dropped.append({"id": example["id"], "layer": example["layer"],
                            "reason": "too_long", "n_tokens": rendered["n_tokens"]})
            continue
        if rendered["n_trained"] == 0:
            dropped.append({"id": example["id"], "layer": example["layer"], "reason": "no_supervised_tokens"})
            continue
        encoded.append({"id": example["id"], "layer": example["layer"],
                        "input_ids": rendered["input_ids"], "labels": rendered["labels"]})
    return encoded, dropped


# --------------------------------------------------------------------------
# torch-dependent code
# --------------------------------------------------------------------------
def set_seed(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def choose_precision():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    major, _ = torch.cuda.get_device_capability(0)
    if major >= 8:
        return "bf16", torch.bfloat16
    return "fp16", torch.float16  # T4 / P100: no native bf16


def load_base(model_name, dtype, token=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=dtype, attn_implementation="sdpa", device_map={"": 0}, token=token)
    return model, tokenizer


def attach_lora(model, lora_cfg):
    from peft import LoraConfig, get_peft_model

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    config = LoraConfig(
        r=lora_cfg["r"], lora_alpha=lora_cfg["alpha"], lora_dropout=lora_cfg["dropout"],
        target_modules=list(lora_cfg["target_modules"]), bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, config)
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()  # fp32 adapters (stable with fp16 autocast)
    return model


def _collate(items, pad_id, device):
    import torch

    longest = max(len(item["input_ids"]) for item in items)
    ids = torch.full((len(items), longest), pad_id, dtype=torch.long)
    labels = torch.full((len(items), longest), IGNORE_INDEX, dtype=torch.long)
    attention = torch.zeros((len(items), longest), dtype=torch.long)
    for row, item in enumerate(items):
        n = len(item["input_ids"])
        ids[row, :n] = torch.tensor(item["input_ids"])
        labels[row, :n] = torch.tensor(item["labels"])
        attention[row, :n] = 1
    return ids.to(device), labels.to(device), attention.to(device)


def _batch_loss_sum(model, batch, pad_id, device, autocast_dtype):
    """Summed CE over supervised positions of one micro-batch."""
    import torch
    import torch.nn.functional as F

    ids, labels, attention = _collate(batch, pad_id, device)
    with torch.autocast("cuda", dtype=autocast_dtype):
        logits = model(input_ids=ids, attention_mask=attention).logits
    shifted_targets = labels[:, 1:]
    mask = shifted_targets != IGNORE_INDEX
    selected = logits[:, :-1][mask].float()
    return F.cross_entropy(selected, shifted_targets[mask], reduction="sum"), int(mask.sum())


def evaluate_loss(model, items, pad_id, device, autocast_dtype, micro_batch):
    import torch

    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(items), micro_batch):
            loss_sum, n = _batch_loss_sum(model, items[start:start + micro_batch], pad_id, device, autocast_dtype)
            total += float(loss_sum)
            count += n
    model.train()
    return total / max(1, count)


def _latest_checkpoint(ckpt_dir):
    if not os.path.isdir(ckpt_dir):
        return None
    candidates = sorted(
        (d for d in os.listdir(ckpt_dir) if d.startswith("step_") and
         os.path.exists(os.path.join(ckpt_dir, d, "COMPLETE"))),
        key=lambda d: int(d.split("_")[1]))
    return os.path.join(ckpt_dir, candidates[-1]) if candidates else None


def _save_checkpoint(model, optimizer, scaler, step, ckpt_dir, config_digest, keep_last):
    import torch

    final = os.path.join(ckpt_dir, f"step_{step}")
    temporary = final + ".tmp"
    shutil.rmtree(temporary, ignore_errors=True)
    os.makedirs(temporary)
    model.save_pretrained(os.path.join(temporary, "adapter"))
    torch.save({
        "step": step, "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "config_digest": config_digest,
    }, os.path.join(temporary, "trainer_state.pt"))
    with open(os.path.join(temporary, "COMPLETE"), "w") as handle:
        handle.write("ok")
    shutil.rmtree(final, ignore_errors=True)
    os.replace(temporary, final)
    kept = sorted((d for d in os.listdir(ckpt_dir) if d.startswith("step_") and not d.endswith(".tmp")),
                  key=lambda d: int(d.split("_")[1]))
    for stale in kept[:-keep_last]:
        shutil.rmtree(os.path.join(ckpt_dir, stale), ignore_errors=True)


def train(cfg, train_examples, val_examples, out_dir, config_digest, hf_token=None, log=print):
    """Run (or resume) LoRA training. Returns a result dict.

    cfg keys used: student, seed, max_seq_len, epochs, micro_batch, grad_accum,
    lr, weight_decay, warmup_ratio, max_grad_norm, eval_every, save_every,
    keep_last, time_budget_s, lora{...}.
    """
    import torch

    set_seed(cfg["seed"])
    device = torch.device("cuda:0")
    precision_name, dtype = choose_precision()
    log(f"precision={precision_name} gpu={torch.cuda.get_device_name(0)}")

    model, tokenizer = load_base(cfg["student"], dtype, hf_token)
    train_items, dropped_train = encode_examples(train_examples, tokenizer, cfg["max_seq_len"])
    val_items, dropped_val = encode_examples(val_examples, tokenizer, cfg["max_seq_len"])
    log(f"encoded train={len(train_items)} (dropped {len(dropped_train)}), val={len(val_items)} (dropped {len(dropped_val)})")

    model = attach_lora(model, cfg["lora"])
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg["lr"], weight_decay=cfg["weight_decay"], betas=(0.9, 0.999))
    scaler = None
    if precision_name == "fp16":
        try:
            scaler = torch.amp.GradScaler("cuda")
        except (TypeError, AttributeError):
            scaler = torch.cuda.amp.GradScaler()

    schedule = build_schedule(len(train_items), cfg["epochs"], cfg["micro_batch"], cfg["seed"])
    total_steps = n_optimizer_steps(len(schedule), cfg["grad_accum"])
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "train_log.jsonl")

    start_step = 0
    latest = _latest_checkpoint(ckpt_dir)
    if latest:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        state = torch.load(os.path.join(latest, "trainer_state.pt"), map_location="cpu")
        if state["config_digest"] != config_digest:
            raise RuntimeError(
                "Checkpoint was produced with a different config/data digest. Delete "
                f"{ckpt_dir} or restore the original config before resuming.")
        set_peft_model_state_dict(model, load_file(os.path.join(latest, "adapter", "adapter_model.safetensors")))
        optimizer.load_state_dict(state["optimizer"])
        if scaler is not None and state["scaler"] is not None:
            scaler.load_state_dict(state["scaler"])
        start_step = state["step"]
        log(f"RESUMED from {latest} at optimizer step {start_step}/{total_steps}")

    model.train()
    started = time.time()
    elapsed_offset = 0.0   # cumulative wall time across resumed sessions
    if start_step and os.path.exists(log_path):
        prior = [json.loads(line) for line in open(log_path, encoding="utf-8") if line.strip()]
        prior = [row for row in prior if row["step"] <= start_step]
        elapsed_offset = prior[-1]["elapsed_s"] if prior else 0.0
    status = "completed"
    last_val = None
    for step in range(start_step, total_steps):
        group = schedule[step * cfg["grad_accum"]:(step + 1) * cfg["grad_accum"]]
        group_tokens = sum(supervised_token_count(train_items[i]["labels"]) for _, batch in group for i in batch)
        factor = lr_factor(step, total_steps, cfg["warmup_ratio"])
        for param_group in optimizer.param_groups:
            param_group["lr"] = cfg["lr"] * factor

        step_loss = 0.0
        for _, batch_indices in group:
            batch = [train_items[i] for i in batch_indices]
            loss_sum, _ = _batch_loss_sum(model, batch, tokenizer.pad_token_id, device, dtype)
            loss = loss_sum / max(1, group_tokens)
            (scaler.scale(loss) if scaler else loss).backward()
            step_loss += float(loss_sum)
        if scaler:
            scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, cfg["max_grad_norm"]))
        if scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        entry = {"step": step + 1, "epoch": group[0][0], "train_loss": step_loss / max(1, group_tokens),
                 "lr": cfg["lr"] * factor, "grad_norm": grad_norm, "elapsed_s": round(elapsed_offset + time.time() - started, 1)}
        if (step + 1) % cfg["eval_every"] == 0 or step + 1 == total_steps:
            last_val = evaluate_loss(model, val_items, tokenizer.pad_token_id, device, dtype, cfg["micro_batch"])
            entry["val_loss"] = last_val
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")
        if (step + 1) % 5 == 0 or "val_loss" in entry:
            log(json.dumps(entry))

        out_of_time = cfg.get("time_budget_s") and time.time() - started > cfg["time_budget_s"]  # per SESSION
        if (step + 1) % cfg["save_every"] == 0 or step + 1 == total_steps or out_of_time:
            _save_checkpoint(model, optimizer, scaler, step + 1, ckpt_dir, config_digest, cfg["keep_last"])
        if out_of_time and step + 1 < total_steps:
            status = "paused_time_budget"
            log("Time budget reached: checkpoint saved. Re-run the training cell to resume.")
            break

    if status == "completed":
        final_dir = os.path.join(out_dir, "adapter_final")
        model.save_pretrained(final_dir)
        tokenizer.save_pretrained(final_dir)
    supervised = sum(1 for item in train_items for label in item["labels"] if label != IGNORE_INDEX)
    log_rows = [json.loads(line) for line in open(log_path, encoding="utf-8")] if os.path.exists(log_path) else []
    return {"status": status, "total_steps": total_steps, "start_step": start_step,
            "final_val_loss": last_val, "precision": precision_name,
            "n_train": len(train_items), "n_val": len(val_items),
            "supervised_tokens": supervised, "total_tokens": sum(len(i["input_ids"]) for i in train_items),
            "elapsed_s": log_rows[-1]["elapsed_s"] if log_rows else None,
            "dropped": dropped_train + dropped_val}


def load_for_eval(model_name, adapter_dir=None, hf_token=None):
    """Base model (A0) or base + trained adapter (A1), same dtype, eval mode."""
    from peft import PeftModel

    _, dtype = choose_precision()
    model, tokenizer = load_base(model_name, dtype, hf_token)
    model.config.use_cache = True
    if adapter_dir:
        model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()
    return model, tokenizer
