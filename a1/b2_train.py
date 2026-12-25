"""B2 training: A1's LoRA recipe with SmartAD's segment-weighted loss (GPU only; torch imported lazily).

This is a faithful copy of ``a1.train.train`` (same data order, optimizer, scaler, schedule, atomic checkpoints, resume and
per-session time budget). The ONLY change is the loss:

    A1 :  loss_group = sum_{tokens in group} CE_i / (number of supervised tokens in the group)
    B2 :  loss_group = sum_{tokens in group} w_{s(i)} * CE_i / sum_{tokens in group} w_{s(i)}

with w = 1 / 1.5 / 2 for reason / action / final tokens of tool trajectories and w = 1 for every supervised token of the other
layers (see ``a1.b2_segments``). The "group" is the gradient-accumulation group, exactly as A1's token average. With all
weights equal to 1 the two losses are identical (unit-tested for the normalisation, and re-checked on the GPU by
``selfcheck_weighted_loss`` before training starts). Validation loss is the UNIFORM token average, so it stays comparable
with A1's validation loss.
"""

import json
import os
import time

from a1.b2_segments import SEGMENT_WEIGHTS, render_with_segments, weighted_group_total
from a1.chatdata import IGNORE_INDEX
from a1.train import (
    _batch_loss_sum, _collate, _latest_checkpoint, _save_checkpoint, attach_lora, build_schedule, choose_precision,
    encode_examples, evaluate_loss, load_base, lr_factor, n_optimizer_steps, set_seed,
)

DEFAULT_LOSS = {"weights": dict(SEGMENT_WEIGHTS), "weighted_layers": ["tool_trajectory"]}


def encode_examples_b2(examples, tokenizer, max_len, weights, weighted_layers):
    """Render, mask and weight all examples. Returns (items, dropped_ledger); same drop rules as A1."""
    encoded, dropped = [], []
    for example in examples:
        weighted = example["layer"] in weighted_layers
        rendered = render_with_segments(tokenizer, example["messages"], example.get("tools"), max_len, weights, weighted=weighted)
        if rendered["too_long"]:
            dropped.append({"id": example["id"], "layer": example["layer"], "reason": "too_long", "n_tokens": rendered["n_tokens"]})
            continue
        if rendered["n_trained"] == 0:
            dropped.append({"id": example["id"], "layer": example["layer"], "reason": "no_supervised_tokens"})
            continue
        encoded.append({"id": example["id"], "layer": example["layer"], "input_ids": rendered["input_ids"],
                        "labels": rendered["labels"], "weights": rendered["weights"]})
    return encoded, dropped


def _weighted_batch_loss_sum(model, batch, pad_id, device, autocast_dtype):
    """Weighted summed CE over the supervised positions of one micro-batch (token i's weight multiplies its own loss)."""
    import torch
    import torch.nn.functional as F

    ids, labels, attention = _collate(batch, pad_id, device)
    weights = torch.zeros(labels.shape, dtype=torch.float32)
    for row, item in enumerate(batch):
        weights[row, :len(item["weights"])] = torch.tensor(item["weights"], dtype=torch.float32)
    weights = weights.to(device)
    with torch.autocast("cuda", dtype=autocast_dtype):
        logits = model(input_ids=ids, attention_mask=attention).logits
    targets = labels[:, 1:]
    mask = targets != IGNORE_INDEX
    selected = logits[:, :-1][mask].float()
    per_token = F.cross_entropy(selected, targets[mask], reduction="none")
    return (per_token * weights[:, 1:][mask]).sum()


def selfcheck_weighted_loss(model, tokenizer, examples, max_len, pad_id, device, autocast_dtype, micro_batch=2):
    """GPU sanity check run BEFORE training: all-ones weights must reproduce A1's loss on the same batch."""
    import torch

    ones = {"reason": 1.0, "action": 1.0, "final": 1.0}
    weighted_items, _ = encode_examples_b2(examples, tokenizer, max_len, ones, {"tool_trajectory"})
    plain_items, _ = encode_examples(examples, tokenizer, max_len)
    n = min(len(weighted_items), len(plain_items), micro_batch)
    if n == 0:
        raise RuntimeError("selfcheck needs at least one encodable example")
    model.eval()
    with torch.no_grad():
        a1_sum, a1_tokens = _batch_loss_sum(model, plain_items[:n], pad_id, device, autocast_dtype)
        b2_sum = _weighted_batch_loss_sum(model, weighted_items[:n], pad_id, device, autocast_dtype)
    gap = abs(float(a1_sum) - float(b2_sum))
    denominators = (sum(weighted_group_total(i["weights"], i["labels"]) for i in weighted_items[:n]), a1_tokens)
    if gap > 1e-3 * max(1.0, abs(float(a1_sum))) or abs(denominators[0] - denominators[1]) > 1e-6:
        raise RuntimeError(f"weighted loss with all-ones weights differs from A1's loss (gap {gap}, denominators {denominators})")
    return {"a1_loss_sum": float(a1_sum), "b2_ones_loss_sum": float(b2_sum), "abs_gap": gap, "tokens": a1_tokens}


def train_b2(cfg, train_examples, val_examples, out_dir, config_digest, hf_token=None, log=print, loss_cfg=None):
    """Run (or resume) B2 LoRA training. Same contract and result dict as ``a1.train.train``."""
    import torch

    loss_cfg = loss_cfg or DEFAULT_LOSS
    set_seed(cfg["seed"])
    device = torch.device("cuda:0")
    precision_name, dtype = choose_precision()
    log(f"precision={precision_name} gpu={torch.cuda.get_device_name(0)} loss=segment_weighted {loss_cfg['weights']}")

    model, tokenizer = load_base(cfg["student"], dtype, hf_token)
    train_items, dropped_train = encode_examples_b2(train_examples, tokenizer, cfg["max_seq_len"], loss_cfg["weights"], set(loss_cfg["weighted_layers"]))
    val_items, dropped_val = encode_examples(val_examples, tokenizer, cfg["max_seq_len"])       # uniform: comparable with A1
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
            raise RuntimeError("Checkpoint was produced with a different config/data digest. Delete "
                               f"{ckpt_dir} or restore the original config before resuming.")
        set_peft_model_state_dict(model, load_file(os.path.join(latest, "adapter", "adapter_model.safetensors")))
        optimizer.load_state_dict(state["optimizer"])
        if scaler is not None and state["scaler"] is not None:
            scaler.load_state_dict(state["scaler"])
        start_step = state["step"]
        log(f"RESUMED from {latest} at optimizer step {start_step}/{total_steps}")

    model.train()
    started = time.time()
    elapsed_offset = 0.0
    if start_step and os.path.exists(log_path):
        prior = [json.loads(line) for line in open(log_path, encoding="utf-8") if line.strip()]
        prior = [row for row in prior if row["step"] <= start_step]
        elapsed_offset = prior[-1]["elapsed_s"] if prior else 0.0
    status, last_val = "completed", None
    for step in range(start_step, total_steps):
        group = schedule[step * cfg["grad_accum"]:(step + 1) * cfg["grad_accum"]]
        group_weight = sum(weighted_group_total(train_items[i]["weights"], train_items[i]["labels"]) for _, batch in group for i in batch)
        factor = lr_factor(step, total_steps, cfg["warmup_ratio"])
        for param_group in optimizer.param_groups:
            param_group["lr"] = cfg["lr"] * factor

        step_loss = 0.0
        for _, batch_indices in group:
            batch = [train_items[i] for i in batch_indices]
            loss_sum = _weighted_batch_loss_sum(model, batch, tokenizer.pad_token_id, device, dtype)
            loss = loss_sum / max(1.0, group_weight)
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

        entry = {"step": step + 1, "epoch": group[0][0], "train_loss": step_loss / max(1.0, group_weight), "loss_type": "segment_weighted",
                 "lr": cfg["lr"] * factor, "grad_norm": grad_norm, "elapsed_s": round(elapsed_offset + time.time() - started, 1)}
        if (step + 1) % cfg["eval_every"] == 0 or step + 1 == total_steps:
            last_val = evaluate_loss(model, val_items, tokenizer.pad_token_id, device, dtype, cfg["micro_batch"])
            entry["val_loss"] = last_val
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")
        if (step + 1) % 5 == 0 or "val_loss" in entry:
            log(json.dumps(entry))

        out_of_time = cfg.get("time_budget_s") and time.time() - started > cfg["time_budget_s"]      # per SESSION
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
    weighted_total = sum(weighted_group_total(i["weights"], i["labels"]) for i in train_items)
    log_rows = [json.loads(line) for line in open(log_path, encoding="utf-8")] if os.path.exists(log_path) else []
    return {"status": status, "total_steps": total_steps, "start_step": start_step, "final_val_loss": last_val,
            "precision": precision_name, "n_train": len(train_items), "n_val": len(val_items),
            "supervised_tokens": supervised, "weighted_token_mass": weighted_total,
            "total_tokens": sum(len(i["input_ids"]) for i in train_items),
            "elapsed_s": log_rows[-1]["elapsed_s"] if log_rows else None, "loss": loss_cfg,
            "dropped": dropped_train + dropped_val}
