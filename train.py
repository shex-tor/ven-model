"""
Venaura Training Script
Run: python train.py

Requirements:
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
    pip install tqdm
"""

import os
import time
import math
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from model import VenauraModel, Config
from tokenizer import BPETokenizer
from dataset import build_dataloader


# ── Setup ──────────────────────────────────────────────────────────────────────
def setup_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        device = torch.device("cpu")
        print("No GPU found — using CPU (training will be slow)")
    return device


# ── Train tokenizer ────────────────────────────────────────────────────────────
def train_tokenizer(data_path, vocab_size=8000):
    tok_path = "tokenizer.json"
    if os.path.exists(tok_path):
        print("Loading existing tokenizer...")
        tok = BPETokenizer(vocab_size)
        tok.load(tok_path)
        return tok

    print("Training tokenizer...")
    with open(data_path, "r", encoding="utf-8") as f:
        text = f.read()

    tok = BPETokenizer(vocab_size)
    tok.train(text)
    tok.save(tok_path)
    return tok


# ── Evaluation ─────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, loader, config, device):
    model.eval()
    losses = []
    for i, (x, y) in enumerate(loader):
        if i >= config.eval_steps:
            break
        x, y   = x.to(device), y.to(device)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses) if losses else float('inf')


# ── Main training loop ─────────────────────────────────────────────────────────
def train():
    config     = Config()
    device     = setup_device()
    data_path  = "data/conversations.txt"

    # Validate data file exists
    if not os.path.exists(data_path):
        print(f"ERROR: Training data not found at {data_path}")
        print("Please add your conversations.txt to the data/ folder.")
        print("Format:\n  USER: hello\n  BOT: hi there\n  (blank line)\n  USER: ...")
        return

    # Step 1 — Train tokenizer
    tokenizer = train_tokenizer(data_path, config.vocab_size)
    config.vocab_size = len(tokenizer.vocab)
    print(f"Actual vocab size: {config.vocab_size}")

    # Step 2 — Build dataset
    train_loader, train_dataset = build_dataloader(data_path, tokenizer, config, shuffle=True)

    if len(train_dataset) == 0:
        print("ERROR: No training samples found. Check your conversations.txt format.")
        return

    print(f"Training samples: {len(train_dataset)}")
    print(f"Batches per epoch: {len(train_loader)}")

    # Step 3 — Build model
    model = VenauraModel(config).to(device)

    # Use torch.compile for faster training if available (PyTorch 2.0+)
    try:
        model = torch.compile(model)
        print("Model compiled with torch.compile")
    except Exception:
        pass

    # Step 4 — Optimiser with weight decay
    # Separate parameters — embeddings and LayerNorm don't need weight decay
    decay_params     = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay_params  = [p for n, p in model.named_parameters() if p.dim() < 2]

    optimiser = AdamW([
        {"params": decay_params,    "weight_decay": 0.1},
        {"params": no_decay_params, "weight_decay": 0.0}
    ], lr=config.learning_rate, betas=(0.9, 0.95))

    total_steps = len(train_loader) * config.max_epochs
    scheduler   = CosineAnnealingLR(optimiser, T_max=total_steps, eta_min=config.learning_rate / 10)

    # Step 5 — Training loop
    print(f"\nStarting training for {config.max_epochs} epochs...")
    print("=" * 60)

    global_step   = 0
    best_loss     = float('inf')
    scaler        = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    for epoch in range(config.max_epochs):
        epoch_loss = 0
        epoch_steps = 0
        start_time = time.time()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.max_epochs}")

        for x, y in pbar:
            x, y = x.to(device), y.to(device)

            # Mixed precision training (faster on modern GPUs)
            if scaler:
                with torch.cuda.amp.autocast():
                    _, loss = model(x, y)
                scaler.scale(loss).backward()
                scaler.unscale_(optimiser)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                scaler.step(optimiser)
                scaler.update()
            else:
                _, loss = model(x, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                optimiser.step()

            optimiser.zero_grad(set_to_none=True)
            scheduler.step()

            epoch_loss  += loss.item()
            epoch_steps += 1
            global_step += 1

            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "lr":   f"{scheduler.get_last_lr()[0]:.2e}"
            })

            # Periodic evaluation
            if global_step % config.eval_interval == 0:
                val_loss = evaluate(model, train_loader, config, device)
                print(f"\nStep {global_step} | Train loss: {epoch_loss/epoch_steps:.4f} | Val loss: {val_loss:.4f}")

        elapsed = time.time() - start_time
        avg_loss = epoch_loss / epoch_steps

        print(f"\nEpoch {epoch+1} complete | Loss: {avg_loss:.4f} | Time: {elapsed:.1f}s")

        # Save checkpoint
        checkpoint = {
            "epoch":        epoch + 1,
            "global_step":  global_step,
            "model_state":  model.state_dict(),
            "optimiser":    optimiser.state_dict(),
            "loss":         avg_loss,
            "config":       config.__dict__,
        }
        torch.save(checkpoint, "checkpoint_last.pt")

        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(checkpoint, "checkpoint_best.pt")
            print(f"New best model saved (loss: {best_loss:.4f})")

    print("\n" + "=" * 60)
    print(f"Training complete! Best loss: {best_loss:.4f}")
    print("Model saved to checkpoint_best.pt")
    print("Run: python chat.py  to start chatting")


if __name__ == "__main__":
    train()