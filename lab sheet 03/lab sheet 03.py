import os
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
import matplotlib.pyplot as plt
from tqdm import tqdm

# ============================================================
# 0. Configuration (VERY SMALL for CPU)
# ============================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

config = {
    "subset_size": 1500,      # fewer stories
    "block_size": 64,         # shorter context
    "batch_size": 8,          # small batch
    "n_embd": 64,             # small embedding
    "n_head": 2,              # only 2 heads
    "n_layer": 2,             # only 2 layers
    "dropout": 0.1,
    "learning_rate": 3e-4,
    "epochs": 6,
    "eval_interval": 100,
    "eval_iters": 20,
}

# ============================================================
# 1. Load dataset
# ============================================================
print("\n[1] Loading TinyStories...")
ds = load_dataset("roneneldan/TinyStories", split="train")

print(f"Total stories: {len(ds)}")
for i in range(2):
    print(f"\n--- Story {i+1} ---")
    print(ds[i]["text"][:300] + "...")

# ============================================================
# 2. Character-level tokenizer
# ============================================================
print("\n[2] Building character vocabulary...")
subset = ds.select(range(config["subset_size"]))
all_text = "\n".join([ex["text"] for ex in subset])

chars = sorted(list(set(all_text)))
vocab_size = len(chars)
print(f"Vocab size: {vocab_size}")

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

def encode(s):
    return [stoi[c] for c in s if c in stoi]

def decode(ids):
    return "".join(itos[i] for i in ids)

# ============================================================
# 3. Training data
# ============================================================
print("\n[3] Preparing sequences...")
data = torch.tensor(encode(all_text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data   = data[n:]

print(f"Train tokens: {len(train_data):,} | Val tokens: {len(val_data):,}")

class CharDataset(Dataset):
    def __init__(self, data, block_size):
        self.data = data
        self.block_size = block_size

    def __len__(self):
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        x = self.data[idx:idx + self.block_size]
        y = self.data[idx + 1:idx + self.block_size + 1]
        return x, y

train_ds = CharDataset(train_data, config["block_size"])
val_ds   = CharDataset(val_data, config["block_size"])

train_loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True, drop_last=True)
val_loader   = DataLoader(val_ds, batch_size=config["batch_size"], shuffle=False, drop_last=True)

# ============================================================
# 4. Tiny Transformer
# ============================================================
class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd)
        self.proj = nn.Linear(n_embd, n_embd)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        mask = torch.tril(torch.ones(block_size, block_size))
        self.register_buffer("mask", mask.view(1, 1, block_size, block_size))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))

class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )
    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ff = FeedForward(n_embd, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x

class TinyTransformer(nn.Module):
    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size, dropout):
        super().__init__()
        self.block_size = block_size
        self.token_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)
        ])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)
        self.token_emb.weight = self.head.weight   # weight tying

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok = self.token_emb(idx)
        pos = self.pos_emb(torch.arange(T, device=idx.device))
        x = self.drop(tok + pos)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=200, temperature=0.8, top_k=40):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("Inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx

# ============================================================
# 5. Initialize
# ============================================================
print("\n[5] Creating model...")
model = TinyTransformer(
    vocab_size=vocab_size,
    n_embd=config["n_embd"],
    n_head=config["n_head"],
    n_layer=config["n_layer"],
    block_size=config["block_size"],
    dropout=config["dropout"],
).to(device)

n_params = sum(p.numel() for p in model.parameters())
print(f"Parameters: {n_params/1e6:.3f} M")

optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])

# ============================================================
# Helper
# ============================================================
@torch.no_grad()
def estimate_loss():
    model.eval()
    out = {}
    for name, loader in [("train", train_loader), ("val", val_loader)]:
        losses = []
        for i, (x, y) in enumerate(loader):
            if i >= config["eval_iters"]:
                break
            x, y = x.to(device), y.to(device)
            _, loss = model(x, y)
            losses.append(loss.item())
        out[name] = float(np.mean(losses))
    model.train()
    return out

# ============================================================
# 6 & 7. Train
# ============================================================
print("\n[6/7] Training (this should now fit in memory)...")

train_losses, val_losses, steps = [], [], []
best_val = float("inf")
step = 0

for epoch in range(config["epochs"]):
    model.train()
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['epochs']}")
    for x, y in pbar:
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        step += 1
        pbar.set_postfix(loss=f"{loss.item():.4f}")

        if step % config["eval_interval"] == 0:
            losses = estimate_loss()
            train_losses.append(losses["train"])
            val_losses.append(losses["val"])
            steps.append(step)
            print(f"\nstep {step}: train {losses['train']:.4f} | val {losses['val']:.4f}")

            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save({
                    "model": model.state_dict(),
                    "config": config,
                    "stoi": stoi,
                    "itos": itos,
                }, "tiny_best.pt")
                print("  → best model saved")

# Plot
plt.figure(figsize=(7,4))
plt.plot(steps, train_losses, label="train")
plt.plot(steps, val_losses, label="val")
plt.xlabel("steps"); plt.ylabel("loss")
plt.title("Loss curves"); plt.legend(); plt.grid(True)
plt.tight_layout()
plt.savefig("loss_curves.png", dpi=120)
plt.show()

# ============================================================
# 8. Evaluation
# ============================================================
print("\n[8] Final evaluation")
final = estimate_loss()
print(f"Train loss : {final['train']:.4f}")
print(f"Val loss   : {final['val']:.4f}")
print(f"Val PPL    : {math.exp(final['val']):.2f}")

# ============================================================
# 9. Generate
# ============================================================
print("\n[9] Generating stories...")
model.eval()

def generate_story(prompt="Once upon a time", max_new_tokens=180, temperature=0.8):
    ctx = torch.tensor(encode(prompt), dtype=torch.long, device=device).unsqueeze(0)
    out = model.generate(ctx, max_new_tokens=max_new_tokens, temperature=temperature)
    return decode(out[0].tolist())

for prompt in ["Once upon a time", "There was a little girl", "In a far away land"]:
    print("\n" + "="*55)
    print(f"Prompt: {prompt}")
    print("-"*55)
    print(generate_story(prompt))

# ============================================================
# 11. Save final model
# ============================================================
torch.save({
    "model": model.state_dict(),
    "config": config,
    "stoi": stoi,
    "itos": itos,
}, "tiny_final.pt")
print("\nFinal model saved → tiny_final.pt")
print("Done!")