"""
Venaura Dataset — loads conversation data and prepares batches
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
from tokenizer import BPETokenizer


class ConversationDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_seq_len=256):
        self.tokenizer   = tokenizer
        self.max_seq_len = max_seq_len
        self.samples     = []

        print(f"Loading dataset from {data_path}...")
        self._load(data_path)
        print(f"Dataset loaded: {len(self.samples)} conversation pairs")

    def _load(self, path):
        """
        Expected format in conversations.txt:
        USER: hello how are you
        BOT: I am doing great thanks for asking
        USER: what is your name
        BOT: My name is Venaura
        <blank line separates conversations>
        """
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()

        conversations = content.strip().split("\n\n")

        for conv in conversations:
            lines = conv.strip().split("\n")
            pairs = []
            i = 0
            while i < len(lines) - 1:
                if lines[i].startswith("USER:") and lines[i+1].startswith("BOT:"):
                    user = lines[i][5:].strip()
                    bot  = lines[i+1][4:].strip()
                    pairs.append((user, bot))
                    i += 2
                else:
                    i += 1

            for user, bot in pairs:
                ids = self.tokenizer.encode_conversation(user, bot)
                if len(ids) <= self.max_seq_len:
                    self.samples.append(ids)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ids = self.samples[idx]

        # Pad or truncate to max_seq_len
        if len(ids) < self.max_seq_len:
            ids = ids + [self.tokenizer.PAD_ID] * (self.max_seq_len - len(ids))
        else:
            ids = ids[:self.max_seq_len]

        x = torch.tensor(ids[:-1], dtype=torch.long)
        y = torch.tensor(ids[1:],  dtype=torch.long)

        # Mask padding in targets so we don't learn to predict pad tokens
        y[y == self.tokenizer.PAD_ID] = -1

        return x, y


def build_dataloader(data_path, tokenizer, config, shuffle=True):
    dataset = ConversationDataset(data_path, tokenizer, config.max_seq_len)
    loader  = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,
        num_workers=2,
        pin_memory=True
    )
    return loader, dataset