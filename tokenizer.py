"""
Venaura BPE Tokenizer — built from scratch
Byte Pair Encoding: learns common subword patterns from training data
"""

import re
import json
import os
from collections import Counter, defaultdict


class BPETokenizer:
    def __init__(self, vocab_size=8000):
        self.vocab_size    = vocab_size
        self.merges        = {}   # (pair) -> merged token
        self.vocab         = {}   # token -> id
        self.reverse_vocab = {}   # id -> token

        # Special tokens
        self.PAD_TOKEN   = "<pad>"
        self.UNK_TOKEN   = "<unk>"
        self.BOS_TOKEN   = "<bos>"
        self.EOS_TOKEN   = "<eos>"
        self.SEP_TOKEN   = "<sep>"
        self.USER_TOKEN  = "<user>"
        self.BOT_TOKEN   = "<bot>"

        self.special_tokens = [
            self.PAD_TOKEN, self.UNK_TOKEN, self.BOS_TOKEN,
            self.EOS_TOKEN, self.SEP_TOKEN, self.USER_TOKEN, self.BOT_TOKEN
        ]

        self.PAD_ID  = 0
        self.UNK_ID  = 1
        self.BOS_ID  = 2
        self.EOS_ID  = 3
        self.SEP_ID  = 4
        self.USER_ID = 5
        self.BOT_ID  = 6

    # ── Training ───────────────────────────────────────────────────────────────
    def train(self, text):
        """Train BPE on text corpus"""
        print(f"Training BPE tokenizer (vocab size: {self.vocab_size})...")

        # Start with character-level vocabulary
        # Pre-tokenise: split on whitespace, keep word boundaries
        words = self._pre_tokenise(text)
        word_freq = Counter(words)

        # Represent each word as a tuple of characters + end-of-word marker
        vocab = {" ".join(list(word)) + " </w>": freq
                 for word, freq in word_freq.items()}

        # Build initial character vocab
        chars = set()
        for word in vocab:
            for char in word.split():
                chars.add(char)

        # Initialise vocabulary with special tokens + characters
        self.vocab = {}
        for i, tok in enumerate(self.special_tokens):
            self.vocab[tok] = i

        for char in sorted(chars):
            if char not in self.vocab:
                self.vocab[char] = len(self.vocab)

        # BPE merge loop
        num_merges = self.vocab_size - len(self.vocab)
        for i in range(num_merges):
            pairs = self._get_pairs(vocab)
            if not pairs:
                break

            # Find most frequent pair
            best_pair = max(pairs, key=pairs.get)
            self.merges[best_pair] = "".join(best_pair)

            # Merge the pair in the vocabulary
            vocab = self._merge_pair(best_pair, vocab)

            # Add merged token to vocabulary
            merged = "".join(best_pair)
            if merged not in self.vocab:
                self.vocab[merged] = len(self.vocab)

            if (i + 1) % 500 == 0:
                print(f"  Merges: {i+1}/{num_merges}, vocab size: {len(self.vocab)}")

        self.reverse_vocab = {v: k for k, v in self.vocab.items()}
        print(f"Tokenizer trained. Final vocab size: {len(self.vocab)}")

    def _pre_tokenise(self, text):
        """Split text into words"""
        text = text.lower()
        words = re.findall(r'\b\w+\b|[^\w\s]', text)
        return words

    def _get_pairs(self, vocab):
        """Count all adjacent symbol pairs"""
        pairs = Counter()
        for word, freq in vocab.items():
            symbols = word.split()
            for i in range(len(symbols) - 1):
                pairs[(symbols[i], symbols[i+1])] += freq
        return pairs

    def _merge_pair(self, pair, vocab):
        """Merge all occurrences of pair in vocab"""
        new_vocab = {}
        bigram = re.escape(" ".join(pair))
        pattern = re.compile(r'(?<!\S)' + bigram + r'(?!\S)')
        merged = "".join(pair)
        for word in vocab:
            new_word = pattern.sub(merged, word)
            new_vocab[new_word] = vocab[word]
        return new_vocab

    # ── Encoding ───────────────────────────────────────────────────────────────
    def encode(self, text, add_special=False):
        """Convert text to token ids"""
        ids = []
        if add_special:
            ids.append(self.BOS_ID)

        words = self._pre_tokenise(text)
        for word in words:
            word_tokens = self._encode_word(word)
            for tok in word_tokens:
                ids.append(self.vocab.get(tok, self.UNK_ID))

        if add_special:
            ids.append(self.EOS_ID)

        return ids

    def _encode_word(self, word):
        """Encode a single word using learned BPE merges"""
        symbols = list(word) + ["</w>"]

        while len(symbols) > 1:
            pairs = [(symbols[i], symbols[i+1]) for i in range(len(symbols)-1)]
            # Find the highest priority merge
            mergeable = [(p, self.merges.get(p)) for p in pairs if p in self.merges]
            if not mergeable:
                break
            best = min(mergeable, key=lambda x: list(self.merges.keys()).index(x[0]))
            pair = best[0]
            merged = "".join(pair)
            new_symbols = []
            i = 0
            while i < len(symbols):
                if i < len(symbols) - 1 and (symbols[i], symbols[i+1]) == pair:
                    new_symbols.append(merged)
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols

        return symbols

    def encode_conversation(self, user_text, bot_text=None):
        """Encode a conversation turn"""
        ids = [self.BOS_ID, self.USER_ID]
        ids += self.encode(user_text)
        ids.append(self.SEP_ID)
        if bot_text is not None:
            ids.append(self.BOT_ID)
            ids += self.encode(bot_text)
            ids.append(self.EOS_ID)
        return ids

    # ── Decoding ───────────────────────────────────────────────────────────────
    def decode(self, ids):
        """Convert token ids back to text"""
        tokens = [self.reverse_vocab.get(i, self.UNK_TOKEN) for i in ids]
        # Remove special tokens
        tokens = [t for t in tokens if t not in self.special_tokens]
        text = "".join(tokens).replace("</w>", " ").strip()
        return text

    # ── Save / Load ────────────────────────────────────────────────────────────
    def save(self, path="tokenizer.json"):
        data = {
            "vocab_size": self.vocab_size,
            "vocab":      self.vocab,
            "merges":     {f"{k[0]} {k[1]}": v for k, v in self.merges.items()}
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"Tokenizer saved to {path}")

    def load(self, path="tokenizer.json"):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.vocab_size    = data["vocab_size"]
        self.vocab         = data["vocab"]
        self.merges        = {tuple(k.split(" ", 1)): v for k, v in data["merges"].items()}
        self.reverse_vocab = {v: k for k, v in self.vocab.items()}
        print(f"Tokenizer loaded from {path}. Vocab size: {len(self.vocab)}")
        return self


if __name__ == "__main__":
    # Quick test
    tok = BPETokenizer(vocab_size=500)
    sample = "hello how are you i am fine thank you what is your name my name is venaura"
    tok.train(sample * 100)
    ids = tok.encode("hello how are you")
    print("Encoded:", ids)
    print("Decoded:", tok.decode(ids))