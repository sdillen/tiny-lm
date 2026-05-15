import json

from collections import defaultdict


class BPETokenizer:
    def __init__(self):
        self.merges = []
        self.vocab = {}

    def _merge(self, chars: list, pair: tuple) -> list:
        new_chars = []
        i = 0
        while i < len(chars):
            if i < len(chars) - 1 and chars[i] == pair[0] and chars[i+1] == pair[1]:
                new_chars.append(pair[0] + pair[1])
                i += 2
            else:
                new_chars.append(chars[i])
                i += 1
        return new_chars

    def train(self, text: str, vocab_size: int) -> None:
        corpus = {}
        words = text.split(" ")

        for i in range(128):
            char = chr(i)
            if char not in self.vocab:
                self.vocab[char] = len(self.vocab)

        for word in words:
            if word in corpus:
                corpus[word][1] += 1
            else:
                corpus[word] = [list(word), 1]
            for char in word:
                if char not in self.vocab:
                    self.vocab[char] = len(self.vocab)

        for _ in range(vocab_size):
            pair_counts = defaultdict(int)
            for chars, freq in corpus.values():
                for j in range(len(chars) - 1):
                    pair_counts[(chars[j], chars[j+1])] += freq
            if not pair_counts:
                break
            best_pair = max(pair_counts, key=lambda p: pair_counts[p])
            self.merges.append(best_pair)
            self.vocab[best_pair[0] + best_pair[1]] = len(self.vocab)
            for word in corpus:
                corpus[word][0] = self._merge(corpus[word][0], best_pair)

    def encode(self, text: str) -> list:
        words = text.split(" ")
        ids = []
        for word in words:
            chars = list(word)
            for pair in self.merges:
                chars = self._merge(chars, pair)
            ids.append([self.vocab[c] for c in chars])
        return ids

    def decode(self, tokens: list) -> str:
        id_to_token = {v: k for k, v in self.vocab.items()}
        return " ".join(
            "".join(id_to_token[i] for i in word_ids)
            for word_ids in tokens
        )

    def save(self, path: str) -> None:
        data = {}
        data["vocab"] = self.vocab
        data["merges"] = self.merges
        with open(path + "tokenizer.json", "w") as f:
            json.dump(data, f)

    def load(self, path: str) -> None:
        with open(path + "tokenizer.json", "r") as f:
            data = json.load(f)
        self.vocab = data["vocab"]
        self.merges = [tuple(pair) for pair in data["merges"]]
