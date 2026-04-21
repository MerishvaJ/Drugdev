import hashlib
import numpy as np

def stable_hash(text, mod):
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16) % mod

def advanced_smiles_features(smiles, ngram_dim=512):
    s = smiles.strip().upper()

    base = [
        len(s), s.count('C'), s.count('N'), s.count('O'), s.count('S'), s.count('P'),
        s.count('F'), s.count('Cl'), s.count('Br'), s.count('I'),
        s.count('c'), s.count('n'), s.count('o'), s.count('s'),
        s.count('('), s.count(')'), s.count('='), s.count('#'), s.count('@'),
        s.count('1'), s.count('2'), s.count('3')
    ]

    vec = np.zeros(ngram_dim, dtype=np.float32)

    if len(s) > 0:
        for n in [1, 2, 3]:
            for i in range(max(0, len(s) - n + 1)):
                ng = s[i:i+n]
                h = stable_hash(ng, ngram_dim)
                vec[h] += 1.0 / (n * len(s))

    rings = sum(1 for c in s if c.isdigit())
    branches = s.count('(') + s.count(')')
    return np.concatenate([np.array(base + [rings, branches], dtype=np.float32), vec])