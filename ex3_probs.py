import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

model = GPT2LMHeadModel.from_pretrained("gpt2")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

phrase = "Artificial intelligence is fascinating."
inputs = tokenizer(phrase, return_tensors="pt")

with torch.no_grad():
    outputs = model(**inputs)
    logits = outputs.logits  # (1, seq_len, vocab)

# TODO: convertir en probabilités (softmax)
probs = torch.softmax(logits, dim=-1)

# On affiche P(token_t | tokens_) pour t>=1
input_ids = inputs["input_ids"][0]
for t in range(1, len(input_ids)):
    tok_id = input_ids[t].item()
    p = probs[0, t-1, tok_id].item()
    tok_txt = tokenizer.decode([tok_id])
    print(t, repr(tok_txt), f"{p:.3e}")

import math
import torch

log_probs = torch.log_softmax(logits, dim=-1)
input_ids = inputs["input_ids"][0]

total_logp = 0.0
n = 0

for t in range(1, len(input_ids)):
    tok_id = input_ids[t].item()
    lp = log_probs[0, t-1, tok_id].item()
    total_logp += lp
    n += 1

avg_neg_logp = - total_logp / n
ppl = math.exp(avg_neg_logp)

print("total_logp:", total_logp)
print("avg_neg_logp:", avg_neg_logp)
print("perplexity:", ppl)
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch
import math
model = GPT2LMHeadModel.from_pretrained("gpt2")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

def evaluate_sentence(phrase):
    inputs = tokenizer(phrase, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits

    # Décalage causal : les logits t-1 prédisent le token t
    shift_logits = logits[:, :-1, :]
    target_ids = inputs["input_ids"][:, 1:]

    # Calcul des log-probabilités
    log_probs = torch.log_softmax(shift_logits, dim=-1)

    # Récupération des log-probabilités des vrais tokens
    token_log_probs = log_probs.gather(
        dim=-1,
        index=target_ids.unsqueeze(-1)
    ).squeeze(-1)

    # Log-probabilité totale
    total_logp = token_log_probs.sum().item()

    # Log-probabilité négative moyenne
    avg_neg_logp = -token_log_probs.mean().item()

    # Perplexité
    perplexity = math.exp(avg_neg_logp)

    return total_logp, perplexity


# Comparaison des deux phrases
phrase1 = "Artificial intelligence is fascinating."
phrase2 = "Artificial fascinating intelligence is."

for phrase in [phrase1, phrase2]:
    logp, ppl = evaluate_sentence(phrase)

    print("\nPhrase :", phrase)
    print("Log-probabilité totale :", logp)
    print("Perplexité :", ppl)
phrase_fr = "L'intelligence artificielle est fascinante."

resultat_fr = evaluate_sentence(phrase_fr)

print("Phrase :", phrase_fr)
print("Log-probabilité totale :", resultat_fr[0])
print("Perplexité :", resultat_fr[1])
prefix = "Artificial intelligence is"
inp = tokenizer(prefix, return_tensors="pt")

with torch.no_grad():
    out = model(**inp)
    logits2 = out.logits  # (1, seq_len, vocab)

# TODO: récupérer la distribution pour le prochain token (dernier pas de temps)
last_logits = logits2[0, -1, :]
last_probs = torch.softmax(last_logits, dim=-1)

topk = 10
vals, idx = torch.topk(last_probs, k=topk)

for p, tid in zip(vals.tolist(), idx.tolist()):
    print(repr(tokenizer.decode([tid])), f"{p:.3e}")
        