import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

SEED = 42  # TODO
torch.manual_seed(SEED)

model = GPT2LMHeadModel.from_pretrained("gpt2")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

prompt = "The future of artificial intelligence is"
inputs = tokenizer(prompt, return_tensors="pt")
# Greedy decoding
outputs = model.generate(
    **inputs,
    max_length=50,
    do_sample=False
)

text = tokenizer.decode(outputs[0], skip_special_tokens=True)
print("=== GREEDY DECODING ===")
print(text)
def generate_once(seed):
    torch.manual_seed(seed)
    out = model.generate(
        **inputs,
        max_length=50,
        do_sample=True,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
    )
    return tokenizer.decode(out[0], skip_special_tokens=True)

for s in [1, 2, 3, 4, 5]:
    print("SEED", s)
    print(generate_once(s))
    print("-" * 40)
# Comparaison avec et sans pénalité de répétition
SEED = 42

print("\n=== SANS PENALITE ===")
torch.manual_seed(SEED)

outputs = model.generate(
    **inputs,
    max_length=50,
    do_sample=True,
    temperature=0.7,
    top_k=50,
    top_p=0.95,
    repetition_penalty=1.0
)

text = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(text)


print("\n=== AVEC PENALITE (2.0) ===")
torch.manual_seed(SEED)

outputs = model.generate(
    **inputs,
    max_length=50,
    do_sample=True,
    temperature=0.7,
    top_k=50,
    top_p=0.95,
    repetition_penalty=2.0
)

text = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(text)
# Comparaison de deux températures
print("\n=== TEMPERATURE 0.1 ===")
torch.manual_seed(42)

outputs = model.generate(
    **inputs,
    max_length=50,
    do_sample=True,
    temperature=0.1,
    top_k=50,
    top_p=0.95,
    repetition_penalty=1.0
)

text = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(text)


print("\n=== TEMPERATURE 2.0 ===")
torch.manual_seed(42)

outputs = model.generate(
    **inputs,
    max_length=50,
    do_sample=True,
    temperature=2.0,
    top_k=50,
    top_p=0.95,
    repetition_penalty=1.0
)

text = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(text)
import time

start = time.perf_counter()

out_beam = model.generate(
    **inputs,
    max_length=50,
    num_beams=5,
    early_stopping=True
)

elapsed = time.perf_counter() - start

txt_beam = tokenizer.decode(
    out_beam[0],
    skip_special_tokens=True
)

print("\n=== BEAM SEARCH (5) ===")
print(txt_beam)
print(f"Temps de génération : {elapsed:.3f} secondes")
import time

for n_beams in [5, 10, 20]:

    start = time.perf_counter()

    out_beam = model.generate(
        **inputs,
        max_length=50,
        num_beams=n_beams,
        early_stopping=True
    )

    elapsed = time.perf_counter() - start

    txt_beam = tokenizer.decode(
        out_beam[0],
        skip_special_tokens=True
    )

    print(f"\n=== BEAM SEARCH ({n_beams} beams) ===")
    print(txt_beam)
    print(f"Temps : {elapsed:.3f} secondes")
# Comparaison avec et sans pénalité de répétition

SEED = 42

# 1. Sans pénalité
print("\n=== SANS PENALITE (repetition_penalty=1.0) ===")

torch.manual_seed(SEED)

outputs = model.generate(
    **inputs,
    max_length=50,
    do_sample=True,
    temperature=0.7,
    top_k=50,
    top_p=0.95,
    repetition_penalty=1.0,
    pad_token_id=tokenizer.eos_token_id
)

text = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(text)


# 2. Avec pénalité
print("\n=== AVEC PENALITE (repetition_penalty=2.0) ===")

torch.manual_seed(SEED)

outputs = model.generate(
    **inputs,
    max_length=50,
    do_sample=True,
    temperature=0.7,
    top_k=50,
    top_p=0.95,
    repetition_penalty=2.0,
    pad_token_id=tokenizer.eos_token_id
)

text = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(text)