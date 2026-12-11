# TP2 – Fine-tuning GPT-2 for spam classification

**Name:** ZOUBIR Maroua

**Environment (Windows, venv):**

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**Versions:** Python 3.11.4 · torch 2.9.1 · tiktoken 0.12.0 · pandas 2.3.3 · matplotlib 3.10.8 · tensorflow 2.20.0 · tqdm 4.67.1 · jupyterlab 4.5.1

**Device:** CPU (no GPU)

**Random seed:** `123`. It is used for the dataset shuffle (`random_state=123`) and for `torch.manual_seed(123)`.

---

## 1. Preparing the model

```python
settings, params = download_and_load_gpt2(model_size="124M", models_dir="gpt2_weights")
```

### Q2 – Structure of `settings`

`settings` is a Python `dict` holding the GPT-2 hyperparameters:

```
<class 'dict'>
{'n_vocab': 50257, 'n_ctx': 1024, 'n_embd': 768, 'n_head': 12, 'n_layer': 12}
```

The 124M GPT-2 has a vocabulary of 50,257 tokens, a context length of 1,024 tokens, 768-dimensional embeddings, 12 attention heads and 12 transformer blocks.

### Q3 – Structure of `params`

`params` is a nested `dict` of NumPy `float32` arrays holding the pretrained weights:

```
<class 'dict'>
dict_keys(['blocks', 'b', 'g', 'wpe', 'wte'])
len(params["blocks"]) = 12
params["blocks"][0].keys() = dict_keys(['attn', 'ln_1', 'ln_2', 'mlp'])
```

| Key | Content | Shape |
|---|---|---|
| `wte` | token embeddings | `(50257, 768)` |
| `wpe` | positional embeddings | `(1024, 768)` |
| `blocks` | list of 12 dicts, one per transformer block | – |
| `g`, `b` | scale/shift of the final LayerNorm | `(768,)` |

Each block contains:

| Sub-key | Weights | Shape |
|---|---|---|
| `attn.c_attn` | fused Q/K/V projection | `w (768, 2304)`, `b (2304,)` (2304 = 3 × 768) |
| `attn.c_proj` | attention output projection | `w (768, 768)`, `b (768,)` |
| `ln_1`, `ln_2` | LayerNorms (before attention / before MLP) | `g (768,)`, `b (768,)` |
| `mlp.c_fc` | MLP expansion | `w (768, 3072)`, `b (3072,)` |
| `mlp.c_proj` | MLP projection | `w (3072, 768)`, `b (768,)` |

`settings` describes the architecture, and `params` holds the weights that fill it.

### Q4 – Mapping `settings` to `model_config`

`GPTModel.__init__(cfg)` expects the keys `vocab_size`, `emb_dim`, `context_length`, `n_heads`, `n_layers`, `drop_rate` and `qkv_bias`. `settings` uses OpenAI's names instead, and it has no `drop_rate` or `qkv_bias`, so it has to be converted:

```python
model_config = {
    "vocab_size": settings["n_vocab"],      # 50257
    "emb_dim": settings["n_embd"],          # 768
    "context_length": settings["n_ctx"],    # 1024
    "n_heads": settings["n_head"],          # 12
    "n_layers": settings["n_layer"],        # 12
    "drop_rate": 0.1,
    "qkv_bias": True,
}
```

`qkv_bias=True` is required because OpenAI's GPT-2 has biases in its Q/K/V projection (`c_attn.b`). Without it, `load_weights_into_gpt` would have nowhere to put those weights. Output: `GPT-2 Model Loaded and Configured successfully!`

---

## 2. Preparing the data

```
Total samples loaded: 5572
Train size: 4457
Test size: 1115
```

### Q5.1 – Why `df.sample(frac=1, random_state=123)`?

This line shuffles all rows before the 80/20 split:

- `frac=1` samples 100% of the rows, so nothing is lost and only the order changes.
- `random_state=123` makes the permutation reproducible.
- `reset_index(drop=True)` rebuilds a continuous index, so that `iloc[:split_idx]` works as expected.

Without the shuffle, the split would follow the original order of the file. If messages were grouped (by class, source or date), the train and test sets could have different distributions. The shuffle gives both subsets the same mix of ham and spam, and it gives a test set that is representative of the whole dataset.

### Q5.2 – Class distribution

```
--- Train (4457 samples) ---
  ham:  3860  (86.61%)
 spam:   597  (13.39%)
Ratio ham/spam: 6.47

--- Test (1115 samples) ---
  ham:   965  (86.55%)
 spam:   150  (13.45%)
Ratio ham/spam: 6.43
```

The dataset is **strongly unbalanced**: about 87% ham and 13% spam, a ratio of about 6.5 to 1. The shuffle preserved this ratio in both splits.

This imbalance can hurt fine-tuning:

- A model that always predicts "ham" already gets about 86.6% accuracy. Global accuracy is therefore misleading, and spam recall (the `Spam` accuracy returned by `calc_accuracy`) must be monitored too.
- The gradient is dominated by ham examples, so the model can learn to ignore the minority class.

To compensate, the loss is weighted with `class_weights = [1.0, 3860/597] = [1.0, 6.4657]`. A spam error therefore costs about 6.5 times more than a ham error.

### Q6 – DataLoaders

```python
torch.manual_seed(123)
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True,  drop_last=False)
test_loader  = DataLoader(test_dataset,  batch_size=16, shuffle=False, drop_last=False)
```

```
Input batch shape: torch.Size([16, 120])
Target batch shape: torch.Size([16])
```

Each message is truncated or padded to 120 tokens, using token `50256` (`<|endoftext|>`) as padding.

### Q7 – Number of batches

```
Training samples used : 4457   (full training set, no subsampling)
Batch size            : 16
Train batches / epoch : 279    (= ceil(4457/16))
Test batches          : 70     (= ceil(1115/16))
```

The full training set is used. With 3 epochs, this gives 3 × 279 = **837 optimisation steps**. The last batch of each epoch has 4457 − 278 × 16 = 9 samples.

---

## 3. Fine-tuning

### Q8 – Classification head

```
Original output head: Linear(in_features=768, out_features=50257, bias=False)
New output head:      Linear(in_features=768, out_features=2, bias=True)
Trainable params: 3,074 / 124,441,346 (0.002%)
```

- **8.1:** `num_classes = 2` (0 = ham, 1 = spam).
- **8.2:** The language-modelling head (768 → 50,257 vocabulary logits) is replaced by a classification head (768 → 2 class logits).
- **8.3:** The internal layers are frozen (`requires_grad = False`) for several reasons:
  - **Keep the pretrained knowledge.** The pretrained representations are already good enough to separate spam from ham. Updating all 124M parameters on about 4.5k short messages would risk overfitting and *catastrophic forgetting*.
  - **Cost.** No gradients or optimizer states are needed for the frozen weights, so training uses far less memory and compute. This matters a lot on CPU.
  - **Stability.** Only the new head, which is randomly initialised, and one LayerNorm are trained: 1,538 + 1,536 = **3,074 parameters**. A small, randomly initialised head can't damage the backbone with large early gradients.

### Q9 – Training loop

```python
optimizer.zero_grad()                                                    # 9.1
logits = model(inputs)
last_idx = ((inputs != 50256).sum(dim=1) - 1).clamp(min=0)
last_token_logits = logits[torch.arange(inputs.size(0)), last_idx, :]
loss = F.cross_entropy(last_token_logits, targets, weight=class_weights) # 9.2
loss.backward()                                                          # 9.3
optimizer.step()                                                         # 9.4
train_acc, train_spam_acc = calc_accuracy(train_loader, model, device)   # 9.5
test_acc,  test_spam_acc  = calc_accuracy(test_loader,  model, device)
```

The logits are taken at the **last non-padding token**. GPT-2 uses causal attention, so this is the only position that has "seen" the whole message. With right-padding, the position `[:, -1, :]` would be a padding token.

Settings: AdamW, `lr=5e-5`, `weight_decay=0.1`, 3 epochs, batch size 16, weighted cross-entropy.

### Q10 – Loss trend

Training output (loss logged every 10 batches, extract):

```
Epoch 1, Batch 0,   Loss: 1.0617
Epoch 1, Batch 10,  Loss: 1.1498
Epoch 1, Batch 50,  Loss: 1.0107
Epoch 1, Batch 110, Loss: 0.2841
Epoch 1, Batch 270, Loss: 0.4542
Epoch 1: Train Acc: 90.62% (Spam: 59.30%) | Test Acc: 90.40% (Spam: 56.00%)
Epoch 2, Batch 0,   Loss: 0.5095
Epoch 2, Batch 190, Loss: 0.1946
Epoch 2, Batch 270, Loss: 0.6318
Epoch 2: Train Acc: 96.25% (Spam: 92.63%) | Test Acc: 96.68% (Spam: 92.00%)
Epoch 3, Batch 0,   Loss: 0.3414
Epoch 3, Batch 210, Loss: 0.1589
Epoch 3, Batch 270, Loss: 0.2302
Epoch 3: Train Acc: 96.75% (Spam: 94.30%) | Test Acc: 97.31% (Spam: 94.67%)
```

Statistics of the logged batch losses (28 values per epoch):

| Epoch | Mean loss | Std | Min | Max |
|---|---|---|---|---|
| 1 | 0.672 | 0.206 | 0.284 | 1.150 |
| 2 | 0.468 | 0.135 | 0.195 | 0.778 |
| 3 | 0.268 | 0.079 | 0.159 | 0.485 |

Accuracy after each epoch:

| Epoch | Train acc | Train spam acc | Test acc | Test spam acc |
|---|---|---|---|---|
| 1 | 90.62% | 59.30% | 90.40% | 56.00% |
| 2 | 96.25% | 92.63% | 96.68% | 92.00% |
| 3 | 96.75% | 94.30% | **97.31%** | **94.67%** |

![loss curve](loss_curve.png)

*Weighted cross-entropy per batch (blue) and its 20-batch moving average (orange). The dashed lines mark the epoch boundaries (batches 279 and 558).*

The full curve, covering all 837 batches, confirms the trend:

- **Start of epoch 1:** the per-batch loss is very unstable, with peaks up to about 1.95, while the randomly initialised head is still adapting. The moving average falls quickly from about 1.2 to about 0.8 within the first 50 batches.
- **End of each epoch:** the moving average reaches about 0.55 at the end of epoch 1, about 0.35 at the end of epoch 2 and about 0.25–0.28 at the end of epoch 3.
- **Epoch boundaries:** there is no jump at the dashed lines. The decrease is continuous, which means learning carries over smoothly from one epoch to the next.
- **Epoch 3:** the slope flattens and the moving average levels off around 0.25–0.3. The model is close to convergence for this setup, with only the head and one LayerNorm trained, at lr = 5e-5.
- **Noise:** the spread of the per-batch loss shrinks over training, but isolated spikes remain (about 0.6 near batch 830). These come from batches containing a misclassified spam, which weighs about 6.5 times more in the loss.

**Interpretation:**

- **The model is learning.** The mean loss falls steadily from one epoch to the next: 0.67, then 0.47, then 0.27. The batch-to-batch noise also shrinks, with the standard deviation going from 0.21 to 0.08.
- **Epoch 1 is the slow phase.** Its mean loss (0.67) is still close to `ln 2 ≈ 0.693`, the loss of a 50/50 guess. The randomly initialised head has only just started to separate the classes. Test accuracy (90.4%) is only a little above the 86.6% "always ham" baseline, and the model catches only 56% of spams.
- **Epoch 2 is where most of the gain happens.** Spam accuracy jumps from 56% to 92%, and global test accuracy rises from 90.4% to 96.7%.
- **Epoch 3 refines the result.** The loss keeps dropping (0.27), and the final test accuracy is 97.31%, with 94.67% of spams detected (142 of 150). The gain over epoch 2 is smaller, so learning is starting to level off.
- **The curve stays noisy.** Batches hold only 16 messages, about 2 of them spam on average. Because each spam error weighs about 6.5 times more in the loss, a single misclassified spam produces a spike (for example 0.63 at epoch 2, batch 270, or 0.49 at epoch 3, batch 260).
- **There is no overfitting.** Train and test accuracies stay very close at every epoch, and test is even slightly higher at the end (97.31% vs 96.75%). This is expected with only 3,074 trainable parameters.
- **The class weighting works.** Without it, the model could reach about 87% by predicting only ham. Here, spam accuracy (94.7%) is close to the global accuracy, so the minority class is well learned.

Fine-tuning only the head and one LayerNorm (0.002% of the parameters) is therefore enough to turn GPT-2 into an accurate spam classifier. More epochs or a larger learning rate could still improve spam detection slightly (see Q11).

### Q11 (optional) – Hyper-parameters

Each run reloads the pretrained GPT-2, so the runs are independent (`run_experiment`, seed 123, batch size 16, same class weights). Two variations of the baseline were tested: a doubled learning rate (`1e-4`), and a training set reduced to 2,000 samples.

| Run | lr | Train size | Epoch | Mean loss | Train acc | Train spam | Test acc | Test spam |
|---|---|---|---|---|---|---|---|---|
| baseline | 5e-5 | 4457 | 1 | 0.672* | 90.62% | 59.30% | 90.40% | 56.00% |
| | | | 2 | 0.468* | 96.25% | 92.63% | 96.68% | 92.00% |
| | | | 3 | 0.268* | 96.75% | 94.30% | 97.31% | 94.67% |
| higher lr | 1e-4 | 4457 | 1 | 0.617 | 95.24% | 86.60% | 96.14% | 89.33% |
| | | | 2 | 0.266 | 96.50% | 95.98% | 96.86% | 96.67% |
| | | | 3 | 0.177 | 97.24% | 96.15% | **98.12%** | **98.67%** |
| smaller train set | 5e-5 | 2000 | 1 | 1.027 | 73.25% | 37.23% | 74.17% | 44.00% |
| | | | 2 | 0.649 | 87.30% | 59.49% | 88.70% | 61.33% |
| | | | 3 | 0.493 | 91.40% | 78.10% | 93.54% | 84.00% |

\* For the baseline, the mean loss is computed from the 28 batch losses logged per epoch, not from all 279 batches. For the other runs, it is the true mean over the epoch.

![Q11 comparison](q11_comparison.png)

*Mean training loss, test accuracy and test spam accuracy per epoch for the three runs. The dashed line is the "always ham" baseline (86.6%).*

**Learning rate (5e-5 → 1e-4):**

- Doubling the learning rate speeds up convergence a lot. After **one** epoch, test spam accuracy is already 89.3%, against 56% for the baseline. The model reaches in one epoch roughly what the baseline reaches in two.
- After 3 epochs, it gives the best result of all runs: **98.12% test accuracy** and **98.67% of spams detected** (148 of 150), against 97.31% and 94.67% (142 of 150) for the baseline. The final loss is also lower (0.18 vs about 0.27).
- Training stays stable, and train and test remain close, so there is no overfitting. This confirms the hypothesis from Q10: with only 3,074 trainable parameters, `5e-5` is too conservative, and the head can take larger steps without any risk to the frozen backbone.

**Training set size (4457 → 2000):**

- With 2,000 samples, there are only 125 batches per epoch, about 274 spams in total, and 2.2 times fewer optimisation steps. Learning is clearly slower. After epoch 1, test accuracy (74%) is *below* the 86.6% "always ham" baseline. The class weighting pushes the model to predict spam, but it does not yet separate the classes well.
- After 3 epochs, the model reaches 93.5% test accuracy but only **84% spam accuracy**, against 94.67% with the full set. The loss (0.49) is still high and decreasing, so the model has not converged.
- The cost is about 2.2 times lower, but at equal epochs the model is clearly worse. More epochs or a larger learning rate would be needed to compensate.

**Conclusion:** the limiting factor is the number of optimisation steps multiplied by the step size, not overfitting. With the same compute budget, a larger learning rate is the most effective lever. Reducing the data saves time, but it hurts spam detection the most. Possible next steps: try `lr = 5e-4`, train for more epochs, or unfreeze the whole last transformer block.

### Q12 (optional) – Custom texts

```
Text 1: WINNER!! You have been selected to receive a £1000 cash prize. Call 09061701461 now to claim, T&C apply. -> SPAM
Text 2: Hey, are we still meeting at the library at 6pm? I'll bring the notes for the exam. -> NOT SPAM
```

Both messages are classified correctly:

- **Text 1** has all the typical spam markers seen in the training data: words like "WINNER!!" and "cash prize", a large amount (£1000), a premium-rate number (09061…), a call to action ("call now to claim") and "T&C apply".
- **Text 2** is a normal message between friends: informal tone, a concrete appointment, no money and no phone number.

These two cases are deliberately clear-cut. A more convincing test would use borderline messages, such as a legitimate promotion or a spam written casually, which are more likely to be misclassified.
