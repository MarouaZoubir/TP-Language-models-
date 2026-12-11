# TP3 – Parameter-Efficient Fine-Tuning with LoRA

**Name:** ZOUBIR Maroua

**Environment:** Google Colab **NVIDIA T4 GPU** (`device = cuda`)

```bash
pip install -r requirements.txt
```

**Versions:** Python 3.13.5 · torch 2.9.1 · tiktoken 0.12.0 · pandas 2.3.3 · matplotlib 3.10.8 · tqdm 4.67.1 · tensorflow 2.22.0 · jupyterlab 4.5.1

**Random seed:** `RANDOM_STATE = 123`. It is used for `torch.manual_seed`, for the ham subsampling and for the dataset shuffle.

**LoRA hyper-parameters:** rank `r = 8`, `alpha = 16` (so the scaling is α/r = 2), AdamW with `lr = 5e-4`, 1 epoch, batch size 8.

---

## Exercise 1 – `LoRALayer`

```python
class LoRALayer(nn.Module):
    def __init__(self, in_dim, out_dim, rank, alpha):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank  # Scaling factor per LoRA paper

        # A: in_dim -> rank, B: rank -> out_dim
        self.A = nn.Parameter(torch.empty(rank, in_dim))
        self.B = nn.Parameter(torch.empty(out_dim, rank))

        # A: Kaiming uniform (same init as nn.Linear), B: zeros -> delta W = BA = 0 at start
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        nn.init.zeros_(self.B)

    def forward(self, x):
        # x: (..., in_dim) -> (..., rank) -> (..., out_dim)
        result = self.scaling * (x @ self.A.T @ self.B.T)
        return result
```

- **Shapes.** The code follows the notebook's formulation: $A \in \mathbb{R}^{r \times d_{in}}$ and $B \in \mathbb{R}^{d_{out} \times r}$. Both are wrapped in `nn.Parameter`, so they are registered as trainable weights of the module.
- **Initialisation.** `A` uses Kaiming uniform with `a = √5`, the same default as `nn.Linear`. `B` is initialised to zeros. As a result, $\Delta W = BA = 0$ at the start, and the wrapped model behaves exactly like the pretrained model.
- **Forward pass.** It computes $\frac{\alpha}{r} BAx$. In batched form this is `x @ A.T @ B.T`: x is first projected down to `r = 8` dimensions, then back up to `d_out`. The full $d_{out} \times d_{in}$ matrix $\Delta W$ is never built, which keeps the cost at $O(r(d_{in}+d_{out}))$ instead of $O(d_{in} d_{out})$.
- **Scaling.** The factor α/r keeps the size of the update roughly independent of the chosen rank.

## Exercise 2 – `LinearWithLoRA`

```python
class LinearWithLoRA(nn.Module):
    def __init__(self, linear_layer, rank, alpha):
        super().__init__()
        self.linear = linear_layer            # original (pretrained) layer W0, b
        self.lora = LoRALayer(
            in_dim=linear_layer.in_features,
            out_dim=linear_layer.out_features,
            rank=rank,
            alpha=alpha,
        )

    def forward(self, x):
        # frozen path W0 x + b  +  low-rank update (alpha/r) B A x
        return self.linear(x) + self.lora(x)
```

The wrapper keeps the original layer, including its pretrained weight and bias. It adds a LoRA branch with the same input and output dimensions, and the two outputs are summed: $h = W_0x + b + \frac{\alpha}{r}BAx$. Since `B = 0` at initialisation, the sanity check passes:

```
Test Passed: Wrapper acts identically to original layer at initialization.
```

## Exercise 3 – `replace_linear_with_lora`

```python
def replace_linear_with_lora(model, rank, alpha):
    for name, module in model.named_children():
        if isinstance(module, nn.Linear):
            # Skip the final output head (vocabulary projection)
            if name == "out_head":
                continue
            # Wrap the layer and put it back in place of the original
            new_layer = LinearWithLoRA(module, rank, alpha)
            setattr(model, name, new_layer)
        else:
            # Recursive call for nested modules (TransformerBlocks, attention, FFN...)
            replace_linear_with_lora(module, rank, alpha)
```

- The function walks the module tree recursively with `named_children()`: model, then `trf_blocks`, then each `TransformerBlock`, then `att` and `ff.layers`.
- Every `nn.Linear` is replaced in place, using `setattr(parent, name, wrapper)`. This also works inside an `nn.Sequential`, whose children are named `"0"`, `"2"`, and so on.
- `out_head` (768 → 50,257) is skipped. It is the vocabulary projection, and it is replaced later anyway by the classification head.

## Exercise 4 – Freezing and counting

```python
def freeze_and_activate_lora(model):
    # Freeze ALL parameters (pretrained weights, embeddings, LayerNorms, out_head)
    for param in model.parameters():
        param.requires_grad = False
    # Unfreeze only the LoRA A and B matrices
    for module in model.modules():
        if isinstance(module, LinearWithLoRA):
            module.lora.A.requires_grad = True
            module.lora.B.requires_grad = True
```

The order matters. First everything is frozen, including the pretrained `W0` and biases inside each wrapper. Then only `A` and `B` are re-enabled. `model.modules()` iterates over every sub-module at every depth. `print_trainable_parameters` (provided) sums `numel()` over all parameters, and separately over those with `requires_grad=True`.

---

## Q1 – Model structure before and after LoRA

```
--- Before ---                                     --- After ---
(W_query): Linear(768, 768, bias=True)             (W_query): LinearWithLoRA(
                                                       (linear): Linear(768, 768, bias=True)
                                                       (lora): LoRALayer() )
(W_key), (W_value), (out_proj): Linear(768, 768)   -> LinearWithLoRA(...)
(ff.layers.0): Linear(768, 3072)                   -> LinearWithLoRA( (linear): Linear(768, 3072) ... )
(ff.layers.2): Linear(3072, 768)                   -> LinearWithLoRA( (linear): Linear(3072, 768) ... )
(norm1), (norm2): LayerNorm()                      (norm1), (norm2): LayerNorm()   # unchanged
```

**Yes, the structure changed.** In each transformer block, the **6 linear layers** (`W_query`, `W_key`, `W_value`, `out_proj`, and the two FFN layers) are now `LinearWithLoRA` modules. Each one contains the original `Linear` (with the same shape and pretrained weights) plus a `LoRALayer`. `LoRALayer()` is printed without details because `A` and `B` are raw `nn.Parameter`s, not sub-modules. Non-linear modules (`LayerNorm`, `GELU`, `Dropout`) are untouched. Over 12 blocks, this gives 72 LoRA-wrapped layers.

## Q2 – Trainable parameters after LoRA

```
trainable params: 1,327,104 || all params: 164,364,288 || trainable%: 0.81%
```

This matches the theoretical count, $r(d_{in}+d_{out})$ per layer with r = 8:

| Layer (per block) | Count | LoRA params |
|---|---|---|
| `W_query`, `W_key`, `W_value`, `out_proj` (768→768) | 4 | 4 × 8 × (768+768) = 49,152 |
| `ff.layers.0` (768→3072) | 1 | 8 × (768+3072) = 30,720 |
| `ff.layers.2` (3072→768) | 1 | 8 × (3072+768) = 30,720 |
| **Total per block** | | **110,592** |
| **× 12 blocks** | | **1,327,104** |

The total, 164,364,288, is the 163,037,184 parameters of the GPT-2 implementation plus the 1,327,104 LoRA parameters. The original GPT-2 has 124M parameters, but this implementation does not tie `out_head` to the token embedding, which adds 768 × 50,257 ≈ 38.6M. Only **0.81%** of the parameters are trained.

**Gradient check:**

```
Parameters with gradients: 144
Frozen parameters correctly without gradients: 197
SUCCESS: Gradients are flowing correctly only into LoRA parameters.
```

- **144** = 72 LoRA layers × 2 tensors (`A`, `B`).
- **197** = 12 blocks × (6 linears × [weight, bias] + 2 LayerNorms × [scale, shift]) = 192, plus `tok_emb`, `pos_emb`, `final_norm` (2 tensors) and `out_head.weight`.

No frozen tensor received a gradient.

## Q3 – Trainable parameters after adding the classification head

```
New Output Head: Linear(in_features=768, out_features=2, bias=True)
trainable params: 1,328,642 || all params: 125,768,450 || trainable%: 1.06%
```

| | Trainable | Total | Fraction |
|---|---|---|---|
| After LoRA (Q2) | 1,327,104 | 164,364,288 | 0.81% |
| After new head (Q3) | 1,328,642 | 125,768,450 | 1.06% |
| **Difference** | **+1,538** | **−38,595,838** | |

- **Trainable parameters gain +1,538.** This is the new head, 768 × 2 weights + 2 biases. It is unfrozen by `set_classification_trainable`, since it is randomly initialised and must be learned.
- **The total drops by about 38.6M.** The old vocabulary head (768 × 50,257 = 38,597,376 frozen weights) was replaced by the tiny 2-class head.
- **The fraction rises from 0.81% to 1.06%.** This is mostly because the denominator shrank, not because much was added. About 99% of the model remains frozen.

## Q4 – Training loss and accuracy

The dataset is balanced: 747 spam + 747 subsampled ham = 1,494 messages. The split is 1,195 train (598 spam / 597 ham) and 299 test (149 / 150). With `drop_last=True`, this gives 149 batches of 8 per epoch.

```
Epoch 1 | Batch 0   | Loss: 0.9793
Epoch 1 | Batch 10  | Loss: 0.5579
Epoch 1 | Batch 20  | Loss: 0.0612
Epoch 1 | Batch 30  | Loss: 0.0164
Epoch 1 | Batch 50  | Loss: 0.0067
Epoch 1 | Batch 70  | Loss: 0.1362
Epoch 1 | Batch 90  | Loss: 0.0037
Epoch 1 | Batch 100 | Loss: 0.1137
Epoch 1 | Batch 130 | Loss: 0.0020
Epoch 1 | Batch 140 | Loss: 0.0195
Epoch 1 Finished | Avg Loss: 0.1785 | Acc: 93.12% | Time: 51.61s
```

**Loss trend:**

- The loss starts at about 0.98, close to `ln 2 ≈ 0.69` or above, which means random predictions from the new head.
- It **collapses within about 20 batches** (0.98, then 0.56, then 0.06), after only about 160 examples.
- It then stays near zero (0.002–0.03). There are occasional spikes (0.136 at batch 70, 0.114 at batch 100) when a batch contains a hard or atypical message.
- The average loss over the epoch (0.18) is pulled up mostly by the first 20 batches.

**Accuracy:**

- The training accuracy of 93.12% is a running average over the whole epoch. It includes the first batches, where the model was still near chance, and it is measured with dropout active (`model.train()`). It therefore underestimates the final model.
- This is very reasonable. Spam detection is an easy task for a pretrained LM: spam has strong lexical markers ("free", "win", "claim", phone numbers). The classes are balanced, so the chance level is 50%.
- LoRA adapts all attention and FFN projections, about 1.3M parameters, with `lr = 5e-4`. That is enough capacity to adapt the internal representations, not just a linear probe, so convergence is very fast.
- Training took only **52 s on the T4 GPU**.

## Q5 – Test accuracy

```
Test Set Accuracy: 97.66%
```

- That is **292 of 299** test messages correctly classified, in line with the >97% reference given in the notebook.
- Test accuracy is **higher than train accuracy** (97.66% vs 93.12%). This is not a sign of a problem, and there is no overfitting:
  - the train figure is a running average that includes the early, untrained batches;
  - training runs with dropout, while evaluation uses `model.eval()` and the final weights.
  If the train set were re-evaluated with the final model in eval mode, its accuracy would most likely be at least as high as the test accuracy.

**Comparison with TP2 (head-only fine-tuning):** in TP2, training only the head and one LayerNorm (3,074 parameters, lr 5e-5) needed 3 epochs to reach 97.31% test accuracy, starting from about 90% after epoch 1. With LoRA (1.33M parameters, 1.06%), **one epoch** is enough to reach 97.66%. The two setups are not strictly comparable: TP2 used the full unbalanced dataset, while TP3 uses a balanced subset with a different learning rate. Still, LoRA clearly adapts faster, because it modifies the representations inside every block, while still training only about 1% of the parameters.

## Q6 (optional) – Inference on new texts

```
Text: 'There is a big cash prize for you, call immediately.'
Prediction: HAM (Normal) (Confidence: 0.77)

Text: 'Hey, are we still meeting for lunch tomorrow?'
Prediction: HAM (Normal) (Confidence: 0.99)

Text: 'URGENT! Your mobile number has won a free iPhone. Text CLAIM to 80082 now.'
Prediction: SPAM (Confidence: 0.99)

Text: 'Can you send me the slides from today's lecture please?'
Prediction: HAM (Normal) (Confidence: 0.98)
```

- **3 of 4 texts are classified correctly**, with high confidence (0.98–0.99).
- **Text 1 is misclassified as ham.** Its confidence (0.77) is noticeably lower than for the other predictions, which shows the model is uncertain. The sentence is short and well-written, and it has none of the surface markers typical of SMS spam in the training data: no phone number, no capitals or "!!", no "txt/claim/£", no premium-rate number. The URGENT/iPhone/"Text CLAIM to 80082" message, which matches that style, is caught with 0.99 confidence.
- This shows the model has learned the **style** of the SMS spam in this dataset rather than an abstract notion of a "scam". After one epoch on only about 600 spams, it generalises less well to spam phrased differently. More epochs, more varied data, or the full spam set would likely help.

---

**Summary:** with LoRA (r = 8, α = 16) injected into the 72 linear layers of GPT-2, only **1.06%** of the parameters are trained, about 1.33M out of 125.8M. One epoch of 52 s on a T4 is enough to reach **97.66% test accuracy** on the balanced spam dataset. Frozen weights correctly receive no gradient, and the model at initialisation is identical to the pretrained one because B = 0.
