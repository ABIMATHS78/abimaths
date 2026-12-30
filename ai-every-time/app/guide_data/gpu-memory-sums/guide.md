## Introduction: The One Sum Behind Half of AI Hardware

A model with 7 billion weights at 2 bytes each needs 14 GB just to load. That single multiplication explains why a laptop cannot run some models, why data-centre cards carry 80 GB or more, and why so much engineering effort goes into squeezing numbers into fewer bits. Yet teams still rent a GPU, start a job and wait for the `CUDA out of memory` error to tell them what a two-minute sum could have told them first.

GPU memory is not mysterious. For inference it holds four things: the **weights**, the **KV cache**, the **activations** of the current step and the **framework overhead**. For training you add **gradients** and **optimizer states**, and activations grow much larger because they must be kept for the backward pass. Each bucket has a formula you can work out on paper from numbers printed in the model's `config.json`.

This cheat sheet gives you those formulas, the bytes per parameter for every common precision, worked examples for 8B, 13B and 70B models at several context lengths, a short Python calculator, the commands that measure the real number, and an ordered list of what to change when the sum says no. My rule is the same as always: measure first, optimise second. The sums tell you where to look; the measurement tells you the truth.

### Who This Cheat Sheet Is for

This guide is for engineers who choose hardware for inference or fine-tuning, people self-hosting open-weight models, and anyone who has watched a job die at 95 % of memory and wants to know why. You should be comfortable reading a model config file, running Python and using a terminal on a machine with an NVIDIA GPU. The formulas work for any transformer decoder; the commands assume PyTorch and CUDA.

### Units First: GB and GiB

Most mistakes in memory sums are unit mistakes, so fix the units before anything else.

| Unit | Bytes | Where you see it |
|---|---|---|
| GB (gigabyte) | 1,000,000,000 | Model sizes on hubs, most blog posts, this guide |
| GiB (gibibyte) | 1,073,741,824 | Operating systems, many libraries |
| MiB (mebibyte) | 1,048,576 | `nvidia-smi` output |

A card sold as "24 GB" usually shows about 24,564 MiB in `nvidia-smi`, which is 25.8 GB, but part of that is never available to you. In this guide all sums use **GB = 10^9 bytes**, which keeps the main trick simple: **billions of parameters times bytes per parameter equals gigabytes**. When you compare with `nvidia-smi`, multiply MiB by 1.048576 to get MB.

## The Four Buckets at a Glance

| Bucket | Inference | Training | Grows with |
|---|---|---|---|
| Weights | Yes | Yes | Parameters, precision |
| KV cache | Yes | No (not kept between steps) | Layers, KV heads, context length, batch |
| Activations | Small, short-lived | Large, kept for backward | Batch, sequence length, hidden size, layers |
| Gradients | No | Yes | Trainable parameters |
| Optimizer states | No | Yes | Trainable parameters, optimizer type |
| Overhead | Yes | Yes | CUDA context, libraries, allocator cache, fragmentation |

For a single user with a short prompt, weights dominate. For long contexts or many users, the KV cache can overtake the weights. For full fine-tuning, optimizer states dominate. Knowing which bucket is biggest tells you which knob to turn.

## Bucket 1: Weights

**Formula:** `weights (GB) = parameters (billions) x bytes per parameter`

| Precision | Bytes per parameter | 1B params | 8B params | 70B params | Notes |
|---|---|---|---|---|---|
| FP32 | 4 | 4 GB | 32.1 GB | 282.4 GB | Rarely used for inference today |
| BF16 / FP16 | 2 | 2 GB | 16.1 GB | 141.2 GB | The default release format |
| FP8 | 1 | 1 GB | 8.0 GB | 70.6 GB | Hardware support on Ada, Hopper and Blackwell GPUs |
| INT8 | 1 | 1 GB | 8.0 GB | 70.6 GB | Weight-only or weight-and-activation schemes |
| INT4 / FP4 | about 0.56 | 0.56 GB | 4.5 GB | 39.5 GB | 4 bits plus scales |

The 0.56 for 4-bit formats needs a word of explanation. A 4-bit format stores half a byte per weight plus a scale factor for each small group of weights. NVFP4, for example, adds an 8-bit scale for every 16 values, which is 4.5 bits or 0.5625 bytes per weight. Many 4-bit files also keep the embedding table and the output layer in 16-bit. In practice, plan for **0.55 to 0.6 bytes per parameter** for a 4-bit model, and check the actual file size on disk: for weights, the file size is the best first estimate of the memory they will take.

Take the parameter count from the model card or from the file size, not from the name. "Llama 3.1 8B" has about 8.03 billion parameters; "Llama 2 7B" has about 6.74 billion. A 15 % error at this stage carries through every later sum.

## Bucket 2: The KV Cache

When a model generates text, each new token attends to every earlier token. To avoid recomputing the past, the model stores a key vector and a value vector for every earlier token, in every layer. That store is the KV cache.

**Formula:**

```text
KV cache (bytes) = 2 x layers x KV heads x head dim x tokens x batch x bytes per value
                   ^ one K and one V
```

Read `num_hidden_layers`, `num_key_value_heads` and `head_dim` from `config.json`. If there is no `head_dim`, it is `hidden_size / num_attention_heads`.

### Grouped-Query Attention Changes Everything

Older models used multi-head attention, where every query head has its own key and value head. Most current models use **grouped-query attention (GQA)**: several query heads share one key and value head. Llama 3.1 8B has 32 query heads but only 8 KV heads, so its KV cache is four times smaller than it would be without GQA. Always use `num_key_value_heads` in the formula, never `num_attention_heads`.

### KV Cache per Token and per Context (BF16, batch 1)

| Model | Layers | KV heads | Head dim | Per token | 4k tokens | 8k | 32k | 128k |
|---|---|---|---|---|---|---|---|---|
| Llama 2 7B (no GQA) | 32 | 32 | 128 | 0.52 MB | 2.1 GB | n/a | n/a | n/a |
| Llama 3.1 8B | 32 | 8 | 128 | 0.13 MB | 0.54 GB | 1.1 GB | 4.3 GB | 17.2 GB |
| Llama 2 13B (no GQA) | 40 | 40 | 128 | 0.82 MB | 3.4 GB | n/a | n/a | n/a |
| Llama 3.1 70B | 80 | 8 | 128 | 0.33 MB | 1.3 GB | 2.7 GB | 10.7 GB | 43.0 GB |

Here "4k" means 4,096 tokens, "32k" means 32,768 and "128k" means 131,072. Llama 2 models have a 4,096-token context, so longer entries are marked n/a.

Two things jump out. First, the 70B model needs less KV cache per token than the old 7B model, thanks to GQA. Second, at 128k tokens the 8B model's KV cache (17.2 GB) is larger than its BF16 weights (16.1 GB). Long context is a memory decision, not a free feature.

### Batch Multiplies Everything

The `batch` term means concurrent sequences. Serving 8 users who each hold 8k tokens with Llama 3.1 8B needs `8 x 1.07 GB = 8.6 GB` of KV cache. Serving engines such as vLLM manage this cache in fixed-size blocks and decide how many sequences can run at once from the memory left after loading the weights. If you double the context you allow, you roughly halve the number of users who fit.

### KV Cache Precision

You can store the cache in FP8 (1 byte per value), which halves it. In vLLM this is `--kv-cache-dtype fp8`; in llama.cpp, `--cache-type-k q8_0 --cache-type-v q8_0` quantizes the cache to 8 bits (a quantized V cache needs flash attention; current builds default to `-fa auto`, and `-fa on` forces it). Check quality on your own test prompts after the change, especially for long-context retrieval tasks.

## Bucket 3: Activations and Overhead (Inference)

During inference, activations are the intermediate tensors of the current forward pass. They are freed after each layer, so they stay small compared with weights and KV cache, with one exception: the **prefill** of a long prompt processes every prompt token at once, and the temporary buffers scale with the number of tokens processed together. Serving engines limit this with chunked prefill, which processes a long prompt in pieces.

A second spike to know about is the **logits**. The output layer produces one score per vocabulary entry per position. Llama 3 has a vocabulary of 128,256 tokens, so logits for a 4,096-token prompt in FP32 take `4,096 x 128,256 x 4 bytes = 2.1 GB`. Generation code that only computes logits for the last position avoids this; custom code that calls the model on the full sequence and keeps all logits does not.

Then there is overhead you cannot see in any formula:

- **CUDA context and libraries:** the CUDA runtime, cuBLAS and attention kernels take memory before you load anything. Measure it once on your own machine by loading an empty tensor and reading `nvidia-smi`.
- **Allocator cache:** PyTorch keeps freed memory reserved for reuse. It appears as used in `nvidia-smi`.
- **Fragmentation:** free memory split into pieces too small for the next large tensor.
- **Other processes:** a desktop session, another notebook or a forgotten Python process.

**Planning rule:** add **20 %** on top of weights plus KV cache for single-GPU inference. It is a rule of thumb, not a law. A large model with a short context needs less; small models with many tiny requests can need more. Replace the 20 % with your own measured number as soon as you have one.

## Putting It Together: The Fit Formula

```text
inference need (GB) ~ (weights + KV cache) x 1.2
fits if: need <= usable GPU memory
```

Here is the same thing as a calculator you can keep in a notebook:

```python
BYTES = {"fp32": 4, "bf16": 2, "fp16": 2, "fp8": 1, "int8": 1, "int4": 0.56}

def weights_gb(params_b, dtype="bf16"):
    return params_b * BYTES[dtype]                      # billions x bytes = GB

def kv_gb(layers, kv_heads, head_dim, tokens, batch=1, dtype="bf16"):
    return 2 * layers * kv_heads * head_dim * tokens * batch * BYTES[dtype] / 1e9

def fits(params_b, layers, kv_heads, head_dim, tokens, batch=1,
         w="bf16", kv="bf16", gpu_gb=24, margin=1.2):
    need = (weights_gb(params_b, w) + kv_gb(layers, kv_heads, head_dim, tokens, batch, kv)) * margin
    return round(need, 1), need <= gpu_gb

# Llama 3.1 8B: 8.03B params, 32 layers, 8 KV heads, head dim 128
print(fits(8.03, 32, 8, 128, 4096))            # (19.9, True)
print(fits(8.03, 32, 8, 128, 32768))           # (24.4, False)
print(fits(8.03, 32, 8, 128, 32768, kv="fp8")) # (21.8, True)
```

## Worked Examples

All examples use batch 1 unless stated, the 20 % margin and GB.

### Example 1: Llama 3.1 8B on a 24 GB Card

| Setup | Weights | KV cache | x 1.2 | 24 GB card? |
|---|---|---|---|---|
| BF16, 4k context | 16.1 GB | 0.5 GB | 19.9 GB | Fits |
| BF16, 32k context | 16.1 GB | 4.3 GB | 24.4 GB | Does not fit |
| BF16 weights, FP8 KV, 32k | 16.1 GB | 2.1 GB | 21.8 GB | Fits, little headroom |
| INT4 weights, BF16 KV, 32k | 4.5 GB | 4.3 GB | 10.6 GB | Fits on a 12 GB card |
| BF16, 128k context | 16.1 GB | 17.2 GB | 39.9 GB | Needs a 48 GB card |

The 32k row is the classic trap: the model loads, short tests pass, and the first long document crashes the server. Set the maximum context in your server (`--max-model-len` in vLLM, `-c` in llama.cpp) to what you have budgeted, not to the model's advertised maximum.

### Example 2: Llama 2 13B

| Setup | Weights | KV cache (4k) | x 1.2 | Verdict |
|---|---|---|---|---|
| BF16 | 26.0 GB | 3.4 GB | 35.3 GB | Needs a 48 GB card |
| INT8 | 13.0 GB | 3.4 GB | 19.7 GB | Fits 24 GB |
| INT4 | 7.3 GB | 3.4 GB | 12.8 GB | Fits 16 GB |

Notice how large the KV cache is relative to the INT4 weights. Without GQA, 13B models pay 0.82 MB per token, so quantizing the weights alone stops helping once the cache is a third of the total.

### Example 3: Llama 3.1 70B

| Setup | Weights | KV cache | x 1.2 | Verdict |
|---|---|---|---|---|
| BF16, 8k | 141.2 GB | 2.7 GB | 172.7 GB | Two 80 GB cards are not enough at 1.2; two 141 GB cards or four 80 GB cards |
| FP8, 8k | 70.6 GB | 2.7 GB | 88.0 GB | Over one 80 GB card; fits one 141 GB card or two 80 GB cards |
| INT4, 4k | 39.5 GB | 1.3 GB | 49.0 GB | Borderline on a 48 GB card (20 % is generous for a model this large); measure first, or plan for more memory |
| INT4, 32k | 39.5 GB | 10.7 GB | 60.3 GB | Needs 80 GB or two 48 GB cards |

With tensor parallelism across N GPUs, weights and KV cache are split roughly evenly, but each GPU carries its own overhead and communication buffers. Divide the weights and KV by N, then add the margin per card.

### Example 4: Serving Many Users

Llama 3.1 70B in FP8 on two 80 GB cards (160 GB total). Weights take 70.6 GB. Keep 15 % of the 160 GB for overhead (24 GB), leaving about 65 GB for KV cache. At 0.33 MB per token, that is about 200,000 tokens of cache in total: 24 users at 8k each, or 6 users at 32k. If you need 50 users at 8k, you need about 134 GB of KV cache, which means more GPUs, FP8 KV cache (which halves it to 67 GB, still just over the 65 GB available, so combine it with a slightly lower limit) or a lower context limit.

## Training and Fine-Tuning Sums

### Full Fine-Tuning with Adam: 16 Bytes per Parameter

Mixed-precision training with Adam keeps, for every trainable parameter:

| Item | Bytes |
|---|---|
| BF16 weights | 2 |
| BF16 gradients | 2 |
| FP32 master copy of weights | 4 |
| Adam first moment (FP32) | 4 |
| Adam second moment (FP32) | 4 |
| **Total** | **16** |

This is the accounting used in the ZeRO paper from Microsoft, and it is why full fine-tuning is so expensive: an 8B model needs `8.03 x 16 = 128.5 GB` before a single activation. A 70B model needs about 1.1 TB. Sharding the states across GPUs (DeepSpeed ZeRO-3 or PyTorch FSDP) divides this by the number of GPUs; 8-bit optimizers cut the two moments from 8 bytes to about 2, bringing the total to roughly 10 bytes per parameter.

### Activations in Training

In training, activations of every layer are kept until the backward pass. A widely used estimate from the Megatron-LM team (Korthikanti and colleagues, 2022) puts the activation memory of one transformer layer in 16-bit at:

```text
activations per layer (bytes) ~ s x b x h x (34 + 5 x a x s / h)
s = sequence length, b = micro-batch size, h = hidden size, a = attention heads
```

With FlashAttention, the attention score matrix is not stored, and the second term mostly disappears, leaving about `34 x s x b x h` bytes per layer. Treat it as an order of magnitude: models with gated MLPs, such as Llama, differ in the constant.

For Llama 3.1 8B (h = 4,096, 32 layers) at s = 2,048 and b = 1:

```text
34 x 2,048 x 1 x 4,096 x 32 layers = 9.1 GB without checkpointing
```

**Gradient checkpointing** stores only each layer's input (`2 x s x b x h` bytes per layer) and recomputes the rest during the backward pass:

```text
2 x 2,048 x 1 x 4,096 x 32 layers = 0.54 GB, plus one layer recomputed at a time
```

That is the trade: roughly a third more compute (one extra forward pass) for an order of magnitude less activation memory. Add the logits too: `s x vocab x 4 bytes` in FP32 is about 1 GB for 2,048 tokens with a 128,256-token vocabulary, and training keeps more than one copy of it.

### LoRA and QLoRA

LoRA freezes the base model and trains small low-rank matrices. The frozen weights need no gradients or optimizer states, so they cost only their storage bytes. With rank 16 on all linear layers of Llama 3.1 8B, the adapters have 41,943,040 parameters, about 0.5 % of the model. At 16 bytes each, that is 0.67 GB.

QLoRA goes further and stores the frozen base in 4-bit NF4. The original QLoRA paper fine-tuned a 65B model on a single 48 GB GPU.

### Fine-Tuning Llama 3.1 8B: Planning Table

Sequence 2,048, micro-batch 1, gradient checkpointing on. These are planning estimates; measure your own run.

| Method | Base weights | Trainable states | Activations + logits | Estimate | Card |
|---|---|---|---|---|---|
| Full, AdamW mixed precision | in states | 128.5 GB | 2-4 GB | about 132 GB | 2-4 x 80 GB with FSDP or ZeRO-3 |
| Full, 8-bit Adam | in states | about 80 GB | 2-4 GB | about 84 GB | 2 x 80 GB, or 1 x 141 GB |
| LoRA r=16, BF16 base | 16.1 GB | 0.67 GB | 2-4 GB | about 20 GB | 24 GB |
| QLoRA r=16, NF4 base | about 5.7 GB | 0.67 GB | 2-4 GB | about 10 GB | 12-16 GB |

The QLoRA base is about 5.7 GB rather than 4.5 GB because, in the usual setup, the embedding table and output layer (about 1 billion parameters together for this vocabulary) stay in BF16.

## Measure the Real Number

A sum is a hypothesis. Here is how to test it.

**Watch the card from outside:**

```bash
nvidia-smi --query-gpu=memory.used,memory.total --format=csv -l 1
```

`nvidia-smi` shows everything on the card: your tensors, PyTorch's cached free blocks, the CUDA context and other processes. It is the number that decides whether you crash, but it does not say why.

**Measure the peak from inside PyTorch:**

```python
import torch

torch.cuda.reset_peak_memory_stats()
free, total = torch.cuda.mem_get_info()
print(f"free before: {free/1e9:.1f} GB of {total/1e9:.1f} GB")

# ... load the model and run ONE realistic step: longest prompt, real batch ...

torch.cuda.synchronize()
print(f"peak allocated: {torch.cuda.max_memory_allocated()/1e9:.1f} GB")
print(f"peak reserved:  {torch.cuda.max_memory_reserved()/1e9:.1f} GB")
print(torch.cuda.memory_summary(abbreviated=True))
```

`max_memory_allocated` is the peak memory held by tensors, which is what your sums predict. `max_memory_reserved` adds the allocator's cache. The PyTorch documentation notes that this unused cached memory still shows as used in `nvidia-smi`. The gap between reserved and `nvidia-smi` is mostly the CUDA context.

**Check weights alone with Transformers:** after loading, `model.get_memory_footprint()` returns the bytes of parameters and buffers. Compare it with your weights sum; if they disagree by more than a few per cent, your parameter count or precision assumption is wrong.

**Know your serving engine:** vLLM reserves a fraction of the card set by `--gpu-memory-utilization` and fills what is left after the weights with KV cache blocks. `nvidia-smi` therefore shows the card almost full no matter which model you load. Read the startup log instead: it reports the memory taken by weights and the number of KV cache blocks or tokens available.

**Measure the worst case:** the peak comes from the longest sequence and the largest batch, not the average one. Run your test with the maximum context and batch you will allow in production.

## What to Change When It Does Not Fit

Work down this list. The early items cost the least quality and effort.

| Step | Change | Saves | Cost |
|---|---|---|---|
| 1 | Close other GPU processes; restart the notebook kernel | Leaked memory | None |
| 2 | Lower the maximum context or batch to what you need | KV cache, linearly | Shorter inputs or fewer users |
| 3 | FP8 KV cache | Half the KV cache | Small quality risk; test it |
| 4 | Load weights in FP8 or INT8 | Half the BF16 weights | Small quality risk on most models |
| 5 | INT4 weights (AWQ, GPTQ, GGUF Q4) | About 72 % of BF16 weights | Larger quality risk; test on your tasks |
| 6 | Training: gradient checkpointing | Most activation memory | About a third more compute |
| 7 | Training: LoRA, then QLoRA | Gradients and optimizer states of the base | Slightly different results from full tuning |
| 8 | Training: smaller micro-batch with gradient accumulation | Activations | Slower steps, same effective batch |
| 9 | Shard across GPUs (tensor parallelism, FSDP, ZeRO-3) | Divides weights, states and KV | More cards, communication overhead |
| 10 | Offload to CPU memory (llama.cpp `-ngl` with fewer layers, DeepSpeed offload) | Whatever you move off the card | Much slower |
| 11 | A smaller model | Everything | Capability |

If you see `out of memory` while the sums say you should have several GB free, suspect fragmentation. In PyTorch, setting `PYTORCH_ALLOC_CONF=expandable_segments:True` (the older name `PYTORCH_CUDA_ALLOC_CONF` still works) often helps jobs whose tensor sizes change from step to step.

## Common Mistakes

1. **Using attention heads instead of KV heads.** For a GQA model like Llama 3.1 70B, this overestimates the KV cache eight times and sends you shopping for hardware you do not need.
2. **Forgetting the KV cache entirely.** "16 GB of weights on a 24 GB card" says nothing about 32k-token prompts.
3. **Trusting the model's name for the parameter count.** Check the model card or the file size.
4. **Mixing GB and GiB.** A 7 % error is enough to turn "just fits" into a crash.
5. **Reading `nvidia-smi` as tensor memory.** It includes cache, context and other processes. Use `max_memory_allocated` to compare with your sums.
6. **Testing with short prompts.** Memory peaks at the longest sequence and largest batch.
7. **Counting 2 bytes per parameter for full fine-tuning.** With Adam in mixed precision it is 16, before activations.
8. **Ignoring the logits.** With 128k-token vocabularies, the output layer's scores can cost gigabytes for long sequences.
9. **Setting the server context to the model maximum.** Budget the context you need and set it explicitly.
10. **Quantizing without testing.** A 4-bit model that fits but answers your domain questions badly has not solved your problem.

## Checklist: Will It Fit?

- [ ] Parameter count taken from the model card or file size, in billions.
- [ ] Precision chosen and bytes per parameter looked up (4, 2, 1 or about 0.56).
- [ ] Weights sum: parameters x bytes.
- [ ] `num_hidden_layers`, `num_key_value_heads` and `head_dim` read from `config.json`.
- [ ] KV cache sum at the maximum context and batch you will allow.
- [ ] 20 % margin added for inference, or activations and states added for training.
- [ ] Usable memory per GPU known (measured free memory, not the label).
- [ ] For multi-GPU, weights and KV divided by N and overhead added per card.
- [ ] Peak measured with one realistic worst-case step: `max_memory_allocated` and `nvidia-smi`.
- [ ] Server limits set: maximum context, maximum sequences, memory fraction.
- [ ] If it does not fit, the change list worked in order, with a quality test after each quantization step.

## Key Takeaways

- **Weights:** billions of parameters x bytes per parameter = GB. 8B in BF16 is 16 GB; 70B is 141 GB.
- **KV cache:** `2 x layers x KV heads x head dim x tokens x batch x bytes`. Grouped-query attention makes it several times smaller; long context and many users make it large.
- **Inference margin:** add about 20 % to weights plus KV, then replace that guess with a measurement.
- **Training:** full fine-tuning with Adam costs about 16 bytes per parameter plus activations; LoRA and QLoRA cut this to roughly the frozen weights plus a few GB.
- **Measure:** `torch.cuda.max_memory_allocated` for what your tensors need, `nvidia-smi` for what the card holds.

## Wrapping Up

Every GPU decision, from which card to rent to which context length to promise users, starts with the same few multiplications. Do them before you deploy, write them next to the measured peak, and you will know exactly how much headroom you have and what the next change will buy you.

Your next step: pick the model you plan to run, open its `config.json`, and fill in the calculator above for your real context length and batch. Then run one worst-case step and compare. If your workload involves long documents, read [Tokens and Context Windows: A Practical Cheat Sheet](/guides/tokens-and-context-windows-a-practical-cheat-sheet-for-long-documents-costs-and) to see how token counts grow from real text, because every one of those tokens lives in your KV cache.
