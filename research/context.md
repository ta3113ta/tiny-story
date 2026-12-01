# Research Context — tiny-story

ใช้ไฟล์นี้ตอนอ่าน paper เพื่อตัดสินว่าแนวคิดนั้นเข้ากับ**ระบบนี้**ไหม ไม่ใช่แค่สรุปว่า paper พูดอะไร

## Goal

- ฝึก small decoder-only LM จาก scratch บน TinyStories เพื่อเรียนรู้ / demo
- โค้ดอ่านง่ายใน `src/tiny_story/` (custom PyTorch), ทดลองผ่าน YAML ablations, อัปโหลด Hub
- ทิศทางปัจจุบัน: compact vocab → longer context → scale width/depth (`scale-384-6x6` หลัง plateau ~val PPL 7)
- ไม่ใช่ production / factual generation; ยังไม่มีแผน Thai tokenizer

## Model (current primary)

Source of truth: `configs/more-context-256-long.yaml` + `src/tiny_story/model.py`  
Hub: `wuttichai3/tiny-story` (revision ชื่อ `more-context-256-long`)

- Decoder-only Transformer เขียนเอง, ~7.1M params (weight tying)
- `emb_dim: 192`, `n_heads: 3`, `n_blocks: 3`, `vocab_size: 29312`, `context_length: 512`
  - ชื่อ run / Hub card อาจยังเขียน 256 — ค่าเทรนจริงคือ **512**
- Attention: manual per-head scaled dot-product (ไม่ใช้ `F.scaled_dot_product_attention` / FlashAttention); causal `tril` mask; ไม่มี KV cache; `generate` = full forward ทุก step
- Position: learned absolute embeddings (ไม่มี RoPE / ALiBi)
- Pre-LN `LayerNorm`; MLP default SwiGLU; weight tying (`token_embed` = `lm_head`); dropout 0.1 หลัง tok+pos เท่านั้น
- SwiGLU `hidden_dim = int(8 * emb_dim / 3)` → **512** ที่ `emb_dim=192` (GELU ablation ใช้ 4× = 768)
- AMP: `torch.amp.autocast` + `GradScaler` บน CUDA เท่านั้น
- **`torch.compile`: ไม่ใช้**

Ablations อื่นใน `configs/`: full vocab baseline (`baseline-v1`), compact@128 (`baseline-v2`), depth (`abl_2blocks`), MLP GELU (`abl_mlp_gelu`), scale (`scale-384-6x6`)

## Train recipe (primary)

- `batch_size: 32` → tokens/step = 32 × 512 = **16,384**
- Optimizer: AdamW (`lr=3e-4`, `betas=(0.9, 0.95)`, `weight_decay=0.1`, `grad_clip=1.0`)
- LR: linear warmup **200** steps → cosine ลง `min_lr=3e-5`; `lr_decay_iters` เท่า `max_iters` (90k)
- ไม่มี gradient accumulation / distributed

## Data

- TinyStories → `tiktoken` GPT-2 BPE → `data/stories.h5` (~474M train / ~4.8M val tokens)
- Compact: `data/stories_compact.h5` + `data/vocab_compact.json` (29,252 train-unique + UNK → 29312 ปัด ×64)
- ใช้ BPE เดิม; remap id เท่านั้น — ไม่ฝึก tokenizer ใหม่

## Hardware & budget

- Dev หลักที่วัดได้: Windows 11, RTX 5060 Ti 16GB (CUDA)
- Train path: CUDA ถ้ามี ไม่งั้น CPU — ไม่มี MPS ในโค้ด
- Throughput ที่สังเกต: baseline 9k steps ~6 นาที (~128k tok/s); `more-context-256-long` 90k ~2.1 ชม. (~217k tok/s)

## Metrics

- `val/loss`, `train/loss`, PPL, `perf/tokens_per_sec`, CUDA peak memory, เวลา wall ต่อ run
- wandb project: `tiny-story`

## Current bottleneck

วัดจาก train loop จริง (`python -m tiny_story.profile_train --config configs/more-context-256-long.yaml`, AMP, B=32, T=512, V=29312, 20 active steps หลัง warmup) — self CUDA ของ `record_function` สัมพัทธ์ `train_step`:

| region | ≈ % of train_step |
|---|---|
| `lm_head_ce` (forward logits + CE) | **~24%** |
| `attn` (ทุก block, forward) | **~9%** |
| `mlp` (ทุก block, forward) | **~3%** |
| other (autograd นอก label, optimizer, dtype copy, …) | **~64%** |

- Design: embedding + tied lm_head กินส่วนใหญ่ของ params; logits/CE เป็น `B×T×V` ใหญ่
- Top kernels ใน trace สอดคล้อง: `aten::mm`, cross-entropy / log_softmax (+ backward) เด่นกว่า attention kernels
- **สรุปสำหรับ paper-fit:** FlashAttention / เร่ง attention อย่างเดียวตัดได้แค่ส่วนเล็กของ step; กลุ่มที่ตรง bottleneck กว่าคือลดหรือ fuse ต้นทุน **lm_head + CE บน vocab ใหญ่** (และ vocab efficiency ที่ทำไปแล้ว)

Trace / JSON: `runs/profiler/` (`profile_summary.json`)

## Constraints / non-goals

- ช่วงเรียน: ชอบโค้ดที่อ่านกลไกได้ มากกว่า opaque kernel
- รันต้องเปรียบเทียบได้ผ่าน YAML; ยังไม่มี distributed / gradient accumulation
- อย่าดึง FlashAttention / KV cache / RoPE ฯลฯ เข้ามา ถ้ายังไม่ตรง bottleneck จริงหรือ experiment ถัดไปที่ตั้งใจ

## Paper-fit guidance

**น่าสนใจ / น่าลองเทียบ**

- small LM, TinyStories, vocab efficiency / embedding pruning ตอนเทรน
- **chunked / fused cross-entropy** (ไม่สร้าง logits `B×T×V` เต็ม) — ตรง bottleneck ที่ profile แล้ว
- context-length scaling, SwiGLU vs GELU, depth ablations, weight tying
- cosine LR + warmup, educational from-scratch training loops

**มักยังไม่คุ้ม / fit อ่อน**

- FlashAttention / KV-cache inference ops — attention ~9% ของ train_step; ยังไม่มี SDPA path; ไม่มี `torch.compile`
- MoE, RLHF/DPO, multimodal
- RoPE / ALiBi long-context — เว้นแต่จะเปรียบ positional baseline กับ absolute embeddings ปัจจุบัน
- large-N scaling laws, tokenizer training (เรา remap GPT-2 BPE อยู่แล้ว)
