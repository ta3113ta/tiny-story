# TinyStories

ฝึกโมเดลภาษาขนาดเล็กจากชุดข้อมูล [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) ด้วยแพ็กเกจ [`src/tiny_story/`](src/tiny_story/) แล้วอัปโหลดน้ำหนักโมเดลไปที่ [wuttichai3/tiny-story](https://huggingface.co/wuttichai3/tiny-story)

## ลำดับการทำงาน

```mermaid
flowchart LR
  stories[TinyStories] --> tiktoken[tiktoken gpt2]
  tiktoken --> h5["data/stories.h5"]
  h5 --> train["python -m tiny_story.train"]
  h5 --> compact["data/stories_compact.h5"]
  compact --> ablTrain["abl_compact_vocab"]
  train --> ckpt["runs/&lt;name&gt;/best.pt"]
  ckpt --> export["hf_export/model.safetensors"]
  export --> hub[Hugging Face Hub]
```

1. ติดตั้ง dependencies
2. (ถ้ายังไม่มี) สร้าง `data/stories.h5` — train จะเรียกให้อัตโนมัติ
3. ฝึกด้วย YAML config → checkpoint ที่ `runs/<run_name>/best.pt`
4. (ablation) compact vocab สร้าง `stories_compact.h5` + `vocab_compact.json` อัตโนมัติเมื่อใช้ config นั้น
5. วิเคราะห์ / สร้างข้อความจากโน้ตบุ๊กหรือ CLI
6. ส่งน้ำหนักโมเดล (+ `vocab_compact.json` ถ้าใช้ compact vocab) ไป Hugging Face เป็น safetensors — Hub ปัจจุบันคือ `more-context-256-long`

## โครงสร้างโปรเจกต์

```text
src/tiny_story/
  model.py          # Transformer (+ return_hidden, profiler labels)
  data.py           # HDF5 + batch iterator (+ compact vocab remap)
  train.py          # CLI training loop
  profile_train.py  # torch.profiler บน train step จริง (data+AMP+AdamW)
  checkpoint.py     # save/load (config + seed ในไฟล์)
  generate.py       # CLI text generation (รองรับ vocab_map)
configs/            # baseline + ablation YAMLs
  baseline-v2.yaml / more-context-256-long.yaml / scale-384-6x6.yaml
  abl_2blocks.yaml / abl_mlp_gelu.yaml
data/
  stories.h5              # GPT-2 ids (full)
  stories_compact.h5      # remapped ids (ablation; auto-built)
  vocab_compact.json      # compact <-> GPT-2 map (auto-built)
notebooks/
  explore_data.ipynb
  analyze_runs.ipynb
research/
  context.md        # บริบทระบบสำหรับตัดสิน paper-fit
runs/<name>/        # config.json + best.pt ต่อ experiment
runs/profiler/      # TensorBoard traces + profile_summary.json
```

## ติดตั้ง

```bash
uv sync
```

เปิดโน้ตบุ๊กด้วย kernel จาก `.venv`

## ฝึกโมเดล (ไม่ต้องเปิด browser)

```bash
# baseline
python -m tiny_story.train --config configs/baseline.yaml

# ablations / scale-ups (รันแยกโฟลเดอร์ใน runs/)
python -m tiny_story.train --config configs/abl_2blocks.yaml
python -m tiny_story.train --config configs/abl_mlp_gelu.yaml
python -m tiny_story.train --config configs/baseline-v2.yaml
python -m tiny_story.train --config configs/more-context-256-long.yaml
python -m tiny_story.train --config configs/scale-384-6x6.yaml

# ปิด wandb
python -m tiny_story.train --config configs/baseline.yaml --no-wandb
```

หรือใช้ entrypoint หลัง `uv sync`:

```bash
tiny-story-train --config configs/baseline.yaml
```

แต่ละรันเขียน:

- `runs/<run_name>/config.json` — config ที่ใช้จริง
- `runs/<run_name>/best.pt` — `model` + `optimizer` + `step` + `best_val_loss` + `config` + `seed`

ถ้ามี `best.pt` อยู่แล้ว จะ resume จาก `step + 1` อัตโนมัติ (ลบไฟล์หรือเปลี่ยน `run_name` ถ้าต้องการฝึกใหม่)

## สร้างข้อความ

```bash
python -m tiny_story.generate --checkpoint runs/baseline/best.pt --prompt "Once upon a time"
```

Checkpoint เก่าจากโน้ตบุ๊ก (`checkpoints/best_model.pt`) ยังโหลดได้ — จะใช้ architecture เริ่มต้น (baseline) ถ้าไม่มี config ในไฟล์

## ข้อมูล

| สปลิตในไฟล์ | ที่มาบน Hugging Face | จำนวนโทเคน |
|---|---|---|
| `train` | `train` | 473,992,236 |
| `val` | `validation` | 4,765,918 |

ตัวเข้ารหัสคือ `tiktoken.get_encoding("gpt2")` แต่ละเรื่องใช้ `encode_ordinary` แล้วต่อท้ายด้วย `eot_token` (50256) เก็บเป็น `uint16` ใน HDF5 แบบไม่บีบอัด

สร้าง HDF5 แยกได้ด้วย:

```bash
python -m tiny_story.data
# compact ablation (remap จาก stories.h5):
python -m tiny_story.data --compact
```

## Compact vocab ablation — เปลี่ยนอะไร / ทำไม

### ปัญหา

Baseline ใช้ `vocab_size: 50304` (GPT-2 50257 ปัดขึ้นให้หาร 64 ลงตัว) ทั้งที่ TinyStories เป็นภาษาเด็ก  
วัดจาก `data/stories.h5` จริงแล้ว:

| เมตริก | ค่า |
|---|---|
| train unique GPT-2 ids | **29,252** (~58% ของ 50,257) |
| ไม่เคยโผล่ใน train∪val | **~21k** (~42%) |
| top 47 ids | ครอบคลุม **50%** ของ token ใน train |
| top ~4.5k ids | ครอบคลุม **99%** ของ token ใน train |

ด้วย weight tying (`token_embed` = `lm_head`) ตารางนี้เป็น **~87.7% ของพารามิเตอร์ทั้งโมเดล** (~9.66M / ~11.0M ที่ `emb_dim=192`)  
แถวที่ไม่เคยเป็น input ยังกิน memory และยังขยาย logits ทุก step เป็น `B×T×V` (เช่น 32×128×50304 ≈ 206M ค่า)

การ **prune หลังเทรน** (ตัดแถวจาก checkpoint เต็ม vocab) ช่วยตอน inference แต่ **ไม่ลด compute ตอนเทรน** ที่จ่ายไปแล้ว  
ablation นี้จึง **เทรนด้วย vocab เล็กตั้งแต่ต้น** เพื่อเทียบ baseline แบบแฟร์

### สิ่งที่เปลี่ยน (และสิ่งที่ไม่เปลี่ยน)

| | baseline | `abl_compact_vocab` |
|---|---|---|
| Tokenizer | tiktoken `gpt2` | เหมือนกัน (BPE เดิม) |
| ลำดับ token ในเรื่อง | GPT-2 ids ใน `stories.h5` | **id เดิม remap** เป็น compact ใน `stories_compact.h5` |
| `vocab_size` | 50304 | **29312** (= 29,252 train-unique + 1 UNK ปัด ×64) |
| architecture อื่น / train recipe | — | **เท่า baseline** (emb, heads, blocks, lr, steps, …) |
| encode / decode ตอน generate | `tiktoken` ตรงๆ | `tiktoken` → map → model → map กลับ → `tiktoken` |

ไม่เปลี่ยน: ไม่ฝึก tokenizer ใหม่, ไม่ยุบ rare token เป็น UNK เป็นหลัก  
Hub ปัจจุบัน (`more-context-256-long`) ใช้ compact vocab นี้ร่วมกับ `context_length: 512`

### วิธีทำในโค้ด

1. นับ unique id จาก **train เท่านั้น** (deterministic: เรียง ascending)
2. สำรอง **UNK** สำหรับ id ที่ไม่เคยเจอใน train (val มีนอก train ~33 id — น้อยมาก)
3. เขียน `data/vocab_compact.json` (`itos`: compact → GPT-2 id, `unk_id`, `vocab_size`)
4. Remap `train`/`val` → `data/stories_compact.h5`
5. โมเดลใช้ `vocab_size: 29312`; `generate.py` อ่าน `data.vocab_map` จาก checkpoint config อัตโนมัติ

ผลที่คาด (ประมาณการจากขนาดตาราง):

- ประหยัดพารามิเตอร์ embed ~**4.0M (~37% ของโมเดล)**
- ลดขนาด logits ต่อ step ~**42%** (50304 → 29312)

เทียบรัน:

```bash
python -m tiny_story.train --config configs/baseline-v1.yaml
python -m tiny_story.train --config configs/baseline-v2.yaml
python -m tiny_story.train --config configs/scale-384-6x6.yaml
```

ดู loss / PPL / `perf/tokens_per_sec` ใน wandb หรือ `runs/<name>/`

สร้างข้อความจาก compact checkpoint:

```bash
python -m tiny_story.generate --checkpoint runs/abl_compact_vocab/best.pt --prompt "Once upon a time"
python -m tiny_story.generate --checkpoint runs/scale-384-6x6/best.pt --prompt "Once upon a time"
```

## ไฮเปอร์พารามิเตอร์ (baseline)

ดูค่าจริงใน [`configs/baseline.yaml`](configs/baseline.yaml)

| ค่า | ความหมาย | ค่าปัจจุบัน |
|---|---|---|
| `vocab_size` | ขนาดตาราง embedding | 50304 |
| `context_length` | ความยาวลำดับ | 128 |
| `emb_dim` | ขนาดเวกเตอร์ต่อโทเคน | 192 |
| `n_heads` | จำนวนหัว attention | 3 |
| `n_blocks` | จำนวนบล็อก transformer | 3 |
| `mlp_type` | `swiglu` หรือ `gelu` | swiglu |
| `dropout` | อัตรา dropout | 0.1 |
| `batch_size` | ลำดับต่อแบตช์ | 32 |
| `learning_rate` | learning rate เริ่มต้น | 3e-4 |
| `max_iters` | จำนวนสเต็ปฝึก | 9000 |
| `eval_interval` | ทุกกี่สเต็ปถึงประเมิน | 250 |
| `use_amp` | mixed precision | true |
| `seed` | reproducibility | 42 |

`vocab_size` เป็น 50304 เพราะ GPT-2 มี 50257 โทเคน แล้วปัดขึ้นให้หารด้วย 64 ลงตัว  
Ablation ที่ตัด dead rows ใช้ `29312` — ดู [Compact vocab ablation](#compact-vocab-ablation--เปลี่ยนอะไร--ทำไม)

## แบตช์

```python
from tiny_story.data import get_batch_iterator

xb, yb = next(get_batch_iterator("data/stories.h5", 32, 128, device))
```

- `xb` = โทเคน `[i, i + context_length)`
- `yb` = โทเคน `[i + 1, i + 1 + context_length)` (เป้าหมาย next-token)

## โมเดล

สถาปัตยกรรมใน [`src/tiny_story/model.py`](src/tiny_story/model.py):

- token + position embedding
- Multi-head causal attention
- MLP แบบ SwiGLU (หรือ GELU ตาม `mlp_type`)
- weight tying ระหว่าง `token_embed` กับ `lm_head`
- `forward(..., return_hidden=True)` คืน activation ต่อชั้นสำหรับวิเคราะห์ / ทำซ้ำ

การฝึก log ไป Weights & Biases โปรเจกต์ `tiny-story` (ต้อง `wandb login` ก่อน) เว้นแต่ใช้ `--no-wandb`

| metric | ความหมาย |
|---|---|
| `train/batch_loss` | loss ต่อ batch (ทุกสเต็ป) |
| `lr` | learning rate ตาม schedule |
| `grad_norm` | global L2 ของ gradient ก่อน clip |
| `clip_fraction` | สัดส่วนสะสมของสเต็ปที่ `grad_norm > grad_clip` |
| `gpu/mem_allocated_gb` | VRAM ที่ allocate ตอนนี้ (GiB) |
| `gpu/mem_reserved_gb` | VRAM ที่ CUDA reserve ตอนนี้ (GiB) |
| `gpu/mem_max_allocated_gb` | peak allocate ตั้งแต่เริ่มรัน (GiB) |
| `gpu/mem_max_reserved_gb` | peak reserve ตั้งแต่เริ่มรัน (GiB) |
| `gpu/mem_total_gb` | VRAM รวมของการ์ด (GiB) |
| `gpu/mem_fraction` | `max_allocated / total` — ใกล้ 1.0 = เสี่ยง OOM |
| `perf/tokens_per_sec` | throughput เฉพาะช่วง train (ไม่รวม eval) เฉลี่ยต่อ eval interval |
| `train/loss` / `val/loss` | estimated loss ตอน eval |
| `train/ppl` / `val/ppl` | perplexity = exp(loss) |
| `best_val_loss` | val loss ที่ดีที่สุดจนถึงตอนนั้น |

## Profile train step

ใช้ loop เดียวกับเทรนจริง (HDF5 batch + AMP + AdamW) ไม่ใช่ synthetic ในโน้ตบุ๊ก:

```bash
python -m tiny_story.profile_train --config configs/more-context-256-long.yaml
# หรือ: tiny-story-profile --config configs/more-context-256-long.yaml
```

เขียน TensorBoard traces + `profile_summary.json` ลง `runs/profiler/`  
สรุปสัดส่วนเวลาและ paper-fit อยู่ใน [`research/context.md`](research/context.md)

## วิเคราะห์รัน

- [`notebooks/explore_data.ipynb`](notebooks/explore_data.ipynb) — ดู HDF5 / แบตช์
- [`notebooks/analyze_runs.ipynb`](notebooks/analyze_runs.ipynb) — โหลด checkpoint, `return_hidden`, generate

## อัปโหลดโมเดลไป Hugging Face

ใช้ [`upload_to_hf.py`](upload_to_hf.py) ส่ง **น้ำหนักโมเดลอย่างเดียว** เป็น safetensors (+ `vocab_compact.json` ถ้า checkpoint มี compact vocab)  
ไม่ส่ง optimizer และไม่ส่ง `data/stories.h5`

Hub ปัจจุบัน: [`wuttichai3/tiny-story`](https://huggingface.co/wuttichai3/tiny-story) = `more-context-256-long`  
(`vocab_size: 29312`, `context_length: 512`, ~7.1M params)

```bash
hf auth login
python upload_to_hf.py --checkpoint runs/more-context-256-long/best.pt
python upload_to_hf.py --dry-run --checkpoint runs/more-context-256-long/best.pt
python upload_to_hf.py --repo-id wuttichai3/tiny-story --checkpoint runs/more-context-256-long/best.pt
```

ถ้ายังไม่มี path ที่ระบุและเป็น default `runs/baseline/best.pt` สคริปต์จะลองใช้ `checkpoints/best_model.pt` (legacy)

ไฟล์บน Hub: `model.safetensors`, `config.json`, `vocab_compact.json`, model card (`README.md`)

โหลดกลับ (ต้อง map ผ่าน compact vocab):

```python
import json
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from tiny_story.model import Transformer
from tiny_story.data import decode_from_compact, encode_to_compact, load_vocab_map
import torch

repo = "wuttichai3/tiny-story"
config = json.load(open(hf_hub_download(repo, "config.json")))
weights = load_file(hf_hub_download(repo, "model.safetensors"))
vocab = load_vocab_map(hf_hub_download(repo, "vocab_compact.json"))

model = Transformer(
    n_head=config["n_heads"],
    n_embed=config["emb_dim"],
    context_length=config["context_length"],
    vocab_size=config["vocab_size"],
    n_blocks=config["n_blocks"],
    dropout=config["dropout"],
    mlp_type=config.get("mlp_type", "swiglu"),
)
model.load_state_dict(weights)
model.eval()

prompt = "Once upon a time"
idx = torch.tensor([encode_to_compact(prompt, vocab)], dtype=torch.long)
out = model.generate(idx, max_new_tokens=80, temperature=0.75, top_k=40)
print(decode_from_compact(out[0].tolist(), vocab))
```
