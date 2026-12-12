# W57b disjoint-data split2-t50 soups

**Status: not run (cancelled before job submission to free Kuma GPU quota for RL confirmation runs).** No Kuma scratch directory, Slurm job, or trained checkpoint was created. Only the study design, W52 read-only reference check, and CPU-only deterministic data-split verification (per-half row counts, rendered token capacities, overlap checks, and SHA-256 split hashes) were completed.

## Planned design (not executed)

All planned arms shared the exact W52 `split2-t50` architecture, compute ledger, and training hyperparameters on the frozen W2 `d14:4737` base (`bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e`):

- **Lineage structure:** Two independent lineages (A and B) per soup, each training a 708-update `stack512` parent (`512` positions, microbatch `12`, batch `192`, horizon `1,110`, `init_lr_frac=0.8`, `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1`, W36 boundary isolation, strict deterministic W27/W38 adapter) followed by a 50-update tail (`192` positions, microbatch `32`, batch `512`, horizon `150`, `init_lr_frac=0.4`, `gsm8k:16,mbpp:8,tinygsm:0.125`, fresh optimizer, embedding `0.3` / unembedding `0.008` / matrix `0.02`), averaged uniformly in float64.
- **Exact planned ledger:** Base `2,830,116,177,932,451,840` + `2 × (708 + 50) × 112,021,697,986,560` = **`2,999,941,072,080,076,800` FLOPs** (`<= 3e18`, `1,516` SFT updates; single lineage `2,915,028,625,006,264,320` FLOPs).
- **Arms:**
  1. `disjoint-parent`: Lineage A's parent trains on half A (`bit == 0`) of each SFT source's catalog rows, and lineage B's parent trains on half B (`bit == 1`), preserving mixture weights; tails use the standard full catalog data.
  2. `disjoint-all`: Same as `disjoint-parent`, except each lineage's 50-update tail also trains only on its corresponding disjoint half.
  3. **Read-only reference (`W52 split2-t50`, `/scratch/bche/cs433-weight-averaging-0d48585-w52`):**
     - `split2-t50-r01`: **50.56%** (Arithmetic `85.50%`, GSM8K Easy `42.86%`, Python Math `69.50%`, MBPP Easy `4.40%`)
     - `split2-t50-r02`: **49.81%** (Arithmetic `80.00%`, GSM8K Easy `43.54%`, Python Math `68.00%`, MBPP Easy `7.69%`) -> 2-soup screen mean **50.19%**
     - `split2-t50-r03`: **44.37%** (Arithmetic `61.00%`, GSM8K Easy `44.90%`, Python Math `65.00%`, MBPP Easy `6.59%`) -> 3-soup mean **48.25%**
- **Planned gating:** Two soups per arm screened first, with a third soup gated on mean `>= 50.0%`. Not executed.

## CPU data-split analysis (completed)

Row partitioning was verified on Kuma against the frozen W42/W52 catalog SFT builds (`gsm8k`, `mbpp`, `tinygsm`, `metamathqa`) and `selection/512.json` (`/scratch/bche/cs433-stack512-confirm-w42-bfcd01/selection/512.json`) using the deterministic row-index rule:

```python
half = hashlib.sha256(f"{source_name}:{index}".encode()).digest()[0] & 1
```

No text was modified and no new sources were added.

### Overlap checks

- For every source, `set(half_A) & set(half_B) == set()` and `len(half_A) + len(half_B) == total_catalog_rows`.
- For the 512-position complete-row subset (`selection/512.json`), `set(sel512_A) & set(sel512_B) == set()` and `len(sel512_A) + len(sel512_B) == len(sel512)`.
- Because `sel512_A` and `sel512_B` are filtered directly from `half_A` and `half_B` using the same index predicate, parent and tail halves for a given lineage are disjoint from the opposite lineage's parent and tail halves.

### Per-source row counts, token counts, and split SHA-256 hashes

Token counts below are exact rendered token totals under the frozen tokenizer (`ptokA`/`ptokB`: 1 epoch over `sel512` half with `max_tokens=514`; `ttokA`/`ttokB`: tail mixture epochs over full catalog half capped at `max_tokens=193` per row). SHA-256 digests are over `json.dumps(indices)` for each index list.

| Source | Catalog rows | Half A (`h0`) | Half B (`h1`) | `sel512` rows | `sel512` A (`s0`) | `sel512` B (`s1`) | 1-epoch parent tokens (A / B) | Tail-mix tokens (A / B) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gsm8k` | 7,100 | 3,537 | 3,563 | 7,100 | 3,537 | 3,563 | 632,889 / 628,104 | 9,062,768 / 9,004,096 |
| `mbpp` | 446 | 211 | 235 | 444 | 211 | 233 | 33,188 / 36,577 | 242,104 / 270,096 |
| `tinygsm` | 300,000 | 149,536 | 150,464 | 298,023 | 148,565 | 149,458 | 35,699,284 / 35,880,647 | 3,477,145 / 3,495,280 |
| `metamathqa` | 233,209 | 116,403 | 116,806 | 231,579 | 115,620 | 115,959 | 25,935,484 / 25,990,550 | — |

#### Split index list SHA-256 digests

- `gsm8k` `h0` (= `s0`): `58f18383666a3585d0b49e09fcd71e5bd6751e7e8fc79845919535d8e8a208a9`
- `gsm8k` `h1` (= `s1`): `05f20dc9d7d62e3a52daba6b9c2e07508dc025d39ca16c1cf9bab76527facd95`
- `mbpp` `h0` (= `s0`): `160209bf578c51d1fab0ec21254bf5856359662fcf8a09ccb0e783304b2233ca`
- `mbpp` `h1`: `b9604281a60bb3d15829505408414b2022c762c2511d9d94130d12ea96bd16d9`
- `mbpp` `s1`: `bb04ff458738382f97ad616ba9d7b36f2bcdba907f3d24decec44f078261509f`
- `tinygsm` `h0`: `1b550d6bbc9097520187ebc16592d85608b2990ba1562f29ce637264b0c2ec6f`
- `tinygsm` `h1`: `9374a7d425a5642b38669987706e1d084325f35ecdd26aa643ef43d9630cfa09`
- `tinygsm` `s0`: `b9709348afcc8a56879465e1d71aa72e1674ef5d978e33d3e3dee05dcfdd43ed`
- `tinygsm` `s1`: `aa8271a91e884273d40288495c1493eafbd12a5ef6d2ab7ad1555c3a18fadd95`
- `metamathqa` `h0`: `5b65b5da369a455ab363c8b4d7a148cf445b75cb039240fb4f5145b947e2c769`
- `metamathqa` `h1`: `ade87890a7d3838560947e37596f5f50e9bc6ee68b1e17741ed54208254a7da7`
- `metamathqa` `s0`: `1f777b24902a2a34181a15aa47a45519e86793bce98693db8bf70c4ac59c0482`
- `metamathqa` `s1`: `594a9ae48fe62eecccb91dd47cd0493e2ef898a18c65ec5840b437470bca2d55`

### Mixture token capacity vs. required training positions

- **Parent mixture (`gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1`, 512 positions, 708 updates, batch 192, microbatch 12):**
  - Upper bound required (`(708 × 192 + 12 + 100) × 513`): **`69,792,624` tokens**
  - Half A rendered tokens: **`102,928,172` tokens** (`1.47×` required)
  - Half B rendered tokens: **`103,361,908` tokens** (`1.48×` required)
- **Tail mixture (`gsm8k:16,mbpp:8,tinygsm:0.125`, 192 positions, 50 updates, batch 512, microbatch 32):**
  - Upper bound required (`(50 × 512 + 32 + 100) × 193`): **`4,966,276` tokens**
  - Half A rendered tokens: **`12,782,017` tokens** (`2.57×` required)
  - Half B rendered tokens: **`12,769,472` tokens** (`2.57×` required)

Both halves have sufficient single-pass token capacity for both the 708-update parent stage and the 50-update tail stage without running out of data.

## Results

Not run — study stopped prior to Kuma job submission to reserve GPU quota for RL confirmation runs.
