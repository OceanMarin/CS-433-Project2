# Front-loaded FineMath under Marin sl192 SFT

Kuma job `5229172` scored **25.3275%** on all 638 public validation items. The dataset-driven loader stopped after **871 updates** under the requested 1,120-update cap.

| Comparison | Reference score | Front minus reference in pp [paired 95% interval] | Reference Slurm job |
|---|---:|---:|---|
| FineWeb pre2394 replay | 25.7518% | -0.424 [-3.584, +2.656] | `5226975_1` |
| 20/40/40 cooldown 0.25 | 25.6371% | -0.310 [-3.630, +2.975] | `5226975_0` |
| Mixed 60/40/0 matrix LR 0.02 | 25.4917% | -0.164 [-3.310, +2.996] | `5227196_1` |

Intervals use 20,000 paired resamples of the same validation items within the four equally weighted subsets. They condition on the trained checkpoints. The mixed 60/40/0 reference supplies the same-mixture comparison, with continuous document mixing in place of the front-loaded source schedule.

The ledger matched the shared base's full pretraining stage and UID `1392dae3e5ff42fca3f8e4c69b38e4ce`. The new SFT stage used 85,622,784 token positions and `6.625934757435802e+16` FLOPs. Pretraining used `9.968570500739236e+17` FLOPs and cumulative training used `1.0631163976482816e+18` FLOPs. The four-L40S curriculum pretraining stage is inherited from the shared checkpoint. SFT used one L40S.

The run used team commit `9796ab994331a7eabc27792091aedb5c76e2dd2d`, seed 42, the same four SFT fingerprints and tokenizer hashes, and fresh optimizer state with matched saved parameter-group settings. The geometry was 512 sequences of length 192 per update, with 32 sequences per microbatch and 16 microbatches per update.

## `analyze.py`

```text
subset           n   acc%  calc% fence%  ####%   tok  trunc%  noextr%
---------------------------------------------------------------------
arithmetic     200   10.0    0.0    0.0   99.0   153     0.0      1.0
gsm8k_easy     147   30.6    0.0    0.0  100.0   156     0.0      0.0
python_math    200   58.5    0.0    0.0    0.0   186     0.0      0.0
mbpp_easy       91    2.2    0.0    0.0    0.0   246     0.0      0.0
```

The final model is preserved on Kuma at `/scratch/bche/cs433-marin-integration-9796ab9/curriculum-front/nanochat/chatsft_checkpoints/curriculum-front/model_000871.pt`. The local weight copy is under `results/`. `SHA256SUMS` covers the compact evidence, and `model.sha256` records the weight checksum.
