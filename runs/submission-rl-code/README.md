# W53 `soup-then-rl-code-r02` submission package

The single submitted policy runs stock `scripts.chat_rl` on code RL tokens only (`40,014,516` measured tokens over `841` steps) starting from the 50/50 uniform parameter average (`no-rl-control-r02`) of two independent shortened `stack512` SFT branches (`457`-update parent + `25`-update tail, seeds `53201` and `53202`) on the frozen W2 `d14:4737` base.

The [official packaged evaluation](evaluation.json) reproduced **53.10%** (`53.1011%`) on all 638 validation problems under `scripts.evaluate --submission`. After repackaging with the [canonical runner](../experiment.sh), Kuma job `5287335` completed on one L40S in 1 min 32 s with **`OK, within budget`** and the same subset scores. The policy, tokenizer, model metadata and data manifests matched the original package byte for byte.

| Artifact | Location | SHA-256 / Status |
|---|---|---|
| Packaged submission dir | `/scratch/bche/results/submission/w53-rl-code-r02` | `9` catalog manifests, `0` warnings ([make_submission.log](make_submission.log)) |
| Packaged policy weights | `/scratch/bche/results/submission/w53-rl-code-r02/policy/model_000841.pt` | `c3cdb4c96aeccbca428a4d4138083437442f7e071144f2f78b1a837a8b5b56bb` |
| Archived RL checkpoint | `/scratch/bche/results/checkpoints/rl/rl-soup/soup-then-rl-code-r02/model_000841.pt` | Byte-identical ([verify-ledger.log](verify-ledger.log)) |
| FLOP consistency check | `python -m scripts.check_flops --depth 14` | `OK: estimates match the measured FLOPs` (`train 0.00%`, `prefill -1.87%`, `decode 0.00%`) ([check_flops.log](check_flops.log)) |

## Official packaged validation scores (`scripts.evaluate --submission`)

```text
              code/mbpp_easy:  13.19%  (n=91)
            code/python_math:  71.00%  (n=200)
             math/arithmetic:  84.00%  (n=200)
             math/gsm8k_easy:  44.22%  (n=147)
                 family code:  42.09%
                 family math:  64.11%
                 FINAL SCORE:  53.10
--------------------------------------------------------------------------------
      inference tokens: mean 128 / max 588 per problem (allowance 16,384; inference FLOPs, not charged: 4.27e+10 per problem)
            C_pretrain: 2.830e+18 FLOPs ( 94.34% of budget)
                 C_SFT: 1.080e+17 FLOPs (  3.60% of budget)
                  C_RL: 6.034e+16 FLOPs (  2.01% of budget)
               C_total: 2.998e+18 FLOPs ( 99.95% of budget B=3.0e+18)
                status: OK, within budget
     C_data (not in B): 0.000e+00 FLOPs declared for data selection
```

## Strict compute ledger (measured RL, no tolerance)

The 6-stage ledger in `policy/meta_000841.json` sums to **2,998,445,168,526,137,856 FLOPs** (`99.9482%` of `3e18`; `1,554,831,473,862,144` FLOPs of strict headroom). The RL stage records **measured** rollout and policy-gradient FLOPs (`1,507,954,607` FLOPs/token), not the `1.35×` planner estimate (`1,538,383,914` FLOPs/token, which would give `61,557,687,892,188,616` FLOPs for `40,014,516` tokens).

| Stage | Count | Updates | Exact FLOPs | Notes |
|---|---:|---:|---:|---|
| `base_train` (W2 `d14`) | 1 | 4,737 | 2,830,116,177,932,451,840 | Shared pretraining base (`2,483,552,256` tokens) |
| `sft` (`stack512` parent) | 2 | 457 each | 51,193,915,979,857,920 each | Two independent branches (`53201`, `53202`), horizon `716` |
| `sft` (tail) | 2 | 25 each | 2,800,542,449,664,000 each | Two independent branches (`53201`, `53202`), horizon `150` |
| `rl` (`soup-then-rl-code-r02`) | 1 | 841 | 60,340,073,734,642,040 | **Measured** (`rollout = 10,953,893,319,883,640` + `PG = 49,386,180,414,758,400`), `40,014,516` code tokens |
| **Total** | **6** | — | **2,998,445,168,526,137,856** | **Strict `<= 3e18` (`OK`)** |

## Mid-run `3e18` cap check for code-RL runs

Every saved intermediate and terminal checkpoint of `soup-then-rl-code-r01` and `soup-then-rl-code-r02` stayed strictly below `3e18` throughout training ([verify-ledger.log](verify-ledger.log)); neither run ever exceeded the cap mid-run.

| Replicate | Step | Code tokens | `C_RL` (FLOPs) | Cumulative total (FLOPs) | Share of `3e18` | Status |
|---|---:|---:|---:|---:|---:|---|
| `r01` | 200 | 9,731,647 | 14,860,506,313,041,944 | 2,952,965,601,104,537,600 | 98.432% | `<= 3e18` |
| `r01` | 400 | 19,285,555 | 29,278,918,247,407,040 | 2,967,384,013,038,902,784 | 98.913% | `<= 3e18` |
| `r01` | 600 | 28,799,710 | 43,565,738,620,027,776 | 2,981,670,833,411,523,584 | 99.389% | `<= 3e18` |
| `r01` | 800 | 38,330,523 | 57,803,717,809,426,192 | 2,995,908,812,600,922,112 | 99.864% | `<= 3e18` |
| `r01` | 836 (final) | 40,034,524 | 60,355,255,321,255,912 | 2,998,460,350,112,751,616 | 99.949% | `<= 3e18` |
| `r02` | 200 | 9,612,184 | 14,731,952,107,690,520 | 2,952,837,046,899,186,176 | 98.428% | `<= 3e18` |
| `r02` | 400 | 19,141,168 | 29,117,201,089,451,840 | 2,967,222,295,880,947,712 | 98.907% | `<= 3e18` |
| `r02` | 600 | 28,603,839 | 43,300,404,091,626,112 | 2,981,405,498,883,121,664 | 99.380% | `<= 3e18` |
| `r02` | 800 | 38,078,150 | 57,451,465,577,270,800 | 2,995,556,560,368,766,464 | 99.852% | `<= 3e18` |
| `r02` | 841 (final) | 40,014,516 | 60,340,073,734,642,040 | 2,998,445,168,526,137,856 | 99.948% | `<= 3e18` |

## From-scratch runner and extension status

- From-scratch runner: the packaged [experiment.sh](experiment.sh) matches [runs/experiment.sh](../experiment.sh) byte for byte. It uses `NPROC=4` for W2 pretraining, strict deterministic SFT, uniform averaging, and stock `chat_rl`. It checks the measured ledger before packaging and then evaluates the package.
- Extension panel for six-soup mean: 4 additional `soup-then-rl-code` replicates (`r04`–`r07`, fresh seed blocks `53401`–`53702`, `39,000,000` code RL tokens = 2.5% RL safety margin) and their matched `no-rl-control`s completed (`ext-sft` `5279029`, `ext-ctrl` `5279030`, `ext-rl` `5279031_[0,2,3]`, `ext-rl-r05` `5284382_1`), giving a six-soup mean (`r01, r02, r04`–`r07`) of **51.72%** (`+6.71 pp` vs matched control, `+3.97 pp` vs W41b `split2`; see [../rl-soup/RESULTS.md](../rl-soup/RESULTS.md)).
