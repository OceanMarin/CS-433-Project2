# W69: SFT seed-pair search on archived W2

## Setup

- **Base checkpoint**: archived W2 d14 step 4,737 (`bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e`), no new pretraining.
- **Policy recipe**: canonical `run_policy` from `runs/experiment.sh` (two 457-update stack512 parents on horizon 716 + two 25-update tails on horizon 150, FP64 uniform soup, stock `scripts.chat_rl` with 40M code-token target, strict ≤ 3.0×10¹⁸ FLOPs audit at every saved RL step, packaged `scripts.evaluate --submission` on the final checkpoint only). The `SEEDS` override lives strictly in the study-local copy (`policy.sh` / per-slot `experiment.sh`); `runs/experiment.sh` and all fixed files are unchanged.
- **Reference submission (`runs/submission-rl-code/`)**: 53.1011% overall (Arithmetic 84.00%, GSM8K Easy 44.22%, Python Math 71.00%, MBPP Easy 13.19%), measured ledger 2,998,445,168,526,137,856 FLOPs, policy SHA-256 `c3cdb4c96aeccbca428a4d4138083437442f7e071144f2f78b1a837a8b5b56bb`.
- **Pre-registered switch rule** (all three must hold):
  1. Official score ≥ 54.10%.
  2. Arithmetic ≥ 80.00%.
  3. No subset more than 5.00 pp below the 53.10% package (Arithmetic ≥ 79.00%, GSM8K Easy ≥ 39.22%, Python Math ≥ 66.00%, MBPP Easy ≥ 8.19%).
- **Remote root**: `/scratch/bche/cs433-seed-search-cdac593-w69` (migrated from `/work/cs-433/team_test/bche/cs433-seed-search-cdac593-w69` with identical pinned repo, harness, and input hashes).
- **Cluster policy**: Kuma `--qos=academic -p l40s`, at most 3 GPUs active (1 GPU/job), no node exclusions beyond Slurm-drained nodes, last submission cutoff `2026-12-16 12:00 CET`, Slurm `--deadline=2026-12-16T18:00:00`.

## Results (completed search on `/scratch/bche`)

| Pair | Seeds | Slurm job | Node | State | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Official | Measured ledger (FLOPs) | Policy SHA-256 | Gate |
|---:|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 01 | 69101/69102 | 5335882 | kl012 | Verified (step 834, 40,044,629 tok)* | 79.50% | 43.54% | 63.50% | 9.89% | 49.1069% | 2,998,452,238,316,197,640 | `eab7730b85225b7a378d1bd6a2ac3f9a5514190dac4f2d58de3ac3bfcc138037` | Below gate |
| 02 | 69201/69202 | 5335883 | kl012 | Verified (step 835, 40,003,710 tok)* | 91.00% | 44.90% | 70.00% | 6.59% | 53.1228% | 2,998,417,227,820,847,064 | `7f3257255dd03c9e0f3d4d0ec2d4746d5b434348b0d0db61213f7c36e16bb702` | Below gate |
| 03 | 69301/69302 | 5335884 | kl012 | Verified (step 832, 40,022,591 tok)* | 83.00% | 42.86% | 71.00% | 8.79% | 51.4121% | 2,998,468,965,858,908,792 | `fef57ed9a21f84cfe8086a24d475a3bcc3c4732ab820b565022954336bb6db17` | Below gate |
| 04 | 69401/69402 | 5338948 | kl011 | COMPLETED (step 831, 40,030,465 tok) | 84.00% | 39.46% | 74.50% | 6.59% | 51.1373% | 2,998,361,441,490,845,464 | `9bb3a70a9da51dfe2273405d69019911bdea300b917a17f7c9fe936113a882de` | Below gate |
| 05 | 69501/69502 | 5338949 | kl019 | COMPLETED (step 833, 40,036,319 tok) | 95.00% | 40.14% | 68.00% | 6.59% | 52.4324% | 2,998,492,563,446,551,008 | `fea26961c2579b928281cccdb5a2fd3108c75a5f6af7718ce3a5a3daeb7eca6a` | Below gate |
| 06 | 69601/69602 | 5338950 | kl018 | COMPLETED (step 837, 40,009,536 tok) | 82.50% | 42.18% | 71.00% | 7.69% | 50.8423% | 2,998,362,984,539,119,912 | `9966717752a9a4c0161b92c9808cc57f17da9a42df32fea3571444f2b9a68ac2` | Below gate |
| 07 | 69701/69702 | 5341725 | kl002 | COMPLETED (step 836, 40,029,634 tok) | 89.50% | 43.54% | 69.00% | 4.40% | 51.6083% | 2,998,406,096,618,406,248 | `78c9589c39f46dc68ca3a6d3b8da6a1bbe83a9e083a51dd3574b7a3f73bd05c1` | Below gate |
| 08 | 69801/69802 | 5341765 | kl008 | COMPLETED (step 833, 40,019,589 tok) | 89.50% | 38.10% | 69.00% | 6.59% | 50.7972% | 2,998,435,774,968,920,800 | `41ca1acc8481c648974c537c8c246399947e2cbaad0e2f37e9b667dbbdbf0de4` | Below gate |
| 09 | 69901/69902 | 5341958 | kl015 | COMPLETED (step 832, 40,025,096 tok) | 93.00% | 44.22% | 71.50% | 4.40% | 53.2783% | 2,998,420,579,855,562,616 | `8f709fab24190479026220fdf2ad3437ba493beb98bd01d80ec768a7817f5ca1` | Below gate |
| 10 | 70001/70002 | 5343739 | kl006 | COMPLETED (step 834, 40,038,246 tok) | 66.00% | 40.82% | 67.00% | 9.89% | 45.9266% | 2,998,594,420,615,043,208 | `cc5b28dec938764caeac8616b33c291187612481322e7af6f6e25b5782ffc578` | Below gate |
| 11 | 70101/70102 | 5343808 | kl008 | COMPLETED (step 833, 40,024,895 tok) | 85.00% | 44.90% | 68.50% | 5.49% | 50.9731% | 2,998,442,137,792,022,496 | `5e3bee0a23c002eebf41f1242d9f4ddb90729413105bcb35211659648f386a80` | Below gate |
| 12 | 70201/70202 | 5344258 | kl009 | COMPLETED (step 837, 40,023,080 tok) | 70.00% | 44.90% | 67.50% | 7.69% | 47.5226% | 2,998,500,012,581,617,832 | `1059aa13e4099867c7e66897f3b7feadbeee268771642b55b5b295cd4f76e5fe` | Below gate |
| 13 | 70301/70302 | 5348618 | kl019 | COMPLETED (step 831, 40,004,471 tok) | 75.00% | 42.18% | 67.50% | 7.69% | 48.0923% | 2,998,454,442,331,311,128 | `ab118fe5d60b2bb360127bb7db2f2e76e6f7f367e663ef2605d73cb4226ba634` | Below gate |
| 14 | 70401/70402 | 5348634 | kl019 | COMPLETED (step 835, 40,004,213 tok) | 89.00% | 44.22% | 63.00% | 9.89% | 51.5269% | 2,998,390,279,817,695,448 | `d74b5f09a41e3ca06d049f7741680bf6665d6dba5b1e4587bcbc9fbda9cb422e` | Below gate |
| 15 | 70501/70502 | 5348669 | kl016 | COMPLETED (step 835, 40,002,240 tok) | 73.00% | 43.54% | 70.50% | 3.30% | 47.5835% | 2,998,426,031,889,372,504 | `81c1d4cbe4f52b42ec3f6175817b91f6c1ad81a5293fd8574afcf42b19ecb08d` | Below gate |

\* Jobs `5335882`–`5335884` completed full SFT, FP64 soup, stock 40M code-token RL, strict budget audit, packaging, official `--submission` evaluation, and `selection/512.json` SHA verification (~4 h 15 min on `kl012`). Their Slurm exit code `1:0` occurred only inside post-eval `study.py verify` due to a spurious check on `data_manifest.json["problems"]`, which lists the 3 absent pretrain source manifests because frozen-base runs symlink SFT/RL data only. Removing that check allowed `study.py verify` to pass cleanly on all three pairs without rerunning compute; `study.py` and `source.sha256` were updated atomically before wave 2 starts.

### Final summary (15 completed pairs; search complete)

- **Decision**: **0 / 15 pairs qualified** under the pre-registered switch rule (`official ≥ 54.10%`, `Arithmetic ≥ 80.00%`, and no subset > 5.00 pp below the 53.10% package). Keep `runs/submission-rl-code/` (53.1011%) and `runs/experiment.sh` (seeds `53201`/`53202`) unchanged.
- **Official score distribution (n = 15)**: mean **50.36%** (SD **2.20 pp**), median **50.97%**, range **45.93%–53.28%** (vs archived W53 r02 at 53.1011% and historical 7-replicate W53 mean 51.43%).
- **Top two pairs**:
  - Pair 09 (`69901/69902`, `5341958`): **53.2783%** (Arithmetic 93.00%, GSM8K Easy 44.22%, Python Math 71.50%, MBPP Easy 4.40%) — +0.18 pp above archive, fails ≥ 54.10% gate and MBPP Easy ≥ 8.19% floor.
  - Pair 02 (`69201/69202`, `5335883`): **53.1228%** (Arithmetic 91.00%, GSM8K Easy 44.90%, Python Math 70.00%, MBPP Easy 6.59%) — +0.02 pp above archive, fails ≥ 54.10% gate and MBPP Easy ≥ 8.19% floor.
- **Subset summary across all 15 pairs** (mean ± SD, min–max):
  - Arithmetic: **83.00%** ± 8.73 pp (66.00%–95.00%; archive 84.00%)
  - GSM8K Easy: **42.63%** ± 2.13 pp (38.10%–44.90%; archive 44.22%)
  - Python Math: **68.77%** ± 2.96 pp (63.00%–74.50%; archive 71.00%)
  - MBPP Easy: **7.03%** ± 2.07 pp (3.30%–9.89%; archive 13.19%)
- **Strict budget**: All 15 pairs passed the strict ≤ 3.0×10¹⁸ FLOPs audit at every saved RL step (200, 400, 600, 800, terminal 831–837). Terminal measured stage-sum ledgers ranged from **2,998,361,441,490,845,464** to **2,998,594,420,615,043,208** FLOPs (minimum strict headroom **1,405,579,384,956,792** FLOPs).
- **Cutoff & cleanup**: Submission cutoff `2026-12-16 12:00 CET` enforced cleanly (`cutoff` marker set; no jobs submitted after 12:00 CET). All 15 submitted jobs finished before `15:00 CET` (well ahead of the `18:00 CET` deadline), `squeue -u bche` is empty, `source.sha256` verified (`SHA_OK`), and the detached watcher exited cleanly.

## Prior attempts and failures

### `/work/cs-433` disk quota failure (2026-12-14)

The initial wave 1 run under `/work/cs-433/team_test/bche/cs433-seed-search-cdac593-w69` failed after ~14 minutes when `torch.save` attempted to write the first SFT parent checkpoint at update 457, terminating with `OSError: [Errno 122] Disk quota exceeded` because the shared course filesystem `/work/cs-433` was over quota. The root (repo snapshot, verified archived W2 inputs, `study.py`, `policy.sh`, `reference-evaluation.json`, `selection.sha256`) was migrated to `/scratch/bche/cs433-seed-search-cdac593-w69` with identical pinned SHA-256 checksums, and pairs 01–03 were resubmitted as jobs `5335882`–`5335884`.

| Attempt | Pair | Seeds | Slurm job | Node | Elapsed | State | Cause |
|---|---:|---|---:|---|---|---|---|
| Initial `/work/cs-433` | 01 | 69101/69102 | 5327379 | kl012 | 00:14:42 | FAILED (1:0) | `OSError [Errno 122] Disk quota exceeded` at parent step 457 `torch.save` |
| Initial `/work/cs-433` | 02 | 69201/69202 | 5327380 | kl010 | 00:13:53 | FAILED (1:0) | `OSError [Errno 122] Disk quota exceeded` at parent step 457 `torch.save` |
| Initial `/work/cs-433` | 03 | 69301/69302 | 5327381 | kl014 | 00:13:52 | FAILED (1:0) | `OSError [Errno 122] Disk quota exceeded` at parent step 457 `torch.save` |

### Pre-handoff cancelled allocations (2026-12-14)

Before worker handoff, initial allocations `5326651`, `5326652`, and `5326653` (pairs 01–03 on `/work/cs-433`) were cancelled while `PENDING` with `00:00:00` elapsed time and no compute spent.
