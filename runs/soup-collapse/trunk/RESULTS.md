# W51d shared-trunk split2

W51d tests whether a shared early SFT history reduces Python Math indentation collapse while retaining the benefit of averaging independently continued branches. The primary reference is the same-base W52/W52b independent split2-t50 recipe, with two 708-update parents and a 50-update tail on each. The official evaluator and validation suite stay fixed.

| Base | Shared trunk updates | Continued updates per branch | Continuous parent horizon | Tail updates per branch | Total unique SFT updates | Exact ledger |
|---|---:|---:|---:|---:|---:|---:|
| W2 and s123 | 400 | 508 | 1,424 | 50 | 1,516 | 2,999,941,072,080,076,800 |
| W2 and s123 | 700 | 358 | 1,659 | 50 | 1,516 | 2,999,941,072,080,076,800 |

Each base and trunk length combination uses three disjoint five-seed blocks. The first seed supplies the trunk data order, the next two supply branch orders, and the final two supply tail orders. Both branches start from the same saved trunk weights and full optimizer state. The adapter continues the loader's absolute schedule progress and Muon momentum schedule at the fork while each branch starts a new shuffled data iterator. The 512-position whole-row parent and the W52 192-position fresh-optimizer tail use their original packing, model and hyperparameters. The branch checkpoint ledger records local work, and the soup's union counts the base and trunk once. The horizon is `round(2220 × (trunk + branch) / 1416)`.

The canary freezes 24 TinyGSM prompts from the catalog train split by SHA-256 order. The resulting `panel.json` records the catalog digest and selected IDs. Every matching catalog row is removed from all W51d parent and tail training. The official code validation suite is used only for an overlap check and the official benchmark. The inherited comparison checkpoints were trained before the holdout was frozen, so the prospective canary diagnosis is confined to the new W51d soups. Both score paths use the official solver. The canary checks compile success without executing candidate solutions or scoring their answers.

The collector reports every soup's four subset scores, sample SD, Python Math rates below 40% and 55%, relative L2 and cosine distance on the CPU audit's fixed tensor samples, and agreement between validation flags and the frozen rule of six or more compile failures out of 24 catalog prompts. The overall contrast uses the stratified paired item bootstrap versus the same-base independent split2-t50 control. The historical controls do not share the 24-row holdout.

Kuma scratch root is `/scratch/bche/cs433-soup-collapse-0d48585-w51d`; scored checkpoints publish in the original weight-averaging archive with SHA-256 receipts.

Array `5268818_[0-11%6]` was accepted after CPU preflight compiled both optimizer-fork adapters against the frozen trainer, verified the two base hashes and model ledgers, and froze **24 prompts with 24 excluded rows**. Each task requests one L40S with a 95-minute limit. The original collapse diagnostics remain queued as `5268627`.

```bash
ssh kuma 'bash /scratch/bche/cs433-soup-collapse-0d48585-w51d/runner/collect.sh'
```
