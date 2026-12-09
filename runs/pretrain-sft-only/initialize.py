"""Instrument the pinned pretraining entry point for the seed comparison."""

import hashlib
import json
from pathlib import Path
import sys

import torch


def digest_tensors(tensors):
    digest = hashlib.sha256()
    for name, tensor in tensors:
        digest.update(f"{name}:{tensor.dtype}:{tuple(tensor.shape)}\0".encode())
        digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def rng_digest(device):
    states = [("cpu", torch.random.get_rng_state())]
    if device.type == "cuda":
        states.append(("cuda", torch.cuda.get_rng_state(device)))
    return digest_tensors(states)


class InitializationAudit:
    def __init__(self, model, device, rank, seed, output):
        # Preserve the global streams at exactly the point the original seed-42
        # initialization would leave them, including the draws made by init_weights.
        assert torch.initial_seed() == 42
        if device.type == "cuda":
            assert torch.cuda.initial_seed() == 42
        self.rank = rank
        self.output = Path(output)
        self.record = {
            "rank": rank,
            "init_seed": seed,
            "reference_init_seed": 42,
            "seed42_parameters": digest_tensors(model.named_parameters()),
            "reference_post_init_rng": rng_digest(device),
        }

    def initialize(self, model, device):
        # Start from the original parameter dtypes. The reference initializer
        # casts its embeddings to BF16 on L40S and is already past this point.
        assert model.transformer.wte.weight.dtype == torch.float32
        self.record["embedding_dtype_before_init"] = str(model.transformer.wte.weight.dtype)
        cuda_devices = [device.index] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=cuda_devices):
            if cuda_devices:
                torch.cuda.manual_seed(self.record["init_seed"])
            else:
                torch.random.default_generator.manual_seed(self.record["init_seed"])
            model.init_weights()
        self.record["initial_parameters"] = digest_tensors(model.named_parameters())
        self.record["restored_post_init_rng"] = rng_digest(device)
        assert self.record["restored_post_init_rng"] == self.record["reference_post_init_rng"]
        return model

    def keep_reference(self):
        self.record["initial_parameters"] = self.record["seed42_parameters"]
        self.record["restored_post_init_rng"] = self.record["reference_post_init_rng"]

    def before_first_forward(self, model, inputs, targets, data_state):
        parameters = digest_tensors(model.named_parameters())
        assert parameters == self.record["initial_parameters"], "Weights changed before training"
        self.record["first_forward_parameters"] = parameters
        self.record["first_batch"] = digest_tensors((("inputs", inputs), ("targets", targets)))
        self.record["first_batch_data_state"] = data_state
        self.write("initial")

    def after_first_update(self, model):
        parameters = digest_tensors(model.named_parameters())
        assert parameters not in {self.record["initial_parameters"], self.record["seed42_parameters"]}
        self.record["first_update_parameters"] = parameters
        self.write("first-update")

    def write(self, stage):
        path = self.output / f"{stage}-rank{self.rank}.json"
        path.write_text(json.dumps(self.record, indent=2) + "\n", encoding="utf-8")
        print(f"Seed audit {stage}, rank {self.rank}: {self.record['initial_parameters']}", flush=True)


def instrument(source):
    edits = (
        ("args = parser.parse_args()",
         'parser.add_argument("--init-seed", type=int, required=True)\n'
         'parser.add_argument("--init-audit-dir", required=True)\n'
         'args = parser.parse_args()\n'
         'if args.init_seed not in (42, 123):\n'
         '    parser.error("--init-seed must be 42 or 123")\n'
         'if args.init_from is not None or args.resume_from_step != -1 or args.fp8:\n'
         '    parser.error("Seed check requires fresh, non-FP8 initialization")\n'
         'if args.device_type not in {"", "cuda", "cpu"}:\n'
         '    parser.error("Seed check requires CUDA or CPU")'),
        ("user_config = vars(args).copy()",
         'user_config = {key: value for key, value in vars(args).items() if key != "init_audit_dir"}'),
        ("model.init_weights() # 3) All tensors get initialized",
         "model.init_weights() # Original seed-42 initialization and RNG advance\n"
         "initialization_audit = InitializationAudit(model, device, ddp_rank, args.init_seed, args.init_audit_dir)\n"
         "if args.init_seed == 42:\n"
         "    initialization_audit.keep_reference()\n"
         "else:\n"
         "    model = build_model_meta(args.depth).to_empty(device=device)\n"
         "    model = initialization_audit.initialize(model, device)"),
        ("    for micro_step in range(grad_accum_steps):",
         "    if step == 0:\n"
         "        initialization_audit.before_first_forward(orig_model, x, y, dataloader_state_dict)\n"
         "    for micro_step in range(grad_accum_steps):"),
        ("    model.zero_grad(set_to_none=True)",
         "    if step == 0:\n"
         "        initialization_audit.after_first_update(orig_model)\n"
         "    model.zero_grad(set_to_none=True)"),
    )
    for original, replacement in edits:
        if source.count(original) != 1:
            raise ValueError(f"Expected exactly one anchor: {original}")
        source = source.replace(original, replacement)
    return source


if __name__ == "__main__":
    base_train = Path(sys.argv.pop(1))
    code = compile(instrument(base_train.read_text(encoding="utf-8")), str(base_train), "exec")
    exec(code, {"__name__": "__main__", "__file__": str(base_train), "InitializationAudit": InitializationAudit})
