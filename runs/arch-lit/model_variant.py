"""Render the W47 study GPT variants from frozen nanochat/gpt.py."""

import argparse
import importlib.util
from pathlib import Path
import sys

ARMS = ("w2", "gated-attn", "canon", "bigram-hash")

CANON_HELPER = '''
class CanonLayer(nn.Module):
    """Causal depthwise 1D convolution (kernel=4) with residual connection."""

    def __init__(self, dim, kernel_size=4):
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size
        self.weight = nn.Parameter(torch.empty(dim, kernel_size))

    def forward(self, x, prev_hist=None):
        B, T, C = x.shape
        k_prev = self.kernel_size - 1
        if prev_hist is None:
            prev_hist = torch.zeros(B, k_prev, C, device=x.device, dtype=x.dtype)
        x_cat = torch.cat([prev_hist, x], dim=1)
        w = self.weight.t().contiguous().to(dtype=x.dtype)
        # Fixed-order shifted multiply-add so T>1 prefill and T=1 decode are bit-identical.
        conv = x_cat[:, :T] * w[0]
        conv = conv + x_cat[:, 1:T + 1] * w[1]
        conv = conv + x_cat[:, 2:T + 2] * w[2]
        conv = conv + x * w[3]
        next_hist = x_cat[:, -k_prev:]
        return x + conv, next_hist
'''


def render(source, default):
    if default not in ARMS:
        raise ValueError(default)
    replacements = {
        '    window_pattern: str = "SSSL"':
            f'    window_pattern: str = "SSSL"\n    architecture: str = {default!r}',
        'def has_ve(layer_idx, n_layer):':
            CANON_HELPER + '\ndef has_ve(layer_idx, n_layer):',
        '        self.ve_gate = Linear(self.ve_gate_channels, self.n_kv_head, bias=False) if has_ve(layer_idx, config.n_layer) else None':
            '        self.ve_gate = Linear(self.ve_gate_channels, self.n_kv_head, bias=False) if has_ve(layer_idx, config.n_layer) else None\n'
            '        self.c_gate = Linear(self.n_embd, self.n_embd, bias=False) if config.architecture == "gated-attn" else None\n'
            '        qkv_dim = (self.n_head + 2 * self.n_kv_head) * self.head_dim\n'
            '        self.canon_b = CanonLayer(qkv_dim) if config.architecture == "canon" else None',
        '    def forward(self, x, ve, cos_sin, window_size, kv_cache):\n        B, T, C = x.size()':
            '    def forward(self, x, ve, cos_sin, window_size, kv_cache, prev_b=None):\n        B, T, C = x.size()',
        '        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)\n'
        '        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)\n'
        '        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)':
            '        q_lin = self.c_q(x)\n'
            '        k_lin = self.c_k(x)\n'
            '        v_lin = self.c_v(x)\n'
            '        next_b = None\n'
            '        if self.canon_b is not None:\n'
            '            q_dim, kv_dim = self.n_head * self.head_dim, self.n_kv_head * self.head_dim\n'
            '            qkv, next_b = self.canon_b(torch.cat([q_lin, k_lin, v_lin], dim=-1), prev_b)\n'
            '            q_lin, k_lin, v_lin = qkv.split([q_dim, kv_dim, kv_dim], dim=-1)\n'
            '        q = q_lin.view(B, T, self.n_head, self.head_dim)\n'
            '        k = k_lin.view(B, T, self.n_kv_head, self.head_dim)\n'
            '        v = v_lin.view(B, T, self.n_kv_head, self.head_dim)',
        '        # Re-assemble the heads and project back to residual stream\n'
        '        y = y.contiguous().view(B, T, -1)\n'
        '        y = self.c_proj(y)\n'
        '        return y':
            '        # Re-assemble the heads and project back to residual stream\n'
            '        if self.c_gate is not None:\n'
            '            y = y * torch.sigmoid(self.c_gate(x).view(B, T, self.n_head, self.head_dim))\n'
            '        y = y.contiguous().view(B, T, -1)\n'
            '        y = self.c_proj(y)\n'
            '        return y, next_b',
        'class MLP(nn.Module):\n'
        '    def __init__(self, config):\n'
        '        super().__init__()\n'
        '        self.c_fc = Linear(config.n_embd, 4 * config.n_embd, bias=False)\n'
        '        self.c_proj = Linear(4 * config.n_embd, config.n_embd, bias=False)\n'
        '\n'
        '    def forward(self, x):\n'
        '        x = self.c_fc(x)\n'
        '        x = F.relu(x).square()\n'
        '        x = self.c_proj(x)\n'
        '        return x':
            'class MLP(nn.Module):\n'
            '    def __init__(self, config):\n'
            '        super().__init__()\n'
            '        self.c_fc = Linear(config.n_embd, 4 * config.n_embd, bias=False)\n'
            '        self.c_proj = Linear(4 * config.n_embd, config.n_embd, bias=False)\n'
            '        self.canon_d = CanonLayer(4 * config.n_embd) if config.architecture == "canon" else None\n'
            '\n'
            '    def forward(self, x, prev_d=None):\n'
            '        x = self.c_fc(x)\n'
            '        next_d = None\n'
            '        if self.canon_d is not None:\n'
            '            x, next_d = self.canon_d(x, prev_d)\n'
            '        x = F.relu(x).square()\n'
            '        x = self.c_proj(x)\n'
            '        return x, next_d',
        'class Block(nn.Module):\n'
        '    def __init__(self, config, layer_idx):\n'
        '        super().__init__()\n'
        '        self.attn = CausalSelfAttention(config, layer_idx)\n'
        '        self.mlp = MLP(config)\n'
        '\n'
        '    def forward(self, x, ve, cos_sin, window_size, kv_cache):\n'
        '        x = x + self.attn(norm(x), ve, cos_sin, window_size, kv_cache)\n'
        '        x = x + self.mlp(norm(x))\n'
        '        return x':
            'class Block(nn.Module):\n'
            '    def __init__(self, config, layer_idx):\n'
            '        super().__init__()\n'
            '        self.attn = CausalSelfAttention(config, layer_idx)\n'
            '        self.mlp = MLP(config)\n'
            '        self.canon_a = CanonLayer(config.n_embd) if config.architecture == "canon" else None\n'
            '        self.canon_c = CanonLayer(config.n_embd) if config.architecture == "canon" else None\n'
            '\n'
            '    def forward(self, x, ve, cos_sin, window_size, kv_cache, prev_hist=None):\n'
            '        prev_a, prev_b, prev_c, prev_d = prev_hist if prev_hist is not None else (None, None, None, None)\n'
            '        x_attn = norm(x)\n'
            '        next_a = None\n'
            '        if self.canon_a is not None:\n'
            '            x_attn, next_a = self.canon_a(x_attn, prev_a)\n'
            '        attn_out, next_b = self.attn(x_attn, ve, cos_sin, window_size, kv_cache, prev_b=prev_b)\n'
            '        x = x + attn_out\n'
            '        x_mlp = norm(x)\n'
            '        next_c = None\n'
            '        if self.canon_c is not None:\n'
            '            x_mlp, next_c = self.canon_c(x_mlp, prev_c)\n'
            '        mlp_out, next_d = self.mlp(x_mlp, prev_d=prev_d)\n'
            '        x = x + mlp_out\n'
            '        return x, (next_a, next_b, next_c, next_d)',
        '        self.config = config':
            '        self.config = config\n'
            f'        if config.architecture not in {ARMS!r}:\n'
            '            raise ValueError(config.architecture)',
        '        self.value_embeds = nn.ModuleDict({str(i): nn.Embedding(padded_vocab_size, kv_dim) for i in range(config.n_layer) if has_ve(i, config.n_layer)})':
            '        self.value_embeds = nn.ModuleDict({str(i): nn.Embedding(padded_vocab_size, kv_dim) for i in range(config.n_layer) if has_ve(i, config.n_layer)})\n'
            '        self.bigram_k = 5 * padded_vocab_size if config.architecture == "bigram-hash" else 0\n'
            '        if config.architecture == "bigram-hash":\n'
            '            assert config.vocab_size <= 65536, "2-byte bf16 token encoding requires vocab_size <= 65536"\n'
            '            self.bigram_wte = nn.Embedding(self.bigram_k, config.n_embd)\n'
            '        else:\n'
            '            self.bigram_wte = None',
        '        # Gate weights init with small positive values so gates start slightly above neutral\n'
        '        for block in self.transformer.h:\n'
        '            if block.attn.ve_gate is not None:\n'
        '                torch.nn.init.uniform_(block.attn.ve_gate.weight, 0.0, 0.02)':
            '        # Gate weights init with small positive values so gates start slightly above neutral\n'
            '        for block in self.transformer.h:\n'
            '            if block.attn.ve_gate is not None:\n'
            '                torch.nn.init.uniform_(block.attn.ve_gate.weight, 0.0, 0.02)\n'
            '            if block.attn.c_gate is not None:\n'
            '                torch.nn.init.uniform_(block.attn.c_gate.weight, -s, s)\n'
            '        for m in self.transformer.h.modules():\n'
            '            if isinstance(m, CanonLayer):\n'
            '                torch.nn.init.uniform_(m.weight, -0.5, 0.5)\n'
            '        if self.bigram_wte is not None:\n'
            '            torch.nn.init.normal_(self.bigram_wte.weight, mean=0.0, std=0.02)',
        '        if COMPUTE_DTYPE != torch.float16:\n'
        '            self.transformer.wte.to(dtype=COMPUTE_DTYPE)\n'
        '            for ve in self.value_embeds.values():\n'
        '                ve.to(dtype=COMPUTE_DTYPE)':
            '        if COMPUTE_DTYPE != torch.float16:\n'
            '            self.transformer.wte.to(dtype=COMPUTE_DTYPE)\n'
            '            for ve in self.value_embeds.values():\n'
            '                ve.to(dtype=COMPUTE_DTYPE)\n'
            '            if self.bigram_wte is not None:\n'
            '                self.bigram_wte.to(dtype=COMPUTE_DTYPE)',
        '        num_flops_per_token = 6 * self.num_matmul_params() + attn_flops':
            '        num_flops_per_token = 6 * (self.num_matmul_params() + self.num_conv_params()) + attn_flops',
        '    def num_matmul_params(self):\n'
        '        """\n'
        '        The number of parameters that participate in matmuls with the token stream,\n'
        '        i.e. contribute 2 FLOPs/param to the forward pass. Counted structurally: every\n'
        '        matmul in this model goes through the Linear class, while non-matmul params\n'
        '        (embeddings = lookups, per-layer scalars) are nn.Embedding or raw Parameters.\n'
        '        """\n'
        '        matmul_params = sum(m.weight.numel() for m in self.modules() if isinstance(m, Linear))\n'
        '        return matmul_params':
            '    def num_matmul_params(self):\n'
            '        """\n'
            '        The number of parameters that participate in matmuls with the token stream,\n'
            '        i.e. contribute 2 FLOPs/param to the forward pass. Counted structurally: every\n'
            '        matmul in this model goes through the Linear class, while non-matmul params\n'
            '        (embeddings = lookups, per-layer scalars) are nn.Embedding or raw Parameters.\n'
            '        """\n'
            '        matmul_params = sum(m.weight.numel() for m in self.modules() if isinstance(m, Linear))\n'
            '        return matmul_params\n'
            '\n'
            '    def num_conv_params(self):\n'
            '        """Depthwise Canon convolution parameters (each contributes 2 FLOPs/token fwd, 6 fwd+bwd)."""\n'
            '        return sum(m.weight.numel() for m in self.modules() if isinstance(m, CanonLayer))',
        '        decode_flops = 2 * self.num_matmul_params() + attn_flops':
            '        decode_flops = 2 * (self.num_matmul_params() + self.num_conv_params()) + attn_flops',
        '        prefill_flops = 2 * self.num_matmul_params() * num_tokens + attn_flops':
            '        prefill_flops = 2 * (self.num_matmul_params() + self.num_conv_params()) * num_tokens + attn_flops',
        '        wte = sum(p.numel() for p in self.transformer.wte.parameters())\n'
        '        value_embeds = sum(p.numel() for p in self.value_embeds.parameters())\n'
        '        lm_head = sum(p.numel() for p in self.lm_head.parameters())\n'
        '        transformer_matrices = sum(p.numel() for p in self.transformer.h.parameters())\n'
        '        scalars = self.resid_lambdas.numel() + self.x0_lambdas.numel() + self.smear_gate.weight.numel() + self.smear_lambda.numel() + self.backout_lambda.numel()\n'
        '        total = wte + value_embeds + lm_head + transformer_matrices + scalars\n'
        '        assert total == sum(p.numel() for p in self.parameters()), "Parameter count mismatch"\n'
        '        return {\n'
        '            \'wte\': wte,\n'
        '            \'value_embeds\': value_embeds,\n'
        '            \'lm_head\': lm_head,\n'
        '            \'transformer_matrices\': transformer_matrices,\n'
        '            \'scalars\': scalars,\n'
        '            \'total\': total,\n'
        '        }':
            '        wte = sum(p.numel() for p in self.transformer.wte.parameters())\n'
            '        bigram_embeds = sum(p.numel() for p in self.bigram_wte.parameters()) if self.bigram_wte is not None else 0\n'
            '        value_embeds = sum(p.numel() for p in self.value_embeds.parameters())\n'
            '        lm_head = sum(p.numel() for p in self.lm_head.parameters())\n'
            '        transformer_matrices = sum(p.numel() for p in self.transformer.h.parameters())\n'
            '        scalars = self.resid_lambdas.numel() + self.x0_lambdas.numel() + self.smear_gate.weight.numel() + self.smear_lambda.numel() + self.backout_lambda.numel()\n'
            '        total = wte + bigram_embeds + value_embeds + lm_head + transformer_matrices + scalars\n'
            '        assert total == sum(p.numel() for p in self.parameters()), "Parameter count mismatch"\n'
            '        return {\n'
            '            \'wte\': wte,\n'
            '            \'bigram_embeds\': bigram_embeds,\n'
            '            \'value_embeds\': value_embeds,\n'
            '            \'lm_head\': lm_head,\n'
            '            \'transformer_matrices\': transformer_matrices,\n'
            '            \'scalars\': scalars,\n'
            '            \'total\': total,\n'
            '        }',
        '        matrix_params = list(self.transformer.h.parameters())\n'
        '        value_embeds_params = list(self.value_embeds.parameters())\n'
        '        embedding_params = list(self.transformer.wte.parameters())\n'
        '        lm_head_params = list(self.lm_head.parameters())\n'
        '        resid_params = [self.resid_lambdas]\n'
        '        x0_params = [self.x0_lambdas]\n'
        '        smear_params = [self.smear_gate.weight, self.smear_lambda, self.backout_lambda]\n'
        '        assert len(list(self.parameters())) == len(matrix_params) + len(embedding_params) + len(lm_head_params) + len(value_embeds_params) + len(resid_params) + len(x0_params) + len(smear_params)':
            '        canon_params = [m.weight for m in self.transformer.h.modules() if isinstance(m, CanonLayer)]\n'
            '        canon_ids = {id(p) for p in canon_params}\n'
            '        matrix_params = [p for p in self.transformer.h.parameters() if id(p) not in canon_ids]\n'
            '        value_embeds_params = list(self.value_embeds.parameters())\n'
            '        embedding_params = list(self.transformer.wte.parameters())\n'
            '        bigram_params = list(self.bigram_wte.parameters()) if self.bigram_wte is not None else []\n'
            '        lm_head_params = list(self.lm_head.parameters())\n'
            '        resid_params = [self.resid_lambdas]\n'
            '        x0_params = [self.x0_lambdas]\n'
            '        smear_params = [self.smear_gate.weight, self.smear_lambda, self.backout_lambda]\n'
            '        assert len(list(self.parameters())) == len(matrix_params) + len(canon_params) + len(embedding_params) + len(bigram_params) + len(lm_head_params) + len(value_embeds_params) + len(resid_params) + len(x0_params) + len(smear_params)',
        '            dict(kind=\'adamw\', params=smear_params, lr=0.2, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0),\n'
        '        ]':
            '            dict(kind=\'adamw\', params=smear_params, lr=0.2, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0),\n'
            '        ]\n'
            '        if bigram_params:\n'
            '            param_groups.append(dict(kind=\'adamw\', params=bigram_params, lr=embedding_lr * dmodel_lr_scale, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.001))\n'
            '        if canon_params:\n'
            '            param_groups.append(dict(kind=\'adamw\', params=canon_params, lr=matrix_lr, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0))',
        '        # Smear: mix previous token\'s embedding into current position (cheap bigram info)\n'
        '        if kv_cache is None:\n'
        '            # Training / naive generate: full sequence available, use fast slice\n'
        '            assert T > 1, "Training forward pass should have T > 1"\n'
        '            gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :24]))\n'
        '            x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)\n'
        '        else:\n'
        '            # KV cache inference: read prev embedding from cache, store current for next step\n'
        '            x_pre_smear = kv_cache.prev_embedding\n'
        '            kv_cache.prev_embedding = x[:, -1:, :]\n'
        '            if T > 1:\n'
        '                # Prefill: apply smear to positions 1+, same as training\n'
        '                gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :24]))\n'
        '                x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)\n'
        '            elif x_pre_smear is not None:\n'
        '                # Decode: single token, use cached prev embedding\n'
        '                gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, :, :24]))\n'
        '                x = x + gate * x_pre_smear\n'
        '\n'
        '        # Forward the trunk of the Transformer\n'
        '        x0 = x  # save initial normalized embedding for x0 residual\n'
        '        n_layer = self.config.n_layer\n'
        '        backout_layer = n_layer // 2  # cache at halfway point\n'
        '        x_backout = None\n'
        '        for i, block in enumerate(self.transformer.h):\n'
        '            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0\n'
        '            ve = self.value_embeds[str(i)](idx).to(x.dtype) if str(i) in self.value_embeds else None\n'
        '            x = block(x, ve, cos_sin, self.window_sizes[i], kv_cache)\n'
        '            if i == backout_layer:\n'
        '                x_backout = x':
            '        C = self.config.n_embd\n'
            '        prev_packed = kv_cache.prev_embedding if kv_cache is not None else None\n'
            '        x_for_smear_cache = x[:, -1:, :]\n'
            '\n'
            '        # Smear: mix previous token\'s embedding into current position (cheap bigram info)\n'
            '        if kv_cache is None:\n'
            '            assert T > 1, "Training forward pass should have T > 1"\n'
            '            gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :24]))\n'
            '            x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)\n'
            '        else:\n'
            '            x_pre_smear = prev_packed[:, :, :C] if prev_packed is not None else None\n'
            '            if T > 1:\n'
            '                gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :24]))\n'
            '                x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)\n'
            '            elif x_pre_smear is not None:\n'
            '                gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, :, :24]))\n'
            '                x = x + gate * x_pre_smear\n'
            '\n'
            '        next_state_parts = [x_for_smear_cache]\n'
            '        if self.bigram_wte is not None:\n'
            '            if kv_cache is None:\n'
            '                prev_tokens = torch.cat([torch.zeros(B, 1, dtype=torch.long, device=idx.device), idx[:, :-1]], dim=1)\n'
            '                bigram_mask = torch.cat([torch.zeros(B, 1, device=idx.device, dtype=x.dtype), torch.ones(B, T - 1, device=idx.device, dtype=x.dtype)], dim=1).unsqueeze(-1)\n'
            '            else:\n'
            '                if prev_packed is None:\n'
            '                    has_prev = torch.zeros(B, 1, device=idx.device, dtype=x.dtype)\n'
            '                    prev0 = torch.zeros(B, 1, dtype=torch.long, device=idx.device)\n'
            '                else:\n'
            '                    has_prev = prev_packed[:, :, C]\n'
            '                    prev0 = prev_packed[:, :, C + 1].long() * 256 + prev_packed[:, :, C + 2].long()\n'
            '                if T == 1:\n'
            '                    prev_tokens = prev0\n'
            '                    bigram_mask = has_prev.unsqueeze(-1)\n'
            '                else:\n'
            '                    prev_tokens = torch.cat([prev0, idx[:, :-1]], dim=1)\n'
            '                    bigram_mask = torch.cat([has_prev, torch.ones(B, T - 1, device=idx.device, dtype=x.dtype)], dim=1).unsqueeze(-1)\n'
            '                last_tok = idx[:, -1:]\n'
            '                next_state_parts.extend([\n'
            '                    torch.ones(B, 1, 1, device=idx.device, dtype=x.dtype),\n'
            '                    (last_tok // 256).unsqueeze(-1).to(x.dtype),\n'
            '                    (last_tok % 256).unsqueeze(-1).to(x.dtype),\n'
            '                ])\n'
            '            hash_keys = ((36313 * idx) ^ (27191 * prev_tokens)) % self.bigram_k\n'
            '            x = x + self.bigram_wte(hash_keys).to(x.dtype) * bigram_mask\n'
            '\n'
            '        canon_hists = None\n'
            '        if self.config.architecture == "canon" and kv_cache is not None and prev_packed is not None:\n'
            '            canon_hists = []\n'
            '            offset = C\n'
            '            for block in self.transformer.h:\n'
            '                dims = (block.canon_a.dim, block.attn.canon_b.dim, block.canon_c.dim, block.mlp.canon_d.dim)\n'
            '                layer_hist = []\n'
            '                for d in dims:\n'
            '                    layer_hist.append(prev_packed[:, :, offset:offset + 3 * d].view(B, 3, d))\n'
            '                    offset += 3 * d\n'
            '                canon_hists.append(tuple(layer_hist))\n'
            '            assert offset == prev_packed.size(-1)\n'
            '\n'
            '        # Forward the trunk of the Transformer\n'
            '        x0 = x  # save initial normalized embedding for x0 residual\n'
            '        n_layer = self.config.n_layer\n'
            '        backout_layer = n_layer // 2  # cache at halfway point\n'
            '        x_backout = None\n'
            '        for i, block in enumerate(self.transformer.h):\n'
            '            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0\n'
            '            ve = self.value_embeds[str(i)](idx).to(x.dtype) if str(i) in self.value_embeds else None\n'
            '            x, next_hist = block(x, ve, cos_sin, self.window_sizes[i], kv_cache, prev_hist=canon_hists[i] if canon_hists is not None else None)\n'
            '            if self.config.architecture == "canon" and kv_cache is not None:\n'
            '                for h in next_hist:\n'
            '                    next_state_parts.append(h.reshape(B, 1, -1))\n'
            '            if i == backout_layer:\n'
            '                x_backout = x\n'
            '        if kv_cache is not None:\n'
            '            kv_cache.prev_embedding = next_state_parts[0] if len(next_state_parts) == 1 else torch.cat(next_state_parts, dim=-1)',
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise ValueError(f"Expected one frozen GPT source anchor for {old!r}")
        source = source.replace(old, new)
    return source


def install(default):
    """Install before the stock trainer or checkpoint loader imports nanochat.gpt."""
    name = "nanochat.gpt"
    if name in sys.modules:
        raise RuntimeError("Install the architecture before importing GPT")
    spec = importlib.util.find_spec(name)
    module = importlib.util.module_from_spec(spec)
    source = render(Path(spec.origin).read_text(encoding="utf-8"), default)
    sys.modules[name] = module
    exec(compile(source, spec.origin, "exec"), module.__dict__)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=ARMS)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    print(render(args.source.read_text(encoding="utf-8"), args.variant), end="")
