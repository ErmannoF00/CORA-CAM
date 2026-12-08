"""Capture and verify teacher-forced causal GPT-2 attention tensors."""

import argparse
import hashlib
from pathlib import Path

import numpy as np


def verify_attention(q, k, positions, native):
    errors = []
    for pos in positions:
        scores = k[:pos + 1].astype(np.float64) @ q[pos].astype(np.float64)
        scores /= np.sqrt(q.shape[1])
        weights = np.exp(scores - scores.max())
        weights /= weights.sum()
        reference = native[pos, :pos + 1]
        np.testing.assert_allclose(weights, reference, atol=1e-5, rtol=1e-4)
        errors.append(float(np.max(np.abs(weights - reference))))
    return max(errors)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default='gpt2')
    p.add_argument('--revision')
    p.add_argument('--text', required=True, type=Path)
    p.add_argument('--out', default='results/gpt2.npz', type=Path)
    p.add_argument('--layer', type=int, default=0)
    p.add_argument('--head', type=int, default=0)
    p.add_argument('--queries', type=int, default=8)
    p.add_argument('--max-tokens', type=int, default=1024)
    p.add_argument('--local-only', action='store_true')
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    if min(a.queries, a.max_tokens, a.threads) < 1:
        p.error('queries, max-tokens and threads must be positive')

    import torch
    from transformers import AutoTokenizer, GPT2LMHeadModel

    torch.set_num_threads(a.threads)
    options = dict(local_files_only=a.local_only, revision=a.revision)
    tokenizer = AutoTokenizer.from_pretrained(a.model, **options)
    model = GPT2LMHeadModel.from_pretrained(
        a.model, attn_implementation='eager', **options
    ).eval()
    config = model.config
    if not (0 <= a.layer < config.n_layer and 0 <= a.head < config.n_head):
        p.error('layer/head outside model range')
    if not config.scale_attn_weights or config.scale_attn_by_inverse_layer_idx:
        p.error('nonstandard attention scaling is unsupported')
    raw = a.text.read_bytes()
    ids = tokenizer(raw.decode('utf-8'), return_tensors='pt', truncation=True,
                    max_length=min(a.max_tokens, config.n_positions))['input_ids']
    n = ids.shape[1]
    if n < 2:
        raise ValueError('text must produce at least two tokens')
    captured = []

    def hook(_module, _inputs, output):
        captured.append(output.detach().cpu())

    handle = model.transformer.h[a.layer].attn.c_attn.register_forward_hook(hook)
    try:
        with torch.no_grad():
            outputs = model(ids, use_cache=False, output_attentions=True)
    finally:
        handle.remove()
    if len(captured) != 1 or outputs.attentions[a.layer] is None:
        raise RuntimeError('missing QKV or native attention tensor')
    h, d = config.n_head, config.n_embd // config.n_head
    q, k, v = [x.reshape(n, h, d)[:, a.head, :].numpy().astype(np.float32)
               for x in captured[0].chunk(3, dim=-1)]
    positions = np.arange(max(0, n - a.queries), n)
    native = outputs.attentions[a.layer][0, a.head].detach().cpu().numpy()
    error = verify_attention(q, k, positions, native)
    ks = np.zeros((len(positions), n, d), np.float32)
    vs = ks.copy()
    for i, pos in enumerate(positions):
        ks[i, :pos + 1] = k[:pos + 1]
        vs[i, :pos + 1] = v[:pos + 1]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, q=q[positions], k=ks, v=vs, lengths=positions + 1,
                        model=a.model, layer=a.layer, head=a.head, positions=positions,
                        input_ids=ids.numpy(), text_sha256=hashlib.sha256(raw).hexdigest(),
                        revision=getattr(config, '_commit_hash', None) or a.revision or 'unknown',
                        native_max_error=error)
    print(f'{a.out}: {len(positions)} queries, {n} tokens; native max error={error:.3g}')


if __name__ == '__main__':
    main()
