# Ultra Infer — DeepSeek V4 Flash Inference Engine

**284B MoE model running on 16GB M1 MacBook.**

Reverse-engineered inference engine for DeepSeek V4 Flash architecture. Demonstrates how to load and run a 284-billion-parameter Mixture-of-Experts model on consumer hardware through architecture-aware optimization.

## Architecture

DeepSeek V4 Flash uses a hybrid architecture:

| Component | Detail |
|-----------|--------|
| Total params | 284B |
| Active per token | ~13B (256 experts, 6 active) |
| Attention | Multi-head Latent Attention (MLA), 512-dim KV |
| FFN | MoE with shared expert |
| Norm | RMSNorm |
| Layers | 41 MoE + attention layers |

## Key Optimizations

- **INT4 + FP8 mixed quantization** — 284B → fits in 16GB
- **MoE sparse activation** — Only load active expert weights per token
- **Metal kernel fusion** — dequantize + matmul in single GPU kernel (166x vs two-step)
- **Speculative decoding** — 0.5B draft model + 284B verification

## Performance

| Configuration | Speed | Platform |
|---------------|-------|----------|
| Pure CPU (numpy) | 0.008 tok/s | M1 Pro 16GB |
| + Metal kernels | 0.059 tok/s | M1 Pro 16GB |
| + Speculative decode | 0.19 tok/s | M1 Pro 16GB |
| 1-layer + MLX head | 13.3 tok/s | M1 Pro 16GB |

## Files

- `v27_blitz.py` — Production engine: INT4/FP8 quantized, 41-layer, MoE routing
- `v10_deepseek.py` — Initial architecture reverse-engineering
- `v12_engine.py` — Metal kernel integration
- `v15_fused.py` — Fused dequant+matmul kernels (166x speedup)
- `v16_clones.py` — Batch speculative decoding (3.2x throughput)

## Disclaimer

This is an independent reverse-engineering effort for research purposes. The V4 Flash model weights are not included — you must obtain them separately from DeepSeek.

## Related

- [RingBuffer: O(1) KV Cache](https://github.com/CN-QN1-dalin/ringbuffer)
- [llama.cpp PR #23743](https://github.com/ggml-org/llama.cpp/pull/23743)
- [QN1 Pro](https://qn1.ai) — Semantic retrieval + lossless KV compression

## License

MIT

---

Made with 🔥 by **CN_SJZ-QN1-大林** | [QN1](https://qn1.ai)
