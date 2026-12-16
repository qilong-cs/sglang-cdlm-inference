# Towards Super-fast Serving of Continuous Diffusion Language Models

**Bringing SIGMA to SGLang**

[Technical Blog](https://qilong-cs.github.io/sglang-cdlm-inference-blog/) · [Code](https://github.com/qilong-cs/sglang-cdlm-inference) · [Original SIGMA Paper](https://arxiv.org/abs/2610.02665)

Continuous Diffusion Language Models generate text by denoising continuous
representations in blocks. This repository adds two native SIGMA decoding
paths to SGLang.

- **Diffusion-Only Decoding** uses DDIM or DDPM, diffusion-aware KV cache
  management, Intra-Request Optimization, and Inter-Request Optimization
  through continuous batching. Eligible shapes use CUDA Graphs.
- **Self-Speculative Decoding** uses diffusion drafts and autoregressive
  verification. It retains verified-prefix KV, can fuse the bonus token
  with the next draft, and supports batched draft and verifier CUDA Graphs.

## Supported models

| Checkpoint | Documented decoding path | Validation |
| --- | --- | --- |
| Nemotron-Labs-Sigma-3B | Diffusion-Only | Native A100 smoke |
| Nemotron-Labs-Sigma-3B-instruct | Diffusion-Only | A100 inference and performance measurements |
| Nemotron-Labs-Sigma-distill-spec-3B | Self-Speculative | H200 performance reported in the release results |

See the [model guide](docs/cdlm-models.md) for exact revisions and constraints.

## Performance highlights

| Decoding mode | Workload | Metric | Speedup |
| --- | --- | --- | ---: |
| Diffusion-Only | Synthetic | Single-request E2E latency | 4.70× |
| Diffusion-Only | ShareGPT | Peak output throughput | 3.20× |
| Self-Speculative | Synthetic | Output throughput | 9.33× |
| Self-Speculative | ShareGPT | Output throughput | 9.84× |

The Diffusion-Only results use Instruct, A100 80 GB, BF16 and DDIM-8.
Latency compares HF-1 with Intra-only B=1 at concurrency 1. Throughput
compares HF-8 with Combined B=8 at concurrency 32. Each cell uses three runs.

The Self-Speculative figures use the distilled checkpoint, H200, BF16 and
client concurrency 32, with HF batch size 1 and SGLang maximum batch size 4.
The supplied protocol specifies 64 timed requests per workload and backend
and seed 17. The two studies use different models, hardware and baselines.
See the [benchmark guide](scripts/cdlm/README.md) for methodology, figures,
reproduction commands and available evidence.

## Getting started

1. Install the prebuilt wheel from [GitHub Releases](https://github.com/qilong-cs/sglang-cdlm-inference/releases) and verify a native request.
   [Installation guide](docs/cdlm-installation.md)
2. Run Base text completion, then switch to Instruct chat.
   [Diffusion-Only Quick Start](docs/cdlm-models.md#diffusion-only-decoding)
3. Serve the distilled checkpoint with Self-Speculative Decoding.
   [Self-Speculative Quick Start](docs/cdlm-models.md#self-speculative-decoding)
4. Reproduce the measurements or verify changes from source.
   [Benchmarks](scripts/cdlm/README.md) · [Developer testing](docs/cdlm-testing.md)

## Documentation

| Topic | Guide |
| --- | --- |
| Installation and setup | [Installation](docs/cdlm-installation.md) |
| Models and both decoding modes | [Model and inference guide](docs/cdlm-models.md) |
| Benchmarks and figures | [Benchmark reproduction](scripts/cdlm/README.md) |
| Generation quality | [Standalone evaluation](scripts/cdlm/README.md#standalone-evaluation) |
| Generation demo | [Trace reproduction](scripts/cdlm/demo/README.md) |
| Testing and troubleshooting | [Testing guide](docs/cdlm-testing.md) |

## Citation

```bibtex
@misc{dive_sigma_sglang_2026,
  title  = {{Towards Super-fast Serving of Continuous Diffusion Language Models}},
  author = {Wang, Qilong and Parashar, Shubham and Yu, Wendi and Chagi, Atharv and Kalathil, Dileep and Ji, Shuiwang},
  year   = {2026},
  url    = {https://qilong-cs.github.io/sglang-cdlm-inference-blog/}
}
```

## License

This project builds on [SGLang](https://github.com/sgl-project/sglang) and
retains its [Apache 2.0 license](LICENSE) and notices. NVIDIA checkpoints,
datasets and third-party assets are subject to their respective terms.
