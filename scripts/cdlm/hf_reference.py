"""Official Hugging Face Sigma checkpoint loader for AIPerf."""

import json

SAMPLER = {
    "steps": 32,
    "block_length": 32,
    "sampler": "ddim",
    "time_schedule": "edm_sigma",
    "guidance_scale": 3.0,
    "score_temp": 0.3,
    "last_step_sampling": "argmax",
}


class HuggingFace:
    def __init__(self, model_path):
        import torch
        from safetensors import safe_open
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        self.torch = torch
        if torch.cuda.device_count() != 1:
            raise ValueError("Expected one visible GPU")
        opts = {"trust_remote_code": True, "local_files_only": True}
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, **opts)
        cfg = AutoConfig.from_pretrained(model_path, **opts)
        cfg.schedule_parameterization = "projected_bernstein"
        cfg.schedule_degree = 32
        model, diagnostics = AutoModel.from_pretrained(
            model_path,
            config=cfg,
            dtype=torch.bfloat16,
            output_loading_info=True,
            **opts,
        )
        bad = {key: list(value) for key, value in diagnostics.items() if value}
        if bad:
            raise ValueError(f"Checkpoint loading diagnostics: {bad}")
        names = ("noise_schedule.increment_values", "gamma_bounds.endpoint_values")
        index = json.loads((model_path / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        for name in names:
            with safe_open(
                model_path / index[name], framework="pt", device="cpu"
            ) as shard:
                expected = shard.get_tensor(name)
            parameter = model.get_parameter(name)
            if not torch.equal(parameter.detach(), expected.to(parameter.dtype)):
                raise ValueError(f"Invalid schedule tensor: {name}")
            # Keep the checkpoint schedule precision, independent of backbone dtype.
            parameter.data = expected
        model.encoder.rotary_emb = type(model.encoder.rotary_emb)(cfg)
        if not torch.isfinite(model.encoder.rotary_emb.inv_freq).all():
            raise ValueError("Nonfinite derived RoPE frequencies")
        self.model = model.to("cuda").eval()
        self.info = {
            "loading": "strict",
            "schedule": cfg.schedule_parameterization,
            "attention": "PyTorch scaled_dot_product_attention (automatic kernel dispatch)",
            "cache": "Official request-local clean KV cache; left padding with validity mask",
            "rng": "One independent CUDA generator per row; seed matched, stream differs from native block-derived RNG",
            "model_dtype": str(model.encoder.layers[0].self_attn.q_proj.weight.dtype)
            if hasattr(model.encoder.layers[0], "self_attn")
            else str(model.dtype),
        }
