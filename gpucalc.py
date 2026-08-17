import argparse
import json
import math

from huggingface_hub import HfApi, hf_hub_download


DTYPE_BYTES = {
    "fp32": 4,
    "fp16": 2,
    "bf16": 2,
    "fp8": 1,
    "int8": 1,
    "int4": 0.5,
}


GPUS = {
    "H100-80GB": 80,
    "H200-141GB": 141,
    "A100-80GB": 80,
    "L40S-48GB": 48,
}


def load_hf_config(model_id: str) -> dict:
    """
    Download only config.json from the Hugging Face model repository.
    """
    config_path = hf_hub_download(
        repo_id=model_id,
        filename="config.json",
    )

    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_architecture(config: dict) -> dict:
    """
    Extract architecture fields needed for inference memory estimation.
    """

    required_fields = [
        "num_hidden_layers",
        "hidden_size",
        "num_attention_heads",
    ]

    missing = [
        field
        for field in required_fields
        if field not in config
    ]

    if missing:
        raise ValueError(
            f"Unsupported model config. Missing fields: {missing}"
        )

    attention_heads = config["num_attention_heads"]

    # If num_key_value_heads is absent, assume standard MHA.
    kv_heads = config.get(
        "num_key_value_heads",
        attention_heads,
    )

    return {
        "layers": config["num_hidden_layers"],
        "hidden_size": config["hidden_size"],
        "attention_heads": attention_heads,
        "kv_heads": kv_heads,
        "max_position_embeddings": config.get(
            "max_position_embeddings"
        ),
        "model_type": config.get(
            "model_type",
            "unknown",
        ),
        "torch_dtype": config.get(
            "torch_dtype"
        ),
    }


def get_parameter_count(model_id: str) -> int | None:
    """
    Get total parameter count from Hugging Face SafeTensors metadata.

    This avoids downloading the model weights.
    """
    api = HfApi()

    info = api.model_info(
        model_id,
        expand=["safetensors"],
    )

    if not info.safetensors:
        return None

    parameters = info.safetensors.parameters

    if not parameters:
        return None

    return sum(parameters.values())


def attention_type(
    attention_heads: int,
    kv_heads: int,
) -> str:
    """
    Identify the attention architecture.

    MHA:
        Q heads == KV heads

    MQA:
        many Q heads, 1 KV head

    GQA:
        many Q heads, multiple fewer KV heads
    """

    if kv_heads == attention_heads:
        return "MHA"

    if kv_heads == 1:
        return "MQA"

    if 1 < kv_heads < attention_heads:
        return "GQA"

    return "Unknown"


def weight_memory_gb(
    parameter_count: int,
    dtype: str,
) -> float:
    """
    Calculate model weight memory.
    """

    bytes_required = (
        parameter_count
        * DTYPE_BYTES[dtype]
    )

    return bytes_required / 1e9


def kv_cache_memory_bytes(
    layers: int,
    hidden_size: int,
    attention_heads: int,
    kv_heads: int,
    context_length: int,
    concurrency: int,
    dtype: str,
) -> int:
    """
    Calculate total KV cache memory.

    Formula:

    KV bytes =
        2
        × layers
        × KV heads
        × head dimension
        × context length
        × concurrency
        × bytes per element

    The factor of 2 represents Key + Value tensors.
    """

    if hidden_size % attention_heads != 0:
        raise ValueError(
            "hidden_size must be divisible by attention_heads"
        )

    head_dim = (
        hidden_size
        // attention_heads
    )

    bytes_required = (
        2
        * layers
        * kv_heads
        * head_dim
        * context_length
        * concurrency
        * DTYPE_BYTES[dtype]
    )

    return int(bytes_required)


def bytes_to_gb(value: float) -> float:
    return value / 1e9


def bytes_to_gib(value: float) -> float:
    return value / (1024 ** 3)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Estimate GPU VRAM requirements for "
            "Hugging Face decoder-only LLMs"
        )
    )

    parser.add_argument(
        "model",
        help=(
            "Hugging Face model ID, for example "
            "mistralai/Mistral-7B-v0.1"
        ),
    )

    parser.add_argument(
        "--context",
        type=int,
        default=8192,
        help="Context length in tokens",
    )

    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Number of concurrent sequences",
    )

    parser.add_argument(
        "--dtype",
        choices=DTYPE_BYTES.keys(),
        default="bf16",
        help="Weight and KV-cache precision",
    )

    parser.add_argument(
        "--overhead",
        type=float,
        default=0.10,
        help=(
            "Estimated runtime overhead as a fraction. "
            "Default: 0.10"
        ),
    )

    args = parser.parse_args()

    print(
        f"\nLoading model metadata: {args.model}"
    )

    config = load_hf_config(
        args.model
    )

    arch = extract_architecture(
        config
    )

    parameter_count = get_parameter_count(
        args.model
    )

    if parameter_count is None:
        raise RuntimeError(
            "Unable to determine parameter count "
            "from Hugging Face SafeTensors metadata."
        )

    if args.context <= 0:
        raise ValueError(
            "Context length must be greater than zero."
        )

    if args.concurrency <= 0:
        raise ValueError(
            "Concurrency must be greater than zero."
        )

    if args.overhead < 0:
        raise ValueError(
            "Overhead cannot be negative."
        )

    head_dim = (
        arch["hidden_size"]
        // arch["attention_heads"]
    )

    attn_type = attention_type(
        arch["attention_heads"],
        arch["kv_heads"],
    )

    weights_gb = weight_memory_gb(
        parameter_count,
        args.dtype,
    )

    kv_total_bytes = kv_cache_memory_bytes(
        layers=arch["layers"],
        hidden_size=arch["hidden_size"],
        attention_heads=arch["attention_heads"],
        kv_heads=arch["kv_heads"],
        context_length=args.context,
        concurrency=args.concurrency,
        dtype=args.dtype,
    )

    kv_total_gb = bytes_to_gb(
        kv_total_bytes
    )

    kv_per_token_bytes = (
        2
        * arch["layers"]
        * arch["kv_heads"]
        * head_dim
        * DTYPE_BYTES[args.dtype]
    )

    kv_per_request_bytes = (
        kv_per_token_bytes
        * args.context
    )

    base_memory_gb = (
        weights_gb
        + kv_total_gb
    )

    overhead_gb = (
        base_memory_gb
        * args.overhead
    )

    total_gb = (
        base_memory_gb
        + overhead_gb
    )

    params_billion = (
        parameter_count / 1e9
    )

    print(
        "\n=== Model Architecture ==="
    )

    print(
        f"Model:             {args.model}"
    )

    print(
        f"Model type:        {arch['model_type']}"
    )

    print(
        f"Parameters:        {params_billion:.2f} B"
    )

    print(
        f"Layers:            {arch['layers']}"
    )

    print(
        f"Hidden size:       {arch['hidden_size']}"
    )

    print(
        f"Attention heads:   {arch['attention_heads']}"
    )

    print(
        f"KV heads:          {arch['kv_heads']}"
    )

    print(
        f"Head dimension:    {head_dim}"
    )

    print(
        f"Attention type:    {attn_type}"
    )

    if arch["torch_dtype"]:
        print(
            f"Config dtype:      {arch['torch_dtype']}"
        )

    if arch["max_position_embeddings"]:
        print(
            f"Max context:       "
            f"{arch['max_position_embeddings']}"
        )

    print(
        "\n=== Inference Configuration ==="
    )

    print(
        f"Context:           {args.context}"
    )

    print(
        f"Concurrency:       {args.concurrency}"
    )

    print(
        f"Precision:         {args.dtype}"
    )

    print(
        f"Bytes / element:   "
        f"{DTYPE_BYTES[args.dtype]}"
    )

    print(
        "\n=== KV Cache Derivation ==="
    )

    print(
        "Formula:"
    )

    print(
        "2 × layers × KV_heads × head_dim "
        "× tokens × concurrency × bytes"
    )

    print()

    print(
        f"2 × {arch['layers']} "
        f"× {arch['kv_heads']} "
        f"× {head_dim} "
        f"× {args.context} "
        f"× {args.concurrency} "
        f"× {DTYPE_BYTES[args.dtype]}"
    )

    print()

    print(
        f"KV per token:      "
        f"{kv_per_token_bytes / 1024:.2f} KiB"
    )

    print(
        f"KV per request:    "
        f"{bytes_to_gb(kv_per_request_bytes):.2f} GB"
    )

    print(
        f"KV total:          "
        f"{kv_total_gb:.2f} GB"
    )

    print(
        f"KV total (GiB):    "
        f"{bytes_to_gib(kv_total_bytes):.2f} GiB"
    )

    print(
        "\n=== GPU Memory Estimate ==="
    )

    print(
        f"Weights:           {weights_gb:8.2f} GB"
    )

    print(
        f"KV Cache:          {kv_total_gb:8.2f} GB"
    )

    print(
        f"Runtime overhead:  {overhead_gb:8.2f} GB"
    )

    print(
        "-" * 38
    )

    print(
        f"Estimated VRAM:    {total_gb:8.2f} GB"
    )

    print(
        "\n=== GPU Requirements ==="
    )

    for gpu, memory_gb in GPUS.items():

        count = math.ceil(
            total_gb / memory_gb
        )

        total_capacity = (
            count * memory_gb
        )

        utilization = (
            total_gb
            / total_capacity
            * 100
        )

        headroom = (
            total_capacity
            - total_gb
        )

        print(
            f"{gpu:<12}: "
            f"{count} GPU(s), "
            f"{utilization:5.1f}% used, "
            f"{headroom:6.1f} GB headroom"
        )


if __name__ == "__main__":
    main()