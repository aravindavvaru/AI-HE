# GPUCalc

GPUCalc is a small command-line tool for estimating GPU memory requirements for Hugging Face large language models.

The goal is not only to answer:

**"How many GPUs do I need?"**

The goal is to understand why a model requires that amount of memory.

GPUCalc currently estimates:

* Model weight memory
* KV-cache memory
* Runtime memory overhead
* Minimum GPU count
* GPU memory utilization
* Memory headroom
* Attention architecture: MHA, GQA, or MQA

It retrieves model metadata from Hugging Face without downloading the model weights.

## Why this project exists

LLM inference memory is not just:

```text
parameter count × bytes per parameter
```

A serving system also needs memory for the KV cache, runtime buffers, activations, CUDA kernels, and other runtime structures.

A simplified model is:

```text
Total VRAM
    =
Model Weights
    +
KV Cache
    +
Runtime Overhead
```

GPUCalc currently focuses on these three major components.

## Installation

Python 3.10+ is recommended.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it.

Linux/macOS:

```bash
source .venv/bin/activate
```

Windows:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install huggingface_hub
```

## Usage

Basic example:

```bash
python gpucalc.py mistralai/Mistral-7B-v0.1
```

Specify context length:

```bash
python gpucalc.py \
  mistralai/Mistral-7B-v0.1 \
  --context 32768
```

Specify concurrency:

```bash
python gpucalc.py \
  mistralai/Mistral-7B-v0.1 \
  --context 32768 \
  --concurrency 8
```

Specify precision:

```bash
python gpucalc.py \
  mistralai/Mistral-7B-v0.1 \
  --context 8192 \
  --concurrency 4 \
  --dtype bf16
```

Specify estimated runtime overhead:

```bash
python gpucalc.py \
  mistralai/Mistral-7B-v0.1 \
  --overhead 0.15
```

## Supported precision values

GPUCalc currently supports:

```text
fp32    4 bytes per parameter
fp16    2 bytes per parameter
bf16    2 bytes per parameter
fp8     1 byte per parameter
int8    1 byte per parameter
int4    0.5 byte per parameter
```

These values are simplified memory estimates.

Real quantized model formats may introduce additional metadata, scales, zero-points, padding, and runtime overhead.

## Weight memory

Model weight memory is approximated as:

```text
weight_memory =
    parameter_count
    ×
    bytes_per_parameter
```

For example, a 7-billion-parameter model using BF16 requires approximately:

```text
7 billion × 2 bytes
≈ 14 GB
```

A 70-billion-parameter model using BF16 requires approximately:

```text
70 billion × 2 bytes
≈ 140 GB
```

This is only the model-weight memory.

It does not include KV cache or runtime memory.

## KV cache

During autoregressive inference, Transformers retain the Key and Value tensors generated for previous tokens.

Without this cache, the model would need to recompute attention information for all previous tokens every time it generates another token.

GPUCalc estimates KV-cache memory using:

```text
KV cache =
    2
    × number_of_layers
    × number_of_KV_heads
    × head_dimension
    × sequence_length
    × concurrency
    × bytes_per_element
```

The initial factor of `2` represents:

```text
Key tensor
+
Value tensor
```

Head dimension is calculated as:

```text
head_dimension =
    hidden_size
    /
    attention_heads
```

## Example KV calculation

Suppose a model has:

```text
layers              = 32
attention_heads     = 32
KV_heads            = 8
hidden_size         = 4096
context             = 8192
concurrency         = 1
dtype               = BF16
```

First calculate head dimension:

```text
4096 / 32 = 128
```

Then:

```text
KV =
2
× 32
× 8
× 128
× 8192
× 1
× 2 bytes
```

This gives approximately:

```text
1.07 GB
```

of KV-cache memory.

## Context length matters

KV cache grows approximately linearly with context length.

For example:

```text
8K context  → 1× KV memory
16K context → 2× KV memory
32K context → 4× KV memory
64K context → 8× KV memory
```

Model weights remain essentially fixed.

KV-cache memory does not.

This is one reason long-context serving can significantly increase GPU memory requirements.

## Concurrency matters

KV cache also grows approximately linearly with the number of concurrent sequences.

For example:

```text
1 request   → 1× KV cache
8 requests  → 8× KV cache
16 requests → 16× KV cache
32 requests → 32× KV cache
```

Therefore:

```text
KV memory
∝
context length
×
concurrency
```

If context increases from:

```text
8K → 32K
```

that is a `4×` increase.

If concurrency simultaneously increases from:

```text
1 → 16
```

that is another `16×` increase.

Combined:

```text
4 × 16 = 64×
```

more KV-cache memory than the original workload.

## MHA, GQA, and MQA

GPUCalc detects the model's attention architecture.

### Multi-Head Attention — MHA

With standard Multi-Head Attention:

```text
attention_heads == KV_heads
```

Example:

```text
Q heads = 32
K heads = 32
V heads = 32
```

This requires relatively large KV caches.

### Grouped Query Attention — GQA

With Grouped Query Attention:

```text
1 < KV_heads < attention_heads
```

Example:

```text
Q heads = 32
K heads = 8
V heads = 8
```

Multiple query heads share the same Key and Value heads.

This reduces KV-cache memory substantially.

### Multi-Query Attention — MQA

With Multi-Query Attention:

```text
KV_heads = 1
```

Example:

```text
Q heads = 32
K heads = 1
V heads = 1
```

This reduces KV-cache memory even further.

## Why GQA matters for inference

Consider two architectures with:

```text
32 attention heads
```

Model A uses MHA:

```text
KV heads = 32
```

Model B uses GQA:

```text
KV heads = 8
```

Because KV memory is proportional to the number of KV heads:

```text
8 / 32 = 0.25
```

Model B requires approximately one quarter of the KV-cache memory, assuming the other architecture dimensions are identical.

This becomes increasingly important with long context lengths and high concurrency.

## Hugging Face integration

GPUCalc downloads only:

```text
config.json
```

from the model repository.

It extracts fields such as:

```text
num_hidden_layers
hidden_size
num_attention_heads
num_key_value_heads
max_position_embeddings
model_type
torch_dtype
```

Parameter counts are obtained from Hugging Face SafeTensors metadata when available.

The actual model weights are not downloaded.

## GPU catalog

The current built-in GPU catalog contains:

```text
H100 80GB
H200 141GB
A100 80GB
L40S 48GB
```

For each GPU, GPUCalc calculates:

```text
minimum GPU count
estimated utilization
remaining VRAM headroom
```

The current calculation assumes memory can be distributed perfectly across GPUs.

That is an important simplification.

## Current limitations

GPUCalc is an educational estimator, not yet a production capacity-planning system.

Several important factors are currently simplified or omitted.

### Runtime overhead

Runtime overhead is currently estimated as a fixed percentage:

```text
default = 10%
```

Actual runtime memory depends on the inference engine and workload.

Examples include:

```text
vLLM
TensorRT-LLM
SGLang
Transformers
llama.cpp
```

Each runtime manages memory differently.

### Quantization

INT8 and INT4 are represented using simplified bytes-per-parameter assumptions.

Real quantization formats may include:

```text
scales
zero points
group metadata
padding
packing overhead
```

Actual memory usage can therefore differ.

### Tensor parallelism

GPUCalc currently divides total required memory conceptually across GPUs.

Real tensor-parallel execution introduces additional buffers and communication requirements.

Memory is not always perfectly distributed.

### Activations

Activation memory is currently represented indirectly through the runtime-overhead estimate.

Future versions should estimate this explicitly.

### Mixture-of-Experts models

MoE architectures require additional handling.

Relevant fields may include:

```text
num_local_experts
num_experts_per_tok
expert intermediate size
shared experts
```

Total parameter count and active parameters per token are different concepts for MoE models.

### Sliding-window attention

Some models use sliding-window attention.

Their effective KV-cache behavior can differ from a simple full-context calculation.

### KV-cache precision

GPUCalc currently assumes the selected model dtype is also the KV-cache dtype.

Real serving engines may allow different KV-cache precision, such as:

```text
BF16 weights
FP8 KV cache
```

This should eventually become a separate option.

## Example experiments

Try the same model with different context sizes:

```bash
python gpucalc.py \
  mistralai/Mistral-7B-v0.1 \
  --context 8192 \
  --concurrency 1 \
  --dtype bf16
```

Then:

```bash
python gpucalc.py \
  mistralai/Mistral-7B-v0.1 \
  --context 32768 \
  --concurrency 1 \
  --dtype bf16
```

Then:

```bash
python gpucalc.py \
  mistralai/Mistral-7B-v0.1 \
  --context 32768 \
  --concurrency 16 \
  --dtype bf16
```

Observe how the model-weight memory remains constant while KV-cache memory changes.

## Project roadmap

Potential next steps:

```text
v0.1
✓ Hugging Face config parsing
✓ Parameter-count discovery
✓ Weight-memory calculation
✓ KV-cache calculation
✓ MHA/GQA/MQA detection
✓ GPU-count estimation

v0.2
- Separate weight dtype from KV-cache dtype
- Validate requested context against model limits
- Better GPU catalog
- JSON output mode
- Better error handling

v0.3
- Tensor-parallel awareness
- Per-GPU memory calculation
- GPU interconnect awareness
- NVLink / PCIe considerations

v0.4
- vLLM memory modeling
- gpu_memory_utilization support
- max_num_batched_tokens
- block/page allocation considerations

v0.5
- Benchmark mode
- Compare estimated memory with measured VRAM
- Prediction error reporting

v1.0
- Throughput estimation
- TTFT estimation
- TPOT estimation
- Cost-per-token modeling
- GPU recommendation engine
```

## Long-term goal

The long-term goal is to evolve GPUCalc from:

```text
Will this model fit?
```

into:

```text
What infrastructure is required
to serve this model
for this workload
at this latency target
and concurrency level?
```

That requires understanding the complete path:

```text
Model architecture
        ↓
Memory requirements
        ↓
KV-cache behavior
        ↓
Inference runtime
        ↓
GPU architecture
        ↓
Tensor parallelism
        ↓
Interconnect
        ↓
Batching and scheduling
        ↓
Latency / throughput
        ↓
Infrastructure cost
```

GPUCalc is intended to make those relationships measurable rather than treating LLM infrastructure as a black box.
