# AsymCheck+

The LLM examples run GPT2, BLOOM, and RoBERTa on WikiText-103 and BERT on SQuAD. They use the same trainer, model, and data loading code for the DeepSpeed baseline, AsymCheck, and AsymCheck+.

## Run a model

```bash
cd /home/mzq/workspace/project/AsymCheckPlus/asymcheckplus
"$HOME/miniconda3/envs/py314/bin/python" -m pip install --no-deps --no-build-isolation -e ../asymcheck -e .
ASYMCHECK_GPUS=2 ./example/llm/run.sh gpt2 --output results/gpt2-plus
```

For a short run, use `--steps 18 --profile-steps 5 --sparsity-observations 3`. Set `--prefetch-elements 0 --max-reuse-distance 0` if a small model keeps its parameters cached and leaves too few All-Gather gaps to profile.

Use `bert`, `bloom`, or `roberta` in place of `gpt2`. The default size is a small model for checking the pipeline. The `--size` presets are approximate, and the rank reports give the actual parameter count.

| Option | Library | Checkpoint behavior |
| --- | --- | --- |
| `--method baseline` | `deepspeed` | No checkpoints |
| `--method asymcheck` | `asymcheck_lib` | Partitions sized by communication idle time |
| `--method asymcheckplus --snapshot-policy adaptive` | `asymcheckplus_lib` | Partitions sized by idle time and PCIe use |
| `--method asymcheckplus --snapshot-policy mixed` | `asymcheckplus_lib` | Adaptive partitioning with mixed-frequency snapshots |

Install the original `asymcheck_lib` package from `../asymcheck` to use `--method asymcheck`. The model launchers end in `_asymcheckplus.sh`. Put `--asymcheck` or `--asymcheckplus` first to select the corresponding library. Set the same model size, seed, data, number of GPUs, steps, checkpoint interval and profile length when comparing methods. The rank reports record the actual runtime package and engine class.

## PCIe profiling and partition sizes

The default profile covers 100 optimizer steps with checkpointing disabled. The profiler matches forward and backward All-Gather gaps to GPU PCIe transmit samples. It keeps the original total snapshot size for each pass and divides that size among its gaps in proportion to `(1 - utilization) * gap duration`. Copies use a CUDA stream and pinned host buffers. An All-Gather can proceed while a copy is in flight. Where there is no separate hook between two buckets, or a window cannot fit its assigned bytes, the remaining data is copied before the next optimizer update. The report records both the sizes from Equation (4) and the bytes actually copied.

The sampler uses DCGM fields 1009 (TX) and 1010 (RX). TX tracks PCIe traffic sent by the GPU, including device-to-host snapshot copies. On `mzq200`, the NVIDIA DCGM 4.8 Python bindings are available in `py314` and the native library runs in embedded mode without a system service. For a custom install, set `DCGM_PYTHON_PATH` to the bindings directory and `DCGM_LIBRARY_PATH` to the matching library directory.

```bash
gpu_uuid=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
"$HOME/miniconda3/envs/py314/bin/python" bandwith_profiling/bandwidth_profile.py \
  --gpu-uuid "$gpu_uuid" --backend dcgm --dcgm-host embedded --seconds 2 --output /tmp/pcie.csv

ASYMCHECK_GPUS=2 ./example/llm/run.sh gpt2 --method asymcheckplus \
  --bandwidth-backend dcgm --dcgm-host embedded --output results/gpt2-dcgm
```

Set `--bandwidth-backend dcgm` to require DCGM. With `auto`, the report records when it falls back to live NVML readings. If DCGM rejects the requested sample interval as too short, the sampler retries at 100 ms. The report gives the requested interval, configured interval, and observed sample spacing. The profiler weights DCGM readings by their sampling-interval overlap with the communication gap and uses a nearby reading when there is no overlap. Short gaps therefore use a throughput estimate from a longer sampling interval. Use the phase timestamps and the run's PCIe CSV when analyzing specific windows.

## Mixed-frequency snapshots

On a full profiling snapshot, the ranks compute one Top-1% cutoff across the floating-point differentials from all snapshot partitions. On one GPU the worker uses `torch.topk()`. With multiple GPUs, CPU workers count FP32 magnitude buckets and ranks combine the counts over Gloo to locate the same cutoff without gathering the tensors. A CPU worker counts values below that cutoff for each partition. The trainer collects 65 successive observations by default and selects the longest interval over which full sparsity retention across all ranks stays at 100%. Use `--sparsity-observations` to shorten that measurement for a small run.

High-frequency partitions are copied every step. Low-frequency partitions are copied and rechecked at the interval boundary. Between boundaries, the output marks each skipped partition and recovery uses its previous committed data. The high-frequency set uses the last full-snapshot cutoff until the next boundary. Periodic full checkpoints and the first checkpoint after a restart include all partitions.

## Compression, persistence, and recovery

AsymCheck and AsymCheck+ use the same implementation. The compressor compares each partition's estimated compression cost with the disk time it saves. It divides selected partitions into chunks and runs differential Top-k in a thread pool inside a CPU worker process. The worker shares bounded input buffers with the trainer. The default compression density is 1%.

The batch-size model uses the estimated compressed bytes, per-chunk compression time, and disk write startup cost. A separate writer process receives batches through a multiprocessing queue. Two shared buffers per rank allow batch preparation and writing to overlap. Each batch is capped at 64 MiB and may be smaller on a host with limited shared memory. Rank reports contain the modeled and actual batch sizes and the compressor and writer PIDs.

A checkpoint is published after all ranks have synced their files. Recovery locates the newest committed checkpoint, reads its full base and differential chain, then applies the stored values at their indices with `scatter_()`. It also restores the Adam state, data position, and random states. Use `--resume` with the same model, data settings, and number of GPUs. Use a different `--run-name` to keep the original report. Each rank's JSON report gives the sampling backend, window weights, snapshot bytes, skipped partitions, FSR, and recovered step.
