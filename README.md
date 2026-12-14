# AsymCheck+: Enabling Efficient Asymmetric Partitioned Checkpointing for Distributed LLM Training Systems

**AsymCheck+** is an enhanced asymmetric partitioned checkpointing framework designed to reduce checkpointing overhead in distributed large language model (LLM) training. Building on **[AsymCheck](https://dl.acm.org/doi/10.1145/3770743.3803982) (DAC 2026)**, which exploits asymmetric communication idle periods in forward and backward passes for checkpoint partitioning, AsymCheck+ introduces two new system-level optimizations to further improve checkpointing efficiency:

- **Bandwidth-Aware Adaptive Snapshot Partitioning:** Dynamically adjusts snapshot partition sizes according to profiled PCIe bandwidth utilization, using smaller partitions under high utilization and larger partitions under low utilization to mitigate training stalls.
- **Mixed-Frequency Partition Snapshotting:** Assigns checkpoint partitions to high- and low-frequency snapshotting groups based on their differential sparsity, reducing GPU-to-CPU snapshot transfers and persistence overhead.

AsymCheck+ also retains AsymCheck's selective partition differential compression and optimal batched flushing mechanisms to reduce compression and persistence overhead.

Experiments on local and cloud clusters with representative LLMs demonstrate that AsymCheck+ reduces average training iteration time by up to **32.1%** compared with state-of-the-art partitioned and differential checkpointing methods, and checkpointing time by up to **74.0%** compared with partitioned checkpointing methods that save full model states, while maintaining training accuracy close to the no-checkpointing baseline.


# Introduction

This repository provides the implementations of **AsymCheck and AsymCheck+**, along with several state-of-the-art checkpointing systems for distributed LLM training. It also includes scripts for reproducing the experiments presented in our papers.

## Checkpointing Frameworks

### AsymCheck and AsymCheck+

- **AsymCheck:** Asymmetric Partitioned Checkpointing (DAC 2026), incorporating asymmetric snapshot partitioning, selective partition differential compression, and optimal batched flushing.
- **AsymCheck+/A:** Extends AsymCheck with bandwidth-aware adaptive snapshot partitioning.
- **AsymCheck+/AM:** Further incorporates mixed-frequency partition snapshotting to reduce GPU-to-CPU snapshotting and persistence overhead.

### State-of-the-Art Checkpointing Systems

We implement and integrate the following state-of-the-art checkpointing systems for comparison:

- [PCCheck](https://github.com/eth-easl/pccheck)
- [DataStates-LLM](https://github.com/DataStates/datastates-llm)
- [Gemini](https://github.com/zqming-cs/AsymCheckPlus/tree/main/gemini)
- [CheckFreq](https://github.com/msr-fiddle/CheckFreq)
- [ExCP](https://github.com/Gaffey/ExCP)
- [LowDiff](https://github.com/YuchongHu/LowDiff)
- [AsymCheck](https://github.com/zqming-cs/AsymCheckPlus/tree/main/asymcheck)



# Implementation

AsymCheck+ extends AsymCheck's partitioned checkpointing design with bandwidth-aware adaptive partitioning and mixed-frequency snapshotting. Its implementation consists of five major modules:

1. **Asymmetric and Adaptive Snapshot Partitioning Module:** Exploits asymmetric communication idle periods in forward and backward passes and dynamically adjusts snapshot partition sizes based on profiled PCIe bandwidth utilization to mitigate training stalls.
2. **Mixed-Frequency Partition Snapshotting Module:** Identifies partitions with full differential sparsity and assigns them to low-frequency snapshotting, while maintaining iteration-level snapshotting for other partitions to reduce GPU-to-CPU data transfer overhead.
3. **Selective Partition Differential Compression Module:** Selectively compresses checkpoint partition differentials to reduce compression overhead and checkpoint size.
4. **Optimal Batched Flushing Module:** Aggregates checkpoint data into optimally sized batches for asynchronous persistence to reduce flushing overhead.
5. **Failure Recovery Module:** Recovers training states from persisted checkpoints and subsequent differentials after failures.

## AsymCheck+ System Architecture

The overall system architecture of AsymCheck+ is illustrated below.

<center class='img'>
<img src="checkpoint_workflow_.png" width="700px" />
</center>

# Installation

## Prerequisites

The following software dependencies are required:

- Python >= 3.14
- PyTorch >= 1.3
- CUDA 12.6
- DeepSpeed 0.18.2
- NCCL 2.20.5
- Hadoop 3.3.6
- Hugging Face Transformers 0.24.6

## Get the Code

Clone the repository and install the dependencies:

```shell
git clone https://github.com/zqming-cs/AsymCheckPlus
cd AsymCheckPlus
pip install -r requirements.txt
pip install -e .
```

If the pip installation fails, try upgrading pip:

```shell
pip install --upgrade pip
```

If DeepSpeed installation with NCCL fails, please refer to the [DeepSpeed installation guide](https://www.deepspeed.ai/).

# Quick Start

We provide implementations of seven checkpointing solutions: ExCP, DataStates-LLM, PCCheck, Gemini, CheckFreq, LowDiff, AsymCheck, and AsymCheck+.

For each checkpointing solution, we provide training scripts for six representative models: GPT2, BERT, RoBERTa, BLOOM, ResNet, and ViT.

The following examples demonstrate how to launch 10B-scale LLM training jobs using AsymCheck+.

### GPT-2 10B

```shell
cd asymcheckplus/example/llm/gpt2
bash run_clm_no_trainer_ds_gpt2_layer_10B_asymcheckplus.sh
```

### BERT 10B

```shell
cd asymcheckplus/example/llm/bert
bash run_squad_ds_z3_bert_10B_asymcheckplus.sh
```

### RoBERTa 10B

```shell
cd asymcheckplus/example/llm/roberta
bash run_mlm_no_trainer_roberta_ds_asymcheckplus.sh
```

### BLOOM 10B

```shell
cd asymcheckplus/example/llm/bloom
bash run_clm_no_trainer_bloom_ds_asymcheckplus.sh
```

<!-- ## Reproducing Paper Results

We provide scripts for reproducing the experimental results reported in our DAC 2026 and TACO papers.

The experiments cover the following aspects:

- Average training iteration time and checkpointing time.
- Checkpointing frequency and checkpoint size.
- Ablation studies of AsymCheck and AsymCheck+.
- Failure recovery performance and training accuracy.
- Checkpoint flushing and differential compression overhead.
- Sensitivity to PCIe bandwidth variations.
- System scalability and CPU memory overhead.

Please refer to the experiment scripts and configuration files in this repository for the corresponding workloads and checkpointing methods. -->

## **Citation**

AsymCheck: Asymmetric Partitioned Checkpointing for Efficient Large Language Model Training

If you are using this repository for your paper, please cite our work
```
@inproceedings{ming2026asymcheck,
  title={AsymCheck: Asymmetric Partitioned Checkpointing for Efficient Large Language Model Training},
  author={Zhangqiang Ming and Yuchong Hu and Zhiyuan Luo and Patrick P.C. Lee and Yuanhao Shu and Wenxiang Zhou and Xinjue Zheng and Dan Feng},
  booktitle={Proceedings of the 63rd Design Automation Conference (DAC2026)},
  url={https://doi.org/10.1145/3770743.3803982}
  year={2026}
}
```


# Referred Datasets

The following datasets are used in our experiments:

- Wikitex-2/103: [https://huggingface.co/datasets/wikitext](https://huggingface.co/datasets/wikitext)
- SQuAD: [https://rajpurkar.github.io/SQuAD-explorer/](https://rajpurkar.github.io/SQuAD-explorer/)
- ImageNet: [https://www.image-net.org/](https://www.image-net.org/)
- CIFAR-100: [https://www.cs.utoronto.ca/~kriz/cifar.html](https://www.cs.utoronto.ca/~kriz/cifar.html)




# License
See [LICENSE](https://github.com/zqming-cs/ADTopk/blob/main/LICENSE).