# Awesome MoE LLM Inference System and Algorithm
[![Awesome](https://awesome.re/badge.svg)](https://awesome.re)   [![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/MoE-Inf/awesome-moe-inference/pulls)

A curated list of awesome papers about optimizing the inference of MoE-based LLMs.

Last targeted review: **2026-09-20**. The list is selective, not an exhaustive ranking. New and revised arXiv labels use the first submission month; confirmed conference publications use the venue year. Cross-category references are intentional.

## Contents


- [Awesome MoE LLM Inference System and Algorithm](#awesome-moe-llm-inference-system-and-algorithm)
  - [Contents](#contents)
  - [Related Surveys](#related-surveys)
  - [SOTA Open Source MoE LLMs](#sota-open-source-moe-llms)
  - [Model-Level Optimizations](#model-level-optimizations)
    - [Efficient Architecture Design](#efficient-architecture-design)
      - [Attention Module](#attention-module)
      - [MoE Module](#moe-module)
    - [Model Compression](#model-compression)
      - [Pruning](#pruning)
      - [Quantization](#quantization)
      - [Knowledge Distillation](#knowledge-distillation)
      - [Low Rank Decomposition](#low-rank-decomposition)
    - [Expert Skip/Adaptive Gating](#expert-skipadaptive-gating)
    - [Merge Expert](#merge-expert)
    - [Sparse to Dense](#sparse-to-dense)
  - [System-Level Optimization](#system-level-optimization)
    - [Expert Parallel](#expert-parallel)
    - [Expert Offloading](#expert-offloading)
    - [Others](#others)
  - [Hardware-Level Optimization](#hardware-level-optimization)
  - [Citation](#citation)



## Related Surveys

[Preprints'24.8] [The Evolution of Mixture of Experts: A Survey from Basics to Breakthroughs](https://www.preprints.org/manuscript/202408.0583/v2)

[Arxiv'24.8] [A Survey on Mixture of Experts](https://arxiv.org/abs/2407.06204) [[Github Repo](https://github.com/withinmiaov/A-Survey-on-Mixture-of-Experts)]

[Arxiv'22] [A Review of Sparse Expert Models in Deep Learning](https://arxiv.org/abs/2209.01667)

[Arxiv'25.3] [A Comprehensive Survey of Mixture-of-Experts: Algorithms, Theory, and Applications](https://arxiv.org/abs/2503.07137)

[Arxiv'25.7] [Mixture of Experts in Large Language Models](https://arxiv.org/abs/2507.11181)

[JEIT'26] [混合专家大语言模型的系统与架构优化技术综述](https://jeit.ac.cn/cn/article/doi/10.11999/JEIT250407)

## SOTA Open Source MoE LLMs

This historical section includes representative open-weight models; licenses differ by model, and inclusion does not imply a current SOTA ranking or an OSI-approved license. `Experts` = activated routed / total routed / shared experts; `#L` = backbone layers; `#H` = attention heads (full-attention heads for hybrid models). `Para.` follows the linked source, with exceptions stated below. `UNK` = unverified; `N/A` = not applicable.

|                                                             Reference                                                            | Para. | Experts | \#L | \#H | $d_{model}$ | $d_{ffn}$ | $d_{expert}$ | Affiliation |   Time  |
|:--------------------------------------------------------------------------------------------------------------------------------:|:-----:|:-------:|:---:|:---:|:-----------:|:---------:|:------------:|:-----------:|:-------:|
|                     [NLLB](https://huggingface.co/facebook/nllb-moe-54b)  <br />[[Tech Report](https://arxiv.org/abs/2207.04672)]                  |  54B  |  2/64/0 |  24 |  16 |     1024    |    8192   |     8192     |   FaceBook  | 2022.07 |
|                [Qwen2-57B-A14B](https://huggingface.co/Qwen/Qwen2-57B-A14B) <br /> [[Tech Report](https://arxiv.org/abs/2407.10671)]              | 57.4B |  8/64/0 |  28 |  28 |     3584    |   18944   |     2560     |   Alibaba   | 2024.06 |
|            [Mixtral-8x7B](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1) <br /> [[Tech Report](https://arxiv.org/abs/2401.04088)]            | 46.7B |  2/8/0  |  32 |  32 |     4096    |   14336   |     14336    |  Mistral AI | 2023.12 |
|                 [OpenMoE](https://huggingface.co/OrionZheng/openmoe-base)<br />   [[Tech Report](https://arxiv.org/abs/2402.01739)]                 |  34B  |  2/16/0 |  12 |  12 |     768     |    2048   |     2048     |  NUS et al. | 2023.12 |
|        [DeepSeekMoE](https://huggingface.co/deepseek-ai/deepseek-moe-16b-base) <br />   [[Tech Report](https://arxiv.org/abs/2401.06066)]        | 16.4B |  6/64/2 |  28 |  16 |     2048    |   10944   |     1408     | DeepSeek-AI | 2024.01 |
|                   [Qwen1.5-MoE](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B) <br />    [[Tech Report](https://qwenlm.github.io/blog/qwen-moe/)]                 | 14.3B |  4/60/0 |  24 |  16 |     2048    |    5632   |     1408     |   Alibaba   | 2024.02 |
|                     [JetMoE](https://huggingface.co/jetmoe/jetmoe-8b) <br />    [[Tech Report](https://arxiv.org/abs/2404.07413)]                    | 8.52B |  2/8/0  |  24 |  32 |     2048    |    5632   |     5632     |  MIT et al. | 2024.03 |
|                    [Jamba](https://huggingface.co/ai21labs/Jamba-v0.1) <br />    [[Tech Report](https://arxiv.org/abs/2403.19887)]             | 51.6B |  2/16/0 |  32 |  32 |     4096    |   14336   |     14336    |   ai21labs  | 2024.03 |
|                         [DBRX](https://huggingface.co/databricks/dbrx-base)  <br />   [[Tech Report](https://www.databricks.com/blog/introducing-dbrx-new-state-art-open-llm)]                       |  132B |  4/16/0 |  40 |  48 |     6144    |   10752   |     10752    |  Databricks | 2024.03 |
|             [Grok-1](https://huggingface.co/xai-org/grok-1)<br />  [[Tech Report](https://x.ai/blog/grok-os)] |  314B |  2/8/0  |  64 |  48 |     6144    |    UNK    |      UNK     |     xAI     | 2024.03 |
|                  [Arctic](https://huggingface.co/Snowflake/snowflake-arctic-base) <br />   [[Tech Report](https://www.snowflake.com/en/blog/arctic-open-efficient-foundation-language-models-snowflake/) ]                   |  482B | 2/128/0 |  35 |  56 |     7168    |    4864   |     4864     |  Snowflake  | 2024.04 |
|           [Mixtral-8x22B](https://huggingface.co/mistralai/Mixtral-8x22B-v0.1) <br />   [[Tech Report](https://arxiv.org/abs/2401.04088)]          |  141B |  2/8/0  |  56 |  48 |     6144    |   16384   |     16384    |  Mistral AI | 2024.04 |
| [DeepSeek-V2](https://huggingface.co/deepseek-ai/DeepSeek-V2) <br />  [[Tech Report](https://arxiv.org/abs/2405.04434)] |  236B | 6/160/2 |  60 | 128 |     5120    |   12288   |     1536     | DeepSeek-AI | 2024.04 |
|               [Skywork-MoE](https://huggingface.co/Skywork/Skywork-MoE-Base)  <br />  [[Tech Report](https://arxiv.org/abs/2406.06563)]               |  13B  |  2/16/0 |  52 |  36 |     4608    |   12288   |     12288    | Kunlun Tech | 2024.05 |
|                     [Yuan2](https://huggingface.co/IEITYuan/Yuan2-M32-hf) <br />  [[Tech Report](https://arxiv.org/abs/2405.17976)]                      |  40B  |  2/32/0 |  24 |  16 |     2048    |    8192   |     8192     |  IEIT-Yuan  | 2024.05 |
|                   [LLaMA-MoE](https://github.com/pjlab-sys4nlp/llama-moe) <br />  [[Tech Report](https://arxiv.org/abs/2406.16554)]                       |  6.7B |  2/8/0  |  32 |  32 |     4096    |   11008   |     11008    |  Zhu et al. | 2024.06 |
|               [OLMoE](https://huggingface.co/allenai/OLMoE-1B-7B-0924)<br />  [[Tech Report](https://arxiv.org/abs/2409.02060)]                   | 6.92B |  8/64/0 |  16 |  16 |     2048    |    1024   |     1024     |   AllenAI   | 2024.09 |
|                [Phi-3.5-MoE](https://huggingface.co/microsoft/Phi-3.5-MoE-instruct) <br /> [[Tech Report](https://arxiv.org/abs/2404.14219)]                   | 41.9B |  2/16/0 |  32 |  32 |     4096    |    6400   |     6400     |  MicroSoft  | 2024.08 |
|                     [GRIN-MoE](https://huggingface.co/microsoft/GRIN-MoE) <br /> [[Tech Report](https://arxiv.org/abs/2409.12136)]                        | 41.9B |  2/16/0 |  32 |  32 |     4096    |    6400   |     6400     |  MicroSoft  | 2024.09 |
| [Hunyuan-Large](https://huggingface.co/tencent/Tencent-Hunyuan-Large/tree/main/Hunyuan-A52B-Pretrain)<br /> [[Tech Report](https://arxiv.org/abs/2411.02265)] |  389B |  1/16/1 |  64 |  80 |     6400    |   18304   |     18304    |   Tencent   | 2024.11 |
| [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3-Base) <br /> [[Tech Report](https://arxiv.org/pdf/2412.19437)] | 671B | 8/256/1 | 61 | 128 | 7168 | 18432 | 2048 | DeepSeek-AI   | 2024.12 |
| [MiniMax-Text-01](https://huggingface.co/MiniMaxAI/MiniMax-Text-01) <br /> [[Tech Report](https://arxiv.org/pdf/2501.08313)] | 456B | 2/32/0 | 80 | 64 | 6144 | 9216 | 9216 | MiniMax-AI   | 2025.1 |
| [DeepSeek-R1](https://huggingface.co/deepseek-ai/DeepSeek-R1) <br /> [[Tech Report](https://github.com/deepseek-ai/DeepSeek-R1/blob/main/DeepSeek_R1.pdf) ] | 671B | 8/256/1 | 61 | 128 | 7168 | 18432 | 2048 | DeepSeek-AI   | 2025.1 |
| [Llama 4 Maverick](https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E-Instruct) <br />[[Tech Report](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)] | 402B  | 1/128/0  |  48  |  40  |    5120     |   16384   |     8192     |    Meta     | 2025.4  |
| [Qwen3-235B-A22B](https://huggingface.co/Qwen/Qwen3-235B-A22B-Thinking-2507) <br />[[Tech Report](https://arxiv.org/abs/2505.09388)] | 235B | 8/128/0 | 94 | 64 | 4096 | 12288 | 1536 | Alibaba | 2025.5 |
| [ERNIE-4.5](https://huggingface.co/baidu/ERNIE-4.5-300B-A47B-PT) <br />[[Tech Report](https://ernie.baidu.com/blog/publication/ERNIE_Technical_Report.pdf)] | 300B | 8/64/0 | 54 | 64 | 8192 | 28672 | 3584 | Baidu | 2025.6 |
| [Hunyuan-A13B](https://huggingface.co/tencent/Hunyuan-A13B-Instruct)<br /> [[Tech Report](https://github.com/Tencent-Hunyuan/Hunyuan-A13B/blob/main/report/Hunyuan_A13B_Technical_Report.pdf)] | 80B | 8/64/1 | 32 | 32 | 4096 | 24576 | 3072 | Tencent | 2025.6 |
| [Kimi-K2](https://huggingface.co/moonshotai/Kimi-K2-Instruct-0905) <br />[[Tech Report](https://github.com/MoonshotAI/Kimi-K2/blob/main/tech_report.pdf)] | 1043B | 8/384/1  |  61  |  64  |    7168     |   18432   |     2048     | MoonshotAI  | 2025.7  |
| [GPT-oss<br />](https://huggingface.co/openai/gpt-oss-120b) [[Tech Report](https://arxiv.org/abs/2508.10925)] | 120B | 4/128/0 | 36 | 64 | 2880 | 11520 | 2880 | OpenAI | 2025.8 |
| [GLM-4.5](https://huggingface.co/zai-org/GLM-4.5) <br />[[Tech Report](https://arxiv.org/abs/2508.06471)] | 355B | 8/160/1 | 92 | 96 | 5120 | 12288 | 1536 | Z.ai | 2025.8 |
| [LongCat](https://huggingface.co/meituan-longcat/LongCat-Flash-Chat) <br /> [[Tech Report](https://arxiv.org/abs/2509.01322)] | 560B | 12/512/0 | 28 | 64 | 6144 | 12288 | 2048 | Meituan | 2025.9 |
| [DeepSeek-V3.2](https://huggingface.co/deepseek-ai/DeepSeek-V3.2) <br />[[Tech Report](https://arxiv.org/abs/2512.02556)] | 671B | 8/256/1 | 61 | 128 | 7168 | 18432 | 2048 | DeepSeek-AI | 2025.12 |
| [GLM-4.7](https://huggingface.co/zai-org/GLM-4.7) <br />[[Tech Report](https://z.ai/blog/glm-4.7)] | 358B | 8/160/1 | 92 | 96 | 5120 | 12288 | 1536 | Z.ai | 2025.12 |
| [Qwen3.5-397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B) <br />[[Tech Report](https://qwen.ai/blog?id=qwen3.5)] | 397B | 10/512/1 | 60 | 64 | 4096 | UNK | 1024 | Alibaba | 2026.2 |
| [GLM-5](https://huggingface.co/zai-org/GLM-5) <br />[[Tech Report](https://arxiv.org/abs/2602.15763)] | 744B | 8/256/1 | 78 | 64 | 6144 | 12288 | 2048 | Z.ai | 2026.2 |
| [DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) <br />[[Tech Report](https://arxiv.org/abs/2606.19348)] | 284B | 6/256/1 | 43 | 64 | 4096 | UNK | 2048 | DeepSeek-AI | 2026.4 |
| [DeepSeek-V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) <br />[[Tech Report](https://arxiv.org/abs/2606.19348)] | 1.6T | 6/384/1 | 61 | 128 | 7168 | UNK | 3072 | DeepSeek-AI | 2026.4 |
| [Kimi-K2.6](https://huggingface.co/moonshotai/Kimi-K2.6) <br />[[Tech Report](https://kimi-k2.org/blog/24-kimi-k2-6-release)] | 1T | 8/384/1 | 61 | 64 | 7168 | 18432 | 2048 | MoonshotAI | 2026.4 |
| [MiniMax-M3](https://huggingface.co/MiniMaxAI/MiniMax-M3) <br />[[Tech Report](https://www.minimax.io/blog/minimax-m3)] | 428B | 4/128/0 | 60 | 64 | UNK | UNK | UNK | MiniMax | 2026.6 |
| [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) <br />[[Config](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json)] | ~753B | 8/256/1 | 78 | 64 | 6144 | 12288 | 2048 | Z.ai | 2026.08 |
| [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) <br />[[Tech Report](https://arxiv.org/abs/2608.30320)] [[Config](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/config.json)] | 125B + 51B + 4B | 10/512/1 | 48 | 24 | 2560 | N/A | 640 | Alibaba | 2026.08 |
| [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) <br />[[Tech Report](https://arxiv.org/abs/2609.19969)] | 552B | UNK | 40 | UNK | UNK | UNK | UNK | DeepSeek-AI | 2026.9 |

Model-specific counting notes: Qwen3.8-Flash-Next has 125B language-model parameters, 51B n-gram embeddings and 4B MTP parameters; 6B are activated per token according to its model card. GLM-5.3's approximate 753B count follows the publisher's Hugging Face model listing; it is not an independently recomputed backbone count. DeepSeek-V4.1-Flash's 552B figure is the backbone count, not a claim that every auxiliary parameter is included. For Qwen3.8-Flash-Next, `#H` describes QSA layers, and `d_ffn` is N/A for a separate dense FFN.



## Model-Level Optimizations

### Efficient Architecture Design

#### Attention Module

[Arxiv'24.8] [BAM! Just Like That: Simple and Efficient Parameter Upcycling for Mixture of Experts](https://arxiv.org/abs/2408.08274)

[Arxiv'24.10] [MoH: Multi-Head Attention as Mixture-of-Head Attention](https://arxiv.org/abs/2410.11842) [[Code](https://github.com/SkyworkAI/MoH)]

[Arxiv'24.4] [Dense Training, Sparse Inference: Rethinking Training of Mixture-of-Experts Language Models](https://arxiv.org/abs/2404.05567)

[Arxiv'24.4] [JetMoE: Reaching Llama2 Performance with 0.1M Dollars](https://arxiv.org/abs/2404.07413)[[Code](https://github.com/myshell-ai/JetMoE)]

[NeurIPS'24.10] [MoEUT: Mixture-of-Experts Universal Transformers](https://arxiv.org/abs/2405.16039) [[Code](https://github.com/robertcsordas/moeut)]

[NeurIPS'24.9] [SwitchHead: Accelerating Transformers with Mixture-of-Experts Attention](https://arxiv.org/abs/2312.07987) [[Code](https://github.com/robertcsordas/switchhead)]

[Arxiv'23] [ModuleFormer: Modularity Emerges from Mixture-of-Experts](https://arxiv.org/abs/2306.04640) [[Code](https://github.com/IBM/ModuleFormer)]

[Arxiv'23] [Sparse Universal Transformer](https://arxiv.org/abs/2310.07096)

[EMNLP'22] [Mixture of Attention Heads: Selecting Attention Heads Per Token](https://arxiv.org/abs/2210.05144) [[Code](https://github.com/yikangshen/MoA)]

[ACL'20] [A Mixture of h - 1 Heads is Better than h Heads](https://aclanthology.org/2020.acl-main.587/)

#### MoE Module

[Arxiv'24.10] [MoE++: Accelerating Mixture-of-Experts Methods with Zero-Computation Experts](https://arxiv.org/abs/2410.07348) [[Code](https://github.com/SkyworkAI/MoE-plus-plus)]

[Arxiv'24.2] [MoELoRA: Contrastive Learning Guided Mixture of Experts on Parameter-Efficient Fine-Tuning for Large Language Models](https://arxiv.org/abs/2402.12851)

[Arxiv'26.1] [LatentMoE: Toward Optimal Accuracy per FLOP and Parameter in Mixture of Experts](https://arxiv.org/abs/2601.18089) [[Blog](https://research.nvidia.com/labs/nemotron/LatentMoE/)]



[Arxiv'23] [Pre-gated MoE: An Algorithm-System Co-Design for Fast and Scalable Mixture-of-Expert Inference](https://arxiv.org/abs/2308.12066) [[Code](https://github.com/ranggihwang/Pregated_MoE)]

[ICLR'23] [SCoMoE: Efficient Mixtures of Experts with Structured Communication](https://openreview.net/forum?id=s-c96mSU0u5)

[KDD'23] [COMET: Learning Cardinality Constrained Mixture of Experts with Trees and Local Search](https://dl.acm.org/doi/pdf/10.1145/3580305.3599278)





### Model Compression

#### Pruning

[Arxiv'26.6] [Less is MoE: Trimming Experts in Domain-Specialist Language Models](https://arxiv.org/abs/2606.05538) [Fisher-MoE; EMNLP 2026, to appear]

[Arxiv'24.10] [MoE-Pruner: Pruning Mixture-of-Experts Large Language Model using the Hints from Its Router](https://arxiv.org/abs/2410.12013)

[ACL'24] [HyperMoE: Towards Better Mixture of Experts via Transferring Among Experts](https://aclanthology.org/2024.acl-long.571/) [[Code](https://github.com/Bumble666/Hyper_MoE)]

[Arxiv'24.4] [SEER-MoE: Sparse Expert Efficiency through Regularization for Mixture-of-Experts](https://arxiv.org/abs/2404.05089)

[Arxiv'24.10] [Diversifying the Expert Knowledge for Task-Agnostic Pruning in Sparse Mixture-of-Experts](https://arxiv.org/abs/2407.09590)

[Arxiv'24.7] [Efficient Expert Pruning for Sparse Mixture-of-Experts Language Models: Enhancing Performance and Reducing Inference Costs](https://arxiv.org/abs/2407.00945) [[Code](https://github.com/imagination-research/EEP)] 


[ACL'24.5] [Not All Experts are Equal: Efficient Expert Pruning and Skipping for Mixture-of-Experts Large Language Models](https://arxiv.org/abs/2402.14800) [[Code](https://github.com/Lucky-Lance/Expert_Sparsity)] 

[Arxiv'24.9] [Revisiting SMoE Language Models by Evaluating Inefficiencies with Task Specific Expert Pruning](https://arxiv.org/abs/2409.01483)

[Arxiv'24.9] [STUN: Structured-Then-Unstructured Pruning for Scalable MoE Pruning](https://arxiv.org/abs/2409.06211)

[Arxiv'24.6] [Demystifying the Compression of Mixture-of-Experts Through a Unified Framework](https://arxiv.org/abs/2406.02500) [[Code](https://github.com/DaizeDong/Unified-MoE-Compression)]

[Arxiv'24.5] [A Provably Effective Method for Pruning Experts in Fine-tuned Sparse Mixture-of-Experts](https://arxiv.org/abs/2405.16646)


[Arxiv'24.11] [MoE-I2: Compressing Mixture of Experts Models through Inter-Expert Pruning and Intra-Expert Low-Rank Decomposition](https://arxiv.org/abs/2411.01016) [[Code](https://github.com/xiaochengsky/MoEI-2)]

[ICLR'24.3] [Merge, Then Compress: Demystify Efficient SMoE with Hints from Its Routing Policy](https://arxiv.org/abs/2310.01334) [[Code](https://github.com/unites-lab/mc-smoe)]


[Arxiv'23] [ModuleFormer: Modularity Emerges from Mixture-of-Experts](https://arxiv.org/abs/2306.04640) [[Code](https://github.com/IBM/ModuleFormer)]

[Arxiv'22] [Task-Specific Expert Pruning for Sparse Mixture-of-Experts](https://arxiv.org/abs/2206.00277)

[SENSYS '24] [LiteMoE: Customizing On-device LLM Serving via Proxy Submodel Tuning](https://dl.acm.org/doi/abs/10.1145/3666025.3699355)

[Arxiv'25.6] [Sub-MoE: Efficient Mixture-of-Expert LLMs Compression via Subspace Expert Merging](https://arxiv.org/abs/2506.23266) [Pruning/Merge]

[Arxiv'26.5] [Pruning and Distilling Mixture-of-Experts into Dense Language Models](https://arxiv.org/abs/2605.28207) [Sparse to Dense]

[OpenReview'26] [RaGEP: Rank-aware Geometric Expert Pruning for Mixture-of-Experts Language Models](https://openreview.net/forum?id=SGIQXw1OGu)

[Arxiv'26.9] [Higher-order pruning of experts in mixture-of-experts language models](https://arxiv.org/abs/2609.18916)


#### Quantization
[Arxiv'24.10] [MC-MoE: Mixture Compressor for Mixture-of-Experts LLMs Gains More](https://arxiv.org/abs/2410.06270) [[Code](https://github.com/Aaronhuang-778/MC-MoE)] 

[Arxiv'23] [Mixture of Quantized Experts (MoQE): Complementary Effect of Low-bit Quantization and Robustness](https://arxiv.org/abs/2310.02410)

[Arxiv'23] [QMoE: Practical Sub-1-Bit Compression of Trillion-Parameter Models](https://arxiv.org/abs/2310.16795) [[Code](http://github.com/IST-DASLab/qmoe)]  

[Arxiv'24.11] [HOBBIT: A Mixed Precision Expert Offloading System for Fast MoE Inference](https://arxiv.org/abs/2411.01433)



[Arxiv'24.7] [Mixture of Experts with Mixture of Precisions for Tuning Quality of Service](https://arxiv.org/abs/2407.14417)

[Arxiv'24.6] [QuantMoE-Bench: Examining Post-Training Quantization for Mixture-of-Experts](https://arxiv.org/abs/2406.08155) [[Code](https://github.com/UNITES-Lab/moe-quantization)]


[INTERSPEECH'23] [Compressed MoE ASR Model Based on Knowledge Distillation and Quantization](https://www.isca-archive.org/interspeech_2023/yuan23c_interspeech.pdf)

[Arxiv'23] [EdgeMoE: Fast On-Device Inference of MoE-based Large Language Models](https://arxiv.org/abs/2308.14352) [Quantization]


[EMNLP'22] [Who Says Elephants Can't Run: Bringing Large Scale MoE Models into Cloud Scale Production](https://arxiv.org/abs/2211.10017)

[arXiv'25.9] [MoPEQ: Mixture of Mixed Precision Quantized Experts](https://arxiv.org/abs/2509.02512)

[Findings of ACL'25] [Automated Fine-Grained Mixture-of-Experts Quantization](https://aclanthology.org/2025.findings-acl.1386/)

[arXiv'25] [MxMoE: Mixed-precision Quantization for MoE with Accuracy and Performance Co-Design](https://arxiv.org/abs/2505.05799)

[ICLR'26] [Efficient Quantization of Mixture-of-Experts with Theoretical Generalization Guarantees](https://arxiv.org/abs/2604.06515)

[DATE'26] [DynaMo: Runtime Switchable Quantization for MoE with Cross-Dataset Adaptation](https://arxiv.org/abs/2503.21135) [Earlier version: MoQa]

[arXiv'25] [MoEQuant: Enhancing Quantization for Mixture-of-Experts Large Language Models via Expert-Balanced Sampling](https://arxiv.org/abs/2505.03804)

[arXiv'25.6] [EAQuant: Enhancing Post-Training Quantization for MoE Models via Expert-Aware Optimization](https://arxiv.org/abs/2506.13329)

[arXiv'25.11] [Dynamic Expert Quantization for Scalable Mixture-of-Experts Inference (DynaExq)](https://arxiv.org/abs/2511.15015)

[arXiv'25] [MiLo: Efficient Quantized MoE Inference with Mixture of Low-Rank Compensators](https://arxiv.org/abs/2504.02658)

[arXiv'25.8] [MoQE: Improve Quantization Model performance via Mixture of Quantization Experts](https://arxiv.org/abs/2508.09204)

[arXiv'25.11] [Uncertainty Makes It Stable: Curiosity-Driven Quantized Mixture-of-Experts](https://arxiv.org/abs/2511.11743)

[arXiv'26.1] [ButterflyMoE: Sub-Linear Ternary Experts via Structured Butterfly Orbits](https://arxiv.org/abs/2601.13563)

[arXiv'26.2] [KBVQ-MoE: KLT-guided SVD with Bias-Corrected Vector Quantization for MoE Large Language Models](https://arxiv.org/abs/2602.11184)

[arXiv'26.5] [RQ-MoE: Residual Quantization via Mixture of Experts for Efficient Input-Dependent Vector Compression](https://arxiv.org/abs/2605.14359)

#### Knowledge Distillation

[Arxiv'24.10] [LLaVA-MoD: Making LLaVA Tiny via MoE-Knowledge Distillation](https://arxiv.org/abs/2408.15881)

[Arxiv'24.8] [LaDiMo: Layer-wise Distillation Inspired MoEfier](https://arxiv.org/abs/2408.04278)

[INTERSPEECH'23] [Compressed MoE ASR Model Based on Knowledge Distillation and Quantization](https://www.isca-archive.org/interspeech_2023/yuan23c_interspeech.pdf)


[ICML'22] [DeepSpeed-MoE: Advancing Mixture-of-Experts Inference and Training to Power Next-Generation AI Scale](https://proceedings.mlr.press/v162/rajbhandari22a.html) [[Code](https://github.com/microsoft/DeepSpeed)]   

[MICROSOFT'22] [Knowledge distillation for mixture of experts models in speech recognition](https://www.microsoft.com/en-us/research/uploads/prod/2022/05/MainzSpeech_Interspeech2022_KD_MoE_Network.pdf)

[Arxiv'22] [One Student Knows All Experts Know: From Sparse to Dens](https://arxiv.org/abs/2201.10890)


[JMLR'22] [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://www.jmlr.org/papers/volume23/21-0998/21-0998.pdf)

[Arxiv'21] [Efficient Large Scale Language Modeling with Mixtures of Experts](https://arxiv.org/pdf/2112.10684)


#### Low Rank Decomposition
[Arxiv'24.11] [MoE-I2: Compressing Mixture of Experts Models through Inter-Expert Pruning and Intra-Expert Low-Rank Decomposition](https://arxiv.org/abs/2411.01016) [[Code](https://github.com/xiaochengsky/MoEI-2)]

[ICLR'24.3] [Merge, Then Compress: Demystify Efficient SMoE with Hints from Its Routing Policy](https://arxiv.org/abs/2310.01334) [[Code](https://github.com/unites-lab/mc-smoe)]

[Arxiv'22] [Parameter-Efficient Mixture-of-Experts Architecture for Pre-trained Language Models](https://arxiv.org/abs/2203.01104) [[Code](https://github.com/RUCAIBox/MPOE)]
### Expert Skip/Adaptive Gating

[Arxiv'25.9] [Elastic MoE: Unlocking the Inference-Time Scalability of Mixture-of-Experts](https://arxiv.org/abs/2509.21892)




[Arxiv'24.8] [AdapMoE: Adaptive Sensitivity-based Expert Gating and Management for Efficient MoE Inference](https://arxiv.org/abs/2408.10284) [[Code](https://github.com/PKU-SEC-Lab/AdapMoE)]

[ACL'24.8] [XMoE: Sparse Models with Fine-grained and Adaptive Expert Selection](https://aclanthology.org/2024.findings-acl.694/)

[Arxiv'23] [Dynamic Mixture of Experts: An Auto-Tuning Approach for Efficient Transformer Models](https://arxiv.org/abs/2405.14297) [[Code](https://github.com/LINs-lab/DynMoE)]

[Arxiv'23] [Adaptive Gating in Mixture-of-Experts based Language Models](https://arxiv.org/abs/2310.07188)

[Arxiv'23] [Towards MoE Deployment: Mitigating Inefficiencies in Mixture-of-Expert (MoE) Inference](https://arxiv.org/abs/2303.06182)

[Arxiv'24.8] [AdaMoLE: Fine-Tuning Large Language Models with Adaptive Mixture of Low-Rank Adaptation Experts](https://arxiv.org/abs/2405.00361)

[ICCV'23] [AdaMV-MoE: Adaptive Multi-Task Vision Mixture-of-Experts](https://ieeexplore.ieee.org/document/10377734)

[Arxiv'26.2] [MoE-Spec: Expert Budgeting for Efficient Speculative Decoding](https://arxiv.org/abs/2602.16052)

### Merge Expert

[Arxiv'24.10] [Retraining-Free Merging of Sparse Mixture-of-Experts via Hierarchical Clustering](https://arxiv.org/abs/2410.08589)

[EMNLP'23] [Merging Experts into One: Improving Computational Efficiency of Mixture of Experts](https://aclanthology.org/2023.emnlp-main.907.pdf)

[Arxiv'24.3] [Branch-Train-MiX:Mixing Expert LLMs into a Mixture-of-Experts LLM](https://arxiv.org/abs/2403.07816)

[Arxiv'22] [Branch-Train-Merge: Embarrassingly Parallel Training of Expert Language Models](https://arxiv.org/abs/2208.03306)

[ICLR'24.5] [Fusing Models with Complementary Expertise](https://openreview.net/pdf?id=PhMrGCMIRL)

[Arxiv'24.5] [Learning More Generalized Experts by Merging Experts in Mixture-of-Experts](https://arxiv.org/abs/2405.11530)

[Arxiv'24.9] [DA-MoE: Towards Dynamic Expert Allocation for Mixture-of-Experts Models](https://arxiv.org/abs/2409.06669)

[Arxiv'25.6] [Sub-MoE: Efficient Mixture-of-Expert LLMs Compression via Subspace Expert Merging](https://arxiv.org/abs/2506.23266)

[Arxiv'25.9] [Faster, Smaller, and Smarter: Task-Aware Expert Merging for Online MoE Inference](https://arxiv.org/abs/2509.19781)

[Arxiv'25.9] [FURINA: Free from Unmergeable Router via lINear Aggregation of mixed experts](https://arxiv.org/abs/2509.14900)

[Arxiv'26.4] [Train Separately, Merge Together: Modular Post-Training with Mixture-of-Experts](https://arxiv.org/abs/2604.18473)

[Arxiv'26.8] [UniMoMo: Expert Merging-Based MoE Acceleration for Large Recommendation Models](https://arxiv.org/abs/2608.08627)

### Sparse to Dense

[ACL'24.6] [XFT: Unlocking the Power of Code Instruction Tuning by Simply Merging Upcycled Mixture-of-Experts](https://aclanthology.org/2024.acl-long.699.pdf)

[Arxiv'23] [Moduleformer: Learning modular large language models from uncurated data](https://arxiv.org/abs/2306.04640)


[Arxiv'23] [Experts weights averaging: A new general training scheme for vision transformers](https://arxiv.org/pdf/2308.06093)

[JMLR'22] [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://www.jmlr.org/papers/volume23/21-0998/21-0998.pdf)

[Arxiv'22] [One student knows all experts know: From sparse to dense](https://arxiv.org/abs/2201.10890)

[Arxiv'22] [Task-specific expert pruning for sparse mixture-of experts](https://arxiv.org/abs/2206.00277)

[Arxiv'21] [Efficient Large Scale Language Modeling with Mixtures of Experts](https://arxiv.org/pdf/2112.10684)

[Arxiv'26.5] [Pruning and Distilling Mixture-of-Experts into Dense Language Models](https://arxiv.org/abs/2605.28207) [Pruning]




## System-Level Optimization

### Expert Parallel

[Arxiv'25.1] [Optimizing Distributed Deployment of Mixture-of-Experts Model Inference in Serverless Computing](https://arxiv.org/abs/2501.05313)

[Arxiv'25.3] [Capacity-Aware Inference: Mitigating the Straggler Effect in Mixture of Experts](https://arxiv.org/abs/2503.05066)

[Arxiv'25.5] [PreMoE: Proactive Inference for Efficient Mixture-of-Experts](https://arxiv.org/abs/2505.17639)

[Arxiv'25.9] [DuoServe-MoE: Dual-Phase Expert Prefetch and Caching for LLM Inference QoS Assurance](https://arxiv.org/abs/2509.07379)

[Arxiv'25.9] [GRACE-MoE: Grouping and Replication with Locality-Aware Routing for Efficient Distributed MoE Inference](https://arxiv.org/abs/2509.25041)

[Arxiv'26.3] [MoEless: Efficient MoE LLM Serving via Serverless Computing](https://arxiv.org/abs/2603.06350)

[Arxiv'26.5] [GEM: GPU-Variability-Aware Expert-to-GPU Mapping For Mixture-of-Experts Models](https://arxiv.org/abs/2605.19945)

[Arxiv'26.7] [StateFlow: Multi-Turn Distributed Inference with Mixture of Experts for 6G Edge–Cloud Networks](https://arxiv.org/abs/2607.02522)

[Arxiv'26.3] [Scalable Training of Mixture-of-Experts Models with Megatron Core](https://arxiv.org/abs/2603.07685) [Training]


[ASPLOS'25] [FSMoE: A Flexible and Scalable Training System for Sparse Mixture-of-Experts Models](https://shaohuais.github.io/publications/index.html)

[OpenReview'24.11] [Toward Efficient Inference for Mixture of Experts](https://openreview.net/forum?id=stXtBqyTWX&noteId=p7ADDxdU8g)

[Arxiv'24.10] [EPS-MoE: Expert Pipeline Scheduler for Cost-Efficient MoE Inference](https://arxiv.org/abs/2410.12247)

[IPDPS'24.1] [Exploiting Inter-Layer Expert Affinity for Accelerating Mixture-of-Experts Model Inference](https://arxiv.org/abs/2401.08383)


[Arxiv'24.10] [Optimizing Mixture-of-Experts Inference Time Combining Model Deployment and Communication Scheduling](https://arxiv.org/abs/2410.17043)


[IEEE'24.5] [WDMoE: Wireless Distributed Large Language Models with Mixture of Experts](https://arxiv.org/abs/2405.03131)

[Arxiv'24.11] [Lynx: Enabling Efficient MoE Inference through Dynamic Batch-Aware Expert Selection](https://arxiv.org/abs/2411.08982)

[Arxiv'24.4] [Prediction Is All MoE Needs: Expert Load Distribution Goes from Fluctuating to Stabilizing](https://arxiv.org/abs/2404.16914)

[Arxiv'24.10] [MoE++: Accelerating Mixture-of-Experts Methods with Zero-Computation Experts](https://arxiv.org/abs/2410.07348) [[Code](https://github.com/SkyworkAI/MoE-plus-plus)] [MoE Module Design]


[Arxiv'24.11] [Shortcut-connected Expert Parallelism for Accelerating Mixture-of-Experts](https://arxiv.org/abs/2404.05019)


[TSC'24.5] [MoESys: A Distributed and Efficient Mixture-of-Experts Training and Inference System for Internet Services](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=10528887)

[Arxiv'24.11] [HEXA-MoE: Efficient and Heterogeneous-aware MoE Acceleration with ZERO Computation Redundancy](https://arxiv.org/abs/2411.01288) [[Code](https://github.com/UNITES-Lab/HEXA-MoE)]

[Arxiv'24.5] [LocMoE: A Low-Overhead MoE for Large Language Model Training](https://arxiv.org/abs/2401.13920)

[Arxiv'24.7] [Lazarus: Resilient and Elastic Training of Mixture-of-Experts Models with Adaptive Expert Placement](https://arxiv.org/abs/2407.04656)

[Arxiv'24.10] [Scattered Mixture-of-Experts Implementation](https://arxiv.org/abs/2403.08245) [[Code](https://github.com/shawntan/scattermoe)]


[TPDS'24.4] [MPMoE: Memory Efficient MoE for Pre-Trained Models With Adaptive Pipeline Parallelism](https://ieeexplore.ieee.org/abstract/document/10494556)

[INFOCOM'24.5] [Parm: Efficient Training of Large Sparsely-Activated Models with Dedicated Schedules](https://ieeexplore.ieee.org/abstract/document/10621327)

[EuroSys'24.4] [ScheMoE: An Extensible Mixture-of-Experts Distributed Training System with Tasks Scheduling](https://dl.acm.org/doi/10.1145/3627703.3650083)


[SIGCOMM'23] [Janus: A Unified Distributed Training Framework for Sparse Mixture-of-Experts Models](https://dl.acm.org/doi/10.1145/3603269.3604869)


[INFOCOM'23] [PipeMoE: Accelerating Mixture-of-Experts through Adaptive Pipelining](https://ieeexplore.ieee.org/abstract/document/10228874)

[ATC'23] [Accelerating Distributed MoE Training and Inference with Lina](https://www.usenix.org/conference/atc23/presentation/li-jiamin)

[ATC'23] [SmartMoE: Efficiently Training Sparsely-Activated Models through Combining Offline and Online Parallelization](https://www.usenix.org/conference/atc23/presentation/zhai) [[Code](https://github.com/zms1999/SmartMoE)]

[Arxiv'23] [Towards MoE Deployment: Mitigating Inefficiencies in Mixture-of-Expert (MoE) Inference](https://arxiv.org/abs/2303.06182)



[SIGMOD'23] [FlexMoE: Scaling Large-scale Sparse Pre-trained Model Training via Dynamic Device Placement](https://arxiv.org/abs/2304.03946) [[Code](https://github.com/UNITES-Lab/flex-moe)]


[MLSys'23] [Tutel: Adaptive Mixture-of-Experts at Scale](https://arxiv.org/abs/2206.03382) [[Code](https://github.com/microsoft/tutel)]

[OSDI'23] [Optimizing Dynamic Neural Networks with Brainstorm](https://www.usenix.org/conference/osdi23/presentation/cui) [[Code](https://github.com/Raphael-Hao/brainstorm)]


[ICS'23] [A Hybrid Tensor-Expert-Data Parallelism Approach to Optimize Mixture-of-Experts Training](https://arxiv.org/abs/2303.06318)


[CLUSTER'23] [Prophet: Fine-grained Load Balancing for Parallel Training of Large-scale MoE Models](https://ieeexplore.ieee.org/abstract/document/10319949)

[OSDI'22] [Alpa: Automating Inter- and Intra-Operator Parallelism for Distributed Deep Learning](https://www.usenix.org/conference/osdi22/presentation/zheng-lianmin) [[Code](https://github.com/alpa-projects/alpa)]

[NeurIPS'22] [TA-MoE: Topology-Aware Large Scale Mixture-of-Expert Training](https://arxiv.org/abs/2302.09915) [[Code](https://github.com/chen-chang/ta-moe)]


[NeurIPS'22] [Mixture-of-Experts with Expert Choice Routing](https://proceedings.neurips.cc/paper_files/paper/2022/file/2f00ecd787b432c1d36f3de9800728eb-Paper-Conference.pdf)

[PPoPP'22] [FasterMoE: modeling and optimizing training of large-scale dynamic pre-trained models](https://dl.acm.org/doi/10.1145/3503221.3508418) [[Code](https://github.com/thu-pacman/FasterMoE)]


[PPoPP'22] [BaGuaLu: targeting brain scale pretrained models with over 37 million cores](https://dl.acm.org/doi/10.1145/3503221.3508417)

[SoCC'22] [Accelerating large-scale distributed neural network training with SPMD parallelism](https://dl.acm.org/doi/10.1145/3542929.3563487)

[PMLR'22] [Gating Dropout: Communication-efficient Regularization for Sparsely Activated Transformers](https://proceedings.mlr.press/v162/liu22g/liu22g.pdf)

[ICML'22] [DeepSpeed-MoE: Advancing Mixture-of-Experts Inference and Training to Power Next-Generation AI Scale](https://proceedings.mlr.press/v162/rajbhandari22a.html) [[Code](https://github.com/microsoft/DeepSpeed)]   

[Arxiv'22] [HetuMoE: An Efficient Trillion-scale Mixture-of-Expert Distributed Training System](https://arxiv.org/abs/2203.14685) [[Code](https://github.com/PKU-DAIR/Hetu)]


[Arxiv'21] [FastMoE: A Fast Mixture-of-Expert Training System](https://arxiv.org/abs/2103.13262) [[Code](https://github.com/laekov/fastmoe)]

[PMLR'21] [BASE Layers: Simplifying Training of Large, Sparse Models](https://proceedings.mlr.press/v139/lewis21a/lewis21a.pdf) [[Code](https://github.com/pytorch/fairseq/)]

[Arxiv'20] [GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding](https://arxiv.org/abs/2006.16668)






### Expert Offloading

[Arxiv'26.4] [FluxMoE: Decoupling Expert Residency for High-Performance MoE Serving](https://arxiv.org/abs/2604.02715)

[IJCAI'26] [DoMoE: Domain-Aware Semantic Expert Prediction for Efficient MoE Inference Under Expert Offloading](https://www.ijcai.org/proceedings/2026/657)

[Arxiv'26.9] [BigMoMo: Efficient Inference of Large-Scale MoE with Speculative Decoding on Mobile Devices](https://arxiv.org/abs/2609.14643) [Speculative Decoding]

[Arxiv'26.9] [The Other Half of the Memory Wall: Serving 35B MoEs from SSD with Trained Routing Prediction](https://arxiv.org/abs/2609.18063) [Edge0]

[Arxiv'25.02] [Accurate Expert Predictions in MoE Inference via Cross-Layer Gate](https://arxiv.org/abs/2502.12224v1)

[Arxiv'25.8] [Enabling MoE on the Edge via Importance-Driven Expert Scheduling](https://arxiv.org/abs/2508.18983)

[Arxiv'25.12] [OD-MoE: On-Demand Expert Loading for Cacheless Edge-Distributed MoE Inference](https://arxiv.org/abs/2512.03927)

[Arxiv'26.2] [DALI: A Workload-Aware Offloading Framework for Efficient MoE Inference on Local PCs](https://arxiv.org/abs/2602.03495)

[Arxiv'25.02] [fMoE: Fine-Grained Expert Offloading for Large Mixture-of-Experts Serving](https://www.arxiv.org/abs/2502.05370)

[Arxiv'24.12] [DAOP: Data-Aware Offloading and Predictive Pre-Calculation for Efficient MoE Inference](https://arxiv.org/abs/2501.10375)

[Arxiv'24.11] [Mixture of Cache-Conditional Experts for Efficient Mobile Device Inference](https://arxiv.org/abs/2412.00099)

[Arxiv'24.10] [ProMoE: Fast MoE-based LLM Serving using Proactive Caching](https://arxiv.org/abs/2410.22134)


[NeurIPS'24.10] [Read-ME: Refactorizing LLMs as Router-Decoupled Mixture of Experts with System Co-Design](https://arxiv.org/abs/2410.19123) [[Code](https://github.com/VITA-Group/READ-ME)]


[Arxiv'24.11] [Shortcut-connected Expert Parallelism for Accelerating Mixture-of-Experts](https://arxiv.org/abs/2404.05019)


[Arxiv'24.11] [HOBBIT: A Mixed Precision Expert Offloading System for Fast MoE Inference](https://arxiv.org/abs/2411.01433) [Quantization, Skip Expert]

[Arxiv'24.10] [ExpertFlow: Optimized Expert Activation and Token Allocation for Efficient Mixture-of-Experts Inference](https://arxiv.org/abs/2410.17954)

[Arxiv'24.8] [AdapMoE: Adaptive Sensitivity-based Expert Gating and Management for Efficient MoE Inference](https://arxiv.org/abs/2408.10284) [[Code](https://github.com/PKU-SEC-Lab/AdapMoE)] [Adaptive Gating]


[MLSys'24.5] [SiDA: Sparsity-Inspired Data-Aware Serving for Efficient and Scalable Large Mixture-of-Experts Models](https://proceedings.mlsys.org/paper_files/paper/2024/hash/698cfaf72a208aef2e78bcac55b74328-Abstract-Conference.html) [[Code](https://github.com/timlee0212/SiDA-MoE)]

[Arxiv'24.8] [MoE-Infinity: Offloading-Efficient MoE Model Serving](https://arxiv.org/abs/2401.14361) [[Code](https://github.com/TorchMoE/MoE-Infinity)]

[Arxiv'24.2] [Fiddler: CPU-GPU Orchestration for Fast Inference of Mixture-of-Experts Models](https://arxiv.org/abs/2402.07033) [[Code](https://github.com/efeslab/fiddler)]

[Arxiv'24.7] [Mixture of Experts with Mixture of Precisions for Tuning Quality of Service](https://arxiv.org/abs/2407.14417)

[Electronics'24.5] [Efficient Inference Offloading for Mixture-of-Experts Large Language Models in Internet of Medical Things](https://www.mdpi.com/2079-9292/13/11/2077)

[ISCA'24.4] [Pre-gated MoE: An Algorithm-System Co-Design for Fast and Scalable Mixture-of-Expert Inference](https://arxiv.org/abs/2308.12066) [[Code](https://github.com/ranggihwang/Pregated_MoE)] [MoE Module]


[HPCA'24.3] [Enabling Large Dynamic Neural Network Training with Learning-based Memory Management](https://ieeexplore.ieee.org/document/10476398)

[SC'24.11] [APTMoE: Affinity-Aware Pipeline Tuning for MoE Models on Bandwidth-Constrained GPU Nodes](https://dl.acm.org/doi/10.1109/SC41406.2024.00096)

[Arxiv'23] [Fast Inference of Mixture-of-Experts Language Models with Offloading](https://arxiv.org/abs/2312.17238) [[Code](https://github.com/dvmazur/mixtral-offloading)]

[Arxiv'23] [Towards MoE Deployment: Mitigating Inefficiencies in Mixture-of-Expert (MoE) Inference](https://arxiv.org/abs/2303.06182) [Adaptive Gating]

[Arxiv'23] [EdgeMoE: Fast On-Device Inference of MoE-based Large Language Models](https://arxiv.org/abs/2308.14352) [Quantization]

[ACL'24.5] [SwapMoE: Serving Off-the-shelf MoE-based Large Language Models with Tunable Memory Budget](https://arxiv.org/abs/2308.15030)

[ASPLOS'25] [MoE-Lightning: High-Throughput MoE Inference on Memory-constrained GPUs](https://arxiv.org/abs/2411.11217)

[Arxiv'25] [MOE-GEN: High-Throughput MoE Inference on a Single GPU with Module-Based Batching](https://arxiv.org/abs/2503.09716)

### Others

[SoCC '24.11] [MoEsaic: Shared Mixture of Experts](https://dl.acm.org/doi/10.1145/3698038.3698521)

[Arxiv'25.8] [MoE-Inference-Bench: Performance Evaluation of Mixture of Expert Large Language and Vision Models](https://arxiv.org/abs/2508.17467)

[Arxiv'26.8] [TreeWY: Speculative Verification for Gated DeltaNet Hybrids](https://arxiv.org/abs/2608.20961)

[OpenReview'26] [The Expert Strikes Back: Interpreting Mixture-of-Experts Language Models at Expert Level](https://openreview.net/forum?id=npMOaMWWrW) [Interpretability]




## Hardware-Level Optimization

[MICRO'24.9] [Duplex: A Device for Large Language Models with Mixture of Experts, Grouped Query Attention, and Continuous Batching](https://arxiv.org/abs/2409.01141)

[DAC'24.5] [MoNDE: Mixture of Near-Data Experts for Large-Scale Sparse Models](https://dl.acm.org/doi/pdf/10.1145/3649329.3655951)

[DAC'24.11] [FLAME: Fully Leveraging MoE Sparsity for Transformer on FPGA](https://dl.acm.org/doi/pdf/10.1145/3649329.3656507)

[ISSCC’24.2] [Space-Mate: A 303.5mW Real-Time Sparse Mixture-of-Experts-Based NeRF-SLAM Processor for Mobile Spatial Computing](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=10454487)

[ICCAD'23] [Edge-MoE: Memory-Efficient Multi-Task Vision Transformer Architecture with Task-Level Sparsity via Mixture-of-Experts](https://ieeexplore.ieee.org/abstract/document/10323651) [[Code](https://github.com/sharc-lab/Edge-MoE)]

[NeurIPS'22] [M³ViT: Mixture-of-Experts Vision Transformer for Efficient Multi-task Learning with Model-Accelerator Co-design](https://proceedings.neurips.cc/paper_files/paper/2022/file/b653f34d576d1790481e3797cb740214-Paper-Conference.pdf) [[Code](https://github.com/VITA-Group/M3ViT)]

[Arxiv'26.7] [ThAME: 3D Memory-Enabled Heterogeneous Accelerator for LLM Mixture of Experts](https://arxiv.org/abs/2607.17074)

[Arxiv'26.8] [MoE Expert Execution in Disaggregated LLM Serving with a High-Bandwidth ReRAM Near-Memory Architecture](https://arxiv.org/abs/2608.13962)

[IEEE TSI'26] [MoE-Sched: Enabling Efficient FPGA Deployment of Mixture-of-Experts Vision Transformers via Coordinated Scheduling](https://www.computer.org/csdl/journal/si/2026/01/11153520/29Qzi35ZriM)

[TCAD'26] [HDA-MoE: Hybrid Parallelism and Dynamic, Adaptive Scheduling for Mixture-of-Experts with 3D Near-Memory Processing](https://www.semanticscholar.org/paper/HDA-MoE%3A-Hybrid-Parallelism-and-Dynamic%2C-Adaptive-Huang-Zhong/bf65a89d2d3209f3e6bbdd39311206d77baf9ab8)


## Citation

If you find this repo useful, please cite our paper:

```
@misc{liu2024moeinf,
      title={A Survey on Inference Optimization Techniques for Mixture of Experts Models}, 
      author={Jiacheng Liu and Peng Tang and Wenfeng Wang and Yuhang Ren and Xiaofeng Hou and Pheng-Ann Heng and Minyi Guo and Chao Li},
      year={2024},
      archivePrefix={arXiv},
}
```
