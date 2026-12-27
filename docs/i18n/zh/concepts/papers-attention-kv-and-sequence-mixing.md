# 研究论文与实现对象百科全书 — 第 1 卷：注意力、序列混合、长上下文 KV 压缩与稀疏/量化计算

:::tldr
- **覆盖范围** | 权威的研究论文到代码实现百科全书，将 **66 篇经验证的研究论文与官方技术发布** 映射至跨越 Layer 1（`synop-compute`）、Layer 3（`synop-nn`）、Layer 5（`synop-serve`）以及推理服务运行时（`SynOP-Serve`）的 **250 个已实现 Rust 符号**（`struct`、`enum`、`trait`、`const`、`type`、`fn`）。
- **架构主轴** | 涵盖现代序列计算的全部八大支柱：(1) IO 感知 FlashAttention 与可编程注意力内核，(2) GQA/MLA 投影、RoPE/YaRN/M-RoPE/ALiBi 与 RMSNorm/SwiGLU 基础组件，(3) 原生块稀疏、量化与多模态前沿注意力，(4) PagedAttention、RadixAttention、StreamingLLM、SnapKV、FastKV、DuoAttention、Quest 与 TurboQuant/QJL KV 系统，(5) 线性注意力、SSM、Delta-Rule RNN 与 TTT/Titans 快速权重记忆，(6) Hyper-Connections、Birkhoff 流形 mHC、AttnRes、Engram 与 H-Net 动态分块，(7) 可组合 6-SPI 混合专家（Mixture-of-Experts），以及 (8) 视觉/空间与 `SE(3)` 不变三维几何注意力。
- **零依赖执行契约** | 每个对象均将论文方程直接映射至零外部 crate 依赖的 Rust + NVRTC CUDA 内核 + C-ABI `dlopen` 移植 SPI，严格保持数值不变量与跨后端 CPU/GPU 对等性。
:::

---

## 架构谱系图：从研究论文到 SynOP 各层

```mermaid
flowchart LR
    subgraph PAPERS["研究论文谱系（66 篇经验证文献）"]
        P_FA["IO 感知 Softmax：FA1 / FA2 / FA3 / FA4 / FlashDecoding / FlashInfer / FlexAttn"]:::copper
        P_PROJ["投影与位置编码：GQA / MLA / SWA / RoPE / YaRN / M-RoPE / ALiBi / RMSNorm / SwiGLU"]:::copper
        P_SPARSE["稀疏与量化注意力：MSA2 / NSA / DSA / SageAttn1-2 / Radial / SVG2"]:::copper
        P_KV["服务 KV 与压缩：PagedAttn / RadixAttn / StreamingLLM / SnapKV / FastKV / DuoAttn / Quest / QJL / TurboQuant"]:::copper
        P_REC["O(1) 循环与快速权重：LinearAttn / RetNet / GLA / Mamba1-2 / DeltaNet / GDN / DeltaProduct / KDA / Lightning / RWKV7 / TTT / Titans"]:::copper
        P_RES["残差高速路与记忆：HyperConn / mHC / Raon-mHC / AttnRes / Engram / H-Net"]:::copper
        P_MOE["稀疏 MoE：Switch / ST-MoE / MegaBlocks / Mixtral / DeepSeekMoE / AuxLossFree / LatentMoE"]:::copper
        P_DOM["空间与三维几何：AxialAttn / MSDeformAttn / Swin / AlphaFold2 IPA & Triangle"]:::copper
    end

    subgraph L1["Layer 1：synop-compute（CPU + 融合 CUDA NVRTC 内核）"]
        C_FA["flash_attn_port: FlashAttnTileConfig / flash_attn_dispatch / ExternalFlashAttnPort / flash_attn_varlen / cascade_merge_lse / flex_attention_fwd"]:::teal
        C_KV["turboquant & kv_compress_ops: turboquant_paged_attention_splitk / select_obs_window_indices / compute_head_retrieval_scores / quest_block_sparse_scores"]:::teal
        C_FRONT["frontier_ops & multimodal_frontier_ops: msa2_* / radial_spatiotemporal_attn / svg2_semantic_block_sparse_attn / sage_smooth_quant_attn / mhc_branch_mix_fwd / engram_multihead_lookup_fwd / moe_topk_permute_fwd"]:::teal
        C_HYB["hybrid_ops & specialized_ops: linear_attention_recurrence / gated_deltanet_recurrence / gated_deltaproduct_recurrence / causal_conv1d_silu / partial_mrope / ssm_scan / ttt_linear_inner_step / mamba1_s6_fwd / mamba2_ssd_fwd"]:::teal
    end

    subgraph L3["Layer 3：synop-nn（可组合模块与开放 SPI）"]
        N_ATTN["universal_attn & sparse_attn: UniversalAttention / AttentionProjectionKind / SparseAttentionBlock / KvSequenceCompressor"]:::copper
        N_MIX["linear_attn & specialized & scientific: SequenceMixer / LinearAttention (8 变体) / HybridSequenceBlock / SsmBlock / TttLinearBlock"]:::copper
        N_RES["connections & engram & hnet: ResidualConnection / BirkhoffProjector / ManifoldHyperConnection / AttentionResidualConnection / EngramMemoryBlock / HNetBlock"]:::copper
        N_MOE["moe & spatial_attn & bio_attn: UniversalMoeBlock / UniversalMoeRouter / AxialAttention / MultiScaleDeformableAttention / SwinWindowAttention / InvariantPointAttention / TriangleAttention"]:::copper
    end

    subgraph L5["Layer 5：synop-serve 与 SynOP-Serve（生产级推理服务运行时）"]
        S_KV["core/kv & core/prefix_radix: PagedKvPool / KvCacheManager / KvBlockQuantDesc / PageLeaseGuard / PrefixRadixCache / RadixEdgeKey"]:::teal
        S_COMP["exec/composable_kv & offload_kv: ComposableKvCache / DuoSplitRuntime / MlaLatentKvCache / RecurrentStatePool / PagedStatePool / OffloadedSparseKvPrefetcher"]:::teal
        S_MOD["SynOP-Serve/models: YarnScalingConfig / LightningLinearLayer / PureRecurrentVariant"]:::teal
    end

    P_FA --> C_FA
    P_PROJ --> C_FA & N_ATTN & S_MOD
    P_SPARSE --> C_FRONT & N_ATTN & S_COMP
    P_KV --> C_KV & S_KV & S_COMP
    P_REC --> C_HYB & N_MIX & S_COMP & S_MOD
    P_RES --> C_FRONT & N_RES
    P_MOE --> C_FRONT & N_MOE
    P_DOM --> N_MOE
    C_FA --> N_ATTN & S_COMP
    C_KV --> S_COMP
    C_FRONT --> N_ATTN & N_RES & N_MOE
    C_HYB --> N_MIX & S_MOD
    N_ATTN --> S_COMP
    N_MIX --> S_COMP
```

---

## 论文到实现对象速查总索引

| 章节 | 论文 / 技术报告（经验证编号） | 主要 Crate 与源文件 |
| :--- | :--- | :--- |
| **1. 硬件 IO 感知 Softmax 与可编程注意力** | FlashAttention (`2205.14135`), FlashAttention-2 (`2307.08691`), FlashAttention-3 (`2407.08608`), FlashAttention-4 (`2603.05451`), Flash-Decoding (2023 blog), FlashInfer (`2501.01005`), FlexAttention (`2412.05496`) | `synop-compute/src/flash_attn_port/{mod.rs,port.rs,dispatch.rs}`, `serving_attn.rs`, `ops.rs` |
| **2. 投影、位置编码与基础组件** | GQA (`2305.13245`), DeepSeek-V2 MLA (`2405.04434`), DeepSeek-V3 (`2412.19437`), Mistral 7B SWA (`2310.06825`), Gemma 2 (`2408.00118`), RoFormer/RoPE (`2104.09864`), YaRN (`2309.00071`), Qwen2-VL M-RoPE (`2409.12191`), ALiBi (`2108.12409`), RMSNorm (`1910.07467`), SwiGLU (`2002.05202`) | `synop-nn/src/universal_attn/{mod.rs,config.rs,forward.rs}`, `layers.rs`, `synop-compute/src/{ops.rs,hybrid_ops.rs,kv_compress_ops.rs}`, `synop-serve/src/exec/composable_kv/mla_cache.rs`, `SynOP-Serve/src/models/deepseek_mla.rs` |
| **3. 前沿稀疏、量化与视频注意力** | MSA (`2606.13392`), MSA2 (`2612.07395`), NSA (`2502.11089`), DeepSeek-V3.2 DSA (`2512.02556`), SageAttention (`2410.02367`), SageAttention2 (`2411.10958`), Radial Attention (`2506.19852`), SVG2 (`2505.18875`) | `synop-compute/src/{frontier_ops.rs,multimodal_frontier_ops.rs,ops.rs}`, `synop-nn/src/sparse_attn.rs`, `synop-serve/src/offload_kv.rs` |
| **4. 推理服务 KV 显存、前缀树、剪枝与 TurboQuant** | PagedAttention (`2309.06180`), SGLang/RadixAttention (`2312.07104`), StreamingLLM (`2309.17453`), SnapKV (`2404.14469`), FastKV (`2502.01068`), DuoAttention (`2410.10819`), Quest (`2406.10774`), QJL (`2406.03482`), TurboQuant (`2504.19874`) | `synop-serve/src/core/{kv/*,prefix_radix.rs}`, `synop-serve/src/exec/composable_kv/*`, `synop-compute/src/{turboquant.rs,kv_compress_ops.rs,serving_attn.rs}` |
| **5. 线性注意力、SSM、Delta-Rule RNN 与 TTT/Titans** | Linear Attention (`2006.16236`), RetNet (`2307.08621`), GLA (`2312.06635`), Mamba (`2312.00752`), Mamba-2 SSD (`2405.21060`), DeltaNet (`2406.06484`), Gated DeltaNet (`2412.06464`), DeltaProduct (`2502.10297`), Kimi Linear/KDA (`2510.26692`), MiniMax-01 Lightning (`2501.08313`), RWKV (`2305.13048`), RWKV-7 (`2503.14456`), TTT (`2407.04620`), Titans (`2501.00663`) | `synop-nn/src/{linear_attn/*,specialized.rs,scientific.rs}`, `synop-compute/src/{specialized_ops.rs,hybrid_ops.rs,ops.rs,special_domain_ops/scan_ttt.rs}`, `synop-serve/src/{core/state_and_online.rs,exec/composable_kv/recurrent_pool.rs}`, `SynOP-Serve/src/models/{hybrid_sequence.rs,pure_recurrent.rs}` |
| **6. 残差高速路、条件记忆与动态分块** | Hyper-Connections (`2409.19606`), mHC (`2512.24880`), KRAFTON Raon-mHC (官方发布), Attention Residuals (`2603.15031`), Engram (`2601.07372`), H-Net (`2507.07955`) | `synop-nn/src/{connections.rs,engram.rs,hnet.rs}`, `synop-compute/src/frontier_ops.rs` |
| **7. 可组合混合专家（MoE）** | Switch Transformers (`2101.03961`), ST-MoE (`2202.08906`), MegaBlocks (`2211.15841`), Mixtral (`2401.04088`), DeepSeekMoE (`2401.06066`), Aux-Loss-Free Balancing (`2408.15664`), LatentMoE (`2601.18089`) | `synop-nn/src/moe/{mod.rs,router.rs,block.rs}`, `synop-compute/src/{frontier_ops.rs,ops.rs}` |
| **8. 空间视觉与三维几何注意力** | Axial Attention (`1912.12180`), Deformable DETR (`2010.04159`), Swin Transformer (`2103.14030`), AlphaFold2 (`Nature 596:583-589`) | `synop-nn/src/{spatial_attn.rs,bio_attn.rs}` |

---

## 第 1 节：硬件 IO 感知精确 Softmax 注意力与可编程内核

### 1.1 FlashAttention 各代演进（FA1、FA2、FA3、FA4）与外部移植 SPI

#### 论文引文
- **FlashAttention**: Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré. *"FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness"*. NeurIPS 2022. [`arXiv:2205.14135`](https://arxiv.org/abs/2205.14135)
- **FlashAttention-2**: Tri Dao. *"FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning"*. ICLR 2024. [`arXiv:2307.08691`](https://arxiv.org/abs/2307.08691)
- **FlashAttention-3**: Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao. *"FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision"*. NeurIPS 2024. [`arXiv:2407.08608`](https://arxiv.org/abs/2407.08608)
- **FlashAttention-4**: Ted Zadouri, Markus Hoehnerbach, Jay Shah, Timmy Liu, Vijay Thakkar, Tri Dao. *"FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling"*. 2026. [`arXiv:2603.05451`](https://arxiv.org/abs/2603.05451)

#### 核心思想与数学公式
标准缩放点积注意力会在 GPU 片外 HBM 中显式物化 $S = \tau Q K^\top \in \mathbb{R}^{N \times N}$ 与 $P = \text{softmax}(S)$，从而产生 $\Theta(N^2)$ 级别的显存读写流量。FlashAttention 系列在片上 SRAM 中将 $Q$ 切分为包含 $B_r$ 行的分块，将 $(K, V)$ 切分为包含 $B_c$ 列的分块，并跨块 $j = 1, \dots, T_c$ 执行精确的 **在线 Softmax（online softmax）**：

$$m_i^{(j)} = \max\left(m_i^{(j-1)},\ \tilde{m}_{ij}\right), \qquad \ell_i^{(j)} = e^{m_i^{(j-1)} - m_i^{(j)}}\ell_i^{(j-1)} + \sum_{k \in B_j} e^{S_{ik} - m_i^{(j)}}$$

$$O_i^{(j)} = \operatorname{diag}\!\left(e^{m_i^{(j-1)} - m_i^{(j)}}\right) O_i^{(j-1)} + \tilde{P}_{ij} V_j, \qquad O_i = \operatorname{diag}(\ell_i^{(T_c)})^{-1} O_i^{(T_c)}, \qquad \text{LSE}_i = m_i^{(T_c)} + \ln \ell_i^{(T_c)}$$

- **FA1 → FA2**：将输出除以 $\ell_i$ 的归一化操作推迟至循环尾声（epilogue），交换循环嵌套顺序以跨 CTA 对查询块 $Q$ 并行化，并沿 $Q$ 而非 $K$ 切分 warp，消除跨 warp 的共享内存归约开销。
- **FA3（Hopper SM90a）**：引入生产者-消费者 warp 专用化设计，将 TMA 异步批量拷贝与第 4 代异步 `wgmma.mma_async` 指令重叠执行，结合交错的 softmax/GEMM 流水线与 FP8 非相干块量化（incoherent block quantization）。
- **FA4（Blackwell SM100a/SM103a）**：针对非对称硬件缩放（张量吞吐量翻倍而 SRAM/SFU 吞吐量保持平缓）进行算法与内核协同设计，通过单线程第 5 代 `tcgen05.mma` 指令驱动，使累加器常驻专用片上 **张量内存（Tensor Memory，`TMEM`）**，并实现零 shuffle 的在线 softmax。

#### SynOP 实现对象（`synop-compute/src/flash_attn_port/`）
- **`FLASH_ATTN_TILED_CUDA_SRC`**（`crates/synop-compute/src/flash_attn_port/cuda_src.rs`，并在 `mod.rs` 中重导出）：内嵌零依赖 CUDA NVRTC 源码，包含按 SM 调优的分块内核（`synop_fa1_tiled_smem_fwd`、`synop_fa2_warp_mma_smem_fwd`、`synop_fa2_sm120_blockscaled_fwd`、`synop_fa3_hopper_async_fwd`、`synop_fa3_hopper_tc_bf16_fwd`、`synop_fa3_hopper_tc_bf16_native_fwd`、`synop_fa4_blackwell_sm100_fwd`、`synop_fa4_blackwell_tc_bf16_fwd`、`synop_fa4_blackwell_tc_bf16_native_fwd`）。
- **`FlashAttnTileConfig`**（`crates/synop-compute/src/flash_attn_port/port.rs`）：可复制的硬件分块与流水线描述符（`version`、`br`、`bc`、`num_warps`、`pipeline_stages`、`use_cp_async`、`use_tma`、`use_wgmma`、`use_tcgen05_tmem`、`use_sm120_block_scaled_mma`、`recommended_kv_fp8`、`recommended_kv_nvfp4`、`splitk_min_ctx`、`cuda_kernel_entry`）。其 `const fn for_profile` 与 `const fn for_version` 将 `GpuArchProfile` 直接映射为严格的 ISA 安全分块几何配置：
  - `Fa4BlackwellTcgen05Tmem`：`br=128, bc=128, num_warps=8, pipeline_stages=4`，`use_tcgen05_tmem=true`，`use_wgmma=false`（强制 SM100/103 ISA 隔离），启用 FP8 与 NVFP4 KV。
  - `Fa3HopperWgmmaTma`：`br=128, bc=64, num_warps=8, pipeline_stages=3`，`use_wgmma=true`（Hopper SM90 专属），`use_tma=true`，启用 FP8 KV。
  - `Fa2Sm120BlockScaled`：`br=64, bc=64, num_warps=4, pipeline_stages=2`，`use_sm120_block_scaled_mma=true`，`use_wgmma=false`，`use_tcgen05_tmem=false`（消费级 Blackwell SM120 不具备 Hopper `wgmma` 与数据中心级 `tcgen05`/TMEM）。
  - `Fa2WarpMma`：`br=64`，在 Ampere SM80（`CudaAmpereDcSm80`）上 `bc=64`，在 Ada/Turing 上 `bc=32`，`num_warps=4, pipeline_stages=2`。
  - `Fa1Tiled`：`br=32, bc=32, num_warps=4, pipeline_stages=1`。
  - `SdpaFallback`：`br=16, bc=16, num_warps=1, pipeline_stages=1`。
- **`FlashAttnCallDesc<'a>`**（`crates/synop-compute/src/flash_attn_port/port.rs`）：面向连续 `[B, H, S, D]` 张量的统一前向调用描述符（`q`、`k`、`v`、`is_causal`、`scale`、`sliding_window: Option<usize>`、`logit_softcap: Option<f32>`、`requested_version: Option<FlashAttentionVersion>`）。
- **`FlashAttnExecReceipt`**（`crates/synop-compute/src/flash_attn_port/port.rs`）：每次调用返回的遥测回执（`backend_name`、`version`、`arch_family`、`sm_arch`、`used_external_port`）。
- **`ExternalFlashAttnPort`**（`crates/synop-compute/src/flash_attn_port/port.rs`）：支持动态分发的（`Send + Sync`，通过 `const _: Option<&dyn ExternalFlashAttnPort> = None` 进行编译期校验）SPI，允许通过 `port_name`、`supported_version`、`supports_profile` 和 `forward_sdpa -> (DenseTensor, DenseTensor)` 接入第三方 FA2/FA3/FA4、FlashInfer、cuDNN SDPA、ROCm CK 或 Metal 注意力插件。
- **`ExternalFlashAttnCFn`**（`crates/synop-compute/src/flash_attn_port/port.rs`）：符号 `synop_ext_flash_attn_fwd_v1` 的标准 C-ABI 函数指针签名，接收 `(stream_ptr, q_ptr, k_ptr, v_ptr, out_ptr, lse_ptr, b, h_q, h_kv, s_q, s_k, head_dim, is_causal, sliding_window, scale, softcap, fa_version) -> i32`。
- **`DynamicLibFlashAttnPort`**（`crates/synop-compute/src/flash_attn_port/port.rs`）：零 crate 依赖的 `dlopen` 适配器，通过 `load_c_abi(path, name, version, min_sm, max_sm)` 封装 `Arc<DynamicLib>`（`synop-hal::pal`）。在活跃 `CudaStream` 上调用 C-ABI 符号前，严格校验 SM 范围 `[min_sm..=max_sm]` 与 ISA 兼容性。
- **`FlashAttnBackendRegistry`**（`crates/synop-compute/src/flash_attn_port/port.rs`）：进程全局 `OnceLock<RwLock<Vec<Arc<dyn ExternalFlashAttnPort>>>>` 注册表，提供 `global()`、`register()`（头部插入以获得最高分发优先级）、`unregister()` 与 `find_matching()`。
- **`resolve_flash_attention_version`**（`crates/synop-compute/src/flash_attn_port/dispatch.rs`）：强制执行硬性 ISA 护栏——在 SM100/SM120 上拒绝 `Fa3HopperWgmmaTma`，在 SM120 上拒绝 `Fa4BlackwellTcgen05Tmem` 并返回 `ComputeError::InvalidArgument`，否则默认采用 `profile.preferred_fa`。
- **`flash_attn_dispatch`**（`crates/synop-compute/src/flash_attn_port/dispatch.rs`）：顶层 Layer 1 分发器：优先查询 `FlashAttnBackendRegistry`；对于满足 `1 <= head_dim <= 128` 的原生 BF16 输入，自动路由至 Hopper WGMMA（`flash_attn_fa3_hopper_wgmma_bf16`）或 Blackwell `tcgen05`（`flash_attn_fa4_blackwell_tcgen05_bf16`）；否则按精确乒乓 SMEM 尺寸（FA3/FA4 8-warp CTA 为 `4 * bc_tile * head_dim * 4`）启动 SM 调优的 NVRTC 内核，或回退至精确 CPU 在线 softmax 参考实现（`cpu_flash_attn_exact`），完整支持 GQA、`s_k - s_q` 因果偏移、滑动窗口与 softcap。
- **`flash_attn_fa3_hopper_wgmma_bf16`**（`crates/synop-compute/src/flash_attn_port/dispatch.rs`）：直接面向 Hopper SM90a（`compute_90a`）第 4 代 Tensor Core 的入口函数，启动 2 个 warp-group（`256` 线程，`Br=128, Bc=64`）执行 `wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16`，根据 BF16 I/O 或 FP32 I/O 分别选择 `synop_fa3_hopper_tc_bf16_native_fwd` 或 `synop_fa3_hopper_tc_bf16_fwd`。
- **`flash_attn_fa4_blackwell_tcgen05_bf16`**（`crates/synop-compute/src/flash_attn_port/dispatch.rs`）：直接面向 Blackwell SM100a/SM103a（`compute_100a`）第 5 代 Tensor Core 的入口函数，启动 4 个 warp（`128` 线程 = 128 行 TMEM，`Br=128, Bc=64`），结合 `tcgen05.mma.cta_group::1.kind::f16` 与 `tcgen05.alloc`/`ld`/`st`/`dealloc`，在 $\le 80\text{ KiB}$ SMEM 内实现零 shuffle 在线 softmax。
- **`sdpa`、`sdpa_cached`、`sdpa_bwd`**（`crates/synop-compute/src/ops.rs`）：通用 Layer 1 缩放点积注意力前向（返回 `(out, lse)`）、KV 缓存前向，以及供自动微分 `Tape` 使用的精确重计算反向算子。

---

### 1.2 Flash-Decoding Split-K、FlashInfer Cascade LSE 与不规则变长注意力

#### 论文引文
- **Flash-Decoding**: Tri Dao, Daniel Haziza, Francisco Massa, Grigory Sizov. *"Flash-Decoding for long-context inference"*. PyTorch & Stanford CRFM Technical Blog, October 2023. [`pytorch.org/blog/flash-decoding/`](https://pytorch.org/blog/flash-decoding/) · [`crfm.stanford.edu/2023/10/12/flashdecoding.html`](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)
- **FlashInfer**: Zihao Ye, Lequn Chen, Ruihang Lai, Wuwei Lin, Yineng Zhang, Stephanie Wang, Tianqi Chen, Baris Kasikci, Vinod Grover, Arvind Krishnamurthy, Luis Ceze. *"FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving"*. 2025. [`arXiv:2501.01005`](https://arxiv.org/abs/2501.01005)

#### 核心思想与数学公式
在自回归解码阶段（$S_q = 1$、小批次 $B$），仅在 $(B, H)$ 维度并行会严重造成现代 GPU 利用率不足。**Flash-Decoding** 将 KV 序列切分为 $P$ 个分区（`num_splits`），跨 SM 并行计算局部输出 $(O^{(p)}, \text{LSE}^{(p)})$，再通过精确的 **Log-Sum-Exp 归约** 合并。**FlashInfer** 将这一代数结构推广为 **级联/共享前缀注意力（Cascade / Shared-Prefix Attention）** 与 **不规则变长（`cu_seqlens`）打包**，将共享前缀阶段 $(O_1, L_1)$ 与单请求后缀阶段 $(O_2, L_2)$ 合并，结果与单次全量注意力完全等价：

$$L_{\text{merged}} = \max(L_1, L_2) + \ln\!\left(e^{L_1 - \max(L_1, L_2)} + e^{L_2 - \max(L_1, L_2)}\right)$$

$$O_{\text{merged}} = e^{L_1 - L_{\text{merged}}} O_1 + e^{L_2 - L_{\text{merged}}} O_2$$

#### SynOP 实现对象（`synop-compute/src/serving_attn.rs`）
- **`VarlenFlashAttnParams`**：可复制配置结构体（`scale`、`is_causal`、`sliding_window: Option<usize>`、`logit_softcap: Option<f32>`），提供 `causal(head_dim)` 与 `bidirectional(head_dim)` 构造函数。
- **`flash_attn_varlen`**：零填充（zero-padding）不规则变长 FlashAttention，作用于打包后的 `[total_q, H_q, D]` 查询与 `[total_k, H_kv, D]` 键值张量，通过 `cu_seqlens_q[B+1]` 与 `cu_seqlens_k[B+1]`（`I32`，由 `i32_tensor_from_slice` 构建）索引。支持 GQA（`H_q % H_kv == 0`、`1 <= head_dim <= 256`）、滑动窗口与 softcap，并在原生 CPU 或 CUDA NVRTC 上返回 `(out, lse)`。驱动连续批处理（continuous batching）、混合分块预填充+解码以及 `HNetRaggedBackbone`。
- **`cascade_merge_lse`**：精确两阶段 LSE 合并器，接收 `(o1, lse1, o2, lse2)`（自动将非 F32 输出转为 FP32 累加后再转回），在原生 CPU 或 CUDA NVRTC 上执行。服务于级联共享前缀推理（`ComposableKvCache::attend_cascade_prefix_batch`）、StreamingLLM 双分支注意力汇聚解码（`attention_sink_decode_ex`、`turboquant_sink_attention_ex`）以及 Ring Attention 上下文并行。

---

### 1.3 FlexAttention（可编程分数修改与块掩码）

#### 论文引文
- **FlexAttention**: Juechu Dong, Boyuan Feng, Driss Guessous, Yanbo Liang, Horace He. *"FlexAttention: A Programming Model for Generating Optimized Attention Kernels"*. 2024. [`arXiv:2412.05496`](https://arxiv.org/abs/2412.05496)

#### 核心思想与数学公式
FlexAttention 无需为每一种掩码/偏置组合（因果掩码、滑动窗口、ALiBi、softcap、打包文档掩码）手写专用融合内核，而是定义了一个可编程的 **分数修改（score modification）** 函数 $f_{\text{mod}}$，将其嵌入分块 FlashAttention 内层循环中，并配合粗粒度 **`block_mask`** 跳过完全被掩码屏蔽的分块：

$$\tilde{S}_{b,h,q,k} = f_{\text{mod}}\!\left(\tau\, q_{b,h,q}^\top k_{b,h,k},\ b,\ h,\ q,\ k\right)$$

#### SynOP 实现对象（`synop-compute/src/ops.rs`）
- **`flex_attention_fwd`**：面向 4D `[B, H, S, D]` 张量（`F32`/`BF16`/`F16`）的 Layer 1 CPU + CUDA NVRTC 内核，接受 `score_mod: FlexScoreMod`（`none`、`causal`、`sliding_window`、`alibi`、`softcap`、`causal_softcap`、`sliding_window_softcap`、`document_mask`）、`window_size`、`scale`、`softcap`，以及可选的 `alibi_slopes`、`doc_ids` 与 `block_mask` 张量。

---

## 第 2 节：注意力投影、位置编码与 Transformer 基础组件

### 2.1 分组查询注意力（GQA）、滑动窗口注意力（SWA）与 Logit 软截断

#### 论文引文
- **GQA**: Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, Sumit Sanghai. *"GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints"*. EMNLP 2023. [`arXiv:2305.13245`](https://arxiv.org/abs/2305.13245)
- **Sliding Window Attention (Mistral 7B)**: Albert Q. Jiang, Alexandre Sablayrolles, Arthur Mensch, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, et al. (Mistral AI). *"Mistral 7B"*. 2023. [`arXiv:2310.06825`](https://arxiv.org/abs/2310.06825)
- **Local-Global Interleaving & Logit Soft-Capping (Gemma 2)**: Gemma Team (Google DeepMind). *"Gemma 2: Improving Open Language Models at a Practical Size"*. 2024. [`arXiv:2408.00118`](https://arxiv.org/abs/2408.00118)

#### 核心思想与数学公式
- **GQA**：将 $H_q$ 个查询头划分为 $H_{kv}$ 组（$g = H_q / H_{kv}$），每组共享一个 $(K, V)$ 头（$H_{kv} = H_q$ 时为 `MHA`，$H_{kv} = 1$ 时为 `MQA`），在保持 MHA 精度的同时将 KV 缓存显存与解码带宽开销降低 $g\times$。
- **SWA**：将注意力可见范围限制在 $q - W < k \le q$，将单层 KV 占用界定为 $O(W)$，同时 $L$ 层堆叠仍保留 $O(L \cdot W)$ 的有效感受野。
- **Logit 软截断（Logit Soft-Capping）**：在 softmax 之前通过 $S' = c \cdot \tanh(S / c)$（$c > 0$）平滑约束原始注意力分数，防止深层/宽网络中的注意力 logit 爆炸。

#### SynOP 实现对象（`synop-nn/src/universal_attn/`）
- **`AttentionMaskMode`**（`config.rs`）：穷举 6 变体枚举，涵盖：
  - `Causal`（$k \le q$）
  - `Bidirectional`（无掩码编码器/DiT/ViT）
  - `SlidingWindow { window_size }`（$q - W < k \le q$）
  - `CrossAttention`（Q 来自 `PORT_HIDDEN`，KV 来自 `PORT_ENCODER_KV`/`PORT_COND`）
  - `BlockDiffusion { block_size }`（块间因果 $\lfloor k/B \rfloor \le \lfloor q/B \rfloor$，块内双向）
  - `HybridPrefixBidirectional { prefix_len, block_len }`（TiDAR 单次前向完成因果干净前缀 + 块双向草稿/验证后缀）
- **`AttentionProjectionKind`**（`config.rs`）：用于选择 `StandardGqa { wq, wk, wv, n_heads, n_kv_heads, head_dim }`（强制约束 `n_heads % n_kv_heads == 0`）或 `MultiHeadLatent { wq_a, wq_b, wkv_a, wk_b, wv_b, n_heads, q_lora_rank, kv_lora_rank, qk_head_dim, v_head_dim }` 的枚举。
- **`UniversalAttentionConfig`**（`config.rs`）：完整配置结构体（`d_model`、`kv_in_dim`、`n_heads`、`n_kv_heads`、`head_dim`、`mask_mode`、`pos_encoding`、`qk_norm`、`qk_norm_eps`、`logit_softcap`、`use_bias`），内置 `causal_gqa`、`bidirectional` 与 `cross_attention` 预设。
- **`UniversalAttention`**（`config.rs`、`forward.rs`）：统一 Layer 3 注意力模块，实现 `Module`、`PortModule` 与 `SequenceMixer`（`mixer_kind() == SequenceMixerKind::SoftmaxAttention`），并完整传播 `ParamOverlay`（LoRA/Adapter/Quant）。在 `general_sdpa` 内部执行三层零 D2H 分发：(1) 针对标准 Causal/Bidirectional/CrossAttention 调用融合 L1 `sdpa`；(2) 针对 SWA、softcap、BlockDiffusion 与 HybridPrefixBidirectional 调用融合 L1 `block_diffusion_attn_fwd`；(3) 针对 ALiBi、2D 相对位置偏置、非对称 MLA `v_head_dim` 及任意加性掩码执行全设备驻留的批量 GEMM + `softmax`。

---

### 2.2 多头潜空间注意力（MLA — DeepSeek-V2 与 DeepSeek-V3）

#### 论文引文
- **DeepSeek-V2**: DeepSeek-AI. *"DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model"*. 2024. [`arXiv:2405.04434`](https://arxiv.org/abs/2405.04434)
- **DeepSeek-V3**: DeepSeek-AI. *"DeepSeek-V3 Technical Report"*. 2024. [`arXiv:2412.19437`](https://arxiv.org/abs/2412.19437)

#### 核心思想与数学公式
MLA 用联合低秩键值压缩替代完整多头 KV 缓存，将键值压缩至共享潜向量 $c_t^{KV} \in \mathbb{R}^{d_c}$（$d_c \ll H \cdot d_h$），并配以小维度的 **解耦 RoPE 键（decoupled RoPE key）** $k_t^R \in \mathbb{R}^{d_r}$：

$$c_t^{KV} = W^{DKV} h_t, \qquad k_t^C = W^{UK} c_t^{KV}, \qquad v_t^C = W^{UV} c_t^{KV}, \qquad k_t^R = \operatorname{RoPE}(W^{KR} h_t)$$

在解码阶段，**矩阵吸收（matrix absorption）** 将 $W^{UK}$ 直接折叠进查询投影（$q_{\text{abs}} = q^C (W^{UK})^\top$），从而直接针对缓存的潜向量计算注意力分数，全程无需物化完整键或值：

$$(q_t^C)^\top (W^{UK} c_j^{KV}) + (q_t^R)^\top k_j^R = \left((W^{UK})^\top q_t^C\right)^\top c_j^{KV} + (q_t^R)^\top k_j^R$$

#### SynOP 实现对象（`synop-nn`、`synop-compute`、`synop-serve`）
- **`UniversalAttention::new_mla` 与 `AttentionProjectionKind::MultiHeadLatent`**（`crates/synop-nn/src/universal_attn/config.rs`、`forward.rs`）：持有 `wq_a`（`d_model -> q_lora_rank`）、`wq_b`（`q_lora_rank -> n_heads * qk_head_dim`）、`wkv_a`（`d_model -> kv_lora_rank`）、`wk_b`（`kv_lora_rank -> n_heads * qk_head_dim`）、`wv_b`（`kv_lora_rank -> n_heads * v_head_dim`）及 `wo`（`n_heads * v_head_dim -> d_model`），具备完整 LoRA `ParamOverlay` 路径（`q_a_proj`、`q_b_proj`、`kv_a_proj`、`k_b_proj`、`v_b_proj`、`o_proj`）。
- **`mla_dense_fwd`**（`crates/synop-compute/src/ops.rs`）：Layer 1 矩阵吸收稠密 MLA 内核，接收 `q_nope [B, H, S_q, d_c]`、`q_pe [B, H, S_q, d_r]`、`c_kv [B, S_kv, d_c]`、`k_pe [B, S_kv, d_r]`（针对 `d_c <= 512, d_r <= 128` 与 `F32`/`BF16`/`F16` 提供 CUDA 快速路径）。
- **`absorbed_mla_paged_attention`**（`crates/synop-compute/src/serving_attn.rs`）：Layer 1 分页吸收 MLA 解码内核，通过 `block_tables` 与 `context_lens` 直接对物理潜空间页 `c_kv_cache [num_blocks, block_size, r]`（`1 <= r <= 512`）执行注意力计算，在 CPU 与 CUDA NVRTC 上返回 `(out_latent [B, H, r], lse [B, H])`。
- **`MlaLatentKvCache`、`MlaLatentKvStats`、`OffloadedMlaSequence`**（`crates/synop-serve/src/exec/composable_kv/mla_cache.rs`）：生产级 Layer 5 分页潜空间缓存，支持三种自动存储模式：(1) `FusedF32`（当 `r + d_pe <= 512` 时采用 `[B_phys, blk, r + d_pe]` 并运行融合 `absorbed_mla_paged_attention`），(2) `SplitF32`（当 `r + d_pe > 512` 时分离存储 `c_kv` 与 `k_pe`），以及 (3) `TurboQuantLatent`（通过 `TurboQuantPagedKvBuffers` 将 `c_kv` 填充至 2 的幂次 `storage_r <= 512` 后压缩存储，同时保持 `k_pe` 为精确 FP32）。支持 Quest 动态块稀疏解码（`set_block_sparse`）、零拷贝写时复制 `fork_sequence`、投机回滚 `rewind_sequence` 及完整 D2H/H2D 抢占（`offload_sequence_to_host` / `restore_sequence_from_host`）。

---

### 2.3 RoPE、YaRN、三维多模态 M-RoPE 与 ALiBi

#### 论文引文
- **RoPE**: Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, Yunfeng Liu. *"RoFormer: Enhanced Transformer with Rotary Position Embedding"*. 2021. [`arXiv:2104.09864`](https://arxiv.org/abs/2104.09864)
- **YaRN**: Bowen Peng, Jeffrey Quesnelle, Honglu Fan, Enrico Shippole. *"YaRN: Efficient Context Window Extension of Large Language Models"*. ICLR 2024. [`arXiv:2309.00071`](https://arxiv.org/abs/2309.00071)
- **3D Multimodal M-RoPE**: Peng Wang, Shuai Bai, Sinan Tan, Shijie Wang, Zhihao Fan, Jinze Bai, et al. (Qwen Team). *"Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution"*. 2024. [`arXiv:2409.12191`](https://arxiv.org/abs/2409.12191)
- **ALiBi**: Ofir Press, Noah A. Smith, Mike Lewis. *"Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation"*. ICLR 2022. [`arXiv:2108.12409`](https://arxiv.org/abs/2108.12409)

#### 核心思想与数学公式
- **RoPE**：以逆频率 $\theta_i = \theta_{\text{base}}^{-2i/d}$ 对维度对 $(x_i, x_{i+d/2})$（NeoX 对半切分）或 $(x_{2i}, x_{2i+1})$（交错排列）施加位置相关的二维旋转 $R_{\Theta, m}^d$，确保 $(R_m q)^\top (R_n k) = q^\top R_{n-m} k$ 严格仅依赖相对位置偏移 $n - m$。
- **YaRN（分段 NTK + 温度缩放）**：在波长斜坡区间 $[\beta_{\text{fast}}, \beta_{\text{slow}}]$ 上平滑混合内插频率（$\theta_i / s$）与外推频率（$\theta_i$），并以 $t^{-1} = m(s)^2$ 重缩放注意力 logit，其中 $m(s) = 0.1\,\text{mscale}\ln(s) + 1.0$。
- **3D M-RoPE**：将旋转通道划分为三个偶数分段 $(d_T, d_H, d_W)$，由三轴坐标 `pos_thw[3, B, S]` 驱动（对于文本 token，当 $T = H = W$ 时自动退化为 1D RoPE）。
- **ALiBi**：完全移除位置嵌入，改为施加静态无参线性惩罚 $-m_h |q - k|$，每头采用几何斜率 $m_h = 2^{-8h / H}$（当 $H$ 非 2 的幂时使用交错半步斜率）。

#### SynOP 实现对象（`synop-compute`、`synop-nn`、`SynOP-Serve`）
- **`rope` 与 `rope_bwd`**（`crates/synop-compute/src/ops.rs`）：基于 `[B, H, S, D]` 的设备驻留 NeoX 对半切分 1D RoPE 前向与解析反向算子，支持 `theta` 与 `pos_offset`。
- **`rope_with_pos_ids`**（`crates/synop-compute/src/kv_compress_ops.rs`）：通用 1D/部分 RoPE（`0 < rope_dim <= D`，偶数），接收任意 `I32` `pos_ids`（`[S]` 或 `[B, S]`），在 CPU 与 CUDA 上原生切换对半切分（`interleaved = false`）与 Meta/DeepSeek 交错（`interleaved = true`）布局。
- **`partial_mrope`**（`crates/synop-compute/src/hybrid_ops.rs`）：融合 CPU + CUDA NVRTC 交错三维多模态 RoPE，作用于 `q [B, H_q, S, D]`、`k [B, H_kv, S, D]` 与 `pos_thw [3, B, S]`（`I32`），支持部分旋转比例（例如 `mrope_section = [11, 11, 10]`、`rotary_dim = 64`、`pass_dim = 192`）。
- **`PositionEncodingKind`**（`crates/synop-nn/src/universal_attn/config.rs`、`forward.rs`）：5 变体枚举（`None`、`Rope { theta, pos_offset }`、`MultiAxisRope { theta, axis_dims: [usize; 3] }`、`Alibi`、`RelativeBias2D { window_h, window_w }`）。包含设备驻留的 `UniversalAttention::apply_multiaxis_rope`、精确的 `UniversalAttention::alibi_slopes(n_heads)`（同时处理 2 的幂与非 2 的幂头数）及 `UniversalAttention::build_relative_position_index_2d`。
- **`YarnScalingConfig`、`yarn_get_mscale`、`apply_yarn_rope_bhsd`**（`SynOP-Serve/src/models/deepseek_mla.rs`）：精确兼容 HuggingFace 的 YaRN 实现（`factor`、`original_max_position_embeddings`、`beta_fast`、`beta_slow`、`mscale`、`mscale_all_dim`），计算精确斜坡掩码、`mscale / mscale_all_dim` 旋转幅值缩放及 `DeepSeekMlaConfig::attn_scale()`（$d_{qk}^{-1/2} \cdot \text{yarn\_get\_mscale}(s, \text{mscale\_all\_dim})^2$）。

---

### 2.4 RMSNorm 与 SwiGLU 基础组件

#### 论文引文
- **RMSNorm**: Biao Zhang, Rico Sennrich. *"Root Mean Square Layer Normalization"*. NeurIPS 2019. [`arXiv:1910.07467`](https://arxiv.org/abs/1910.07467)
- **SwiGLU**: Noam Shazeer. *"GLU Variants Improve Transformer"*. 2020. [`arXiv:2002.05202`](https://arxiv.org/abs/2002.05202)

#### 核心思想与数学公式
- **RMSNorm** 省去了 LayerNorm 的均值去中心化步骤，以更低计算开销保留重缩放不变性：$\operatorname{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \varepsilon}} \odot w$。现代变体进一步引入零中心化残差权重 $(1 + w)$（Gemma/Qwen3-Next）、输出 SiLU 门控 $\operatorname{RMSNorm}(x) \odot \operatorname{SiLU}(g)$（Mamba-2/GDN）或 AdaLN 仿射调制 $\operatorname{RMSNorm}(x) \odot (1 + \gamma) + \beta$（DiT/MMDiT）。
- **SwiGLU** 使用门控双线性投影替代标准 MLP 非线性激活：$\operatorname{SwiGLU}(x) = \left(\operatorname{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\right) W_{\text{down}}$。

#### SynOP 实现对象（`synop-compute`、`synop-nn`）
- **`rmsnorm` 与 `rmsnorm_bwd`**（`crates/synop-compute/src/ops.rs`）：经 schema 校验（`RMS_NORM 0x0108`）的 CPU + CUDA RMSNorm，输出 `(normalized, rstd [F32])` 并提供精确反向传递。
- **`RmsNorm`**（`crates/synop-nn/src/layers.rs`）：Layer 3 模块，持有 `weight: DenseTensor [d_model]`（单位初始化）与 `eps: f32`，实现 `forward_train`（记录至磁带）、`forward_infer` 与 `forward_infer_with_overlay`。
- **`rmsnorm_zero_centered`、`rmsnorm_gated`、`adaln_rmsnorm`、`embedding_gather_f32`**（`crates/synop-compute/src/hybrid_ops.rs`）：融合 CPU + CUDA NVRTC 内核，分别实现零中心化 RMSNorm（$x \cdot \text{rsqrt}(\overline{x^2}+\varepsilon)\cdot(1+w)$）、SiLU 门控 RMSNorm、可广播 AdaLN 调制 RMSNorm，以及无需将数 GB 嵌入表上转型即可直接索引的 BF16/F32 词表 gather。
- **`swiglu` 与 `swiglu_bwd`**（`crates/synop-compute/src/ops.rs`）：跨 CPU 与 CUDA 的逐元素融合 $\operatorname{SiLU}(\text{gate}) \odot \text{up}$ 前向与反向内核。

---

## 第 3 节：原生稀疏、量化与多模态前沿注意力

### 3.1 MiniMax Sparse Attention 2（MSA2）、DeepSeek NSA 与 DeepSeek-V3.2 DSA

#### 论文引文
- **MiniMax Sparse Attention (MSA)**: MiniMax. *"MiniMax Sparse Attention"*. 2026. [`arXiv:2606.13392`](https://arxiv.org/abs/2606.13392)
- **MiniMax Sparse Attention 2 (MSA2)**: MiniMax. *"MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale"*. 2026. [`arXiv:2612.07395`](https://arxiv.org/abs/2612.07395)
- **Native Sparse Attention (NSA)**: Jingyang Yuan, Huazuo Gao, Damai Dai, Junyu Luo, Liang Zhao, Zhengyan Zhang, et al. (DeepSeek-AI). *"Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention"*. 2025. [`arXiv:2502.11089`](https://arxiv.org/abs/2502.11089)
- **DeepSeek-V3.2 / DSA**: DeepSeek-AI. *"DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models"*. 2025. [`arXiv:2512.02556`](https://arxiv.org/abs/2512.02556)

#### 核心思想与数学公式
硬件对齐的原生稀疏注意力采用双分支协同设计替代 $O(S^2)$ 稠密注意力：轻量级 **索引分支（Index Branch）** 选出因果可见的 Top-$K$ 键值块，而 **主分支（Main Branch）** 仅在这些选中块上执行精确注意力（始终强制纳入查询所在的局部块）。
- **MSA2 核心创新**：
  1. **无旋转值的共享 KV MQA（Shared-KV MQA with Rotary-Free Value）**：每个 token 仅存储一个共享 KV 向量 $c_j = [R_j c_j^R;\ c_j^N] \in \mathbb{R}^{d_h}$（`16 tokens × 256 dims × 1B FP8 = 4,096 B` = 严格对齐 4 KB 操作系统/PCIe 页）。键使用完整 $c_j[0..d_h]$，而值仅使用未旋转后缀 $v_j = c_j[d_R..d_h]$（$d_v = d_h - d_R$）。在反向传播中，$dK$ 与 $dV$ 在片上融合至单个 `dKVAccm` 缓冲区。
  2. **可学习探针 4× Softmax Pool 索引键**：在大小为 $C$ 的窗口 $W_g$ 内，使用初始化为 $\mathbb{E}[q^I]$ 的校准探针向量 $\hat{q} \in \mathbb{R}^{d_I}$ 对连续的 RoPE 后索引键 $k_j^I$ 进行压缩：$\tilde{k}_g = \sum_{j \in W_g} \operatorname{softmax}_j(\hat{q}^\top k_j^I / \sqrt{d_I})\, k_j^I$。
  3. **无 Exp 原始 Logit Max-Max 块打分**：通过 $s_{i,b} = \max_{h \in [H_I]} \max_{w \in b} (q_{i,h}^I)^\top \tilde{k}_w / \sqrt{d_I}$ 计算块分数，全程 **零 SFU `exp()` 指令**，并将每个候选块打包为保序 32 位键 `(ordered_f16_score << 16) | block_id`（支持 65,536 个块 = 1M+ token）。
  4. **共享 LSE 窗口 KL 蒸馏**：通过跨头共享对数归一化因子 $\bar{L} = \ln\left(\frac{1}{H_I}\sum_r e^{L_r}\right)$ 将压缩索引器 logit $\bar{s}_{h,g}$ 与停止梯度的主分支教师窗口概率 $P_{h,g}$ 对齐，分解为 $\mathcal{L}_{\text{distill}} + \mathcal{L}_{\text{head}}$，同时排除局部块以防止因果泄漏。
  5. **两层前瞻预取（2-Layer Lookahead Prefetch）**：将第 $n-2$ 层的隐藏状态 $x'_{n-2}$ 送入第 $n$ 层的 `lookahead_norm` + 索引器，提前两层从主机内存预取 4 KB FP8 KV 页。
- **NSA**：将三条门控分支（粗粒度压缩 token、Top-$N$ 精选细粒度块及局部滑动窗口）结合起来进行端到端训练。

#### SynOP 实现对象（`synop-compute`、`synop-nn`、`synop-serve`）
- **`msa2_softmax_pool_keys_fwd`**（`crates/synop-compute/src/frontier_ops.rs`）：CPU + CUDA NVRTC 内核（`synop_msa2_softmax_pool_keys_fwd`），对 `k_idx [B, S, d_I]` 执行寄存器分块的可学习探针 Softmax Pool（支持 `1 <= win_c <= 16`）。
- **`pack_msa2_score_block_u32` 与 `unpack_msa2_block_id`**（`crates/synop-compute/src/frontier_ops.rs`）：IEEE-754 F16 符号幅值位翻转编解码器，生成可单调排序的 `u32` 键 `(score_code << 16) | block_id`。
- **`msa2_exp_free_block_score_topk`**（`crates/synop-compute/src/frontier_ops.rs`）：CPU + CUDA NVRTC 内核（`synop_msa2_exp_free_block_score_fwd`），计算零 `exp()` Max-Max 因果块分数，并执行打包 `u32` Top-K 选块且保证局部块必选。
- **`msa2_shared_kv_sparse_attn_fwd` 与 `msa2_shared_kv_sparse_attn_bwd`**（`crates/synop-compute/src/frontier_ops.rs`）：Q 外层 / KV 内层共享 KV MQA 稀疏前向与反向内核（`synop_msa2_shared_kv_sparse_attn_fwd` / `_bwd`），对无旋转值切片 `kv_shared[d_r..d_h]` 进行读取，并将 $dK$ + $dV$ 合并至单个片上 `dkv_accm` 原子累加器。
- **`msa2_shared_lse_window_kl_loss`**（`crates/synop-compute/src/frontier_ops.rs`）：精确共享 LSE 窗口 KL 蒸馏损失，屏蔽查询所在局部块并返回 `(l_kl, l_head)`。
- **`KvSequenceCompressor`**（`crates/synop-nn/src/sparse_attn.rs`）：动态分发 SPI（`compressor_name`、`compression_ratio`、`compress_keys`），具备 5 种具体实现：
  - **`IdentityCompressor`**：1:1 token 索引器（DeepSeek DSA）。
  - **`AvgPoolCompressor`**：经由 `avg_pool_keys_fwd` 的窗口平均池化（Qwen QSA）。
  - **`SoftmaxPoolCompressor`**：持有可学习 `probe_q [d_idx]`，提供 `calibrate_from_queries`（$\hat{q} = \mathbb{E}[q^I]$）并分发至 `msa2_softmax_pool_keys_fwd`（MSA2）。
  - **`FpsL2KMeansCompressor`**：非平衡最远点采样（以最大 L2 范数键初始化）+ 分块 Lloyd L2 K-Means，用于保留离群键（MSA2 Appendix G / CSA）。
  - **`HeavyKvCompressor`**：通过 `residual_blend` 将重命中最大范数键与窗口均值融合（DeepSeek HCA）。
- **`SparseAttentionVariant`、`SparseAttentionConfig`、`SparseAttentionBlock`**（`crates/synop-nn/src/sparse_attn.rs`）：统一 `Module + PortModule + SequenceMixer`，支持 `Msa2`、`Dsa`、`Csa`、`Hca`、`Qsa` 与 `GatedMla`（SiLU 输出门 `o_gate_proj`）。暴露前瞻与蒸馏数据包端口 `PORT_LOOKAHEAD_HIDDEN`、`PORT_PRECOMPUTED_TOPK`、`PORT_SELECTED_TOPK` 与 `PORT_AUX_KL_LOSS`，并提供 `compute_indexer_topk` 与 `forward_detailed`。
- **`OffloadedKvPage`、`OffloadPrefetchStats`、`LookaheadPrefetchTicket`、`OffloadedSparseKvPrefetcher`** 及常量 `MSA2_OFFLOAD_BLOCK_TOKENS`（`16`）、`MSA2_OFFLOAD_HEAD_DIM`（`256`）、`MSA2_OFFLOAD_PAGE_BYTES`（`4096`）（`crates/synop-serve/src/offload_kv.rs`）：主机内存 4 KB FP8 E4M3 页存储（按 `max_abs / 240.0` 缩放的 `quantize_from_f32` / `dequantize_to_f32`）、有界 HBM LRU 缓存、两层前瞻 `schedule_lookahead_prefetch`，以及经由 `consume_prefetched_blocks` 的零 D2H D2D 装配。
- **`nsa_attention_fwd`、`dilated_sparse_attn_fwd`、`hca_attention_fwd`、`csa_attention_fwd`、`gdla_attention_fwd`**（`crates/synop-compute/src/ops.rs`）：直接面向三分支 DeepSeek NSA、LongNet 风格空洞注意力、重命中/压缩稀疏注意力（HCA/CSA）以及分组差分潜空间注意力（GDLA）的 Layer 1 CPU + CUDA 内核。

---

### 3.2 量化与多模态视频稀疏注意力（SageAttention、Radial Attention、SVG2）

#### 论文引文
- **SageAttention**: Jintao Zhang, Jia Wei, Pengle Zhang, Jun Zhu, Jianfei Chen. *"SageAttention: Accurate 8-Bit Attention for Plug-and-play Inference Acceleration"*. ICLR 2025. [`arXiv:2410.02367`](https://arxiv.org/abs/2410.02367)
- **SageAttention2**: Jintao Zhang, Haofeng Huang, Pengle Zhang, Jia Wei, Jun Zhu, Jianfei Chen. *"SageAttention2: Efficient Attention with Thorough Outlier Smoothing and Per-thread INT4 Quantization"*. ICML 2025. [`arXiv:2411.10958`](https://arxiv.org/abs/2411.10958)
- **Radial Attention**: Xingyang Li, Muyang Li, Tianle Cai, Haocheng Xi, Shuo Yang, Yujun Lin, et al. *"Radial Attention: O(n log n) Sparse Attention with Energy Decay for Long Video Generation"*. 2025. [`arXiv:2506.19852`](https://arxiv.org/abs/2506.19852)
- **Sparse VideoGen2 (SVG2)**: Shuo Yang, Haocheng Xi, Yilong Zhao, Muyang Li, Jintao Zhang, Han Cai, et al. *"Sparse VideoGen2: Accelerate Video Generation with Sparse Attention via Semantic-Aware Permutation"*. 2025. [`arXiv:2505.18875`](https://arxiv.org/abs/2505.18875)

#### 核心思想与数学公式
- **SageAttention（键离群值平滑 + 分块 INT8）**：利用 softmax 平移不变性（$\operatorname{softmax}(q^\top (K - \mathbf{1}\bar{k}^\top)) = \operatorname{softmax}(q^\top K)$），在按块对称 INT8 量化（$\hat{Q}, \hat{K} \in [-127, 127]$）前先减去通道级键均值 $\bar{k}_d = \frac{1}{N}\sum_t K_{t,d}$ 以抑制巨幅通道离群值，同时保持 softmax 与值累加在高精度下运行。
- **Radial Attention（$O(N \log N)$ 时空能量衰减）**：视频 DiT 的注意力能量随时间距离 $\Delta t = |t_q - t_k|$ 呈几何衰减。通过分配空间半窗宽度 $b(\Delta t) = \max\!\left(1,\ \lfloor W_0 / 2^{\lfloor \log_2(\Delta t + 1) \rfloor} \rfloor\right)$，将复杂度由 $O(N^2)$ 降至 $O(N \log N)$。
- **SVG2（语义感知 K-Means 置换）**：相比按固定空间坐标掩码（会将内存访问打散为离散读取），SVG2 通过 Lloyd K-Means 对键进行聚类，将 $(K, V)$ 置换为连续语义块，根据聚类中心路由查询（`top_k_clusters`），执行稠密块注意力后再逆向散射回原位置。

#### SynOP 实现对象（`synop-compute/src/multimodal_frontier_ops.rs`）
- **`sage_smooth_quant_attn`**：作用于 `[B, H_q, N, D]` / `[B, H_kv, N, D]`（`H_q % H_kv == 0`）的 CPU + CUDA NVRTC 内核，依次执行通道级键均值消除、按 `block_size` 对称 INT8 量化（`[-127, 127]`）、反量化整数点积打分、在线稳定 softmax 以及 FP32 值聚合（支持可选 `causal` 掩码）。
- **`radial_spatiotemporal_attn`**：CPU + CUDA NVRTC 内核，以 `i = t * spatial_tokens + s` 索引 3D `(T, S)` 序列，执行精确分层空间衰减 `band(dt) = (base_band_width >> floor_log2(dt + 1)).max(1)` 与可选 `causal_temporal` 未来帧掩码。返回 `(out [B, H, N, D], active_density)`，且单帧宽带退化为精确稠密 SDPA。
- **`svg2_semantic_block_sparse_attn`**：CPU + CUDA NVRTC 内核，针对每个 `(batch, h_kv)` 执行确定性步长初始化 Lloyd K-Means（`num_clusters`、`kmeans_iters`）、连续聚类置换、质心打分与 `top_k_clusters` 选择（强制保留每个查询所属聚类以保证严格正的 softmax 归一化）、块稀疏注意力以及逆向散射。返回 `(out, active_density)`，且当 `top_k_clusters == num_clusters` 时精确等价于稠密 SDPA。

---

## 第 4 节：长上下文推理服务 KV 显存、前缀树、剪枝与在线量化

### 4.1 PagedAttention（vLLM）与 RadixAttention（SGLang）

#### 论文引文
- **PagedAttention (vLLM)**: Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica. *"Efficient Memory Management for Large Language Model Serving with PagedAttention"*. SOSP 2023. [`arXiv:2309.06180`](https://arxiv.org/abs/2309.06180)
- **RadixAttention (SGLang)**: Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, Ying Sheng. *"SGLang: Efficient Execution of Structured Language Model Programs"*. NeurIPS 2024. [`arXiv:2312.07104`](https://arxiv.org/abs/2312.07104)

#### 核心思想与数学公式
- **PagedAttention**：将每条序列的 KV 缓存切分为固定包含 $B_{\text{tok}}$ 个 token 的逻辑块，通过每序列块表 $\pi_s[j] \in \{0, \dots, M-1\}$ 映射至非连续物理页。彻底消除内外部碎片，并为束搜索与共享前缀实现单页 $O(1)$ 写时复制（Copy-on-Write，CoW）。
- **RadixAttention**：将已缓存的 KV 页组织在以 token 页序列为键的 LRU **基数树（radix tree）** 中，实现多轮对话、智能体与少样本提示间的自动前缀复用，免去重复预填充计算。

#### SynOP 实现对象（`synop-compute/src/serving_attn.rs`、`synop-serve/src/core/kv/`、`synop-serve/src/core/prefix_radix.rs`）
- **`KvCacheStorageMode`**（`serving_attn.rs`）：存储格式枚举（`F32`、`Int8PerToken`、`Fp8E4M3PerToken`）。
- **`PagedAttentionParams`**（`serving_attn.rs`）：解码配置结构体（`scale`、`num_splits`、`kv_mode`、`sliding_window`、`num_sink_tokens`、`logit_softcap`），提供 `default_for_head_dim`。
- **`paged_kv_scatter` 与 `paged_attention_splitk`**（`serving_attn.rs`）：Layer 1 CPU + CUDA NVRTC 内核，将新 token `[N, H_kv, D]` 散射写入物理 `[num_blocks, block_size, H_kv, D]` 显存板（融合 INT8/FP8 量化），并运行非连续 Split-K FlashDecoding，完整支持在线 softmax LSE 归约、GQA、滑动窗口、注意力汇聚可见性（`t < num_sink_tokens || t >= ctx_len - window`）、softcap 与实时反量化。
- **`PagedBlockId`、`PageLeaseKind`、`KvQuantKind`**（`core/kv/types.rs`）：固定布局 POD 标识符——4B `PagedBlockId(u32)`、1B `PageLeaseKind`（`DmaRead`/`DmaWrite`/`HostSwapDma`）与 1B `KvQuantKind`（`UnquantizedDense`、`Fp8E4M3Fn`、`Fp8E5M2`、`Fp8E4M3Fnuz`、`Int4SymmetricGroup`、`Int4AsymmetricGroup`、`MlaCompressedLatent`、`TurboQuant3Bit`、`TurboQuant4Bit`）。
- **`KvPageEntry`（16B）、`KvRewindReceipt`（32B）、`KvBlockQuantDesc`（48B）、`SeqLayerReady`（64B）**（`core/kv/types.rs`）：经编译期尺寸/对齐校验的纯 C99 POD。`KvBlockQuantDesc` 为稠密 F32 与 TurboQuant 3/4-bit 布局计算精确 `block_bytes`，生成 32 位 FNV-1a `quant_fingerprint()` 防止跨精度基数缓存污染，并通过 `resolve_dtype_for_profile` 校验硬件 dtype 兼容性。`SeqLayerReady` 内嵌 24B `HalEventToken` DMA 栅栏以实现零延迟调度器唤醒（`deliver_to`）。
- **`PagedKvPool`、`PagedBlockLease`、`PageLeaseGuard`**（`core/kv/pool.rs`）：物理页池，每块使用单个位打包 `AtomicU64` 状态字（`[ref:24 | dma_pin:24 | gen:12 | flags:4]`）。`PagedBlockLease` 提供 RAII 引用计数所有权、`clone_ref()`（$O(1)$ CoW）与 `acquire_dma_pin()`。`PageLeaseGuard` 在 DMA 完成（`dma_pin_cnt == 0`）之前封存物理页，防止抢占、逐出以及投机回滚引发的 UAF。
- **`KvBlockTable`（`PagedKvBlockTable`）与 `KvCacheManager`**（`core/kv/manager.rs`）：每序列逻辑到物理页映射表，提供 `attach_prefix_leases`、`cow_fork` 与 `truncate_to_tokens`（立即释放未钉住尾部页，并将 DMA 钉住页标记为 `FLAG_DEFERRED_RECLAIM`）。`KvCacheManager` 负责多序列分配、预留预热、OOM 恢复（`OOM_PRIORITY = 48`，严格在锁外释放）、分叉纪元安全（`ForkEpochStamp`）及主机换出/换入。
- **`RadixEdgeKey`**（`core/prefix_radix.rs`）：防碰撞四元组隔离键 `(page_tokens, adapter_slot_id, mm_hash: ModalityHash, quant_fingerprint)` 附带预计算 64 位 FNV-1a 哈希——从结构上杜绝跨 LoRA、跨多模态与跨精度的 KV 缓存污染。
- **`PrefixCacheMetrics`（64B POD）、`RadixEvictionGuard`、`PrefixMatchResult`、`PrefixRadixCache`**（`core/prefix_radix.rs`）：基于 Arena 的 LRU 基数前缀缓存（`OOM_PRIORITY = 8`，位于 OOM 回收阶梯首位），提供 `match_prefix_and_fork`（单页 $O(1)$ CoW + RAII 分支逐出封存）、`insert_committed_prefix`、`release_sequence_prefix_refs` 与 DMA 钉住安全的 `evict_lru_pages`（跳过已钉住页并严格在锁外释放租约）。

---

### 4.2 StreamingLLM、SnapKV、FastKV（TSP）、DuoAttention 与 Quest 动态块稀疏

#### 论文引文
- **StreamingLLM**: Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, Mike Lewis. *"Efficient Streaming Language Models with Attention Sinks"*. ICLR 2024. [`arXiv:2309.17453`](https://arxiv.org/abs/2309.17453)
- **SnapKV**: Yuhong Li, Yingbing Huang, Bowen Yang, Bharat Venkitesh, Acyr Locatelli, Hanchen Ye, Tianle Cai, Patrick Lewis, Deming Chen. *"SnapKV: LLM Knows What You are Looking for Before Generation"*. NeurIPS 2024. [`arXiv:2404.14469`](https://arxiv.org/abs/2404.14469)
- **FastKV (TSP)**: Dongwon Jo, Jiwon Song, Yulhwa Kim, Jae-Joon Kim. *"FastKV: KV Cache Compression for Fast Long-Context Processing with Token-Selective Propagation"*. ACL Findings 2025. [`arXiv:2502.01068`](https://arxiv.org/abs/2502.01068)
- **DuoAttention**: Guangxuan Xiao, Jiaming Tang, Jingwei Zuo, Junxian Guo, Shang Yang, Haotian Tang, Yao Fu, Song Han. *"DuoAttention: Efficient Long-Context LLM Inference with Retrieval and Streaming Heads"*. ICLR 2025. [`arXiv:2410.10819`](https://arxiv.org/abs/2410.10819)
- **Quest**: Jiaming Tang, Yilong Zhao, Kan Zhu, Guangxuan Xiao, Baris Kasikci, Song Han. *"Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference"*. ICML 2024. [`arXiv:2406.10774`](https://arxiv.org/abs/2406.10774)

#### 核心思想与数学公式
- **StreamingLLM**：保留起始 $S_{\text{sink}}$ 个注意力汇聚 token（吸收多余 softmax 概率质量）与最近 $W$ 个滚动窗口 token，使无限长度生成流的 KV 显存保持 $O(1)$。
- **SnapKV**：利用提示词末尾的观测窗口 $W_{\text{obs}}$ 对历史 token 重要性投票 $I_{h, j} = \frac{1}{W_{\text{obs}} g}\sum_{q \in W_{\text{obs}}}\sum_{h_q \in G(h)} \operatorname{softmax}(q_{h_q}^\top K_h / \sqrt{d})_j$，通过 1D 池化（核大小 $k$ 的 `Max` 或 `Avg`）平滑 $I_{h,\cdot}$ 以保留连续语义簇，固定保留汇聚 token 与观测窗口，并按头保留中间 Top-$K$ token。
- **FastKV（TSP）**：在指定中间层 $\ell_{\text{TSP}}$ 评估 token 重要性，仅将比例为 $\rho_{\text{TSP}}$ 的隐藏状态传播至更深层（降低预填充 FLOPs），干净地将预填充 token 传播与各层 SnapKV 解码保留预算 **解耦**。
- **DuoAttention**：在全局范围内将 KV 头划分为 **检索头（Retrieval heads）**（保留全量或 SnapKV 预算 KV）与 **流式头（Streaming heads）**（使用有界汇聚+窗口 KV），并重排投影权重使两类头各自占据连续切片，实现零 gather 开销。
- **Quest**：无损保留全部物理 KV 块，同时维护每块坐标包围盒 $(k_{\min}[b,h,d], k_{\max}[b,h,d])$，通过精确点积上界对当前实时解码查询的每个候选块打分：

$$U_{b, h_{kv}} = \max_{h_q \in G(h_{kv})} \tau \sum_{d=0}^{D-1} \max\!\left(q_{h_q,d} \cdot k_{\min}[b,h_{kv},d],\ q_{h_q,d} \cdot k_{\max}[b,h_{kv},d]\right)$$

#### SynOP 实现对象（`synop-compute/src/kv_compress_ops.rs`、`serving_attn.rs`、`synop-serve/src/exec/composable_kv/`）
- **`KvPoolKind` 与 `ObsWindowSelectParams`**（`kv_compress_ops.rs`）：1D 池化枚举（`Max`/`Avg`）及选点参数包（`obs_window`、`num_sink_tokens`、`kv_budget`、`pool_kernel`、`pool_kind`、`scale`、`logit_softcap`、`shared_across_heads`）。
- **`obs_window_attn_scores`、`pool1d_importance_scores`、`select_obs_window_indices`、`gather_kv_by_head_indices`**（`kv_compress_ops.rs`）：完整 Layer 1 CPU + CUDA NVRTC 流水线，依次计算 GQA 平均因果观测窗口注意力分数 `[H_kv, S]`、对称 1D 池化、严格递增的确定性保留索引选择（共享 `[K]` 或按头 `[H_kv, K]`），以及将 KV 紧缩收集至稠密 `[K, H_kv, D]`。
- **`compute_head_retrieval_scores`、`reorder_weight_rows_by_heads`、`reorder_weight_cols_by_heads`**（`kv_compress_ops.rs`）：Layer 1 DuoAttention 校准原语，计算中间上下文注意力质量 `[H_kv]`（$S_{\text{sink}} \le t_k < t_q - W_{\text{recent}}$），并提供保持 dtype（`F32`/`BF16`/`F16`）的头置换工具以实现零 gather 连续检索/流式切分。
- **`paged_kv_block_minmax_reset`、`paged_kv_block_minmax_update`、`quest_block_sparse_scores`**（`kv_compress_ops.rs`）：无锁 CUDA（`atomicCAS` 浮点最小/最大）与 CPU 物理块包围盒维护，以及精确 GQA 上界块打分器，返回 `[B, H_kv, max_blocks]`（越界为 `-1e30`，未索引哨兵为 `+1e30`）。
- **`attention_sink_decode` 与 `attention_sink_decode_ex`**（`serving_attn.rs`）：解耦 StreamingLLM 解码器，分别在固定汇聚 KV 与滑动窗口 KV 上执行 `flash_attn_varlen`，再通过精确 `cascade_merge_lse` 合并（支持可选 `logit_softcap`）。
- **`KvCompressionCodec`、`AttentionExecutionMode`、`RecurrentKvCacheMode`、`LayerKvConfig`、`ServingComboSpec`**（`composable_kv/spec.rs`）：正交组合矩阵，将 5 种执行布局（`FlashAttention`、`PagedAttention`、`AttentionSink`、`PagedAttentionSink`、`CascadePrefixPaged`）与 8 种编解码器（`F32`、`Int8PerToken`、`Fp8E4M3PerToken`、`TurboQuant2BitQjl`、`TurboQuant3BitFast`、`TurboQuant3BitQjl`、`TurboQuant4BitFast`、`TurboQuant4BitQjl`）正交组合，外加面向循环深度模型的 `RecurrentKvCacheMode`（`PerLoop` 与 `LastLoop`）和异构 `LayerKvConfig`（`qk_head_dim != v_head_dim`、每层 `sliding_window`、`logit_softcap`、`attn_scale`）。
- **`BlockSparseConfig`、`KvScorePoolMode`、`SnapKvConfig`、`FastKvTspConfig`、`KvPruningPolicy`**（`composable_kv/policy.rs`）：经校验的配置结构体，强制执行精确预算不变量（`obs_window + num_sink_tokens <= kv_budget`、`target_tsp_len`、`effective_layer_prefill_kv_len`）。
- **`DuoLayerHeadSpec`、`DuoHeadProfile`、`DuoSplitRuntime`**（`composable_kv/policy.rs`、`duo_cache.rs`）：全局跨层检索头排序（`from_scores`）、GQA 查询头顺序展开（`q_head_order` / `inverse_q_head_order`）、零依赖 JSON 往返序列化（`to_json` / `from_json`），以及连续切分子缓存运行时（`ret_cache` + `str_cache`，仅在混合层调用 `slice_dim` / `cat_dim`）。
- **`ComposableKvCache`、`ComposableKvStats`、`OffloadedKvSequence`**（`composable_kv/cache.rs`）：统一 Layer 5 推理服务 KV 门面，整合全部 `ServingComboSpec` 组合、SnapKV/FastKV 预填充剪枝、Quest 动态块稀疏解码（`set_block_sparse`）、DuoAttention 校准探针（`start_duo_calibration` / `finish_duo_calibration`）与切分执行（`new_with_duo_profile`）、级联前缀批处理（`attend_cascade_prefix_batch`）、投机验证（`verify_layer_causal`）与回滚（`rewind_sequence`）、D2D CoW `fork_sequence` 及主机抢占（`offload_sequence_to_host` / `restore_sequence_from_host`）。

---

### 4.3 TurboQuant 与 1-Bit QJL 无偏内积残差校正

#### 论文引文
- **QJL**: Amir Zandieh, Majid Daliri, Insu Han. *"QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead"*. AAAI 2025. [`arXiv:2406.03482`](https://arxiv.org/abs/2406.03482)
- **TurboQuant**: Amir Zandieh, Majid Daliri, Majid Hadian, Vahab Mirrokni. *"TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate"*. ICLR 2026. [`arXiv:2504.19874`](https://arxiv.org/abs/2504.19874)

#### 核心思想与数学公式
数据无关的在线向量量化彻底消除了离线校准与每块最大/最小元数据开销：
1. **正交随机预处理（Orthogonal Random Preconditioning）**：对归一化向量 $u = x / \|x\|_2$ 施加正交随机化 Hadamard 旋转 $R = \frac{1}{\sqrt{D}} H_D D_{\text{sign}}$（寄存器内 $O(D \log D)$ 快速 Walsh-Hadamard 变换，严格满足 $R^\top R = I$），使各坐标近似服从独立同分布 $\mathcal{N}(0, 1/D)$。
2. **第 1 阶段 — 最优 Lloyd-Max 标量量化（PolarQuant）**：使用按 $1/\sqrt{D}$ 缩放的精确高斯 Max-Lloyd 质心，将 $u$ 的每个旋转坐标量化为 2、3 或 4 bit，仅存储位打包编码与单个 FP32 范数 $r = \|x\|_2$。
3. **第 2 阶段 — 1-Bit QJL 无偏内积残差校正**：由于 MSE 最优量化器会在键向量上引入内积偏差，将单位球残差 $e = u - \hat{u}$ 经由独立随机变换 $S$ 投影，存储 $\gamma = \|e\|_2$ 与 1-bit 符号 $z = \operatorname{sign}(S e) \in \{\pm 1\}^D$。内积估计量 $\hat{y} = r \left(\langle R q, \hat{u} \rangle + \gamma \sqrt{\frac{\pi}{2}}\frac{1}{D}\langle S q, z \rangle\right)$ **严格无偏**（$\mathbb{E}[\hat{y}] = \langle q, x \rangle$）。
4. **零逆旋转解码（Zero-Inverse-Rotation Decode）**：由于 $R$ 正交，$\langle q, k \rangle = \langle R_k q, R_k k \rangle$ 且 $\sum_j p_j v_j = R_v^\top \left(\sum_j p_j (R_v v_j)\right)$：每个查询仅需旋转一次，所有 K/V 页直接在旋转空间内打分与累加，仅对最终归约输出执行一次逆变换 $R_v^\top$。

#### SynOP 实现对象（`synop-compute/src/turboquant.rs`）
- **`TurboQuantBits`**：`#[repr(u8)]` 枚举（`Bits2 = 2`、`Bits3 = 3`、`Bits4 = 4`），提供 `from_u8`、`bits()` 与 `packed_bytes(head_dim)`。
- **`TurboQuantConfig`**：逐层量化配置（`bits_k`、`bits_v`、`enable_qjl_k`、确定性 SplitMix64 种子 `seed_k`、`seed_v`、`seed_qjl`），提供命名预设 `balanced_3bit_qjl`、`fast_3bit`、`ultra_2bit_qjl`、`high_4bit`、`for_layer`，以及精确的 `effective_bits_per_elem` 与 `compression_ratio_vs_bf16`。
- **`LLOYD_MAX_2BIT`、`LLOYD_MAX_2BIT_THRESH`、`LLOYD_MAX_3BIT`、`LLOYD_MAX_3BIT_THRESH`、`LLOYD_MAX_4BIT`、`LLOYD_MAX_4BIT_THRESH`**：预计算的精确高斯 `N(0, 1)` Max-Lloyd 质心与决策边界（4、8、16 级）。
- **`validate_turboquant_head_dim`**：强制校验寄存器内 WHT 蝶形阶段所需的 2 的幂次 `head_dim` 位于 `[16, 512]`。
- **`TurboQuantPagedKvBuffers`**：物理分页池，持有 `k_packed`、`v_packed`（`U8`）、`k_norms`、`v_norms`（`F32`），以及可选的 `k_qjl_signs`（`[B_phys, blk, H_kv, D/8]` `U8`）与 `k_qjl_gammas`（`F32`），提供 `allocate` 与 `total_bytes`。
- **`turboquant_paged_kv_scatter`、`turboquant_paged_attention_splitk`、`turboquant_dequantize_slots`**：CPU + CUDA NVRTC 内核，分别执行实时 WHT 旋转 + Lloyd-Max + QJL 物理页散射写入、基于打包页的零逆旋转 Split-K FlashDecoding 以及精确槽位反量化。
- **`TurboQuantCompressedTensor`、`turboquant_quantize_kv`、`turboquant_dequantize_kv`**：布局无关的连续压缩 KV 表示（`packed`、`norms`、可选 `qjl_signs`/`qjl_gammas`），通过零拷贝单块重塑（`as_single_block_k_v`）复用完全相同的 WHT + Lloyd-Max + QJL 内核。
- **`turboquant_flash_attention`、`turboquant_flash_attention_ex`、`turboquant_sink_attention`、`turboquant_sink_attention_ex`**：零逆旋转连续 TurboQuant FlashAttention（支持 `sliding_window` 与 `logit_softcap`）以及混合 StreamingLLM Attention Sink × TurboQuant（将汇聚 token 保留为精确 FP32，使用 TurboQuant 压缩滑动窗口，并通过 `cascade_merge_lse` 合并）。

---

## 第 5 节：线性注意力、状态空间模型、Delta-Rule RNN 与测试时记忆

### 5.1 线性注意力、RetNet、GLA 与 MiniMax-01 Lightning Attention（加性与门控衰减）

#### 论文引文
- **Linear Attention**: Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, François Fleuret. *"Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention"*. ICML 2020. [`arXiv:2006.16236`](https://arxiv.org/abs/2006.16236)
- **RetNet**: Yutao Sun, Li Dong, Shaohan Huang, Shuming Ma, Yuqing Xia, Jilong Xue, Jianyong Wang, Furu Wei. *"Retentive Network: A Successor to Transformer for Large Language Models"*. 2023. [`arXiv:2307.08621`](https://arxiv.org/abs/2307.08621)
- **Gated Linear Attention (GLA)**: Songlin Yang, Bailin Wang, Yikang Shen, Rameswar Panda, Yoon Kim. *"Gated Linear Attention Transformers with Hardware-Efficient Training"*. ICML 2024. [`arXiv:2312.06635`](https://arxiv.org/abs/2312.06635)
- **MiniMax-01 Lightning Attention**: MiniMax. *"MiniMax-01: Scaling Foundation Models with Lightning Attention"*. 2025. [`arXiv:2501.08313`](https://arxiv.org/abs/2501.08313)

#### 核心思想与数学公式
移除 softmax 可释放矩阵乘法结合律，将历史压缩进固定尺寸矩阵状态 $S_t \in \mathbb{R}^{D_k \times D_v}$，实现 $O(T)$ 时间复杂度与 $O(1)$ 推理显存占用：

$$S_t = \operatorname{Diag}(\alpha_t)\, S_{t-1} + \beta_t\, k_t v_t^\top, \qquad y_t = S_t^\top q_t$$

- **StandardLinear**：核特征映射 $\phi(x) = \operatorname{ELU}(x) + 1$，$\alpha_t = \mathbf{1}$，$\beta_t = 1$。
- **RetNet**：固定多尺度逐头几何衰减 $\gamma_h = 1 - 2^{-5 - h}$，$\beta_t = 1$。
- **GLA**：数据依赖的逐通道遗忘门 $\alpha_t = \sigma(W_\alpha x_t) \in (0, 1)^{D_k}$，配以门控 RMSNorm 输出。
- **Lightning Attention**：按深度与注意力头缩放的固定指数斜率衰减 $\gamma_{l,h} = \exp\!\left(-2^{-8(h+1)/H}\cdot\max(1 - l/L, 0.1)\right)$，在混合线性+GQA 堆叠中结合 SiLU 激活的 Q/K/V 与门控 RMSNorm 读出。

#### SynOP 实现对象（`synop-nn/src/linear_attn/`、`synop-compute/src/specialized_ops.rs`、`SynOP-Serve/src/models/hybrid_sequence.rs`）
- **`LinearAttnRecurrenceMode`**（`crates/synop-compute/src/specialized_ops.rs`）：区分 `Additive`（$S_t = \operatorname{Diag}(\alpha_t)S_{t-1} + \beta_t k_t v_t^\top$）与 `GatedDelta`（$S_{\text{dec}} = \operatorname{Diag}(\alpha_t)S_{t-1},\ u_t = S_{\text{dec}}^\top k_{\text{erase},t},\ S_t = S_{\text{dec}} + \beta_t k_t(v_t - u_t)^\top$）的枚举。
- **`linear_attention_recurrence`**（`crates/synop-compute/src/specialized_ops.rs`）：统一 Layer 1 CPU + CUDA NVRTC 内核（`synop_s_linear_attn_fwd`），作用于 `q/k [B, H, T, D_k]`（`1 <= D_k <= 256`）、可选解耦 `k_erase`、`v [B, H, T, D_v]`、标量 `[B, H, T, 1]` 或向量 `[B, H, T, D_k]` 衰减 `alpha`、`beta [B, H, T]` 及可选 `init_state [B, H, D_k, D_v]`，返回 `(y, final_state)`。
- **`LinearAttentionVariant`**（`crates/synop-nn/src/linear_attn/mixer.rs`）：统一 `StandardLinear`、`RetNet`、`Gla`、`Mamba2Ssd`、`DeltaNet`、`Gdn`、`Gdn2` 与 `Kda` 的 8 变体枚举。
- **`SequenceMixerKind` 与 `SequenceMixer`**（`crates/synop-nn/src/linear_attn/mixer.rs`）：支持动态分发的类等价 SPI（`mixer_kind`、`d_model`、`is_recurrent_o1`、`recurrent_state_shape`、`forward_sequence_with_state`），由 `UniversalAttention`、`LinearAttention`、`SsmBlock` 与 `SparseAttentionBlock` 统一实现。
- **`LinearAttentionConfig` 与 `LinearAttention`**（`crates/synop-nn/src/linear_attn/layer.rs`）：Layer 3 模块，实现 `Module + PortModule + SequenceMixer`（配备 `PORT_STATE_IN` / `PORT_STATE_OUT` 与完整 `ParamOverlay`），持有各变体专用投影（`wq`、`wk`、可选 `wk_erase`、`wv`、可选低秩 `w_alpha_in`/`w_alpha_out`、可选 `w_beta`、可选 `w_g_in`/`w_g_out`、`out_norm`、`wo`），执行设备驻留的 L2 QK 归一化（`eps=1e-6`）与 `exp(-softplus(x))` 截断。
- **`HybridSequenceBlock`**（`crates/synop-nn/src/linear_attn/mixer.rs`）：多态 Transformer/混合块，持有 `norm1`、`mixer: Arc<dyn SequenceMixer>`、`norm2` 及 SwiGLU FFN（`w_gate`、`w_up`、`w_down`），通过单一 `PortModule` 接口支持任意混合比例（例如 3:1 GDN:GQA、3:1 KDA:MLA、Jamba/Zamba）。
- **`LightningLinearLayer`**（`SynOP-Serve/src/models/hybrid_sequence.rs`）：生产级 MiniMax-01/M1 层，持有 `q_proj`、`k_proj`、`v_proj`、`g_proj`、`o_proj`、`norm_w` 与按深度缩放的 `head_decay [num_heads]`，以 $O(1)$ 状态传递执行循环更新。

---

### 5.2 Mamba（S6）与 Mamba-2 状态空间对偶（SSD）

#### 论文引文
- **Mamba (S6)**: Albert Gu, Tri Dao. *"Mamba: Linear-Time Sequence Modeling with Selective State Spaces"*. COLM 2024. [`arXiv:2312.00752`](https://arxiv.org/abs/2312.00752)
- **Mamba-2 (SSD)**: Tri Dao, Albert Gu. *"Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality"*. ICML 2024. [`arXiv:2405.21060`](https://arxiv.org/abs/2405.21060)

#### 核心思想与数学公式
- **Mamba（选择性 SSM / S6）**：以输入依赖投影 $(\Delta_t, B_t, C_t)$ 取代线性时不变 SSM 参数，通过零阶保持离散化 $\bar{A}_t = \exp(\Delta_t A)$、$\bar{B}_t = \Delta_t B_t$ 得到选择性递推 $h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t$、$y_t = C_t^\top h_t + D x_t$，前置短因果深度卷积 `Conv1d + SiLU` 并后接 SiLU 乘法门控。
- **Mamba-2（状态空间对偶）**：证明标量单位阵结构化 SSM（$A_t = a_t I$）与 $N$-半可分矩阵上的掩码线性注意力互为对偶，从而支持基于 Tensor Core 的分块矩阵乘法，并可直接通过统一加性线性注意力递推执行（`alpha = exp(-softplus(g))`，`beta = softplus(dt)`）。

#### SynOP 实现对象（`synop-compute`、`synop-nn`、`synop-serve`、`SynOP-Serve`）
- **`ssm_scan` 与 `ssm_scan_bwd`**（`crates/synop-compute/src/specialized_ops.rs`）：通用 CPU + CUDA 选择性扫描（`n_state <= 32`），返回 `(y, h_states)` 并提供已集成至 `synop-math::Tape` 的解析反向 `(dx, da, db, dc)`。
- **`mamba1_s6_fwd`、`mamba2_ssd_fwd`、`mamba3_fwd`、`s4_fwd`、`lmu_fwd`、`hippo_matrix`**（`crates/synop-compute/src/ops.rs`）：专用 Layer 1 CPU + CUDA 内核，覆盖 Mamba-1 S6（`N <= 64`，可选 `d_skip` 与 `z_gate`）、Mamba-2 SSD（`N <= 256`，返回 `(out, final_state)`）、Mamba-3（5D MIMO 指数梯形离散化 + 复数 RoPE 状态）、S4 复对角全局 FFT 卷积（CUDA 上调用 `cuFFT`）、Legendre 记忆单元（`lmu_fwd`）以及 HiPPO（`"legs"`/`"legt"`）状态矩阵构造。
- **`causal_conv1d_silu`**（`crates/synop-compute/src/hybrid_ops.rs`）：统一预填充 / 分块预填充 / $O(1)$ 解码的深度因果 Conv1d + SiLU 内核（`x [B, C, S]`、`weight [C, K]` 或 `[C, 1, K]`、`K >= 2`），在 CPU 与 CUDA NVRTC 上原地更新 `[B, C, K-1]` 环形缓冲区 `conv_state`。
- **`SsmBlock`**（`crates/synop-nn/src/specialized.rs` 与 `linear_attn/mixer.rs`）：Layer 3 选择性 SSM 模块（`w_a`、`w_b`、`w_c`、`w_out`），实现 `Module + UnaryModule + PortModule + SequenceMixer`（`SequenceMixerKind::StateSpaceModel`，`is_recurrent_o1() == true`）。
- **`parallel_associative_scan` 与 `parallel_associative_scan_bwd`**（`crates/synop-compute/src/special_domain_ops/scan_ttt.rs`）：面向一般线性递推 $h_t = a_t h_{t-1} + b_t$ 的 Blelloch 工作高效树并行前缀扫描，在 CPU 与 CUDA NVRTC（`synop_parallel_assoc_scan_f32`）上基于结合算子 $(a_2, b_2) \circ (a_1, b_1) = (a_2 a_1,\ a_2 b_1 + b_2)$ 运行，并配备精确反向模式梯度。

---

### 5.3 DeltaNet、Gated DeltaNet（GDN）、DeltaProduct、Kimi Delta Attention（KDA）与 RWKV-7 "Goose"

#### 论文引文
- **DeltaNet**: Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, Yoon Kim. *"Parallelizing Linear Transformers with the Delta Rule over Sequence Length"*. NeurIPS 2024. [`arXiv:2406.06484`](https://arxiv.org/abs/2406.06484)
- **Gated DeltaNet (GDN)**: Songlin Yang, Jan Kautz, Ali Hatamizadeh. *"Gated Delta Networks: Improving Mamba2 with Delta Rule"*. ICLR 2025. [`arXiv:2412.06464`](https://arxiv.org/abs/2412.06464)
- **DeltaProduct**: Julien Siems, Timur Carstensen, Arber Zela, Frank Hutter, Massimiliano Pontil, Riccardo Grazzi. *"DeltaProduct: Increasing the Expressivity of DeltaNet Through Products of Householders"*. 2025. [`arXiv:2502.10297`](https://arxiv.org/abs/2502.10297)
- **Kimi Linear / Kimi Delta Attention (KDA)**: Kimi Team (Moonshot AI). *"Kimi Linear: An Expressive, Efficient Attention Architecture"*. 2025. [`arXiv:2510.26692`](https://arxiv.org/abs/2510.26692)
- **RWKV**: Bo Peng, Eric Alcaide, Quentin Anthony, Alon Albalak, Samuel Arcadinho, Stella Biderman, et al. *"RWKV: Reinventing RNNs for the Transformer Era"*. EMNLP 2023. [`arXiv:2305.13048`](https://arxiv.org/abs/2305.13048)
- **RWKV-7 "Goose"**: Bo Peng, Ruichong Zhang, Daniel Goldstein, Eric Alcaide, Haowen Hou, Janna Lu, et al. *"RWKV-7 "Goose" with Expressive Dynamic State Evolution"*. 2025. [`arXiv:2503.14456`](https://arxiv.org/abs/2503.14456)

#### 核心思想与数学公式
加性线性注意力因新键值对简单叠加在 $S_t$ 上而遭受联想记忆干扰。**Delta-Rule 线性 RNN** 借助广义 Householder 变换实现定向擦除与误差驱动的记忆更新：

$$S_{\text{dec}} = \operatorname{Diag}(\alpha_t)\, S_{t-1}, \qquad S_t = S_{\text{dec}}\!\left(I - \beta_t k_{\text{erase},t} k_t^\top\right) + \beta_t v_t k_t^\top = S_{\text{dec}} + \beta_t \left(v_t - S_{\text{dec}}^\top k_{\text{erase},t}\right) k_t^\top$$

- **DeltaNet**：$\alpha_t = 1$，$k_{\text{erase}} = k$（L2 归一化），$\beta_t \in (0, 2)$ 支持完整反射（$\beta = 2$）与精确擦除（$\beta = 1$）。
- **Gated DeltaNet（GDN）**：将 Mamba-2 的标量头遗忘门 $g_t = -\exp(A_{\log})\,\operatorname{softplus}(a_t + \text{dt\_bias})$、$\alpha_t = \exp(g_t)$ 与 Delta 规则及分组值注意力（Grouped-Value Attention，$H_v / H_k$）相结合。
- **DeltaProduct**：对每个 token 顺序施加 $n_h \ge 1$ 次秩 1 Householder 微步（$H_t = \prod_{j=1}^{n_h} (I - \beta_{t,j} \hat{k}_{t,j}\hat{k}_{t,j}^\top)$），支持可选负特征值（`allow_neg_eigval => beta = 2 * sigmoid(b)`），突破 $\mathsf{TC}^0$ 状态追踪上限。
- **Kimi Delta Attention（KDA）**：引入细粒度低秩逐通道衰减 $\alpha_t = \exp(-\operatorname{softplus}(W_b\,\operatorname{SiLU}(W_a x_t))) \in (0,1)^{D_k}$、$\beta_t \in (0, 1)$、L2 归一化 Q/K 以及低秩 SiLU 输出门控，并与 MLA 以 3:1 比例混合。
- **RWKV-7 "Goose" 与 GDN-2**：采用逐通道衰减与解耦擦除/替换键（$k_{\text{erase},t} \neq k_t$）推广 Delta 转移，可在 $O(1)$ 单步显存下可证明地识别所有正则语言。

#### SynOP 实现对象（`synop-compute`、`synop-nn`、`synop-serve`、`SynOP-Serve`）
- **`gated_deltanet_recurrence`**（`crates/synop-compute/src/hybrid_ops.rs`）：精确 CPU + CUDA NVRTC Gated DeltaNet 内核，支持 GVA（`H_v % H_k == 0`）、融合 L2 归一化（`eps = 1e-6`）、`q / sqrt(D_k)`、$g = -\exp(a_{\log})\operatorname{softplus}(a + \text{dt\_bias})$、$\beta = \sigma(b)$，以及原地 FP32 状态更新 `[B, H_v, D_k, D_v]`。
- **`gated_deltaproduct_recurrence`**（`crates/synop-compute/src/hybrid_ops.rs`）：精确 CPU + CUDA NVRTC Householder 乘积内核，在 5D `k [B, S, n_h, H_k, D_k]` 与 `v [B, S, n_h, H_v, D_v]` 上每 token 执行 `n_h >= 1` 次微步，支持 `allow_neg_eigval`（`beta = 2 * sigmoid(b)` 对比 `sigmoid(b)`）、GVA 与原地 FP32 状态更新 `[B, H_v, D_k, D_v]`。
- **`adaptive_delta_state_update`**（`crates/synop-compute/src/hybrid_ops.rs`）：融合 CPU + CUDA 内核，计算 $\text{state} + \sigma(\text{gate\_logits}) \cdot \operatorname{softplus}(\text{base\_alpha\_raw}) \cdot (\text{proposal} - \text{state})$，通过数值截断 softplus 服务于循环/自适应 Delta 状态更新。
- **`delta_seq_fwd` 与 `gdp_fwd`**（`crates/synop-compute/src/ops.rs`）：通用 Layer 1 分发器，覆盖 `DeltaSeqMode`（`GLA`、`GatedDeltaNet`、`KDA`、`ComplexKDA`、`SolarDelta`、`Muir`）与秩 $n_h$ 的 `gdp_fwd`。
- **`LinearAttentionVariant::{DeltaNet, Gdn, Gdn2, Kda}`**（`crates/synop-nn/src/linear_attn/`）：具体 Layer 3 配置，将 L2 QK 归一化、解耦 `wk_erase`（`Gdn2` / RWKV-7）、低秩 `w_alpha_in -> w_alpha_out` 与 `w_g_in -> w_g_out`（`Kda`）及 `beta` 缩放直接接驳至 `linear_attention_recurrence(GatedDelta)`。
- **`PureRecurrentVariant` 与 `PureRecurrentConfig`**（`SynOP-Serve/src/models/pure_recurrent.rs`）：零 KV 缓存推理服务模型家族，涵盖全部 8 种纯循环变体（`Mamba1`、`Mamba2`、`Rwkv`、`Rwkv6`、`Rwkv7`、`Gla`、`RetNet`、`DeltaNet`），支持 token-shift WKV / 解耦键 RWKV-7 Goose 与 `ReLU^2` ChannelMix。
- **`RecurrentLayerState`、`RecurrentSeqSnapshot`、`OffloadedRecurrentSequence`、`RecurrentStatePool`**（`crates/synop-serve/src/exec/composable_kv/recurrent_pool.rs`）：模型无关的 Layer 5 $O(1)$ 状态池，管理逐层 `conv_state [1, conv_dim, conv_window]` 与 `rec_state [1, num_v_heads, head_k_dim, head_v_dim]`，支持流序 CoW `snapshot`/`restore`（用于投机解码回滚）与事务性 D2H/H2D 抢占（`offload_sequence_to_host` / `restore_sequence_from_host`）。
- **`RecurrentStateKind`、`StateSlotHandle`（16B POD）、`StateSnapshotToken`（32B POD）、`HybridSequenceState`、`PagedStatePool`**（`crates/synop-serve/src/core/state_and_online.rs`）：核心 Layer 5 防 ABA 世代守护 CoW 状态池，封装 Layer 4 `ModelStateSlot`，横跨 `SsmMambaSsd`、`LinearAttnFastWeight`、`RnnLstmGru`、`SpikingLifAlif`、`HybridKvPlusSsm` 与 `HybridKvPlusSnn`，支持 $O(1)$ `Arc` CoW 快照（`0B` HBM 拷贝）。

---

### 5.4 测试时训练（TTT-Linear）与 Titans 快速权重神经记忆

#### 论文引文
- **TTT**: Yu Sun, Xinhao Li, Karan Dalal, Jiarui Xu, Arjun Vikram, Genghan Zhang, Yann Dubois, Xinlei Chen, Xiaolong Wang, Sanmi Koyejo, Tatsunori Hashimoto, Carlos Guestrin. *"Learning to (Learn at Test Time): RNNs with Expressive Hidden States"*. ICML 2025. [`arXiv:2407.04620`](https://arxiv.org/abs/2407.04620)
- **Titans**: Ali Behrouz, Peilin Zhong, Vahab Mirrokni. *"Titans: Learning to Memorize at Test Time"*. NeurIPS 2025. [`arXiv:2501.00663`](https://arxiv.org/abs/2501.00663)

#### 核心思想与数学公式
不同于将上下文压缩为固定线性向量或外积矩阵，TTT 与 Titans 将循环隐藏状态本身视为 **快速神经网络权重（fast neural network weights）** $(W_t, b_t)$，在推理期间通过自监督小批量梯度下降实时更新，以最小化重构误差 $\ell(W, b; x_k, x_v) = \frac{1}{2}\|x_k W + b - x_v\|_2^2$：

$$W_{\text{next}} = W_{\text{fast}} - \frac{1}{M}\sum_{r=1}^{M} \eta_r\, x_{k,r}^\top \!\left(x_{k,r} W_{\text{fast}} + b_{\text{fast}} - x_{v,r}\right), \qquad b_{\text{next}} = b_{\text{fast}} - \frac{1}{M}\sum_{r=1}^{M} \eta_r \!\left(x_{k,r} W_{\text{fast}} + b_{\text{fast}} - x_{v,r}\right)$$

$$y_r = x_{q,r} + \operatorname{LayerNorm}\!\left(x_{q,r} W_{\text{next}} + b_{\text{next}}\right)$$

#### SynOP 实现对象（`synop-compute`、`synop-nn`）
- **`ttt_linear_inner_step`**（`crates/synop-compute/src/special_domain_ops/scan_ttt.rs`）：Layer 1 CPU + 融合 CUDA NVRTC（`synop_ttt_fast_weight_update_f32` + `synop_ttt_query_ln_residual_f32`），以逐 token 自适应学习率 `eta [M]` 在 `(w_fast [D, D], b_fast [D])` 上执行单次小批量（`[M, D]`）内循环 SGD 更新，随后执行 LayerNorm 残差查询读出，返回 `(output, w_fast_next, b_fast_next)`。
- **`TttLinearBlock`**（`crates/synop-nn/src/scientific.rs`）：Layer 3 `Module + PortModule`，持有 `wk`、`wv`、`wq`、`w_lr`（生成逐 token $\eta_t = \text{base\_lr} \cdot \sigma(\text{lr\_logits}_t)$）、`wo`、元学习初始快速权重 `w_fast_init [D, D]` 与 `b_fast_init [D]` 以及 `norm: RmsNorm`。`forward_adapt_with_overlay` 将 `[seq_len, hidden_size]` 切分为 `mini_batch_size` 窗口，通过 `ttt_linear_inner_step` 迭代适配 `(w_fast, b_fast)` 并返回 `(residual_out, final_w_fast, final_b_fast)`。

---

## 第 6 节：残差高速路、条件记忆与动态分块

### 6.1 Hyper-Connections（HC）、Birkhoff 流形 mHC、Raon-mHC、门控残差与注意力残差（AttnRes）

#### 论文引文
- **Hyper-Connections (HC)**: Defa Zhu, Hongzhi Huang, Zihao Huang, Yutao Zeng, Yunyao Mao, Banggu Wu, Qiyang Min, Xun Zhou (ByteDance Seed). *"Hyper-Connections"*. ICLR 2025. [`arXiv:2409.19606`](https://arxiv.org/abs/2409.19606)
- **Manifold-Constrained Hyper-Connections (mHC)**: DeepSeek-AI. *"mHC: Manifold-Constrained Hyper-Connections"*. 2025. [`arXiv:2512.24880`](https://arxiv.org/abs/2512.24880)
- **KRAFTON Raon-mHC**: KRAFTON AI. *"Raon-1 / Raon-mHC Closed-Form Helmert-Radial Birkhoff Parameterization"*. Official Open Release. [`github.com/krafton-ai/Raon-1-mini`](https://github.com/krafton-ai/Raon-1-mini) · [`huggingface.co/KRAFTON/Raon-1-mini`](https://huggingface.co/KRAFTON/Raon-1-mini)
- **Attention Residuals (AttnRes)**: Kimi Team (Moonshot AI). *"Attention Residuals"*. 2026. [`arXiv:2603.15031`](https://arxiv.org/abs/2603.15031)

#### 核心思想与数学公式
- **Hyper-Connections**：将单一残差流 $x \in \mathbb{R}^{D}$ 扩展为 $n$ 条并行分支 $X \in \mathbb{R}^{n \times D}$，配以可学习前置归约 $\alpha_{\text{pre}}$、跨分支混合矩阵 $H \in \mathbb{R}^{n \times n}$ 及后置注入权重 $\beta_{\text{post}}$：

$$u = \sum_{j=1}^n \alpha_{\text{pre}, j} X_j, \qquad X'_i = \sum_{j=1}^n H_{ij} X_j + \beta_{\text{post}, i}\, F(u)$$

- **mHC（Birkhoff 多面体约束）**：无约束的 $H$ 会破坏恒等保持性并导致信号范数随深度爆炸。将 $H$ 约束在 Birkhoff 多面体 $H \in \mathcal{B}_n$（双随机矩阵：$H_{ij} \ge 0$，$H \mathbf{1} = \mathbf{1}$，$\mathbf{1}^\top H = \mathbf{1}^\top$）可保证谱范数 $\|H\|_2 \le 1$ 与严格凸守恒：
  - **DeepSeek-V4 Sinkhorn-Knopp**：对 $\exp(M - \max M)$ 执行 $K$ 次交替行/列归一化。
  - **KRAFTON Raon Helmert-Radial（零迭代精确闭式解）**：构造 $(n \times (n-1))$ 正交 **Helmert 基** $Q$（$Q^\top \mathbf{1} = 0$，$Q^\top Q = I_{n-1}$），将无约束参数 $Z \in \mathbb{R}^{(n-1)\times(n-1)}$ 映射为精确零和扰动 $E = Q Z Q^\top$，围绕严格正内点中心 $B = \frac{1}{2}(I + \frac{1}{n}\mathbf{1}\mathbf{1}^\top)$ 按 $\rho = \max(0, \max_{i,j} -E_{ij}/B_{ij})$ 径向收缩得到 $\Phi = B + \frac{E}{1+\rho} \in \mathcal{B}_n$，最后与单位阵混合 $H = (1 - \gamma)I + \gamma\Phi$，$\gamma = \sigma(\eta)$。
- **Attention Residuals（Full 与 Block AttnRes）**：用深度维度上的 softmax 注意力取代均匀的 $+1$ 深度累加，消除 PreNorm 稀释效应；利用可学习伪查询 $w_l \in \mathbb{R}^D$ 对先前各层/各块摘要 $\{v_i\}$ 加权聚合：

$$h_l = \sum_i \operatorname{softmax}_i\!\left(\frac{\langle w_l,\ \operatorname{RMSNorm}(v_i)\rangle}{\sqrt{D}}\right) v_i$$

  Block AttnRes 每隔 $B_{\text{blk}}$ 层封存一次累计和，将深度显存从 $O(L)$ 界定至 $O(N_{\text{blocks}})$。

#### SynOP 实现对象（`synop-compute/src/frontier_ops.rs`、`synop-nn/src/connections.rs`）
- **`mhc_branch_mix_fwd`**（`crates/synop-compute/src/frontier_ops.rs`）：融合 CPU + CUDA NVRTC 内核（`synop_mhc_branch_mix_fwd`），在 `[N, n_branches, D]` 上执行 `out[t, i, d] = sum_j H[i, j] * streams[t, j, d] + beta_post[i] * sub_out[t, d]`，全程零主机往返。
- **`ResidualStreamState`**（`crates/synop-nn/src/connections.rs`）：带标签状态容器，支持 `Single(DenseTensor)`、`MultiBranch { streams, batch, seq_len, num_branches, d_model }`（通过 `init_multi_branch` / `multi_branch_init_fwd` 在设备端初始化）以及 `DepthHistory { current, block_summaries, partial_block, layers_in_current_block, block_size }`（`init_depth_history`）。
- **`BirkhoffProjector`**（`crates/synop-nn/src/connections.rs`）：开放 SPI（`method_name`、`num_branches`、`param_len`、`project(&[f32]) -> Vec<f32>`），包含两种实现：
  - **`SinkhornKnoppProjector`**：作用于 $n^2$ 个原始参数的数值稳定迭代 Sinkhorn-Knopp 投影器（`"mhc_sinkhorn_knopp"`）。
  - **`RaonHelmertRadialProjector`** + **`build_helmert_basis`** + **`RaonProjectionDetail`**：作用于 $(n-1)^2$ 个参数的精确闭式零迭代 Birkhoff 投影器（`"mhc_raon_helmert_radial"`），暴露 `project_detailed` 返回 `(H, Phi, E, rho, gamma)`。
- **`ResidualConnection`**（`crates/synop-nn/src/connections.rs`）：开放 SPI（`connection_name`、`num_branches`、`prepare_sublayer_input`、`merge_sublayer_output`、`merge_sublayer_output_with_overlay`、`collapse_to_single` 与参数内省），以 5 个具体实现覆盖 6 种模式：
  - **`StandardResidual`**：经典单流 `x + F(x)`。
  - **`HyperConnection`**：无约束 $n$ 分支加宽残差流。
  - **`ManifoldHyperConnection`**：由 `Arc<dyn BirkhoffProjector>`（`new_sinkhorn` / `new_raon_helmert`）参数化的 Birkhoff 约束 mHC，配备单纯形归一化 `alpha_pre_logits` 与 `2 * sigmoid(beta_post_logits)`。
  - **`GatedResidualConnection`**：$n$ 分支加宽流，采用轻微平滑双随机基矩阵 `0.85 I + (0.15/n) 11^T` 与逐 token 动态 `gate_proj: Linear`，分发至设备驻留的 `gated_residual_mix_fwd`（完整支持 `ParamOverlay`）。
  - **`AttentionResidualConnection`**：统一 Full（`full_attn_res`，`block_size = 1`）与 Block（`block_attn_res`，`block_size >= 2`）AttnRes，在设备端经 `copy_async` 堆叠深度候选并执行 `attn_res_depth_mix_fwd`，全程零主机张量回读。

---

### 6.2 Engram 条件记忆（$O(1)$ 静态 N-Gram 查表）

#### 论文引文
- **Engram**: Xin Cheng, Wangding Zeng, Damai Dai, Qinyu Chen, Bingxuan Wang, Zhenda Xie, et al. (DeepSeek-AI & Peking University). *"Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models"*. 2026. [`arXiv:2601.07372`](https://arxiv.org/abs/2601.07372)

#### 核心思想与数学公式
与 MoE 的*条件计算*互补，**Engram** 为静态语言学与事实性模式提供原生 $O(1)$ *条件记忆查表*：
1. **分词规范化（Tokenizer Canonicalization）**：将大小写、空白与分词器前缀变体（`Ġ`、`▁`）归并为规范 token ID，使语义等价的 N-gram 共享表项槽位。
2. **多头素数桶 N-Gram 哈希**：使用彼此不同的素数桶规模跨 $K$ 个独立哈希头对尾随 $n$-gram（$n \in \{2, 3, \dots\}$）哈希以抑制冲突，并对检索到的嵌入取平均 $e_t = \frac{1}{K}\sum_{h=1}^K E[\text{hash}_h(c_{t-n+1..t})]$。
3. **上下文感知记忆门控**：当局部上下文与静态 N-gram 先验冲突时，通过 RMSNorm 点积门控抑制检索记忆：

$$g_t = \sigma\!\left(\frac{\langle \operatorname{RMSNorm}(h_t),\ \operatorname{RMSNorm}(W_k e_t)\rangle}{\sqrt{D}}\right), \qquad h'_t = h_t + g_t \cdot (W_v e_t)$$

由于哈希地址完全仅取决于 token ID，数 GB 级别的静态查找表可常驻主机/CXL DRAM（`HostOffload`），并实现确定性零显存预取。

#### SynOP 实现对象（`synop-compute/src/frontier_ops.rs`、`synop-nn/src/engram.rs`）
- **`engram_multihead_lookup_fwd`**（`crates/synop-compute/src/frontier_ops.rs`）：CPU + CUDA NVRTC 内核（`synop_engram_multihead_lookup_fwd`），在 `table [E, d_mem]` 与 `indices [T, K] (I32)` 上执行带越界检查的多头查表 gather 与 $1/K$ 平均。
- **`TokenCanonicalizer` 与 `LutTokenCanonicalizer`**（`crates/synop-nn/src/engram.rs`）：开放 SPI 及预计算 LUT 规范化器（`from_vocab_surfaces`、`identity`、`unique_canonical_count`），剥离空白 / `Ġ` / `▁` 并将 ASCII token 转为小写。
- **`MultiHeadNgramHasher`**（`crates/synop-nn/src/engram.rs`）：确定性 $O(T \cdot K)$ 多阶 N-gram 哈希器，分配互异连续素数桶大小（`next_prime(base_buckets + h * 7)`）与扁平表偏移，并在 `hash_sequence` 中干净处理 BOS 填充哨兵。
- **`MemoryTableResidency`、`EngramConfig`、`EngramMemoryBlock`**（`crates/synop-nn/src/engram.rs`）：Layer 3 `Module + PortModule`（`PORT_HIDDEN`、`PORT_TOKEN_IDS`），同时支持 `DeviceHbm`（HBM 驻留 CUDA gather）与 `HostOffload`（`permanent_table_device_bytes() == 0`，仅从主机 RAM 收集当前活跃批次行）。持有 `w_k`、`w_v`、`norm_h`、`norm_k`，传播 `ParamOverlay`，并通过 `engram_context_gate_fwd` 执行设备驻留上下文门控。

---

### 6.3 H-Net：无分词器动态分块层次网络

#### 论文引文
- **H-Net**: Sukjun Hwang, Brandon Wang, Albert Gu. *"Dynamic Chunking for End-to-End Hierarchical Sequence Modeling"*. 2025. [`arXiv:2507.07955`](https://arxiv.org/abs/2507.07955)

#### 核心思想与数学公式
直接在原始 UTF-8 字节流上采用端到端可学习层次切分替代固定 BPE 分词器：
1. **字节编码器**：细粒度 $O(S)$ 循环编码器（GDN/KDA `LinearAttention` 或 SSM）将原始字节映射为上下文表示 $h_t$。
2. **余弦相异性边界路由器**：根据相邻位置表示预测分块起始概率：$p_t = \frac{1}{2}\!\left(1 - \cos(W_q h_t,\ W_k h_{t-1})\right)$，输出边界位 $b_t = \mathbb{I}[p_t \ge \tau]$（且固定 $b_0 = 1$）。
3. **不规则打包与主干网络**：仅提取边界位置组成零填充不规则分块 `[total_chunks, D_main]`（由 `cu_seqlens` 索引），经 `flash_attn_varlen` 运行高容量 Transformer 主干。
4. **EMA 平滑与置信度加权反分块**：对分块输出执行指数移动平滑 $\bar{z}_m = p_m z_m + (1 - p_m)\bar{z}_{m-1}$，以直通置信度权重 $c_t = b_t p_t + (1 - b_t)(1 - p_t)$ 广播回字节分辨率，叠加编码器残差 $h_t + c_t \bar{z}_{m(t)}$ 后送入细粒度字节解码器。

#### SynOP 实现对象（`synop-nn/src/hnet.rs`）
- **`HNetConfig`**：配置结构体（`d_byte`、`d_main`、`n_main_heads`、`n_main_kv_heads`、`d_ff_byte`、`d_ff_main`、`boundary_threshold`、`norm_eps`），附带 `byte_level_default`。
- **`DynamicChunkRouter`**：持有 `wq`、`wk`（`Linear`）及限幅 `threshold`，实现 `Module` 与 `route`，通过 `synop_math::cosine_similarity_f64` 返回 `(probs: Vec<f32>, mask: Vec<bool>)`。
- **`HNetRaggedBackbone`**：完整 GQA Transformer + SwiGLU 块（`norm1`、`wq/wk/wv/wo`、`norm2`、`w_gate/w_up/w_down`），通过 Layer 1 `flash_attn_varlen(VarlenFlashAttnParams::causal)` 直接在零填充不规则分块 `[total_chunks, d_main]` 上原生执行。
- **`HNetBlock`**：完整端到端 `Module + PortModule`，持有 `byte_embed [256, d_byte]`、`byte_encoder: HybridSequenceBlock`（GDN `LinearAttention`）、`router`、`up_proj`、`main_backbone`、`down_proj` 及 `byte_decoder: HybridSequenceBlock`。暴露 `embed_utf8_batch`（无分词器原始 UTF-8 接入）、`forward_hnet_with_overlay` 以及输出端口 `PORT_CHUNK_RATIOS`。

---

## 第 7 节：可组合稀疏混合专家（MoE）

### 7.1 Switch、ST-MoE、MegaBlocks、Mixtral、DeepSeekMoE、无辅助损失负载均衡与 LatentMoE

#### 论文引文
- **Switch Transformers**: William Fedus, Barret Zoph, Noam Shazeer. *"Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity"*. JMLR 2022. [`arXiv:2101.03961`](https://arxiv.org/abs/2101.03961)
- **ST-MoE (Router Z-Loss)**: Barret Zoph, Irwan Bello, Sameer Kumar, Nan Du, Yanping Huang, Jeff Dean, Noam Shazeer, William Fedus. *"ST-MoE: Designing Stable and Transferable Sparse Expert Models"*. 2022. [`arXiv:2202.08906`](https://arxiv.org/abs/2202.08906)
- **MegaBlocks (Dropless MoE)**: Trevor Gale, Deepak Narayanan, Cliff Young, Matei Zaharia. *"MegaBlocks: Efficient Sparse Training with Mixture-of-Experts"*. MLSys 2023. [`arXiv:2211.15841`](https://arxiv.org/abs/2211.15841)
- **Mixtral of Experts**: Albert Q. Jiang, Alexandre Sablayrolles, Antoine Roux, Arthur Mensch, Blanche Savary, Chris Bamford, et al. (Mistral AI). *"Mixtral of Experts"*. 2024. [`arXiv:2401.04088`](https://arxiv.org/abs/2401.04088)
- **DeepSeekMoE**: Damai Dai, Chengqi Deng, Chenggang Zhao, R. X. Xu, Huazuo Gao, Deli Chen, et al. (DeepSeek-AI). *"DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models"*. ACL 2024. [`arXiv:2401.06066`](https://arxiv.org/abs/2401.06066)
- **Auxiliary-Loss-Free Load Balancing**: Lean Wang, Huazuo Gao, Chenggang Zhao, Xu Sun, Damai Dai (DeepSeek-AI). *"Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts"*. 2024. [`arXiv:2408.15664`](https://arxiv.org/abs/2408.15664)
- **LatentMoE (NVIDIA Nemotron 3)**: Pradeep Elango et al. (NVIDIA). *"LatentMoE: Toward Optimal Accuracy per FLOP and Parameter in Mixture of Experts"*. 2026. [`arXiv:2601.18089`](https://arxiv.org/abs/2601.18089)

#### 核心思想与数学公式
SynOP 将整个 MoE 设计空间分解为 **6 个正交 SPI**，完整覆盖所有主流路由、稳定化、分发与压缩机制：
- **亲和度与选择**：计算路由亲和度 $s_{t,e} = \operatorname{softmax}(W_g x_t)_e$（Mixtral/Switch）或 $\sigma(W_g x_t)_e$（DeepSeek-V3），并可按每组前 2 大亲和度之和将 Top-$K$ 选择限定于前 `topk_groups` 个专家组（`GroupLimitedTopK`），从而界定跨节点专家并行（EP）通信开销。
- **无辅助损失负载均衡（Auxiliary-Loss-Free Load Balancing）**：*仅在* Top-$K$ 选择阶段添加不可微的每专家偏置 $b_e$（$s_{t,e}^{\text{sel}} = s_{t,e} + b_e$），同时严格使用无偏置的 $s_{t,e}$ 计算输出门控权重，并在每步结束后按 $b_e \leftarrow \operatorname{clamp}(b_e + \gamma\,\operatorname{sign}(\bar{L} - L_e))$ 更新偏置，避免干扰主损失梯度。
- **互补损失函数**：支持 Switch 全局负载均衡损失 $\mathcal{L}_{\text{switch}} = E \sum_e f_e P_e$、DeepSeek-V3 互补序列级均衡损失 $\mathcal{L}_{\text{seq}}$ 以及 ST-MoE 路由 Z-Loss $\mathcal{L}_z = \frac{1}{T}\sum_t (\operatorname{logsumexp}(z_t))^2$。
- **细粒度 + 共享专家**：结合常激活共享专家（`SharedExpertBranch`，可选 sigmoid 门控）与细粒度路由 SwiGLU 专家，既支持无丢弃模式（MegaBlocks 变长连续切片），也支持硬容量因子 $\lceil c \cdot T \cdot K / E \rceil$ 模式。
- **LatentMoE 瓶颈**：在专家执行与 EP All-to-All 通信之前通过 $W_{\text{down}}: D \to d_{\text{lat}}$（可选配 `RmsNorm`）压缩 token，执行完毕后再经 $W_{\text{up}}: d_{\text{lat}} \to D$ 还原——将通信量与专家权重带宽缩减 $D / d_{\text{lat}}$ 倍。

#### SynOP 实现对象（`synop-compute`、`synop-nn/src/moe/`）
- **`moe_topk_permute_fwd` 与 `moe_unpermute_combine_fwd`**（`crates/synop-compute/src/frontier_ops.rs`）：CPU + CUDA NVRTC 稀疏 gather/原子 scatter 内核，将 token 打包至按专家连续排列的桶 `[M, D]`，再将加权专家输出累加回 `[T, D]`（CUDA 上使用 `atomicAdd`）。
- **`moe_topk_router`、`moe_swiglu_ffn`、`latent_moe_ffn`、`moe_load_balance_loss`、`moe_update_router_bias`**（`crates/synop-compute/src/ops.rs`）：融合 Layer 1 CPU + CUDA MoE 内核，支持带偏置的 Softmax/Sigmoid 路由、分组 SwiGLU FFN、带可选潜空间 RMSNorm 的 LatentMoE 降维/升维投影、Switch 均衡损失以及基于符号的偏置更新。
- **`MoeTokenProjector`、`IdentityProjector`、`LatentBottleneckProjector`**（`crates/synop-nn/src/moe/router.rs`）：SPI 1，可在标准 $D$ 维 MoE 与 NVIDIA LatentMoE（`w_down`、`w_up`、可选 `latent_norm`、`compression_ratio()`，支持 overlay）之间无缝切换。
- **`AffinityKind`、`RoutingSelection`、`AuxLossFreeBiasState`、`MoeBalancePolicy`、`MoeRoutingTelemetry`、`TokenDropPolicy`、`MoeDispatchPolicy`、`MoeRoutingPlan`、`UniversalMoeRouter`**（`crates/synop-nn/src/moe/router.rs`）：SPI 2–4，实现 `Softmax`/`Sigmoid` 亲和度、`StandardTopK` / `GroupLimitedTopK`、`AuxLossFreeBiasState::update_from_loads`、组合 Switch/Seq/Z-loss 遥测（`load_cv`、`max_overload_ratio`、`drop_rate`）以及 `Dropless` 与 `CapacityFactor { factor, drop_policy: FirstCome | HighestProb }` 分发规划。
- **`SwiGluExpert`、`SwiGluExpertBank`、`SharedExpertBranch`、`UniversalMoeConfig`、`UniversalMoeBlock`**（`crates/synop-nn/src/moe/block.rs`）：SPI 5–6，执行分组连续 D2D 专家切片（`forward_grouped_with_overlay`）、可选设备驻留 sigmoid 门控 `SharedExpertBranch`（`row_sigmoid_scale_fwd`）以及端到端 `PortModule` 编排（`forward_moe_with_overlay` + `update_load_balance_bias`）。

---

## 第 8 节：空间视觉与三维 `SE(3)` 不变几何注意力

### 8.1 轴向注意力、多尺度可变形注意力与 Swin 移位窗口注意力

#### 论文引文
- **Axial Attention**: Jonathan Ho, Nal Kalchbrenner, Dirk Weissenborn, Tim Salimans. *"Axial Attention in Multidimensional Transformers"*. 2019. [`arXiv:1912.12180`](https://arxiv.org/abs/1912.12180)
- **Deformable DETR (`MSDeformAttn`)**: Xizhou Zhu, Weijie Su, Lewei Lu, Bin Li, Xiaogang Wang, Jifeng Dai. *"Deformable DETR: Deformable Transformers for End-to-End Object Detection"*. ICLR 2021. [`arXiv:2010.04159`](https://arxiv.org/abs/2010.04159)
- **Swin Transformer**: Ze Liu, Yutong Lin, Yue Cao, Han Hu, Yixuan Wei, Zheng Zhang, Stephen Lin, Baining Guo. *"Swin Transformer: Hierarchical Vision Transformer using Shifted Windows"*. ICCV 2021. [`arXiv:2103.14030`](https://arxiv.org/abs/2103.14030)

#### 核心思想与数学公式
- **轴向注意力（Axial Attention）**：将二维 $O((HW)^2)$ 或三维 $O((THW)^2)$ 网格注意力分解为沿高度、宽度（及可选因果/双向时间轴）顺序执行的 1D 注意力，在保留全局感受野的同时将计算复杂度降至 $O(HW(H+W))$ 或 $O(THW(T+H+W))$。
- **多尺度可变形注意力（Multi-Scale Deformable Attention）**：每个查询 $q$ 跨 $L$ 个特征金字塔层级，仅通过双线性插值关注参考点 $\hat{p}_{q,l}$ 周围的 $P$ 个可学习 2D 采样偏移 $\Delta p_{hlp}$：

$$\operatorname{MSDeformAttn}(z_q, \hat{p}_q, \{x^l\}) = \sum_{h=1}^H W_h \left[\sum_{l=1}^L \sum_{p=1}^P A_{qhlp} \cdot W'_h\, x^l\!\left(\phi_l(\hat{p}_{ql}) + \Delta p_{qhlp}\right)\right]$$

- **Swin 窗口注意力（Swin Window Attention）**：将 2D 特征图划分为互不重叠的 $M \times M$ 窗口（`W-MSA`）并与循环移位窗口（`SW-MSA`）交替执行，使用可学习 2D 相对位置偏置表 $B \in \mathbb{R}^{(2M-1)^2 \times H}$，按 $(\Delta y + M - 1)(2M - 1) + (\Delta x + M - 1)$ 索引。

#### SynOP 实现对象（`synop-nn/src/spatial_attn.rs`，`#![forbid(unsafe_code)]`）
- **`AxialAttentionConfig` 与 `AxialAttention`**：配置（`new_2d`、`new_3d`）并组合设备驻留的 `UniversalAttention` 通道（`time_attn`、`height_attn`、`width_attn`），在 `forward_2d`（`[B, H, W, C]`）与 `forward_3d`（`[B, T, H, W, C]`）中采用零 D2H `permute_nd` + `reshape` + 可选残差跳跃连接。
- **`ms_deform_attn_core_f32` 与 `ms_deform_attn_core_bwd_f32`**：与 PyTorch 严格数值对等（`align_corners=False`、边界零填充）的多尺度双线性网格采样函数式前向内核与精确解析反向内核，返回 `(d_value, d_sampling_locations, d_attention_weights)`。
- **`MSDeformAttnConfig` 与 `MultiScaleDeformableAttention`**：完整 Layer 3 模块（`value_proj`、`sampling_offsets`、`attention_weights`、`output_proj`），通过 `synop_math::softmax_slice_f32` 在 $L \cdot P$ 上计算 softmax 权重，构造按层级缩放的坐标 `ref + offset / (W_l, H_l)` 并调用 `ms_deform_attn_core_f32`。
- **`SwinWindowAttention`**：在 100% 设备驻留路径上组合 `cyclic_shift_2d_tensor`、`window_partition_2d_tensor`、配置为 `PositionEncodingKind::RelativeBias2D { window_h: window_size, window_w: window_size }` 的 `UniversalAttention`、`window_reverse_2d_tensor` 及逆向移位。

---

### 8.2 AlphaFold2：`SE(3)` 不变点注意力（IPA）、三角对更新与 FAPE

#### 论文引文
- **AlphaFold2**: John Jumper, Richard Evans, Alexander Pritzel, Tim Green, Michael Figurnov, Olaf Ronneberger, et al. (DeepMind). *"Highly accurate protein structure prediction with AlphaFold"*. *Nature*, Vol. 596, pp. 583–589, 2021. [`DOI: 10.1038/s41586-021-03819-2`](https://doi.org/10.1038/s41586-021-03819-2)

#### 核心思想与数学公式
结构生物学模型作用于单残基表示 $s \in \mathbb{R}^{N \times c_s}$、成对边表示 $z \in \mathbb{R}^{N \times N \times c_z}$ 以及逐残基三维刚体局部坐标系 $T_i = (R_i, t_i) \in \mathrm{SE}(3)$：
- **不变点注意力（Invariant Point Attention，Algorithm 22）**：融合标量点积亲和度、残基对偏置 $b_{ij}^h$ 以及经 $T_i, T_j$ 变换至全局空间后的查询/键点间三维欧氏距离平方：

$$a_{ij}^h = \operatorname{softmax}_j\!\left(w_L \left(\frac{(q_i^h)^\top k_j^h}{\sqrt{c}} + b_{ij}^h - \frac{\gamma_h w_C}{2} \sum_{p=1}^{N_{\text{qk}}} \left\|T_i(q_i^{h,p}) - T_j(k_j^{h,p})\right\|_2^2\right)\right)$$

  加权全局值点 $\sum_j a_{ij}^h T_j(v_j^{h,p})$ 通过 $T_i^{-1}$ 拉回查询残基 $i$ 的局部坐标系（并拼接其 L2 范数），从而保证在任意全局刚体变换 $g \in \mathrm{SE}(3)$ 下严格满足 $\mathrm{SE}(3)$ 不变性。
- **三角乘法更新（Triangle Multiplicative Update，Algorithms 11 & 12）**：通过门控出边（$\sum_k a_{ik} \odot b_{jk}$）与入边（$\sum_k a_{ki} \odot b_{kj}$）缩并在残基对上施加度量三角不等式约束。
- **三角自注意力（Triangle Self-Attention，Algorithms 13 & 14）**：沿行（`StartingNode`，偏置 $b_{jk}$）与沿列（`EndingNode`，偏置 $b_{ki}$）执行带残基对偏置的轴向自注意力，并配以 sigmoid 输出门控。
- **FAPE 损失（Algorithm 28）**：严格 $\mathrm{SE}(3)$ 不变的截断局部坐标系原子距离误差 $\frac{1}{N_{\text{f}} N_{\text{p}}}\sum_{i,j}\min\!\left(\|T_{\text{pred},i}^{-1}(x_{\text{pred},j}) - T_{\text{true},i}^{-1}(x_{\text{true},j})\|_2,\ d_{\text{clamp}}\right) / Z$。

#### SynOP 实现对象（`synop-nn/src/bio_attn.rs`，`#![forbid(unsafe_code)]`）
- **`Rigid3D`**：由 `synop_math::algebra::{SE3, SO3}` 李群原语（`identity`、`rot_from_quat`、`frame_se3`、`from_se3_frames`、`apply_point`、`invert_apply_point`、`left_compose_global`）支撑的 $N$ 个 `SE(3)` 刚体坐标系批次（`rot: Vec<[f32; 9]>`、`trans: Vec<[f32; 3]>`）。
- **`fape_loss`**：基于 `synop_math::analysis::vector_distance(..., NormKind::L2)` 的精确截断 `SE(3)` 不变坐标系对齐点误差（Frame Aligned Point Error）。
- **`IpaConfig` 与 `InvariantPointAttention`**：完整 AlphaFold2 Algorithm 22 模块（`linear_q`、`linear_kv`、`linear_q_points`、`linear_kv_points`、`linear_b`、初始化为 `0.54132485` 以使 $\operatorname{softplus}(w) \approx 1.0$ 的 `head_weights`、`linear_out`），内置精确缩放因子 $w_L = \sqrt{1/3}$、$w_C = \sqrt{2 / (9 N_{\text{qk}})}$、多核 CPU 线程池并行（`parallel_for_chunks_mut`）以及精确局部坐标系坐标与范数拼接。
- **`TriangleDirection`（`Outgoing`、`Incoming`）与 `TriangleMultiplicativeUpdate`**：100% 设备驻留的门控残基对更新（`norm_in`、`linear_a_p/g`、`linear_b_p/g`、`norm_out`、`linear_z`、`linear_g`），在 `[c_hidden, N, N]` 上将出边（`a_c @ b_c^T`）与入边（`a_c^T @ b_c`）缩并作为批量 GEMM 执行，零 D2H。
- **`TriangleAttnAxis`（`StartingNode`、`EndingNode`）与 `TriangleAttention`**：100% 设备驻留的残基对偏置三角自注意力（`norm`、`linear_q/k/v/b/g`、`linear_out`），执行行/列轴置换（`permute_nd`）、缩放批量 GEMM + 残基对偏置 + softmax 及 sigmoid 输出门控，零 D2H。
