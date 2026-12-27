# Enciclopedia de artículos de investigación a implementación — Volumen 1: Atención, mezcla de secuencias, compresión KV de contexto largo y cómputo disperso/cuantizado

:::tldr
- **Alcance** | Enciclopedia autorizada de investigación a código que mapea **66 artículos verificados y publicaciones técnicas oficiales** sobre **250 símbolos Rust implementados** (`struct`, `enum`, `trait`, `const`, `type`, `fn`) a través de la Capa 1 (`synop-compute`), la Capa 3 (`synop-nn`), la Capa 5 (`synop-serve`) y el runtime de serving (`SynOP-Serve`).
- **Eje arquitectónico** | Cubre los ocho pilares del cómputo moderno de secuencias: (1) FlashAttention consciente de E/S y kernels de atención programables, (2) proyecciones GQA/MLA, RoPE/YaRN/M-RoPE/ALiBi y fundamentos RMSNorm/SwiGLU, (3) atención de frontera nativa dispersa por bloques, cuantizada y multimodal, (4) sistemas KV PagedAttention, RadixAttention, StreamingLLM, SnapKV, FastKV, DuoAttention, Quest y TurboQuant/QJL, (5) atención lineal, SSMs, RNNs de regla delta y memoria de pesos rápidos TTT/Titans, (6) Hyper-Connections, mHC en variedad de Birkhoff, AttnRes, Engram y fragmentación dinámica H-Net, (7) Mixture-of-Experts componible de 6 SPI, y (8) atención visual/espacial y geométrica 3D `SE(3)`-invariante.
- **Contrato de ejecución sin dependencias** | Cada objeto mapea directamente las ecuaciones de los artículos sobre Rust sin crates externos + kernels CUDA NVRTC + SPIs de portabilidad `dlopen` con ABI C, manteniendo invariantes numéricos estrictos y paridad entre backends CPU/GPU.
:::

---

## Mapa de linaje arquitectónico: de los artículos de investigación a las capas de SynOP

```mermaid
flowchart LR
    subgraph PAPERS["Linajes de artículos de investigación (66 citas verificadas)"]
        P_FA["Softmax consciente de E/S: FA1 / FA2 / FA3 / FA4 / FlashDecoding / FlashInfer / FlexAttn"]:::copper
        P_PROJ["Proyecciones y PosEnc: GQA / MLA / SWA / RoPE / YaRN / M-RoPE / ALiBi / RMSNorm / SwiGLU"]:::copper
        P_SPARSE["Atención dispersa y cuantizada: MSA2 / NSA / DSA / SageAttn1-2 / Radial / SVG2"]:::copper
        P_KV["KV de serving y compresión: PagedAttn / RadixAttn / StreamingLLM / SnapKV / FastKV / DuoAttn / Quest / QJL / TurboQuant"]:::copper
        P_REC["Recurrentes O(1) y pesos rápidos: LinearAttn / RetNet / GLA / Mamba1-2 / DeltaNet / GDN / DeltaProduct / KDA / Lightning / RWKV7 / TTT / Titans"]:::copper
        P_RES["Autopistas y memoria: HyperConn / mHC / Raon-mHC / AttnRes / Engram / H-Net"]:::copper
        P_MOE["MoE disperso: Switch / ST-MoE / MegaBlocks / Mixtral / DeepSeekMoE / AuxLossFree / LatentMoE"]:::copper
        P_DOM["Espacial y geométrica 3D: AxialAttn / MSDeformAttn / Swin / AlphaFold2 IPA y Triangle"]:::copper
    end

    subgraph L1["Capa 1: synop-compute (CPU + kernels CUDA NVRTC fusionados)"]
        C_FA["flash_attn_port: FlashAttnTileConfig / flash_attn_dispatch / ExternalFlashAttnPort / flash_attn_varlen / cascade_merge_lse / flex_attention_fwd"]:::teal
        C_KV["turboquant & kv_compress_ops: turboquant_paged_attention_splitk / select_obs_window_indices / compute_head_retrieval_scores / quest_block_sparse_scores"]:::teal
        C_FRONT["frontier_ops & multimodal_frontier_ops: msa2_* / radial_spatiotemporal_attn / svg2_semantic_block_sparse_attn / sage_smooth_quant_attn / mhc_branch_mix_fwd / engram_multihead_lookup_fwd / moe_topk_permute_fwd"]:::teal
        C_HYB["hybrid_ops & specialized_ops: linear_attention_recurrence / gated_deltanet_recurrence / gated_deltaproduct_recurrence / causal_conv1d_silu / partial_mrope / ssm_scan / ttt_linear_inner_step / mamba1_s6_fwd / mamba2_ssd_fwd"]:::teal
    end

    subgraph L3["Capa 3: synop-nn (Módulos componibles y SPI abiertos)"]
        N_ATTN["universal_attn & sparse_attn: UniversalAttention / AttentionProjectionKind / SparseAttentionBlock / KvSequenceCompressor"]:::copper
        N_MIX["linear_attn & specialized & scientific: SequenceMixer / LinearAttention (8 variantes) / HybridSequenceBlock / SsmBlock / TttLinearBlock"]:::copper
        N_RES["connections & engram & hnet: ResidualConnection / BirkhoffProjector / ManifoldHyperConnection / AttentionResidualConnection / EngramMemoryBlock / HNetBlock"]:::copper
        N_MOE["moe & spatial_attn & bio_attn: UniversalMoeBlock / UniversalMoeRouter / AxialAttention / MultiScaleDeformableAttention / SwinWindowAttention / InvariantPointAttention / TriangleAttention"]:::copper
    end

    subgraph L5["Capa 5: synop-serve y SynOP-Serve (Runtime de serving en producción)"]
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

## Índice maestro de referencia rápida de artículos a objetos

| Sección | Artículos / informes (IDs verificados) | Crates y archivos fuente principales |
| :--- | :--- | :--- |
| **1. Softmax consciente de E/S de hardware y atención programable** | FlashAttention (`2205.14135`), FlashAttention-2 (`2307.08691`), FlashAttention-3 (`2407.08608`), FlashAttention-4 (`2603.05451`), Flash-Decoding (blog 2023), FlashInfer (`2501.01005`), FlexAttention (`2412.05496`) | `synop-compute/src/flash_attn_port/{mod.rs,port.rs,dispatch.rs}`, `serving_attn.rs`, `ops.rs` |
| **2. Proyecciones, PosEnc y fundamentos** | GQA (`2305.13245`), DeepSeek-V2 MLA (`2405.04434`), DeepSeek-V3 (`2412.19437`), Mistral 7B SWA (`2310.06825`), Gemma 2 (`2408.00118`), RoFormer/RoPE (`2104.09864`), YaRN (`2309.00071`), Qwen2-VL M-RoPE (`2409.12191`), ALiBi (`2108.12409`), RMSNorm (`1910.07467`), SwiGLU (`2002.05202`) | `synop-nn/src/universal_attn/{mod.rs,config.rs,forward.rs}`, `layers.rs`, `synop-compute/src/{ops.rs,hybrid_ops.rs,kv_compress_ops.rs}`, `synop-serve/src/exec/composable_kv/mla_cache.rs`, `SynOP-Serve/src/models/deepseek_mla.rs` |
| **3. Atención dispersa, cuantizada y de vídeo de frontera** | MSA (`2606.13392`), MSA2 (`2612.07395`), NSA (`2502.11089`), DeepSeek-V3.2 DSA (`2512.02556`), SageAttention (`2410.02367`), SageAttention2 (`2411.10958`), Radial Attention (`2506.19852`), SVG2 (`2505.18875`) | `synop-compute/src/{frontier_ops.rs,multimodal_frontier_ops.rs,ops.rs}`, `synop-nn/src/sparse_attn.rs`, `synop-serve/src/offload_kv.rs` |
| **4. Memoria KV de serving, árboles radix, poda y TurboQuant** | PagedAttention (`2309.06180`), SGLang/RadixAttention (`2312.07104`), StreamingLLM (`2309.17453`), SnapKV (`2404.14469`), FastKV (`2502.01068`), DuoAttention (`2410.10819`), Quest (`2406.10774`), QJL (`2406.03482`), TurboQuant (`2504.19874`) | `synop-serve/src/core/{kv/*,prefix_radix.rs}`, `synop-serve/src/exec/composable_kv/*`, `synop-compute/src/{turboquant.rs,kv_compress_ops.rs,serving_attn.rs}` |
| **5. Atención lineal, SSMs, RNNs de regla delta y TTT/Titans** | Linear Attention (`2006.16236`), RetNet (`2307.08621`), GLA (`2312.06635`), Mamba (`2312.00752`), Mamba-2 SSD (`2405.21060`), DeltaNet (`2406.06484`), Gated DeltaNet (`2412.06464`), DeltaProduct (`2502.10297`), Kimi Linear/KDA (`2510.26692`), MiniMax-01 Lightning (`2501.08313`), RWKV (`2305.13048`), RWKV-7 (`2503.14456`), TTT (`2407.04620`), Titans (`2501.00663`) | `synop-nn/src/{linear_attn/*,specialized.rs,scientific.rs}`, `synop-compute/src/{specialized_ops.rs,hybrid_ops.rs,ops.rs,special_domain_ops/scan_ttt.rs}`, `synop-serve/src/{core/state_and_online.rs,exec/composable_kv/recurrent_pool.rs}`, `SynOP-Serve/src/models/{hybrid_sequence.rs,pure_recurrent.rs}` |
| **6. Autopistas residuales, memoria condicional y fragmentación dinámica** | Hyper-Connections (`2409.19606`), mHC (`2512.24880`), KRAFTON Raon-mHC (publicación oficial), Attention Residuals (`2603.15031`), Engram (`2601.07372`), H-Net (`2507.07955`) | `synop-nn/src/{connections.rs,engram.rs,hnet.rs}`, `synop-compute/src/frontier_ops.rs` |
| **7. Mixture-of-Experts (MoE) componible** | Switch Transformers (`2101.03961`), ST-MoE (`2202.08906`), MegaBlocks (`2211.15841`), Mixtral (`2401.04088`), DeepSeekMoE (`2401.06066`), Aux-Loss-Free Balancing (`2408.15664`), LatentMoE (`2601.18089`) | `synop-nn/src/moe/{mod.rs,router.rs,block.rs}`, `synop-compute/src/{frontier_ops.rs,ops.rs}` |
| **8. Visión espacial y atención geométrica 3D** | Axial Attention (`1912.12180`), Deformable DETR (`2010.04159`), Swin Transformer (`2103.14030`), AlphaFold2 (`Nature 596:583-589`) | `synop-nn/src/{spatial_attn.rs,bio_attn.rs}` |

---

## Sección 1: Atención Softmax exacta consciente de E/S de hardware y kernels programables

### 1.1 Generaciones de FlashAttention (FA1, FA2, FA3, FA4) y SPI de portabilidad externa

#### Citas bibliográficas
- **FlashAttention**: Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré. *"FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness"*. NeurIPS 2022. [`arXiv:2205.14135`](https://arxiv.org/abs/2205.14135)
- **FlashAttention-2**: Tri Dao. *"FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning"*. ICLR 2024. [`arXiv:2307.08691`](https://arxiv.org/abs/2307.08691)
- **FlashAttention-3**: Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao. *"FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision"*. NeurIPS 2024. [`arXiv:2407.08608`](https://arxiv.org/abs/2407.08608)
- **FlashAttention-4**: Ted Zadouri, Markus Hoehnerbach, Jay Shah, Timmy Liu, Vijay Thakkar, Tri Dao. *"FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling"*. 2026. [`arXiv:2603.05451`](https://arxiv.org/abs/2603.05451)

#### Idea central y formulación matemática
La atención estándar de producto escalar escalado materializa $S = \tau Q K^\top \in \mathbb{R}^{N \times N}$ y $P = \text{softmax}(S)$ en la memoria HBM externa al chip de la GPU, incurriendo en un tráfico de memoria de $\Theta(N^2)$. La familia FlashAttention divide en mosaicos (*tiling*) $Q$ en bloques de $B_r$ filas y $(K, V)$ en bloques de $B_c$ columnas dentro de la SRAM interna del chip, aplicando **softmax en línea** exacto sobre los bloques $j = 1, \dots, T_c$:

$$m_i^{(j)} = \max\left(m_i^{(j-1)},\ \tilde{m}_{ij}\right), \qquad \ell_i^{(j)} = e^{m_i^{(j-1)} - m_i^{(j)}}\ell_i^{(j-1)} + \sum_{k \in B_j} e^{S_{ik} - m_i^{(j)}}$$

$$O_i^{(j)} = \operatorname{diag}\!\left(e^{m_i^{(j-1)} - m_i^{(j)}}\right) O_i^{(j-1)} + \tilde{P}_{ij} V_j, \qquad O_i = \operatorname{diag}(\ell_i^{(T_c)})^{-1} O_i^{(T_c)}, \qquad \text{LSE}_i = m_i^{(T_c)} + \ln \ell_i^{(T_c)}$$

- **FA1 → FA2**: Difiere la división de la salida por $\ell_i$ hasta el epílogo del bucle, invierte el anidamiento de bucles para paralelizar sobre los bloques de consulta $Q$ entre CTAs y divide los warps a lo largo de $Q$ en lugar de $K$ para eliminar reducciones en memoria compartida entre warps.
- **FA3 (Hopper SM90a)**: Introduce especialización de warps productor-consumidor solapando copias masivas asíncronas TMA con instrucciones asíncronas de 4.ª generación `wgmma.mma_async`, segmentación intercalada softmax/GEMM y cuantización por bloques incoherente en FP8.
- **FA4 (Blackwell SM100a/SM103a)**: Aborda el escalado asimétrico del hardware (rendimiento tensorial 2× frente a un rendimiento plano de SRAM/SFU) manteniendo los acumuladores residentes en una **Tensor Memory (`TMEM`)** dedicada en el chip, impulsada por instrucciones de 5.ª generación de un solo hilo `tcgen05.mma` con softmax en línea sin *shuffles*.

#### Objetos implementados en SynOP (`synop-compute/src/flash_attn_port/`)
- **`FLASH_ATTN_TILED_CUDA_SRC`** (`crates/synop-compute/src/flash_attn_port/cuda_src.rs`, reexportado en `mod.rs`): Código fuente CUDA NVRTC integrado sin dependencias que contiene kernels en mosaico ajustados por SM (`synop_fa1_tiled_smem_fwd`, `synop_fa2_warp_mma_smem_fwd`, `synop_fa2_sm120_blockscaled_fwd`, `synop_fa3_hopper_async_fwd`, `synop_fa3_hopper_tc_bf16_fwd`, `synop_fa3_hopper_tc_bf16_native_fwd`, `synop_fa4_blackwell_sm100_fwd`, `synop_fa4_blackwell_tc_bf16_fwd`, `synop_fa4_blackwell_tc_bf16_native_fwd`).
- **`FlashAttnTileConfig`** (`crates/synop-compute/src/flash_attn_port/port.rs`): Descriptor copiable de mosaico y *pipeline* de hardware (`version`, `br`, `bc`, `num_warps`, `pipeline_stages`, `use_cp_async`, `use_tma`, `use_wgmma`, `use_tcgen05_tmem`, `use_sm120_block_scaled_mma`, `recommended_kv_fp8`, `recommended_kv_nvfp4`, `splitk_min_ctx`, `cuda_kernel_entry`). Sus funciones `const fn for_profile` y `const fn for_version` mapean `GpuArchProfile` directamente a geometrías de mosaico exactas y seguras para la ISA:
  - `Fa4BlackwellTcgen05Tmem`: `br=128, bc=128, num_warps=8, pipeline_stages=4`, `use_tcgen05_tmem=true`, `use_wgmma=false` (exige aislamiento de ISA SM100/103), KV en FP8 y NVFP4 habilitado.
  - `Fa3HopperWgmmaTma`: `br=128, bc=64, num_warps=8, pipeline_stages=3`, `use_wgmma=true` (exclusivo de Hopper SM90), `use_tma=true`, KV en FP8 habilitado.
  - `Fa2Sm120BlockScaled`: `br=64, bc=64, num_warps=4, pipeline_stages=2`, `use_sm120_block_scaled_mma=true`, `use_wgmma=false`, `use_tcgen05_tmem=false` (Blackwell de consumo SM120 carece de `wgmma` de Hopper y de `tcgen05`/TMEM de centro de datos).
  - `Fa2WarpMma`: `br=64`, `bc=64` en Ampere SM80 (`CudaAmpereDcSm80`) o `bc=32` en Ada/Turing, `num_warps=4, pipeline_stages=2`.
  - `Fa1Tiled`: `br=32, bc=32, num_warps=4, pipeline_stages=1`.
  - `SdpaFallback`: `br=16, bc=16, num_warps=1, pipeline_stages=1`.
- **`FlashAttnCallDesc<'a>`** (`crates/synop-compute/src/flash_attn_port/port.rs`): Descriptor unificado de llamada *forward* sobre tensores contiguos `[B, H, S, D]` (`q`, `k`, `v`, `is_causal`, `scale`, `sliding_window: Option<usize>`, `logit_softcap: Option<f32>`, `requested_version: Option<FlashAttentionVersion>`).
- **`FlashAttnExecReceipt`** (`crates/synop-compute/src/flash_attn_port/port.rs`): Recibo de telemetría devuelto en cada llamada (`backend_name`, `version`, `arch_family`, `sm_arch`, `used_external_port`).
- **`ExternalFlashAttnPort`** (`crates/synop-compute/src/flash_attn_port/port.rs`): SPI compatible con `dyn` (`Send + Sync`, verificado en tiempo de compilación mediante `const _: Option<&dyn ExternalFlashAttnPort> = None`) que habilita plugins externos de atención FA2/FA3/FA4, FlashInfer, cuDNN SDPA, ROCm CK o Metal mediante `port_name`, `supported_version`, `supports_profile` y `forward_sdpa -> (DenseTensor, DenseTensor)`.
- **`ExternalFlashAttnCFn`** (`crates/synop-compute/src/flash_attn_port/port.rs`): Firma estándar de puntero a función con ABI C para el símbolo `synop_ext_flash_attn_fwd_v1` que recibe `(stream_ptr, q_ptr, k_ptr, v_ptr, out_ptr, lse_ptr, b, h_q, h_kv, s_q, s_k, head_dim, is_causal, sliding_window, scale, softcap, fa_version) -> i32`.
- **`DynamicLibFlashAttnPort`** (`crates/synop-compute/src/flash_attn_port/port.rs`): Adaptador `dlopen` sin crates externos que envuelve `Arc<DynamicLib>` (`synop-hal::pal`) mediante `load_c_abi(path, name, version, min_sm, max_sm)`. Valida el rango SM `[min_sm..=max_sm]` y la compatibilidad de ISA antes de invocar el símbolo de ABI C en el `CudaStream` activo.
- **`FlashAttnBackendRegistry`** (`crates/synop-compute/src/flash_attn_port/port.rs`): Registro global por proceso `OnceLock<RwLock<Vec<Arc<dyn ExternalFlashAttnPort>>>>` con `global()`, `register()` (antepone la máxima prioridad de despacho), `unregister()` y `find_matching()`.
- **`resolve_flash_attention_version`** (`crates/synop-compute/src/flash_attn_port/dispatch.rs`): Impone salvaguardas estrictas de ISA: rechaza `Fa3HopperWgmmaTma` en SM100/SM120 y `Fa4BlackwellTcgen05Tmem` en SM120 con `ComputeError::InvalidArgument`, o recurre por defecto a `profile.preferred_fa`.
- **`flash_attn_dispatch`** (`crates/synop-compute/src/flash_attn_port/dispatch.rs`): Despachador de nivel superior de la Capa 1: consulta primero `FlashAttnBackendRegistry`; para entradas BF16 nativas con `1 <= head_dim <= 128`, enruta automáticamente a Hopper WGMMA (`flash_attn_fa3_hopper_wgmma_bf16`) o Blackwell `tcgen05` (`flash_attn_fa4_blackwell_tcgen05_bf16`); en caso contrario lanza el kernel NVRTC ajustado a la SM con dimensionamiento exacto de SMEM en *ping-pong* (`4 * bc_tile * head_dim * 4` para CTAs de 8 warps en FA3/FA4) o la referencia exacta de softmax en línea en CPU (`cpu_flash_attn_exact`) compatible con GQA, desplazamiento causal `s_k - s_q`, ventana deslizante y *softcap*.
- **`flash_attn_fa3_hopper_wgmma_bf16`** (`crates/synop-compute/src/flash_attn_port/dispatch.rs`): Punto de entrada directo para Tensor Cores de 4.ª generación de Hopper SM90a (`compute_90a`) que lanza 2 *warp-groups* (`256` hilos, `Br=128, Bc=64`) ejecutando `wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16`, seleccionando `synop_fa3_hopper_tc_bf16_native_fwd` para E/S BF16 o `synop_fa3_hopper_tc_bf16_fwd` para E/S FP32.
- **`flash_attn_fa4_blackwell_tcgen05_bf16`** (`crates/synop-compute/src/flash_attn_port/dispatch.rs`): Punto de entrada directo para Tensor Cores de 5.ª generación de Blackwell SM100a/SM103a (`compute_100a`) que lanza 4 warps (`128` hilos = 128 filas de TMEM, `Br=128, Bc=64`) usando `tcgen05.mma.cta_group::1.kind::f16` + `tcgen05.alloc`/`ld`/`st`/`dealloc` con $\le 80\text{ KiB}$ de SMEM y softmax en línea sin *shuffles*.
- **`sdpa`, `sdpa_cached`, `sdpa_bwd`** (`crates/synop-compute/src/ops.rs`): Atención de producto escalar escalado general de Capa 1 en *forward* (devuelve `(out, lse)`), *forward* con caché KV y *backward* exacto con recomputación utilizado por `Tape` de diferenciación automática.

---

### 1.2 Flash-Decoding Split-K, LSE en cascada de FlashInfer y atención ragged de longitud variable

#### Citas bibliográficas
- **Flash-Decoding**: Tri Dao, Daniel Haziza, Francisco Massa, Grigory Sizov. *"Flash-Decoding for long-context inference"*. PyTorch & Stanford CRFM Technical Blog, October 2023. [`pytorch.org/blog/flash-decoding/`](https://pytorch.org/blog/flash-decoding/) · [`crfm.stanford.edu/2023/10/12/flashdecoding.html`](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)
- **FlashInfer**: Zihao Ye, Lequn Chen, Ruihang Lai, Wuwei Lin, Yineng Zhang, Stephanie Wang, Tianqi Chen, Baris Kasikci, Vinod Grover, Arvind Krishnamurthy, Luis Ceze. *"FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving"*. 2025. [`arXiv:2501.01005`](https://arxiv.org/abs/2501.01005)

#### Idea central y formulación matemática
Durante la decodificación autorregresiva ($S_q = 1$, lote pequeño $B$), paralelizar solo sobre $(B, H)$ infrautiliza gravemente las GPUs modernas. **Flash-Decoding** divide la secuencia KV en $P$ particiones (`num_splits`), calculando salidas parciales $(O^{(p)}, \text{LSE}^{(p)})$ en paralelo entre SMs y combinándolas mediante una **reducción Log-Sum-Exp** exacta. **FlashInfer** generaliza esta álgebra a **atención en cascada / de prefijo compartido** (*Cascade / Shared-Prefix Attention*) y **empaquetado ragged de longitud variable (`cu_seqlens`)**, combinando una etapa de prefijo compartido $(O_1, L_1)$ con una etapa de sufijo por solicitud $(O_2, L_2)$ de forma idéntica a la atención completa en una sola pasada:

$$L_{\text{merged}} = \max(L_1, L_2) + \ln\!\left(e^{L_1 - \max(L_1, L_2)} + e^{L_2 - \max(L_1, L_2)}\right)$$

$$O_{\text{merged}} = e^{L_1 - L_{\text{merged}}} O_1 + e^{L_2 - L_{\text{merged}}} O_2$$

#### Objetos implementados en SynOP (`synop-compute/src/serving_attn.rs`)
- **`VarlenFlashAttnParams`**: Estructura copiable de configuración (`scale`, `is_causal`, `sliding_window: Option<usize>`, `logit_softcap: Option<f32>`) con constructores `causal(head_dim)` y `bidirectional(head_dim)`.
- **`flash_attn_varlen`**: FlashAttention ragged sin relleno sobre consultas empaquetadas `[total_q, H_q, D]` y claves/valores `[total_k, H_kv, D]` indexados por `cu_seqlens_q[B+1]` y `cu_seqlens_k[B+1]` (`I32`, construidos con `i32_tensor_from_slice`). Admite GQA (`H_q % H_kv == 0`, `1 <= head_dim <= 256`), ventana deslizante y *softcap*, y devuelve `(out, lse)` de forma nativa en CPU o CUDA NVRTC. Impulsa el *continuous batching*, la mezcla de *chunked prefill* + *decode* y `HNetRaggedBackbone`.
- **`cascade_merge_lse`**: Fusionador LSE exacto de dos etapas que recibe `(o1, lse1, o2, lse2)` (convirtiendo automáticamente salidas distintas de F32 a FP32 para acumulación y reconvirtiéndolas al tipo original) de forma nativa en CPU o CUDA NVRTC. Se utiliza en el serving de prefijo compartido en cascada (`ComposableKvCache::attend_cascade_prefix_batch`), la decodificación con *sink* de doble rama de StreamingLLM (`attention_sink_decode_ex`, `turboquant_sink_attention_ex`) y el paralelismo de contexto de Ring Attention.

---

### 1.3 FlexAttention (modificación programable de puntuaciones y máscaras por bloques)

#### Cita bibliográfica
- **FlexAttention**: Juechu Dong, Boyuan Feng, Driss Guessous, Yanbo Liang, Horace He. *"FlexAttention: A Programming Model for Generating Optimized Attention Kernels"*. 2024. [`arXiv:2412.05496`](https://arxiv.org/abs/2412.05496)

#### Idea central y formulación matemática
En lugar de escribir kernels fusionados a medida para cada combinación de máscara y sesgo (causal, ventana deslizante, ALiBi, *softcap*, máscaras de documentos empaquetados), FlexAttention define una función programable de **modificación de puntuaciones** $f_{\text{mod}}$ aplicada dentro del bucle interno en mosaico de FlashAttention junto con una **`block_mask`** de grano grueso que omite los mosaicos completamente enmascarados:

$$\tilde{S}_{b,h,q,k} = f_{\text{mod}}\!\left(\tau\, q_{b,h,q}^\top k_{b,h,k},\ b,\ h,\ q,\ k\right)$$

#### Objeto implementado en SynOP (`synop-compute/src/ops.rs`)
- **`flex_attention_fwd`**: Kernel de Capa 1 en CPU + CUDA NVRTC sobre tensores 4D `[B, H, S, D]` (`F32`/`BF16`/`F16`) que acepta `score_mod: FlexScoreMod` (`none`, `causal`, `sliding_window`, `alibi`, `softcap`, `causal_softcap`, `sliding_window_softcap`, `document_mask`), `window_size`, `scale`, `softcap`, además de tensores opcionales `alibi_slopes`, `doc_ids` y `block_mask`.

---

## Sección 2: Proyecciones de atención, codificaciones posicionales y fundamentos del Transformer

### 2.1 Grouped-Query Attention (GQA), Sliding Window Attention (SWA) y *soft-capping* de logits

#### Citas bibliográficas
- **GQA**: Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, Sumit Sanghai. *"GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints"*. EMNLP 2023. [`arXiv:2305.13245`](https://arxiv.org/abs/2305.13245)
- **Sliding Window Attention (Mistral 7B)**: Albert Q. Jiang, Alexandre Sablayrolles, Arthur Mensch, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, et al. (Mistral AI). *"Mistral 7B"*. 2023. [`arXiv:2310.06825`](https://arxiv.org/abs/2310.06825)
- **Intercalado local-global y *soft-capping* de logits (Gemma 2)**: Gemma Team (Google DeepMind). *"Gemma 2: Improving Open Language Models at a Practical Size"*. 2024. [`arXiv:2408.00118`](https://arxiv.org/abs/2408.00118)

#### Idea central y formulación matemática
- **GQA**: Particiona $H_q$ cabezas de consulta en $H_{kv}$ grupos ($g = H_q / H_{kv}$), compartiendo una cabeza $(K, V)$ por grupo (`MHA` cuando $H_{kv} = H_q$, `MQA` cuando $H_{kv} = 1$), lo que reduce la memoria de caché KV y el ancho de banda de decodificación en un factor de $g\times$ preservando la calidad de MHA.
- **SWA**: Restringe la visibilidad de la atención a $q - W < k \le q$, acotando la huella KV por capa en $O(W)$ mientras $L$ capas apiladas conservan un campo receptivo efectivo de $O(L \cdot W)$.
- ***Soft-capping* de logits**: Acota suavemente las puntuaciones de atención sin procesar antes de softmax mediante $S' = c \cdot \tanh(S / c)$ ($c > 0$) para evitar la explosión de logits de atención en redes profundas o anchas.

#### Objetos implementados en SynOP (`synop-nn/src/universal_attn/`)
- **`AttentionMaskMode`** (`config.rs`): Enum exhaustivo de 6 variantes que cubre:
  - `Causal` ($k \le q$)
  - `Bidirectional` (codificador/DiT/ViT sin máscara)
  - `SlidingWindow { window_size }` ($q - W < k \le q$)
  - `CrossAttention` (Q desde `PORT_HIDDEN`, KV desde `PORT_ENCODER_KV`/`PORT_COND`)
  - `BlockDiffusion { block_size }` (causal entre bloques $\lfloor k/B \rfloor \le \lfloor q/B \rfloor$, bidireccional dentro de cada bloque)
  - `HybridPrefixBidirectional { prefix_len, block_len }` (prefijo limpio causal TiDAR + sufijo de borrador/verificación bidireccional por bloques en una sola pasada)
- **`AttentionProjectionKind`** (`config.rs`): Enum que selecciona `StandardGqa { wq, wk, wv, n_heads, n_kv_heads, head_dim }` (exigiendo `n_heads % n_kv_heads == 0`) o `MultiHeadLatent { wq_a, wq_b, wkv_a, wk_b, wv_b, n_heads, q_lora_rank, kv_lora_rank, qk_head_dim, v_head_dim }`.
- **`UniversalAttentionConfig`** (`config.rs`): Estructura de configuración completa (`d_model`, `kv_in_dim`, `n_heads`, `n_kv_heads`, `head_dim`, `mask_mode`, `pos_encoding`, `qk_norm`, `qk_norm_eps`, `logit_softcap`, `use_bias`) con preajustes `causal_gqa`, `bidirectional` y `cross_attention`.
- **`UniversalAttention`** (`config.rs`, `forward.rs`): Módulo unificado de atención de Capa 3 que implementa `Module`, `PortModule` y `SequenceMixer` (`mixer_kind() == SequenceMixerKind::SoftmaxAttention`) con propagación completa de `ParamOverlay` (LoRA/Adapter/Quant). Ejecuta un despacho en tres niveles con cero D2H dentro de `general_sdpa`: (1) `sdpa` fusionado de Capa 1 para `Causal`/`Bidirectional`/`CrossAttention` estándar; (2) `block_diffusion_attn_fwd` fusionado de Capa 1 para SWA, *softcap*, `BlockDiffusion` y `HybridPrefixBidirectional`; (3) GEMM por lotes residente en dispositivo + `softmax` general para ALiBi, sesgo relativo 2D, `v_head_dim` asimétrico de MLA y máscaras aditivas arbitrarias.

---

### 2.2 Multi-Head Latent Attention (MLA — DeepSeek-V2 y DeepSeek-V3)

#### Citas bibliográficas
- **DeepSeek-V2**: DeepSeek-AI. *"DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model"*. 2024. [`arXiv:2405.04434`](https://arxiv.org/abs/2405.04434)
- **DeepSeek-V3**: DeepSeek-AI. *"DeepSeek-V3 Technical Report"*. 2024. [`arXiv:2412.19437`](https://arxiv.org/abs/2412.19437)

#### Idea central y formulación matemática
MLA reemplaza el almacenamiento en caché KV multicabeza completo por una compresión conjunta de bajo rango de claves y valores en un vector latente compartido $c_t^{KV} \in \mathbb{R}^{d_c}$ ($d_c \ll H \cdot d_h$) emparejado con una pequeña **clave RoPE desacoplada** $k_t^R \in \mathbb{R}^{d_r}$:

$$c_t^{KV} = W^{DKV} h_t, \qquad k_t^C = W^{UK} c_t^{KV}, \qquad v_t^C = W^{UV} c_t^{KV}, \qquad k_t^R = \operatorname{RoPE}(W^{KR} h_t)$$

Durante la decodificación, la **absorción matricial** pliega $W^{UK}$ directamente en la proyección de consulta ($q_{\text{abs}} = q^C (W^{UK})^\top$) de modo que las puntuaciones de atención se calculan directamente contra los vectores latentes en caché sin materializar jamás las claves o valores completos:

$$(q_t^C)^\top (W^{UK} c_j^{KV}) + (q_t^R)^\top k_j^R = \left((W^{UK})^\top q_t^C\right)^\top c_j^{KV} + (q_t^R)^\top k_j^R$$

#### Objetos implementados en SynOP (`synop-nn`, `synop-compute`, `synop-serve`)
- **`UniversalAttention::new_mla` y `AttentionProjectionKind::MultiHeadLatent`** (`crates/synop-nn/src/universal_attn/config.rs`, `forward.rs`): Posee `wq_a` (`d_model -> q_lora_rank`), `wq_b` (`q_lora_rank -> n_heads * qk_head_dim`), `wkv_a` (`d_model -> kv_lora_rank`), `wk_b` (`kv_lora_rank -> n_heads * qk_head_dim`), `wv_b` (`kv_lora_rank -> n_heads * v_head_dim`) y `wo` (`n_heads * v_head_dim -> d_model`) con rutas completas de `ParamOverlay` LoRA (`q_a_proj`, `q_b_proj`, `kv_a_proj`, `k_b_proj`, `v_b_proj`, `o_proj`).
- **`mla_dense_fwd`** (`crates/synop-compute/src/ops.rs`): Kernel MLA denso absorbido de Capa 1 que recibe `q_nope [B, H, S_q, d_c]`, `q_pe [B, H, S_q, d_r]`, `c_kv [B, S_kv, d_c]` y `k_pe [B, S_kv, d_r]` (ruta rápida CUDA para `d_c <= 512, d_r <= 128`, `F32`/`BF16`/`F16`).
- **`absorbed_mla_paged_attention`** (`crates/synop-compute/src/serving_attn.rs`): Kernel de decodificación MLA absorbido paginado de Capa 1 que atiende directamente sobre páginas latentes físicas `c_kv_cache [num_blocks, block_size, r]` (`1 <= r <= 512`) mediante `block_tables` y `context_lens`, devolviendo `(out_latent [B, H, r], lse [B, H])` en CPU y CUDA NVRTC.
- **`MlaLatentKvCache`**, **`MlaLatentKvStats`**, **`OffloadedMlaSequence`** (`crates/synop-serve/src/exec/composable_kv/mla_cache.rs`): Caché latente paginada de producción de Capa 5 que soporta tres regímenes automáticos de almacenamiento: (1) `FusedF32` (`[B_phys, blk, r + d_pe]` cuando `r + d_pe <= 512`, ejecutando `absorbed_mla_paged_attention` fusionado), (2) `SplitF32` (`c_kv` y `k_pe` separados cuando `r + d_pe > 512`) y (3) `TurboQuantLatent` (compactando `c_kv` mediante `TurboQuantPagedKvBuffers` rellenado hasta una potencia de 2 `storage_r <= 512` mientras mantiene `k_pe` en FP32 exacto). Soporta decodificación dinámica dispersa por bloques Quest (`set_block_sparse`), `fork_sequence` CoW sin copias, `rewind_sequence` especulativo y desalojo preventivo completo D2H/H2D (`offload_sequence_to_host` / `restore_sequence_from_host`).

---

### 2.3 RoPE, YaRN, M-RoPE multimodal 3D y ALiBi

#### Citas bibliográficas
- **RoPE**: Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, Yunfeng Liu. *"RoFormer: Enhanced Transformer with Rotary Position Embedding"*. 2021. [`arXiv:2104.09864`](https://arxiv.org/abs/2104.09864)
- **YaRN**: Bowen Peng, Jeffrey Quesnelle, Honglu Fan, Enrico Shippole. *"YaRN: Efficient Context Window Extension of Large Language Models"*. ICLR 2024. [`arXiv:2309.00071`](https://arxiv.org/abs/2309.00071)
- **M-RoPE multimodal 3D**: Peng Wang, Shuai Bai, Sinan Tan, Shijie Wang, Zhihao Fan, Jinze Bai, et al. (Qwen Team). *"Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution"*. 2024. [`arXiv:2409.12191`](https://arxiv.org/abs/2409.12191)
- **ALiBi**: Ofir Press, Noah A. Smith, Mike Lewis. *"Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation"*. ICLR 2022. [`arXiv:2108.12409`](https://arxiv.org/abs/2108.12409)

#### Idea central y formulación matemática
- **RoPE**: Aplica rotaciones 2D dependientes de la posición $R_{\Theta, m}^d$ a pares de dimensiones $(x_i, x_{i+d/2})$ (división por mitades NeoX) o $(x_{2i}, x_{2i+1})$ (intercalado) con frecuencias inversas $\theta_i = \theta_{\text{base}}^{-2i/d}$, garantizando que $(R_m q)^\top (R_n k) = q^\top R_{n-m} k$ dependa estrictamente del desplazamiento relativo $n - m$.
- **YaRN (NTK por partes + escalado de temperatura)**: Combina frecuencias interpoladas ($\theta_i / s$) y extrapoladas ($\theta_i$) a lo largo de una rampa de longitud de onda $[\beta_{\text{fast}}, \beta_{\text{slow}}]$ y reescala los logits de atención por $t^{-1} = m(s)^2$, donde $m(s) = 0.1\,\text{mscale}\ln(s) + 1.0$.
- **M-RoPE 3D**: Particiona los canales rotatorios en tres secciones pares $(d_T, d_H, d_W)$ gobernadas por coordenadas de 3 ejes `pos_thw[3, B, S]` (colapsando a RoPE 1D cuando $T = H = W$ para tokens de texto).
- **ALiBi**: Elimina por completo las incrustaciones posicionales y añade una penalización lineal estática sin parámetros $-m_h |q - k|$ con pendientes geométricas por cabeza $m_h = 2^{-8h / H}$ (y pendientes intercaladas de medio paso cuando $H$ no es potencia de 2).

#### Objetos implementados en SynOP (`synop-compute`, `synop-nn`, `SynOP-Serve`)
- **`rope` y `rope_bwd`** (`crates/synop-compute/src/ops.rs`): *Forward* y *backward* analítico de RoPE 1D *split-half* NeoX residentes en dispositivo sobre `[B, H, S, D]` con `theta` y `pos_offset`.
- **`rope_with_pos_ids`** (`crates/synop-compute/src/kv_compress_ops.rs`): RoPE 1D/parcial general (`0 < rope_dim <= D`, par) que acepta `pos_ids` `I32` arbitrarios (`[S]` o `[B, S]`), alternando de forma nativa entre disposiciones *split-half* (`interleaved = false`) e intercalada de Meta/DeepSeek (`interleaved = true`) en CPU y CUDA.
- **`partial_mrope`** (`crates/synop-compute/src/hybrid_ops.rs`): RoPE multimodal 3D intercalado fusionado en CPU + CUDA NVRTC sobre `q [B, H_q, S, D]`, `k [B, H_kv, S, D]` y `pos_thw [3, B, S]` (`I32`), con soporte para factores rotatorios parciales (p. ej., `mrope_section = [11, 11, 10]`, `rotary_dim = 64`, `pass_dim = 192`).
- **`PositionEncodingKind`** (`crates/synop-nn/src/universal_attn/config.rs`, `forward.rs`): Enum de 5 variantes (`None`, `Rope { theta, pos_offset }`, `MultiAxisRope { theta, axis_dims: [usize; 3] }`, `Alibi`, `RelativeBias2D { window_h, window_w }`). Incluye `UniversalAttention::apply_multiaxis_rope` residente en dispositivo, `UniversalAttention::alibi_slopes(n_heads)` exacto (manejando conteos de cabezas potencia de 2 y no potencia de 2) y `UniversalAttention::build_relative_position_index_2d`.
- **`YarnScalingConfig`, `yarn_get_mscale`, `apply_yarn_rope_bhsd`** (`SynOP-Serve/src/models/deepseek_mla.rs`): Implementación exacta compatible con HuggingFace de YaRN (`factor`, `original_max_position_embeddings`, `beta_fast`, `beta_slow`, `mscale`, `mscale_all_dim`) que calcula la máscara de rampa exacta, el escalado rotatorio de amplitud `mscale / mscale_all_dim` y `DeepSeekMlaConfig::attn_scale()` ($d_{qk}^{-1/2} \cdot \text{yarn\_get\_mscale}(s, \text{mscale\_all\_dim})^2$).

---

### 2.4 Fundamentos de RMSNorm y SwiGLU

#### Citas bibliográficas
- **RMSNorm**: Biao Zhang, Rico Sennrich. *"Root Mean Square Layer Normalization"*. NeurIPS 2019. [`arXiv:1910.07467`](https://arxiv.org/abs/1910.07467)
- **SwiGLU**: Noam Shazeer. *"GLU Variants Improve Transformer"*. 2020. [`arXiv:2002.05202`](https://arxiv.org/abs/2002.05202)

#### Idea central y formulación matemática
- **RMSNorm** prescinde del recentrado de media de LayerNorm y conserva la invariancia de reescalado con menor coste computacional: $\operatorname{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \varepsilon}} \odot w$. Las variantes modernas añaden pesos residuales centrados en cero $(1 + w)$ (Gemma/Qwen3-Next), compuerta SiLU de salida $\operatorname{RMSNorm}(x) \odot \operatorname{SiLU}(g)$ (Mamba-2/GDN) o modulación afín AdaLN $\operatorname{RMSNorm}(x) \odot (1 + \gamma) + \beta$ (DiT/MMDiT).
- **SwiGLU** reemplaza las no linealidades MLP estándar por una proyección bilineal con compuerta: $\operatorname{SwiGLU}(x) = \left(\operatorname{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\right) W_{\text{down}}$.

#### Objetos implementados en SynOP (`synop-compute`, `synop-nn`)
- **`rmsnorm` y `rmsnorm_bwd`** (`crates/synop-compute/src/ops.rs`): RMSNorm en CPU + CUDA validado por esquema (`RMS_NORM 0x0108`) que emite `(normalized, rstd [F32])` y pase *backward* exacto.
- **`RmsNorm`** (`crates/synop-nn/src/layers.rs`): Módulo de Capa 3 que contiene `weight: DenseTensor [d_model]` (inicializado a la unidad) y `eps: f32`, implementando `forward_train` (registrado en *tape*), `forward_infer` y `forward_infer_with_overlay`.
- **`rmsnorm_zero_centered`, `rmsnorm_gated`, `adaln_rmsnorm`, `embedding_gather_f32`** (`crates/synop-compute/src/hybrid_ops.rs`): Kernels fusionados en CPU + CUDA NVRTC que implementan RMSNorm centrado en cero ($x \cdot \text{rsqrt}(\overline{x^2}+\varepsilon)\cdot(1+w)$), RMSNorm con compuerta SiLU, RMSNorm modulado por AdaLN con difusión (*broadcast*) y recolección directa de vocabulario BF16/F32 sin convertir al alza tablas de incrustación de varios GB.
- **`swiglu` y `swiglu_bwd`** (`crates/synop-compute/src/ops.rs`): Kernels fusionados elemento a elemento de $\operatorname{SiLU}(\text{gate}) \odot \text{up}$ en *forward* y *backward* para CPU y CUDA.

---

## Sección 3: Atención de frontera nativa dispersa, cuantizada y multimodal

### 3.1 MiniMax Sparse Attention 2 (MSA2), DeepSeek NSA y DeepSeek-V3.2 DSA

#### Citas bibliográficas
- **MiniMax Sparse Attention (MSA)**: MiniMax. *"MiniMax Sparse Attention"*. 2026. [`arXiv:2606.13392`](https://arxiv.org/abs/2606.13392)
- **MiniMax Sparse Attention 2 (MSA2)**: MiniMax. *"MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale"*. 2026. [`arXiv:2612.07395`](https://arxiv.org/abs/2612.07395)
- **Native Sparse Attention (NSA)**: Jingyang Yuan, Huazuo Gao, Damai Dai, Junyu Luo, Liang Zhao, Zhengyan Zhang, et al. (DeepSeek-AI). *"Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention"*. 2025. [`arXiv:2502.11089`](https://arxiv.org/abs/2502.11089)
- **DeepSeek-V3.2 / DSA**: DeepSeek-AI. *"DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models"*. 2025. [`arXiv:2512.02556`](https://arxiv.org/abs/2512.02556)

#### Idea central y formulación matemática
La atención dispersa nativa alineada con hardware reemplaza la atención densa $O(S^2)$ por un codiseño de dos ramas: una **rama de índice** (*Index Branch*) ligera selecciona los bloques clave-valor top-$K$ causalmente visibles, y una **rama principal** (*Main Branch*) ejecuta atención exacta exclusivamente sobre esos bloques seleccionados (forzando siempre el bloque local de la consulta).
- **Innovaciones de MSA2**:
  1. **MQA de KV compartido con valor sin rotación**: Almacena un único vector KV compartido $c_j = [R_j c_j^R;\ c_j^N] \in \mathbb{R}^{d_h}$ por token (`16 tokens × 256 dims × 1B FP8 = 4,096 B` = página exacta de 4 KB de SO/PCIe). Las claves utilizan el vector completo $c_j[0..d_h]$, mientras que los valores utilizan solo el sufijo no rotado $v_j = c_j[d_R..d_h]$ ($d_v = d_h - d_R$). En *backward*, $dK$ y $dV$ se fusionan en el chip dentro de UN único búfer `dKVAccm`.
  2. **Claves de índice con Softmax Pool 4× de sonda aprendida**: Comprime claves de índice consecutivas post-RoPE $k_j^I$ en ventanas $W_g$ de tamaño $C$ usando un vector sonda calibrado $\hat{q} \in \mathbb{R}^{d_I}$ inicializado a $\mathbb{E}[q^I]$: $\tilde{k}_g = \sum_{j \in W_g} \operatorname{softmax}_j(\hat{q}^\top k_j^I / \sqrt{d_I})\, k_j^I$.
  3. **Puntuación de bloques Max-Max sobre logits en bruto sin `exp`**: Calcula las puntuaciones de bloque mediante $s_{i,b} = \max_{h \in [H_I]} \max_{w \in b} (q_{i,h}^I)^\top \tilde{k}_w / \sqrt{d_I}$ con **cero instrucciones SFU `exp()`**, empaquetando cada candidato en una clave de 32 bits que preserva el orden `(ordered_f16_score << 16) | block_id` (soportando 65,536 bloques = 1M+ tokens).
  4. **Destilación KL de ventana con LSE compartido**: Alinea los logits comprimidos del indexador $\bar{s}_{h,g}$ frente a las probabilidades de ventana del maestro de la rama principal desconectadas del grafo $P_{h,g}$ mediante un único normalizador logarítmico compartido entre cabezas $\bar{L} = \ln\left(\frac{1}{H_I}\sum_r e^{L_r}\right)$, descomponiéndolo en $\mathcal{L}_{\text{distill}} + \mathcal{L}_{\text{head}}$ y excluyendo el bloque local para evitar fugas causales.
  5. **Precarga anticipada de 2 capas**: Introduce el estado oculto $x'_{n-2}$ de la capa $n-2$ a través de `lookahead_norm` + el indexador de la capa $n$ para precargar páginas KV FP8 de 4 KB desde la RAM del host con dos capas de antelación.
- **NSA**: Combina tres ramas con compuerta (tokens comprimidos gruesos, bloques de grano fino seleccionados top-$N$ y una ventana deslizante local) entrenadas de extremo a extremo.

#### Objetos implementados en SynOP (`synop-compute`, `synop-nn`, `synop-serve`)
- **`msa2_softmax_pool_keys_fwd`** (`crates/synop-compute/src/frontier_ops.rs`): Kernel en CPU + CUDA NVRTC (`synop_msa2_softmax_pool_keys_fwd`) que realiza Softmax Pool con sonda aprendida en mosaico de registros sobre `k_idx [B, S, d_I]` con `1 <= win_c <= 16`.
- **`pack_msa2_score_block_u32` y `unpack_msa2_block_id`** (`crates/synop-compute/src/frontier_ops.rs`): Codificador/decodificador con inversión de bits de signo-magnitud IEEE-754 F16 que produce claves `u32` ordenables de forma monótona `(score_code << 16) | block_id`.
- **`msa2_exp_free_block_score_topk`** (`crates/synop-compute/src/frontier_ops.rs`): Kernel en CPU + CUDA NVRTC (`synop_msa2_exp_free_block_score_fwd`) que calcula puntuaciones causales de bloque Max-Max sin `exp()` y selección Top-K sobre claves `u32` empaquetadas con inclusión garantizada del bloque local.
- **`msa2_shared_kv_sparse_attn_fwd` y `msa2_shared_kv_sparse_attn_bwd`** (`crates/synop-compute/src/frontier_ops.rs`): Kernels dispersos *forward* y *backward* de MQA con KV compartido y bucle externo en Q / interno en KV (`synop_msa2_shared_kv_sparse_attn_fwd` / `_bwd`) que recortan valores sin rotación `kv_shared[d_r..d_h]` y fusionan $dK$ + $dV$ en un único acumulador atómico en chip `dkv_accm`.
- **`msa2_shared_lse_window_kl_loss`** (`crates/synop-compute/src/frontier_ops.rs`): Pérdida exacta de destilación KL de ventana con LSE compartido que devuelve `(l_kl, l_head)` enmascarando el bloque local de la consulta.
- **`KvSequenceCompressor`** (`crates/synop-nn/src/sparse_attn.rs`): SPI compatible con `dyn` (`compressor_name`, `compression_ratio`, `compress_keys`) con 5 implementaciones concretas:
  - **`IdentityCompressor`**: Indexador de tokens 1:1 (DeepSeek DSA).
  - **`AvgPoolCompressor`**: Agrupamiento promedio por ventana mediante `avg_pool_keys_fwd` (Qwen QSA).
  - **`SoftmaxPoolCompressor`**: Mantiene `probe_q [d_idx]` entrenable con `calibrate_from_queries` ($\hat{q} = \mathbb{E}[q^I]$) y despacha a `msa2_softmax_pool_keys_fwd` (MSA2).
  - **`FpsL2KMeansCompressor`**: Muestreo de puntos más lejanos (*Farthest-Point-Sampling*) no balanceado (inicializado desde la clave con norma L2 máxima) + Lloyd L2 K-Means por bloque preservando claves atípicas (MSA2 Apéndice G / CSA).
  - **`HeavyKvCompressor`**: Clave dominante de norma máxima combinada con la media de la ventana mediante `residual_blend` (DeepSeek HCA).
- **`SparseAttentionVariant`, `SparseAttentionConfig`, `SparseAttentionBlock`** (`crates/synop-nn/src/sparse_attn.rs`): Módulo unificado `Module + PortModule + SequenceMixer` que soporta `Msa2`, `Dsa`, `Csa`, `Hca`, `Qsa` y `GatedMla` (compuerta SiLU de salida `o_gate_proj`). Expone los puertos de paquetes de precarga anticipada y destilación `PORT_LOOKAHEAD_HIDDEN`, `PORT_PRECOMPUTED_TOPK`, `PORT_SELECTED_TOPK` y `PORT_AUX_KL_LOSS`, junto con `compute_indexer_topk` y `forward_detailed`.
- **`OffloadedKvPage`, `OffloadPrefetchStats`, `LookaheadPrefetchTicket`, `OffloadedSparseKvPrefetcher`** + constantes `MSA2_OFFLOAD_BLOCK_TOKENS` (`16`), `MSA2_OFFLOAD_HEAD_DIM` (`256`), `MSA2_OFFLOAD_PAGE_BYTES` (`4096`) (`crates/synop-serve/src/offload_kv.rs`): Almacén de páginas FP8 E4M3 de 4 KB en RAM del host (`quantize_from_f32` / `dequantize_to_f32` escalado por `max_abs / 240.0`), caché LRU acotada en HBM, `schedule_lookahead_prefetch` con 2 capas de antelación y ensamblado D2D con cero D2H mediante `consume_prefetched_blocks`.
- **`nsa_attention_fwd`, `dilated_sparse_attn_fwd`, `hca_attention_fwd`, `csa_attention_fwd`, `gdla_attention_fwd`** (`crates/synop-compute/src/ops.rs`): Kernels directos de Capa 1 en CPU + CUDA para DeepSeek NSA de 3 ramas, atención dilatada al estilo LongNet, atención dispersa comprimida/pesada (HCA/CSA) y atención latente diferencial agrupada (GDLA).

---

### 3.2 Atención dispersa cuantizada y multimodal para vídeo (SageAttention, Radial Attention, SVG2)

#### Citas bibliográficas
- **SageAttention**: Jintao Zhang, Jia Wei, Pengle Zhang, Jun Zhu, Jianfei Chen. *"SageAttention: Accurate 8-Bit Attention for Plug-and-play Inference Acceleration"*. ICLR 2025. [`arXiv:2410.02367`](https://arxiv.org/abs/2410.02367)
- **SageAttention2**: Jintao Zhang, Haofeng Huang, Pengle Zhang, Jia Wei, Jun Zhu, Jianfei Chen. *"SageAttention2: Efficient Attention with Thorough Outlier Smoothing and Per-thread INT4 Quantization"*. ICML 2025. [`arXiv:2411.10958`](https://arxiv.org/abs/2411.10958)
- **Radial Attention**: Xingyang Li, Muyang Li, Tianle Cai, Haocheng Xi, Shuo Yang, Yujun Lin, et al. *"Radial Attention: O(n log n) Sparse Attention with Energy Decay for Long Video Generation"*. 2025. [`arXiv:2506.19852`](https://arxiv.org/abs/2506.19852)
- **Sparse VideoGen2 (SVG2)**: Shuo Yang, Haocheng Xi, Yilong Zhao, Muyang Li, Jintao Zhang, Han Cai, et al. *"Sparse VideoGen2: Accelerate Video Generation with Sparse Attention via Semantic-Aware Permutation"*. 2025. [`arXiv:2505.18875`](https://arxiv.org/abs/2505.18875)

#### Idea central y formulación matemática
- **SageAttention (suavizado de valores atípicos en claves + INT8 por bloques)**: Aprovecha la invariancia al desplazamiento de softmax ($\operatorname{softmax}(q^\top (K - \mathbf{1}\bar{k}^\top)) = \operatorname{softmax}(q^\top K)$) restando la media de claves por canal $\bar{k}_d = \frac{1}{N}\sum_t K_{t,d}$ para suprimir valores atípicos masivos por canal antes de la cuantización simétrica INT8 por bloque ($\hat{Q}, \hat{K} \in [-127, 127]$), manteniendo el softmax y la acumulación de valores en alta precisión.
- **Radial Attention (decaimiento energético espaciotemporal $O(N \log N)$)**: La energía de atención de DiT de vídeo decae geométricamente con la distancia temporal $\Delta t = |t_q - t_k|$. Asignar una semianchura de ventana espacial $b(\Delta t) = \max\!\left(1,\ \lfloor W_0 / 2^{\lfloor \log_2(\Delta t + 1) \rfloor} \rfloor\right)$ reduce la complejidad de $O(N^2)$ a $O(N \log N)$.
- **SVG2 (permutación K-Means consciente de la semántica)**: En lugar de enmascarar tokens por coordenadas espaciales fijas (lo que fragmenta la memoria en lecturas dispersas), SVG2 agrupa las claves mediante Lloyd K-Means, permuta $(K, V)$ en bloques semánticos contiguos, enruta consultas contra los centroides de los clústeres (`top_k_clusters`), ejecuta atención densa por bloques y dispersa de vuelta las salidas.

#### Objetos implementados en SynOP (`synop-compute/src/multimodal_frontier_ops.rs`)
- **`sage_smooth_quant_attn`**: Kernel en CPU + CUDA NVRTC sobre `[B, H_q, N, D]` / `[B, H_kv, N, D]` (`H_q % H_kv == 0`) que realiza resta de la media de claves por canal, cuantización simétrica INT8 por `block_size` (`[-127, 127]`), puntuación por producto escalar entero descuantizado, softmax estabilizado en línea y agregación de valores en FP32 (con enmascaramiento `causal` opcional).
- **`radial_spatiotemporal_attn`**: Kernel en CPU + CUDA NVRTC que indexa secuencias 3D `(T, S)` como `i = t * spatial_tokens + s` con decaimiento espacial jerárquico exacto `band(dt) = (base_band_width >> floor_log2(dt + 1)).max(1)` y enmascaramiento opcional `causal_temporal` de fotogramas futuros. Devuelve `(out [B, H, N, D], active_density)`, donde bandas anchas en un solo fotograma coinciden exactamente con SDPA denso.
- **`svg2_semantic_block_sparse_attn`**: Kernel en CPU + CUDA NVRTC que ejecuta Lloyd K-Means determinista con inicialización a intervalos fijos (`num_clusters`, `kmeans_iters`) por cada `(batch, h_kv)`, permutación contigua de clústeres, puntuación de centroides con selección `top_k_clusters` (forzando el propio clúster de cada consulta para garantizar una normalización softmax estrictamente positiva), atención dispersa por bloques y dispersión inversa. Devuelve `(out, active_density)` y recupera exactamente SDPA denso cuando `top_k_clusters == num_clusters`.

---

## Sección 4: Memoria KV de serving para contexto largo, árboles de prefijos, poda y cuantización en línea

### 4.1 PagedAttention (vLLM) y RadixAttention (SGLang)

#### Citas bibliográficas
- **PagedAttention (vLLM)**: Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica. *"Efficient Memory Management for Large Language Model Serving with PagedAttention"*. SOSP 2023. [`arXiv:2309.06180`](https://arxiv.org/abs/2309.06180)
- **RadixAttention (SGLang)**: Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, Ying Sheng. *"SGLang: Efficient Execution of Structured Language Model Programs"*. NeurIPS 2024. [`arXiv:2312.07104`](https://arxiv.org/abs/2312.07104)

#### Idea central y formulación matemática
- **PagedAttention**: Particiona la caché KV de cada secuencia en bloques lógicos de tamaño fijo de $B_{\text{tok}}$ tokens mapeados a través de una tabla de bloques por secuencia $\pi_s[j] \in \{0, \dots, M-1\}$ sobre páginas físicas no contiguas. Elimina la fragmentación interna/externa y habilita Copy-on-Write (CoW) en $O(1)$ por página para *beam search* y prefijos compartidos.
- **RadixAttention**: Organiza las páginas KV en caché dentro de un **árbol radix** LRU indexado por secuencias de páginas de tokens, habilitando la reutilización automática de prefijos en chats multiturno, agentes y *prompts* *few-shot* sin recalcular el *prefill*.

#### Objetos implementados en SynOP (`synop-compute/src/serving_attn.rs`, `synop-serve/src/core/kv/`, `synop-serve/src/core/prefix_radix.rs`)
- **`KvCacheStorageMode`** (`serving_attn.rs`): Enum de formato de almacenamiento (`F32`, `Int8PerToken`, `Fp8E4M3PerToken`).
- **`PagedAttentionParams`** (`serving_attn.rs`): Configuración de decodificación (`scale`, `num_splits`, `kv_mode`, `sliding_window`, `num_sink_tokens`, `logit_softcap`) con `default_for_head_dim`.
- **`paged_kv_scatter` y `paged_attention_splitk`** (`serving_attn.rs`): Kernels de Capa 1 en CPU + CUDA NVRTC que dispersan nuevos tokens `[N, H_kv, D]` en losas físicas `[num_blocks, block_size, H_kv, D]` (con cuantización INT8/FP8 fusionada) y ejecutan FlashDecoding Split-K no contiguo con reducción LSE de softmax en línea, GQA, ventana deslizante, visibilidad de *sink* (`t < num_sink_tokens || t >= ctx_len - window`), *softcap* y descuantización al vuelo.
- **`PagedBlockId`, `PageLeaseKind`, `KvQuantKind`** (`core/kv/types.rs`): Identificadores POD de disposición fija: `PagedBlockId(u32)` de 4B, `PageLeaseKind` de 1B (`DmaRead`/`DmaWrite`/`HostSwapDma`) y `KvQuantKind` de 1B (`UnquantizedDense`, `Fp8E4M3Fn`, `Fp8E5M2`, `Fp8E4M3Fnuz`, `Int4SymmetricGroup`, `Int4AsymmetricGroup`, `MlaCompressedLatent`, `TurboQuant3Bit`, `TurboQuant4Bit`).
- **`KvPageEntry` (16B), `KvRewindReceipt` (32B), `KvBlockQuantDesc` (48B), `SeqLayerReady` (64B)** (`core/kv/types.rs`): PODs C99 puros con tamaño y alineación verificados en tiempo de compilación. `KvBlockQuantDesc` calcula exactamente `block_bytes` para disposiciones F32 densas y TurboQuant de 3/4 bits, emite una huella FNV-1a de 32 bits `quant_fingerprint()` que evita el envenenamiento de caché radix entre precisiones distintas y verifica la compatibilidad de tipos de hardware mediante `resolve_dtype_for_profile`. `SeqLayerReady` incrusta una barrera DMA `HalEventToken` de 24B para despertares del planificador con latencia cero (`deliver_to`).
- **`PagedKvPool`, `PagedBlockLease`, `PageLeaseGuard`** (`core/kv/pool.rs`): Pool de páginas físicas que usa una única palabra de estado `AtomicU64` empaquetada a nivel de bits por bloque (`[ref:24 | dma_pin:24 | gen:12 | flags:4]`). `PagedBlockLease` proporciona propiedad con conteo de referencias RAII, `clone_ref()` (CoW en $O(1)$) y `acquire_dma_pin()`. `PageLeaseGuard` sella las páginas físicas contra desalojo preventivo, expulsión y retroceso especulativo con riesgo UAF hasta la finalización del DMA (`dma_pin_cnt == 0`).
- **`KvBlockTable` (`PagedKvBlockTable`) y `KvCacheManager`** (`core/kv/manager.rs`): Mapeo lógico a físico por secuencia con `attach_prefix_leases`, `cow_fork` y `truncate_to_tokens` (liberando inmediatamente páginas finales no fijadas mientras marca las páginas fijadas por DMA con `FLAG_DEFERRED_RECLAIM`). `KvCacheManager` orquesta la asignación multisecuencia, el precalentamiento de reservas, la recuperación OOM (`OOM_PRIORITY = 48`, liberaciones estrictamente fuera de bloqueos), la seguridad de época de bifurcación (`ForkEpochStamp`) y el intercambio (*swap-out/in*) con el host.
- **`RadixEdgeKey`** (`core/prefix_radix.rs`): Clave de aislamiento de 4 tuplas resistente a colisiones `(page_tokens, adapter_slot_id, mm_hash: ModalityHash, quant_fingerprint)` con hash FNV-1a de 64 bits precalculado, que previene estructuralmente el envenenamiento de caché KV entre adaptadores LoRA, modalidades y precisiones.
- **`PrefixCacheMetrics` (64B POD), `RadixEvictionGuard`, `PrefixMatchResult`, `PrefixRadixCache`** (`core/prefix_radix.rs`): Caché radix de prefijos LRU respaldada por arena (`OOM_PRIORITY = 8`, reclamada primero en la escalera OOM) que ofrece `match_prefix_and_fork` (CoW en $O(1)$/página + sello RAII de desalojo de rama), `insert_committed_prefix`, `release_sequence_prefix_refs` y `evict_lru_pages` seguro ante fijaciones DMA (omitiendo páginas fijadas y liberando concesiones estrictamente fuera de los bloqueos).

---

### 4.2 StreamingLLM, SnapKV, FastKV (TSP), DuoAttention y dispersión dinámica por bloques de Quest

#### Citas bibliográficas
- **StreamingLLM**: Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, Mike Lewis. *"Efficient Streaming Language Models with Attention Sinks"*. ICLR 2024. [`arXiv:2309.17453`](https://arxiv.org/abs/2309.17453)
- **SnapKV**: Yuhong Li, Yingbing Huang, Bowen Yang, Bharat Venkitesh, Acyr Locatelli, Hanchen Ye, Tianle Cai, Patrick Lewis, Deming Chen. *"SnapKV: LLM Knows What You are Looking for Before Generation"*. NeurIPS 2024. [`arXiv:2404.14469`](https://arxiv.org/abs/2404.14469)
- **FastKV (TSP)**: Dongwon Jo, Jiwon Song, Yulhwa Kim, Jae-Joon Kim. *"FastKV: KV Cache Compression for Fast Long-Context Processing with Token-Selective Propagation"*. ACL Findings 2025. [`arXiv:2502.01068`](https://arxiv.org/abs/2502.01068)
- **DuoAttention**: Guangxuan Xiao, Jiaming Tang, Jingwei Zuo, Junxian Guo, Shang Yang, Haotian Tang, Yao Fu, Song Han. *"DuoAttention: Efficient Long-Context LLM Inference with Retrieval and Streaming Heads"*. ICLR 2025. [`arXiv:2410.10819`](https://arxiv.org/abs/2410.10819)
- **Quest**: Jiaming Tang, Yilong Zhao, Kan Zhu, Guangxuan Xiao, Baris Kasikci, Song Han. *"Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference"*. ICML 2024. [`arXiv:2406.10774`](https://arxiv.org/abs/2406.10774)

#### Idea central y formulación matemática
- **StreamingLLM**: Retiene $S_{\text{sink}}$ tokens iniciales (que absorben el exceso de masa de probabilidad de softmax) más una ventana rodante de $W$ tokens recientes, manteniendo la memoria KV en $O(1)$ en flujos de generación infinitos.
- **SnapKV**: Utiliza la ventana de observación final del *prompt* $W_{\text{obs}}$ para votar la importancia histórica de los tokens $I_{h, j} = \frac{1}{W_{\text{obs}} g}\sum_{q \in W_{\text{obs}}}\sum_{h_q \in G(h)} \operatorname{softmax}(q_{h_q}^\top K_h / \sqrt{d})_j$, suaviza $I_{h,\cdot}$ mediante agrupamiento 1D (`Max` o `Avg` con kernel $k$) para preservar clústeres semánticos contiguos, fija los *sinks* + la ventana de observación y retiene los top-$K$ tokens intermedios por cabeza.
- **FastKV (TSP)**: Evalúa la importancia en una capa intermedia elegida $\ell_{\text{TSP}}$ y propaga solo una fracción $\rho_{\text{TSP}}$ de los estados ocultos hacia las capas más profundas (reduciendo los FLOPs de *prefill*), **desacoplando** limpiamente la propagación de tokens en *prefill* de los presupuestos de retención SnapKV por capa en decodificación.
- **DuoAttention**: Separa globalmente las cabezas KV en **cabezas de recuperación** (*Retrieval heads*, que retienen KV completo o con presupuesto SnapKV) y **cabezas de streaming** (*Streaming heads*, que usan KV acotado de *sink* + ventana), reordenando los pesos de proyección para que ambos subconjuntos ocupen porciones contiguas de cabezas con cero sobrecarga de recolección (*gather*).
- **Quest**: Mantiene intactos sin pérdidas todos los bloques KV físicos mientras conserva cajas delimitadoras de coordenadas por bloque $(k_{\min}[b,h,d], k_{\max}[b,h,d])$ y puntúa cada bloque candidato frente a la consulta de decodificación activa mediante su cota superior exacta de producto escalar:

$$U_{b, h_{kv}} = \max_{h_q \in G(h_{kv})} \tau \sum_{d=0}^{D-1} \max\!\left(q_{h_q,d} \cdot k_{\min}[b,h_{kv},d],\ q_{h_q,d} \cdot k_{\max}[b,h_{kv},d]\right)$$

#### Objetos implementados en SynOP (`synop-compute/src/kv_compress_ops.rs`, `serving_attn.rs`, `synop-serve/src/exec/composable_kv/`)
- **`KvPoolKind` y `ObsWindowSelectParams`** (`kv_compress_ops.rs`): Enum de agrupamiento 1D (`Max`/`Avg`) y paquete de parámetros de selección (`obs_window`, `num_sink_tokens`, `kv_budget`, `pool_kernel`, `pool_kind`, `scale`, `logit_softcap`, `shared_across_heads`).
- **`obs_window_attn_scores`, `pool1d_importance_scores`, `select_obs_window_indices`, `gather_kv_by_head_indices`** (`kv_compress_ops.rs`): *Pipeline* completo de Capa 1 en CPU + CUDA NVRTC que calcula las puntuaciones de atención causales de la ventana de observación promediadas por GQA `[H_kv, S]`, agrupamiento 1D simétrico, selección determinista estrictamente ascendente de índices retenidos (`[K]` compartido o `[H_kv, K]` por cabeza) y compactación densa KV en `[K, H_kv, D]`.
- **`compute_head_retrieval_scores`, `reorder_weight_rows_by_heads`, `reorder_weight_cols_by_heads`** (`kv_compress_ops.rs`): Primitiva de calibración DuoAttention de Capa 1 que calcula la masa de atención de contexto intermedio `[H_kv]` ($S_{\text{sink}} \le t_k < t_q - W_{\text{recent}}$) y utilidades de permutación de cabezas que preservan el tipo de datos (`F32`/`BF16`/`F16`) para divisiones contiguas de recuperación/streaming sin *gather*.
- **`paged_kv_block_minmax_reset`, `paged_kv_block_minmax_update`, `quest_block_sparse_scores`** (`kv_compress_ops.rs`): Mantenimiento sin bloqueos en CUDA (`atomicCAS` float min/max) y CPU de las cajas delimitadoras por bloque físico y puntuador exacto de cota superior GQA por bloque que devuelve `[B, H_kv, max_blocks]` (`-1e30` para fuera de rango, `+1e30` para centinelas sin indexar).
- **`attention_sink_decode` y `attention_sink_decode_ex`** (`serving_attn.rs`): Decodificador desacoplado StreamingLLM que ejecuta `flash_attn_varlen` por separado sobre KV de *sink* fijado y KV de ventana deslizante, y fusiona ambos mediante `cascade_merge_lse` exacto (con `logit_softcap` opcional).
- **`KvCompressionCodec`, `AttentionExecutionMode`, `RecurrentKvCacheMode`, `LayerKvConfig`, `ServingComboSpec`** (`composable_kv/spec.rs`): Matriz de composición ortogonal que empareja 5 disposiciones de ejecución (`FlashAttention`, `PagedAttention`, `AttentionSink`, `PagedAttentionSink`, `CascadePrefixPaged`) con 8 códecs (`F32`, `Int8PerToken`, `Fp8E4M3PerToken`, `TurboQuant2BitQjl`, `TurboQuant3BitFast`, `TurboQuant3BitQjl`, `TurboQuant4BitFast`, `TurboQuant4BitQjl`), además de `RecurrentKvCacheMode` (`PerLoop` vs. `LastLoop`) para modelos de profundidad en bucle (*looped-depth*) y `LayerKvConfig` heterogéneo (`qk_head_dim != v_head_dim`, `sliding_window` por capa, `logit_softcap`, `attn_scale`).
- **`BlockSparseConfig`, `KvScorePoolMode`, `SnapKvConfig`, `FastKvTspConfig`, `KvPruningPolicy`** (`composable_kv/policy.rs`): Estructuras de configuración validadas con invariantes exactos de presupuesto (`obs_window + num_sink_tokens <= kv_budget`, `target_tsp_len`, `effective_layer_prefill_kv_len`).
- **`DuoLayerHeadSpec`, `DuoHeadProfile`, `DuoSplitRuntime`** (`composable_kv/policy.rs`, `duo_cache.rs`): Clasificación global de cabezas de recuperación entre capas (`from_scores`), expansión de orden de cabezas de consulta GQA (`q_head_order` / `inverse_q_head_order`), serialización/deserialización JSON sin dependencias (`to_json` / `from_json`) y runtime de subcachés divididas contiguas (`ret_cache` + `str_cache` usando `slice_dim` / `cat_dim` solo en capas mixtas).
- **`ComposableKvCache`, `ComposableKvStats`, `OffloadedKvSequence`** (`composable_kv/cache.rs`): Fachada unificada de KV de serving de Capa 5 que integra todas las combinaciones de `ServingComboSpec`, poda en *prefill* SnapKV/FastKV, decodificación dinámica dispersa por bloques Quest (`set_block_sparse`), sondas de calibración DuoAttention (`start_duo_calibration` / `finish_duo_calibration`) y ejecución dividida (`new_with_duo_profile`), procesamiento por lotes de prefijos en cascada (`attend_cascade_prefix_batch`), verificación especulativa (`verify_layer_causal`) y reversión (`rewind_sequence`), `fork_sequence` CoW D2D y desalojo preventivo hacia el host (`offload_sequence_to_host` / `restore_sequence_from_host`).

---

### 4.3 TurboQuant y corrección residual insesgada de producto interno QJL de 1 bit

#### Citas bibliográficas
- **QJL**: Amir Zandieh, Majid Daliri, Insu Han. *"QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead"*. AAAI 2025. [`arXiv:2406.03482`](https://arxiv.org/abs/2406.03482)
- **TurboQuant**: Amir Zandieh, Majid Daliri, Majid Hadian, Vahab Mirrokni. *"TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate"*. ICLR 2026. [`arXiv:2504.19874`](https://arxiv.org/abs/2504.19874)

#### Idea central y formulación matemática
La cuantización vectorial en línea agnóstica a los datos elimina las pasadas de calibración y la sobrecarga de metadatos mín./máx. por bloque:
1. **Preacondicionamiento aleatorio ortogonal**: Aplica una rotación ortogonal aleatorizada de Hadamard $R = \frac{1}{\sqrt{D}} H_D D_{\text{sign}}$ (transformada rápida de Walsh-Hadamard en registros en $O(D \log D)$, exacta $R^\top R = I$) a vectores normalizados $u = x / \|x\|_2$, haciendo que las coordenadas sean aproximadamente i.i.d. $\mathcal{N}(0, 1/D)$.
2. **Etapa 1 — Cuantización escalar óptima de Lloyd-Max (PolarQuant)**: Cuantiza cada coordenada rotada de $u$ a 2, 3 o 4 bits mediante centroides gaussianos exactos de Max-Lloyd escalados por $1/\sqrt{D}$, almacenando únicamente los códigos empaquetados a nivel de bits y una norma FP32 $r = \|x\|_2$.
3. **Etapa 2 — Corrección residual insesgada de producto interno QJL de 1 bit**: Dado que los cuantizadores óptimos en MSE introducen sesgo en el producto interno de las claves, el residuo sobre la esfera unidad $e = u - \hat{u}$ se proyecta mediante una transformada aleatorizada independiente $S$, almacenando $\gamma = \|e\|_2$ y signos de 1 bit $z = \operatorname{sign}(S e) \in \{\pm 1\}^D$. El estimador del producto interno $\hat{y} = r \left(\langle R q, \hat{u} \rangle + \gamma \sqrt{\frac{\pi}{2}}\frac{1}{D}\langle S q, z \rangle\right)$ es **estrictamente insesgado** ($\mathbb{E}[\hat{y}] = \langle q, x \rangle$).
4. **Decodificación sin rotación inversa por página**: Como $R$ es ortogonal, $\langle q, k \rangle = \langle R_k q, R_k k \rangle$ y $\sum_j p_j v_j = R_v^\top \left(\sum_j p_j (R_v v_j)\right)$: cada consulta se rota una sola vez, todas las páginas K/V se puntúan y acumulan directamente en el espacio rotado y se ejecuta una única transformada inversa $R_v^\top$ sobre la salida final reducida.

#### Objetos implementados en SynOP (`synop-compute/src/turboquant.rs`)
- **`TurboQuantBits`**: Enum `#[repr(u8)]` (`Bits2 = 2`, `Bits3 = 3`, `Bits4 = 4`) con `from_u8`, `bits()` y `packed_bytes(head_dim)`.
- **`TurboQuantConfig`**: Configuración de cuantización por capa (`bits_k`, `bits_v`, `enable_qjl_k`, semillas deterministas SplitMix64 `seed_k`, `seed_v`, `seed_qjl`) con preajustes nombrados `balanced_3bit_qjl`, `fast_3bit`, `ultra_2bit_qjl`, `high_4bit`, `for_layer`, más cálculos exactos `effective_bits_per_elem` y `compression_ratio_vs_bf16`.
- **`LLOYD_MAX_2BIT`, `LLOYD_MAX_2BIT_THRESH`, `LLOYD_MAX_3BIT`, `LLOYD_MAX_3BIT_THRESH`, `LLOYD_MAX_4BIT`, `LLOYD_MAX_4BIT_THRESH`**: Centroides y umbrales de decisión gaussianos `N(0, 1)` de Max-Lloyd exactos precalculados (4, 8 y 16 niveles).
- **`validate_turboquant_head_dim`**: Impone `head_dim` potencia de 2 en `[16, 512]` requerido por las etapas mariposa de WHT en registros.
- **`TurboQuantPagedKvBuffers`**: Pool paginado físico propietario de `k_packed`, `v_packed` (`U8`), `k_norms`, `v_norms` (`F32`) y opcionalmente `k_qjl_signs` (`[B_phys, blk, H_kv, D/8]` `U8`) y `k_qjl_gammas` (`F32`), con `allocate` y `total_bytes`.
- **`turboquant_paged_kv_scatter`, `turboquant_paged_attention_splitk`, `turboquant_dequantize_slots`**: Kernels en CPU + CUDA NVRTC que ejecutan al vuelo la rotación WHT + Lloyd-Max + dispersión QJL en páginas físicas, FlashDecoding Split-K sin rotación inversa sobre páginas empaquetadas y descuantización exacta por ranura.
- **`TurboQuantCompressedTensor`, `turboquant_quantize_kv`, `turboquant_dequantize_kv`**: Representación KV comprimida contigua independiente de la disposición (`packed`, `norms`, opcionales `qjl_signs`/`qjl_gammas`) que comparte exactamente los mismos kernels WHT + Lloyd-Max + QJL mediante remodelación de 1 bloque sin copias (`as_single_block_k_v`).
- **`turboquant_flash_attention`, `turboquant_flash_attention_ex`, `turboquant_sink_attention`, `turboquant_sink_attention_ex`**: FlashAttention TurboQuant contiguo sin rotación inversa (con `sliding_window` y `logit_softcap`) e híbrido StreamingLLM Attention Sink × TurboQuant (manteniendo los tokens *sink* en FP32 exacto mientras comprime la ventana deslizante con TurboQuant y fusiona mediante `cascade_merge_lse`).

---

## Sección 5: Atención lineal, modelos de espacio de estados, RNNs de regla delta y memoria en tiempo de prueba

### 5.1 Atención lineal, RetNet, GLA y MiniMax-01 Lightning Attention (decaimiento aditivo y con compuerta)

#### Citas bibliográficas
- **Linear Attention**: Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, François Fleuret. *"Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention"*. ICML 2020. [`arXiv:2006.16236`](https://arxiv.org/abs/2006.16236)
- **RetNet**: Yutao Sun, Li Dong, Shaohan Huang, Shuming Ma, Yuqing Xia, Jilong Xue, Jianyong Wang, Furu Wei. *"Retentive Network: A Successor to Transformer for Large Language Models"*. 2023. [`arXiv:2307.08621`](https://arxiv.org/abs/2307.08621)
- **Gated Linear Attention (GLA)**: Songlin Yang, Bailin Wang, Yikang Shen, Rameswar Panda, Yoon Kim. *"Gated Linear Attention Transformers with Hardware-Efficient Training"*. ICML 2024. [`arXiv:2312.06635`](https://arxiv.org/abs/2312.06635)
- **MiniMax-01 Lightning Attention**: MiniMax. *"MiniMax-01: Scaling Foundation Models with Lightning Attention"*. 2025. [`arXiv:2501.08313`](https://arxiv.org/abs/2501.08313)

#### Idea central y formulación matemática
Eliminar softmax expone la asociatividad de la multiplicación de matrices, comprimiendo el historial en un estado matricial de tamaño fijo $S_t \in \mathbb{R}^{D_k \times D_v}$ con tiempo $O(T)$ y memoria de inferencia $O(1)$:

$$S_t = \operatorname{Diag}(\alpha_t)\, S_{t-1} + \beta_t\, k_t v_t^\top, \qquad y_t = S_t^\top q_t$$

- **StandardLinear**: Mapa de características de kernel $\phi(x) = \operatorname{ELU}(x) + 1$, $\alpha_t = \mathbf{1}$, $\beta_t = 1$.
- **RetNet**: Decaimiento geométrico fijo multiescala por cabeza $\gamma_h = 1 - 2^{-5 - h}$, $\beta_t = 1$.
- **GLA**: Compuerta de olvido por canal dependiente de los datos $\alpha_t = \sigma(W_\alpha x_t) \in (0, 1)^{D_k}$ con salida RMSNorm con compuerta.
- **Lightning Attention**: Decaimiento de pendiente exponencial fijo escalado por profundidad y cabeza $\gamma_{l,h} = \exp\!\left(-2^{-8(h+1)/H}\cdot\max(1 - l/L, 0.1)\right)$ emparejado con Q/K/V activados por SiLU y lectura RMSNorm con compuerta en pilas híbridas lineales + GQA.

#### Objetos implementados en SynOP (`synop-nn/src/linear_attn/`, `synop-compute/src/specialized_ops.rs`, `SynOP-Serve/src/models/hybrid_sequence.rs`)
- **`LinearAttnRecurrenceMode`** (`crates/synop-compute/src/specialized_ops.rs`): Enum que separa `Additive` ($S_t = \operatorname{Diag}(\alpha_t)S_{t-1} + \beta_t k_t v_t^\top$) de `GatedDelta` ($S_{\text{dec}} = \operatorname{Diag}(\alpha_t)S_{t-1},\ u_t = S_{\text{dec}}^\top k_{\text{erase},t},\ S_t = S_{\text{dec}} + \beta_t k_t(v_t - u_t)^\top$).
- **`linear_attention_recurrence`** (`crates/synop-compute/src/specialized_ops.rs`): Kernel unificado de Capa 1 en CPU + CUDA NVRTC (`synop_s_linear_attn_fwd`) sobre `q/k [B, H, T, D_k]` (`1 <= D_k <= 256`), `k_erase` desacoplado opcional, `v [B, H, T, D_v]`, decaimiento escalar `[B, H, T, 1]` o vectorial `[B, H, T, D_k]` `alpha`, `beta [B, H, T]` e `init_state [B, H, D_k, D_v]` opcional, devolviendo `(y, final_state)`.
- **`LinearAttentionVariant`** (`crates/synop-nn/src/linear_attn/mixer.rs`): Enum de 8 variantes que unifica `StandardLinear`, `RetNet`, `Gla`, `Mamba2Ssd`, `DeltaNet`, `Gdn`, `Gdn2` y `Kda`.
- **`SequenceMixerKind` y `SequenceMixer`** (`crates/synop-nn/src/linear_attn/mixer.rs`): SPI de equivalencia de clase compatible con `dyn` (`mixer_kind`, `d_model`, `is_recurrent_o1`, `recurrent_state_shape`, `forward_sequence_with_state`) implementado uniformemente por `UniversalAttention`, `LinearAttention`, `SsmBlock` y `SparseAttentionBlock`.
- **`LinearAttentionConfig` y `LinearAttention`** (`crates/synop-nn/src/linear_attn/layer.rs`): Módulo de Capa 3 que implementa `Module + PortModule + SequenceMixer` (con `PORT_STATE_IN` / `PORT_STATE_OUT` y `ParamOverlay` completo), propietario de proyecciones específicas por variante (`wq`, `wk`, `wk_erase` opcional, `wv`, `w_alpha_in`/`w_alpha_out` de bajo rango opcionales, `w_beta` opcional, `w_g_in`/`w_g_out` opcionales, `out_norm`, `wo`), normalización L2 QK residente en dispositivo (`eps=1e-6`) y acotación `exp(-softplus(x))`.
- **`HybridSequenceBlock`** (`crates/synop-nn/src/linear_attn/mixer.rs`): Bloque Transformer/híbrido polimórfico que mantiene `norm1`, `mixer: Arc<dyn SequenceMixer>`, `norm2` y FFN SwiGLU (`w_gate`, `w_up`, `w_down`), permitiendo proporciones híbridas arbitrarias (p. ej., 3:1 GDN:GQA, 3:1 KDA:MLA, Jamba/Zamba) mediante una única interfaz `PortModule`.
- **`LightningLinearLayer`** (`SynOP-Serve/src/models/hybrid_sequence.rs`): Capa de producción MiniMax-01/M1 propietaria de `q_proj`, `k_proj`, `v_proj`, `g_proj`, `o_proj`, `norm_w` y `head_decay [num_heads]` escalado por profundidad, que despacha actualizaciones recurrentes con arrastre de estado en $O(1)$.

---

### 5.2 Mamba (S6) y Mamba-2 State Space Duality (SSD)

#### Citas bibliográficas
- **Mamba (S6)**: Albert Gu, Tri Dao. *"Mamba: Linear-Time Sequence Modeling with Selective State Spaces"*. COLM 2024. [`arXiv:2312.00752`](https://arxiv.org/abs/2312.00752)
- **Mamba-2 (SSD)**: Tri Dao, Albert Gu. *"Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality"*. ICML 2024. [`arXiv:2405.21060`](https://arxiv.org/abs/2405.21060)

#### Idea central y formulación matemática
- **Mamba (SSM selectivo / S6)**: Reemplaza los parámetros SSM LTI por proyecciones dependientes de la entrada $(\Delta_t, B_t, C_t)$, discretizando mediante retención de orden cero $\bar{A}_t = \exp(\Delta_t A)$, $\bar{B}_t = \Delta_t B_t$ en la recurrencia selectiva $h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t$, $y_t = C_t^\top h_t + D x_t$, precedida por una convolución corta causal por profundidad `Conv1d + SiLU` y seguida de compuerta multiplicativa SiLU.
- **Mamba-2 (Dualidad de espacio de estados)**: Demuestra que los SSM estructurados de identidad escalar ($A_t = a_t I$) son duales a la atención lineal enmascarada sobre matrices $N$-semiseparables, lo que permite multiplicaciones matriciales por fragmentos en Tensor Cores y la ejecución directa a través de la recurrencia unificada de atención lineal aditiva (`alpha = exp(-softplus(g))`, `beta = softplus(dt)`).

#### Objetos implementados en SynOP (`synop-compute`, `synop-nn`, `synop-serve`, `SynOP-Serve`)
- **`ssm_scan` y `ssm_scan_bwd`** (`crates/synop-compute/src/specialized_ops.rs`): Escaneo selectivo general en CPU + CUDA (`n_state <= 32`) que devuelve `(y, h_states)` y *backward* analítico `(dx, da, db, dc)` integrado en `synop-math::Tape`.
- **`mamba1_s6_fwd`, `mamba2_ssd_fwd`, `mamba3_fwd`, `s4_fwd`, `lmu_fwd`, `hippo_matrix`** (`crates/synop-compute/src/ops.rs`): Kernels dedicados de Capa 1 en CPU + CUDA que cubren Mamba-1 S6 (`N <= 64`, `d_skip` y `z_gate` opcionales), Mamba-2 SSD (`N <= 256`, devolviendo `(out, final_state)`), Mamba-3 (estado exponencial-trapezoidal MIMO 5D + RoPE complejo), convolución FFT global diagonal compleja S4 (`cuFFT` en CUDA), Legendre Memory Unit (`lmu_fwd`) y construcción de matrices de estado HiPPO (`"legs"`/`"legt"`).
- **`causal_conv1d_silu`** (`crates/synop-compute/src/hybrid_ops.rs`): Kernel unificado de `Conv1d` causal por profundidad + SiLU para *prefill* / *chunked-prefill* / decodificación $O(1)$ (`x [B, C, S]`, `weight [C, K]` o `[C, 1, K]`, `K >= 2`) que actualiza in situ el búfer circular `[B, C, K-1]` `conv_state` en CPU y CUDA NVRTC.
- **`SsmBlock`** (`crates/synop-nn/src/specialized.rs` y `linear_attn/mixer.rs`): Módulo SSM selectivo de Capa 3 (`w_a`, `w_b`, `w_c`, `w_out`) que implementa `Module + UnaryModule + PortModule + SequenceMixer` (`SequenceMixerKind::StateSpaceModel`, `is_recurrent_o1() == true`).
- **`parallel_associative_scan` y `parallel_associative_scan_bwd`** (`crates/synop-compute/src/special_domain_ops/scan_ttt.rs`): Escaneo de prefijos paralelo en árbol eficiente en trabajo de Blelloch para recurrencias lineales generales $h_t = a_t h_{t-1} + b_t$ usando el operador asociativo $(a_2, b_2) \circ (a_1, b_1) = (a_2 a_1,\ a_2 b_1 + b_2)$ en CPU y CUDA NVRTC (`synop_parallel_assoc_scan_f32`), con *backward* exacto en modo inverso.

---

### 5.3 DeltaNet, Gated DeltaNet (GDN), DeltaProduct, Kimi Delta Attention (KDA) y RWKV-7 "Goose"

#### Citas bibliográficas
- **DeltaNet**: Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, Yoon Kim. *"Parallelizing Linear Transformers with the Delta Rule over Sequence Length"*. NeurIPS 2024. [`arXiv:2406.06484`](https://arxiv.org/abs/2406.06484)
- **Gated DeltaNet (GDN)**: Songlin Yang, Jan Kautz, Ali Hatamizadeh. *"Gated Delta Networks: Improving Mamba2 with Delta Rule"*. ICLR 2025. [`arXiv:2412.06464`](https://arxiv.org/abs/2412.06464)
- **DeltaProduct**: Julien Siems, Timur Carstensen, Arber Zela, Frank Hutter, Massimiliano Pontil, Riccardo Grazzi. *"DeltaProduct: Increasing the Expressivity of DeltaNet Through Products of Householders"*. 2025. [`arXiv:2502.10297`](https://arxiv.org/abs/2502.10297)
- **Kimi Linear / Kimi Delta Attention (KDA)**: Kimi Team (Moonshot AI). *"Kimi Linear: An Expressive, Efficient Attention Architecture"*. 2025. [`arXiv:2510.26692`](https://arxiv.org/abs/2510.26692)
- **RWKV**: Bo Peng, Eric Alcaide, Quentin Anthony, Alon Albalak, Samuel Arcadinho, Stella Biderman, et al. *"RWKV: Reinventing RNNs for the Transformer Era"*. EMNLP 2023. [`arXiv:2305.13048`](https://arxiv.org/abs/2305.13048)
- **RWKV-7 "Goose"**: Bo Peng, Ruichong Zhang, Daniel Goldstein, Eric Alcaide, Haowen Hou, Janna Lu, et al. *"RWKV-7 "Goose" with Expressive Dynamic State Evolution"*. 2025. [`arXiv:2503.14456`](https://arxiv.org/abs/2503.14456)

#### Idea central y formulación matemática
La atención lineal aditiva sufre interferencia de memoria asociativa porque los nuevos pares clave-valor simplemente se apilan sobre $S_t$. Las **RNN lineales de regla delta** realizan un borrado dirigido y actualizaciones de memoria guiadas por error mediante transiciones de Householder generalizadas:

$$S_{\text{dec}} = \operatorname{Diag}(\alpha_t)\, S_{t-1}, \qquad S_t = S_{\text{dec}}\!\left(I - \beta_t k_{\text{erase},t} k_t^\top\right) + \beta_t v_t k_t^\top = S_{\text{dec}} + \beta_t \left(v_t - S_{\text{dec}}^\top k_{\text{erase},t}\right) k_t^\top$$

- **DeltaNet**: $\alpha_t = 1$, $k_{\text{erase}} = k$ (normalizado en L2), $\beta_t \in (0, 2)$, lo que permite reflexiones completas ($\beta = 2$) y borrados exactos ($\beta = 1$).
- **Gated DeltaNet (GDN)**: Combina la compuerta escalar de olvido por cabeza de Mamba-2 $g_t = -\exp(A_{\log})\,\operatorname{softplus}(a_t + \text{dt\_bias})$, $\alpha_t = \exp(g_t)$ con la regla delta y Grouped-Value Attention ($H_v / H_k$).
- **DeltaProduct**: Aplica $n_h \ge 1$ micropasos secuenciales de Householder de rango 1 por token ($H_t = \prod_{j=1}^{n_h} (I - \beta_{t,j} \hat{k}_{t,j}\hat{k}_{t,j}^\top)$) con autovalores negativos opcionales (`allow_neg_eigval => beta = 2 * sigmoid(b)`), superando los límites de seguimiento de estado de $\mathsf{TC}^0$.
- **Kimi Delta Attention (KDA)**: Introduce decaimiento fino por canal de bajo rango $\alpha_t = \exp(-\operatorname{softplus}(W_b\,\operatorname{SiLU}(W_a x_t))) \in (0,1)^{D_k}$, $\beta_t \in (0, 1)$, Q/K normalizados en L2 y compuerta SiLU de salida de bajo rango, emparejado 3:1 con MLA.
- **RWKV-7 "Goose" y GDN-2**: Generaliza la transición delta con decaimiento por canal y claves de borrado/reemplazo desacopladas ($k_{\text{erase},t} \neq k_t$), reconociendo de forma demostrable todos los lenguajes regulares con memoria $O(1)$ por paso.

#### Objetos implementados en SynOP (`synop-compute`, `synop-nn`, `synop-serve`, `SynOP-Serve`)
- **`gated_deltanet_recurrence`** (`crates/synop-compute/src/hybrid_ops.rs`): Kernel exacto en CPU + CUDA NVRTC para Gated DeltaNet compatible con GVA (`H_v % H_k == 0`), normalización L2 fusionada (`eps = 1e-6`), `q / sqrt(D_k)`, $g = -\exp(a_{\log})\operatorname{softplus}(a + \text{dt\_bias})$, $\beta = \sigma(b)$ y actualización in situ de estado FP32 `[B, H_v, D_k, D_v]`.
- **`gated_deltaproduct_recurrence`** (`crates/synop-compute/src/hybrid_ops.rs`): Kernel exacto en CPU + CUDA NVRTC de producto de Householder que ejecuta `n_h >= 1` micropasos por token sobre tensores 5D `k [B, S, n_h, H_k, D_k]` y `v [B, S, n_h, H_v, D_v]`, `allow_neg_eigval` (`beta = 2 * sigmoid(b)` frente a `sigmoid(b)`), GVA y estado FP32 in situ `[B, H_v, D_k, D_v]`.
- **`adaptive_delta_state_update`** (`crates/synop-compute/src/hybrid_ops.rs`): Kernel fusionado en CPU + CUDA que calcula $\text{state} + \sigma(\text{gate\_logits}) \cdot \operatorname{softplus}(\text{base\_alpha\_raw}) \cdot (\text{proposal} - \text{state})$ con *softplus* acotado numéricamente para estados en bucle o delta adaptativos.
- **`delta_seq_fwd` y `gdp_fwd`** (`crates/synop-compute/src/ops.rs`): Despachadores generales de Capa 1 que cubren `DeltaSeqMode` (`GLA`, `GatedDeltaNet`, `KDA`, `ComplexKDA`, `SolarDelta`, `Muir`) y `gdp_fwd` de rango $n_h$.
- **`LinearAttentionVariant::{DeltaNet, Gdn, Gdn2, Kda}`** (`crates/synop-nn/src/linear_attn/`): Configuraciones concretas de Capa 3 que conectan la norma L2 QK, `wk_erase` desacoplada (`Gdn2` / RWKV-7), `w_alpha_in -> w_alpha_out` y `w_g_in -> w_g_out` de bajo rango (`Kda`) y escalado `beta` directamente sobre `linear_attention_recurrence(GatedDelta)`.
- **`PureRecurrentVariant` y `PureRecurrentConfig`** (`SynOP-Serve/src/models/pure_recurrent.rs`): Familia de modelos de serving sin caché KV que cubre las 8 variantes puramente recurrentes (`Mamba1`, `Mamba2`, `Rwkv`, `Rwkv6`, `Rwkv7`, `Gla`, `RetNet`, `DeltaNet`) con WKV de desplazamiento de tokens / RWKV-7 Goose de claves desacopladas y ChannelMix `ReLU^2`.
- **`RecurrentLayerState`, `RecurrentSeqSnapshot`, `OffloadedRecurrentSequence`, `RecurrentStatePool`** (`crates/synop-serve/src/exec/composable_kv/recurrent_pool.rs`): Pool de estados $O(1)$ agnóstico al modelo de Capa 5 que gestiona por capa `conv_state [1, conv_dim, conv_window]` y `rec_state [1, num_v_heads, head_k_dim, head_v_dim]` con `snapshot`/`restore` CoW ordenados por flujo (para reversión de decodificación especulativa) y desalojo preventivo transaccional D2H/H2D (`offload_sequence_to_host` / `restore_sequence_from_host`).
- **`RecurrentStateKind`, `StateSlotHandle` (16B POD), `StateSnapshotToken` (32B POD), `HybridSequenceState`, `PagedStatePool`** (`crates/synop-serve/src/core/state_and_online.rs`): Pool de estados CoW central de Capa 5 protegido por generación ABA que envuelve `ModelStateSlot` de Capa 4 a través de `SsmMambaSsd`, `LinearAttnFastWeight`, `RnnLstmGru`, `SpikingLifAlif`, `HybridKvPlusSsm` y `HybridKvPlusSnn` con instantáneas CoW `Arc` en $O(1)$ (`0B` de copia en HBM).

---

### 5.4 Test-Time Training (TTT-Linear) y memoria neuronal de pesos rápidos Titans

#### Citas bibliográficas
- **TTT**: Yu Sun, Xinhao Li, Karan Dalal, Jiarui Xu, Arjun Vikram, Genghan Zhang, Yann Dubois, Xinlei Chen, Xiaolong Wang, Sanmi Koyejo, Tatsunori Hashimoto, Carlos Guestrin. *"Learning to (Learn at Test Time): RNNs with Expressive Hidden States"*. ICML 2025. [`arXiv:2407.04620`](https://arxiv.org/abs/2407.04620)
- **Titans**: Ali Behrouz, Peilin Zhong, Vahab Mirrokni. *"Titans: Learning to Memorize at Test Time"*. NeurIPS 2025. [`arXiv:2501.00663`](https://arxiv.org/abs/2501.00663)

#### Idea central y formulación matemática
En lugar de comprimir el contexto en un vector lineal fijo o una matriz de producto externo, TTT y Titans tratan el propio estado oculto recurrente como **pesos rápidos de una red neuronal** $(W_t, b_t)$ actualizados sobre la marcha en tiempo de inferencia mediante descenso por gradiente por minilotes autosupervisado que minimiza el error de reconstrucción $\ell(W, b; x_k, x_v) = \frac{1}{2}\|x_k W + b - x_v\|_2^2$:

$$W_{\text{next}} = W_{\text{fast}} - \frac{1}{M}\sum_{r=1}^{M} \eta_r\, x_{k,r}^\top \!\left(x_{k,r} W_{\text{fast}} + b_{\text{fast}} - x_{v,r}\right), \qquad b_{\text{next}} = b_{\text{fast}} - \frac{1}{M}\sum_{r=1}^{M} \eta_r \!\left(x_{k,r} W_{\text{fast}} + b_{\text{fast}} - x_{v,r}\right)$$

$$y_r = x_{q,r} + \operatorname{LayerNorm}\!\left(x_{q,r} W_{\text{next}} + b_{\text{next}}\right)$$

#### Objetos implementados en SynOP (`synop-compute`, `synop-nn`)
- **`ttt_linear_inner_step`** (`crates/synop-compute/src/special_domain_ops/scan_ttt.rs`): Kernel de Capa 1 en CPU + CUDA NVRTC fusionado (`synop_ttt_fast_weight_update_f32` + `synop_ttt_query_ln_residual_f32`) que ejecuta un paso SGD de bucle interno por minilote (`[M, D]`) sobre `(w_fast [D, D], b_fast [D])` con tasas de aprendizaje adaptativas por token `eta [M]`, seguido de una lectura de consulta con LayerNorm residual, devolviendo `(output, w_fast_next, b_fast_next)`.
- **`TttLinearBlock`** (`crates/synop-nn/src/scientific.rs`): Módulo `Module + PortModule` de Capa 3 propietario de `wk`, `wv`, `wq`, `w_lr` (que emite $\eta_t = \text{base\_lr} \cdot \sigma(\text{lr\_logits}_t)$ por token), `wo`, pesos rápidos iniciales metaaprendidos `w_fast_init [D, D]` y `b_fast_init [D]`, y `norm: RmsNorm`. `forward_adapt_with_overlay` fragmenta `[seq_len, hidden_size]` en ventanas `mini_batch_size`, adaptando iterativamente `(w_fast, b_fast)` mediante `ttt_linear_inner_step` y devolviendo `(residual_out, final_w_fast, final_b_fast)`.

---

## Sección 6: Autopistas residuales, memoria condicional y fragmentación dinámica

### 6.1 Hyper-Connections (HC), mHC en variedad de Birkhoff, Raon-mHC, residual con compuerta y Attention Residuals (AttnRes)

#### Citas bibliográficas
- **Hyper-Connections (HC)**: Defa Zhu, Hongzhi Huang, Zihao Huang, Yutao Zeng, Yunyao Mao, Banggu Wu, Qiyang Min, Xun Zhou (ByteDance Seed). *"Hyper-Connections"*. ICLR 2025. [`arXiv:2409.19606`](https://arxiv.org/abs/2409.19606)
- **Manifold-Constrained Hyper-Connections (mHC)**: DeepSeek-AI. *"mHC: Manifold-Constrained Hyper-Connections"*. 2025. [`arXiv:2512.24880`](https://arxiv.org/abs/2512.24880)
- **KRAFTON Raon-mHC**: KRAFTON AI. *"Raon-1 / Raon-mHC Closed-Form Helmert-Radial Birkhoff Parameterization"*. Official Open Release. [`github.com/krafton-ai/Raon-1-mini`](https://github.com/krafton-ai/Raon-1-mini) · [`huggingface.co/KRAFTON/Raon-1-mini`](https://huggingface.co/KRAFTON/Raon-1-mini)
- **Attention Residuals (AttnRes)**: Kimi Team (Moonshot AI). *"Attention Residuals"*. 2026. [`arXiv:2603.15031`](https://arxiv.org/abs/2603.15031)

#### Idea central y formulación matemática
- **Hyper-Connections**: Expande el flujo residual único $x \in \mathbb{R}^{D}$ en $n$ ramas paralelas $X \in \mathbb{R}^{n \times D}$ con prerreducción aprendida $\alpha_{\text{pre}}$, matriz de mezcla entre ramas $H \in \mathbb{R}^{n \times n}$ y pesos de posinyección $\beta_{\text{post}}$:

$$u = \sum_{j=1}^n \alpha_{\text{pre}, j} X_j, \qquad X'_i = \sum_{j=1}^n H_{ij} X_j + \beta_{\text{post}, i}\, F(u)$$

- **mHC (restricción al politopo de Birkhoff)**: Una $H$ sin restricciones rompe la preservación de la identidad y hace explotar las normas de señal en profundidad. Restringir $H \in \mathcal{B}_n$ (doblemente estocástica: $H_{ij} \ge 0$, $H \mathbf{1} = \mathbf{1}$, $\mathbf{1}^\top H = \mathbf{1}^\top$) garantiza norma espectral $\|H\|_2 \le 1$ y conservación convexa exacta:
  - **Sinkhorn-Knopp de DeepSeek-V4**: Normalizaciones alternadas de filas y columnas de $\exp(M - \max M)$ durante $K$ iteraciones.
  - **Helmert-Radial de KRAFTON Raon (forma cerrada exacta sin iteraciones)**: Construye la **base de Helmert** ortogonal $(n \times (n-1))$ $Q$ ($Q^\top \mathbf{1} = 0$, $Q^\top Q = I_{n-1}$), mapea $Z \in \mathbb{R}^{(n-1)\times(n-1)}$ sin restricciones a una perturbación exacta de suma cero $E = Q Z Q^\top$, contrae radialmente alrededor del centro interior estrictamente positivo $B = \frac{1}{2}(I + \frac{1}{n}\mathbf{1}\mathbf{1}^\top)$ con $\rho = \max(0, \max_{i,j} -E_{ij}/B_{ij})$ para producir $\Phi = B + \frac{E}{1+\rho} \in \mathcal{B}_n$, y combina con la identidad $H = (1 - \gamma)I + \gamma\Phi$, $\gamma = \sigma(\eta)$.
- **Attention Residuals (Full y Block AttnRes)**: Elimina la dilución de PreNorm reemplazando la acumulación uniforme $+1$ en profundidad por atención softmax a lo largo de la profundidad sobre resúmenes de capas/bloques previos $\{v_i\}$ usando una pseudoconsulta aprendida $w_l \in \mathbb{R}^D$:

$$h_l = \sum_i \operatorname{softmax}_i\!\left(\frac{\langle w_l,\ \operatorname{RMSNorm}(v_i)\rangle}{\sqrt{D}}\right) v_i$$

  Block AttnRes sella las sumas acumuladas cada $B_{\text{blk}}$ capas, acotando la memoria en profundidad en $O(N_{\text{blocks}})$ en lugar de $O(L)$.

#### Objetos implementados en SynOP (`synop-compute/src/frontier_ops.rs`, `synop-nn/src/connections.rs`)
- **`mhc_branch_mix_fwd`** (`crates/synop-compute/src/frontier_ops.rs`): Kernel fusionado en CPU + CUDA NVRTC (`synop_mhc_branch_mix_fwd`) que ejecuta `out[t, i, d] = sum_j H[i, j] * streams[t, j, d] + beta_post[i] * sub_out[t, d]` sobre `[N, n_branches, D]` con cero idas y vueltas al host.
- **`ResidualStreamState`** (`crates/synop-nn/src/connections.rs`): Contenedor de estado etiquetado que admite `Single(DenseTensor)`, `MultiBranch { streams, batch, seq_len, num_branches, d_model }` (inicializado en dispositivo mediante `init_multi_branch` / `multi_branch_init_fwd`) y `DepthHistory { current, block_summaries, partial_block, layers_in_current_block, block_size }` (`init_depth_history`).
- **`BirkhoffProjector`** (`crates/synop-nn/src/connections.rs`): SPI abierto (`method_name`, `num_branches`, `param_len`, `project(&[f32]) -> Vec<f32>`) con dos implementaciones:
  - **`SinkhornKnoppProjector`**: Sinkhorn-Knopp iterativo estabilizado sobre $n^2$ parámetros en bruto (`"mhc_sinkhorn_knopp"`).
  - **`RaonHelmertRadialProjector`** + **`build_helmert_basis`** + **`RaonProjectionDetail`**: Proyector de Birkhoff exacto en forma cerrada sin iteraciones sobre $(n-1)^2$ parámetros (`"mhc_raon_helmert_radial"`) que expone `project_detailed` devolviendo `(H, Phi, E, rho, gamma)`.
- **`ResidualConnection`** (`crates/synop-nn/src/connections.rs`): SPI abierto (`connection_name`, `num_branches`, `prepare_sublayer_input`, `merge_sublayer_output`, `merge_sublayer_output_with_overlay`, `collapse_to_single`, introspección de parámetros) con 5 implementaciones concretas que cubren 6 modos:
  - **`StandardResidual`**: Flujo único clásico `x + F(x)`.
  - **`HyperConnection`**: Flujo residual ensanchado de $n$ ramas sin restricciones.
  - **`ManifoldHyperConnection`**: mHC restringido a Birkhoff parametrizado por `Arc<dyn BirkhoffProjector>` (`new_sinkhorn` / `new_raon_helmert`) con `alpha_pre_logits` normalizados en el símplice y `2 * sigmoid(beta_post_logits)`.
  - **`GatedResidualConnection`**: Flujo ensanchado de $n$ ramas con base doblemente estocástica suavemente amortiguada `0.85 I + (0.15/n) 11^T` y `gate_proj: Linear` dinámica por token despachada a `gated_residual_mix_fwd` residente en dispositivo (con `ParamOverlay` completo).
  - **`AttentionResidualConnection`**: AttnRes unificado Full (`full_attn_res`, `block_size = 1`) y Block (`block_attn_res`, `block_size >= 2`) que apila candidatos de profundidad en dispositivo mediante `copy_async` y ejecuta `attn_res_depth_mix_fwd` con cero lecturas de retorno de tensores al host.

---

### 6.2 Memoria condicional Engram (búsqueda estática de N-gramas en $O(1)$)

#### Cita bibliográfica
- **Engram**: Xin Cheng, Wangding Zeng, Damai Dai, Qinyu Chen, Bingxuan Wang, Zhenda Xie, et al. (DeepSeek-AI & Peking University). *"Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models"*. 2026. [`arXiv:2601.07372`](https://arxiv.org/abs/2601.07372)

#### Idea central y formulación matemática
Complementaria al *cómputo condicional* de MoE, **Engram** proporciona una *búsqueda nativa de memoria condicional* en $O(1)$ para patrones lingüísticos y factuales estáticos:
1. **Canonización de tokenizador**: Colapsa mayúsculas/minúsculas, espacios en blanco y variantes de prefijo de tokenizador (`Ġ`, `▁`) en IDs de token canónicos para que N-gramas semánticamente equivalentes compartan ranuras de tabla.
2. **Hashing de N-gramas multicabeza en cubetas primas**: Aplica hash a los $n$-gramas finales ($n \in \{2, 3, \dots\}$) a través de $K$ cabezas independientes con conteos primos distintos de cubetas para suprimir colisiones de hash, promediando las incrustaciones recuperadas $e_t = \frac{1}{K}\sum_{h=1}^K E[\text{hash}_h(c_{t-n+1..t})]$.
3. **Compuerta de memoria consciente del contexto**: Suprime la memoria recuperada cuando el contexto local entra en conflicto con los previos estáticos de N-gramas mediante compuerta de producto escalar con RMSNorm:

$$g_t = \sigma\!\left(\frac{\langle \operatorname{RMSNorm}(h_t),\ \operatorname{RMSNorm}(W_k e_t)\rangle}{\sqrt{D}}\right), \qquad h'_t = h_t + g_t \cdot (W_v e_t)$$

Dado que las direcciones de hash dependen puramente de los IDs de token, las tablas estáticas de varios GB pueden residir en DRAM de Host/CXL (`HostOffload`) con precarga determinista sin consumo de VRAM.

#### Objetos implementados en SynOP (`synop-compute/src/frontier_ops.rs`, `synop-nn/src/engram.rs`)
- **`engram_multihead_lookup_fwd`** (`crates/synop-compute/src/frontier_ops.rs`): Kernel en CPU + CUDA NVRTC (`synop_engram_multihead_lookup_fwd`) que realiza recolección en tabla multicabeza con verificación de límites y promediado $1/K$ sobre `table [E, d_mem]` e `indices [T, K] (I32)`.
- **`TokenCanonicalizer` y `LutTokenCanonicalizer`** (`crates/synop-nn/src/engram.rs`): SPI abierto y canonizador LUT precalculado (`from_vocab_surfaces`, `identity`, `unique_canonical_count`) que elimina espacios en blanco / `Ġ` / `▁` y convierte tokens ASCII a minúsculas.
- **`MultiHeadNgramHasher`** (`crates/synop-nn/src/engram.rs`): Hasher determinista de N-gramas multiorden en $O(T \cdot K)$ que asigna tamaños primos consecutivos distintos de cubeta (`next_prime(base_buckets + h * 7)`) y desplazamientos planos de tabla, gestionando limpiamente los centinelas de relleno BOS en `hash_sequence`.
- **`MemoryTableResidency`, `EngramConfig`, `EngramMemoryBlock`** (`crates/synop-nn/src/engram.rs`): Módulo `Module + PortModule` de Capa 3 (`PORT_HIDDEN`, `PORT_TOKEN_IDS`) que soporta tanto `DeviceHbm` (recolección CUDA residente en HBM) como `HostOffload` (`permanent_table_device_bytes() == 0`, recolectando únicamente las filas activas del lote desde la RAM del host). Posee `w_k`, `w_v`, `norm_h`, `norm_k`, propaga `ParamOverlay` y ejecuta la compuerta contextual residente en dispositivo mediante `engram_context_gate_fwd`.

---

### 6.3 H-Net: red jerárquica de fragmentación dinámica sin tokenizador

#### Cita bibliográfica
- **H-Net**: Sukjun Hwang, Brandon Wang, Albert Gu. *"Dynamic Chunking for End-to-End Hierarchical Sequence Modeling"*. 2025. [`arXiv:2507.07955`](https://arxiv.org/abs/2507.07955)

#### Idea central y formulación matemática
Reemplaza los tokenizadores BPE fijos por segmentación jerárquica aprendida de extremo a extremo directamente sobre bytes UTF-8 sin procesar:
1. **Codificador de bytes**: Un codificador recurrente fino en $O(S)$ (`LinearAttention` GDN/KDA o SSM) mapea bytes en bruto a representaciones contextuales $h_t$.
2. **Enrutador de fronteras por disimilitud coseno**: Predice la probabilidad de inicio de fragmento a partir de representaciones adyacentes: $p_t = \frac{1}{2}\!\left(1 - \cos(W_q h_t,\ W_k h_{t-1})\right)$, emitiendo el bit de frontera $b_t = \mathbb{I}[p_t \ge \tau]$ (con $b_0 = 1$).
3. **Empaquetado ragged y backbone principal**: Extrae únicamente las posiciones de frontera en fragmentos ragged sin relleno `[total_chunks, D_main]` indexados por `cu_seqlens`, ejecutando un backbone Transformer de alta capacidad mediante `flash_attn_varlen`.
4. **Suavizado EMA y desfragmentación ponderada por confianza**: Suaviza las salidas de los fragmentos $\bar{z}_m = p_m z_m + (1 - p_m)\bar{z}_{m-1}$, las difunde de vuelta a resolución de bytes con ponderación de confianza *straight-through* $c_t = b_t p_t + (1 - b_t)(1 - p_t)$, suma el residuo del codificador $h_t + c_t \bar{z}_{m(t)}$ y decodifica mediante un decodificador fino de bytes.

#### Objetos implementados en SynOP (`synop-nn/src/hnet.rs`)
- **`HNetConfig`**: Estructura de configuración (`d_byte`, `d_main`, `n_main_heads`, `n_main_kv_heads`, `d_ff_byte`, `d_ff_main`, `boundary_threshold`, `norm_eps`) con `byte_level_default`.
- **`DynamicChunkRouter`**: Mantiene `wq`, `wk` (`Linear`) y `threshold` acotado, implementando `Module` y `route`, devolviendo `(probs: Vec<f32>, mask: Vec<bool>)` mediante `synop_math::cosine_similarity_f64`.
- **`HNetRaggedBackbone`**: Bloque completo GQA Transformer + SwiGLU (`norm1`, `wq/wk/wv/wo`, `norm2`, `w_gate/w_up/w_down`) que opera de forma nativa sobre fragmentos ragged `[total_chunks, d_main]` sin relleno mediante `flash_attn_varlen(VarlenFlashAttnParams::causal)` de Capa 1.
- **`HNetBlock`**: Módulo completo de extremo a extremo `Module + PortModule` propietario de `byte_embed [256, d_byte]`, `byte_encoder: HybridSequenceBlock` (`LinearAttention` GDN), `router`, `up_proj`, `main_backbone`, `down_proj` y `byte_decoder: HybridSequenceBlock`. Expone `embed_utf8_batch` (ingesta directa de UTF-8 sin tokenizador), `forward_hnet_with_overlay` y el puerto de salida `PORT_CHUNK_RATIOS`.

---

## Sección 7: Mixture-of-Experts (MoE) disperso componible

### 7.1 Switch, ST-MoE, MegaBlocks, Mixtral, DeepSeekMoE, equilibrado sin pérdida auxiliar y LatentMoE

#### Citas bibliográficas
- **Switch Transformers**: William Fedus, Barret Zoph, Noam Shazeer. *"Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity"*. JMLR 2022. [`arXiv:2101.03961`](https://arxiv.org/abs/2101.03961)
- **ST-MoE (Router Z-Loss)**: Barret Zoph, Irwan Bello, Sameer Kumar, Nan Du, Yanping Huang, Jeff Dean, Noam Shazeer, William Fedus. *"ST-MoE: Designing Stable and Transferable Sparse Expert Models"*. 2022. [`arXiv:2202.08906`](https://arxiv.org/abs/2202.08906)
- **MegaBlocks (Dropless MoE)**: Trevor Gale, Deepak Narayanan, Cliff Young, Matei Zaharia. *"MegaBlocks: Efficient Sparse Training with Mixture-of-Experts"*. MLSys 2023. [`arXiv:2211.15841`](https://arxiv.org/abs/2211.15841)
- **Mixtral of Experts**: Albert Q. Jiang, Alexandre Sablayrolles, Antoine Roux, Arthur Mensch, Blanche Savary, Chris Bamford, et al. (Mistral AI). *"Mixtral of Experts"*. 2024. [`arXiv:2401.04088`](https://arxiv.org/abs/2401.04088)
- **DeepSeekMoE**: Damai Dai, Chengqi Deng, Chenggang Zhao, R. X. Xu, Huazuo Gao, Deli Chen, et al. (DeepSeek-AI). *"DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models"*. ACL 2024. [`arXiv:2401.06066`](https://arxiv.org/abs/2401.06066)
- **Auxiliary-Loss-Free Load Balancing**: Lean Wang, Huazuo Gao, Chenggang Zhao, Xu Sun, Damai Dai (DeepSeek-AI). *"Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts"*. 2024. [`arXiv:2408.15664`](https://arxiv.org/abs/2408.15664)
- **LatentMoE (NVIDIA Nemotron 3)**: Pradeep Elango et al. (NVIDIA). *"LatentMoE: Toward Optimal Accuracy per FLOP and Parameter in Mixture of Experts"*. 2026. [`arXiv:2601.18089`](https://arxiv.org/abs/2601.18089)

#### Idea central y formulación matemática
SynOP descompone todo el espacio de diseño MoE en **6 SPI ortogonales** que capturan cada mecanismo principal de enrutamiento, estabilización, despacho y compresión:
- **Afinidad y selección**: Calcula las afinidades del enrutador $s_{t,e} = \operatorname{softmax}(W_g x_t)_e$ (Mixtral/Switch) o $\sigma(W_g x_t)_e$ (DeepSeek-V3), restringiendo opcionalmente la selección Top-$K$ a los `topk_groups` mejores grupos de expertos puntuados por la suma de las 2 mayores afinidades de cada grupo (`GroupLimitedTopK`) para acotar la comunicación de Expert Parallelism (EP) entre nodos.
- **Equilibrado de carga sin pérdida auxiliar**: Añade un sesgo no diferenciable por experto $b_e$ *exclusivamente* durante la selección Top-$K$ ($s_{t,e}^{\text{sel}} = s_{t,e} + b_e$) mientras calcula los pesos de compuerta de salida estrictamente a partir de $s_{t,e}$ sin sesgo, actualizando $b_e \leftarrow \operatorname{clamp}(b_e + \gamma\,\operatorname{sign}(\bar{L} - L_e))$ tras cada paso sin perturbar los gradientes de la pérdida principal.
- **Pérdidas complementarias**: Soporta la pérdida global de equilibrio de carga de Switch $\mathcal{L}_{\text{switch}} = E \sum_e f_e P_e$, la pérdida complementaria de equilibrio por secuencia de DeepSeek-V3 $\mathcal{L}_{\text{seq}}$ y la Router Z-Loss de ST-MoE $\mathcal{L}_z = \frac{1}{T}\sum_t (\operatorname{logsumexp}(z_t))^2$.
- **Expertos de grano fino + compartidos**: Combina expertos compartidos siempre activos (`SharedExpertBranch`, opcionalmente con compuerta sigmoide) con expertos SwiGLU enrutados de grano fino ejecutados bien sin descartes (porciones contiguas de longitud variable al estilo MegaBlocks) o bajo un factor de capacidad estricto $\lceil c \cdot T \cdot K / E \rceil$.
- **Cuello de botella LatentMoE**: Proyecta los tokens mediante $W_{\text{down}}: D \to d_{\text{lat}}$ (con `RmsNorm` opcional) antes de la ejecución de expertos y el All-to-All de EP, expandiendo de vuelta mediante $W_{\text{up}}: d_{\text{lat}} \to D$ después, lo que reduce la comunicación y el ancho de banda de pesos de expertos en un factor de $D / d_{\text{lat}}$.

#### Objetos implementados en SynOP (`synop-compute`, `synop-nn/src/moe/`)
- **`moe_topk_permute_fwd` y `moe_unpermute_combine_fwd`** (`crates/synop-compute/src/frontier_ops.rs`): Kernels dispersos de recolección/dispersión atómica en CPU + CUDA NVRTC que empaquetan tokens en cubetas contiguas por experto `[M, D]` y acumulan de vuelta las salidas ponderadas de expertos en `[T, D]` (`atomicAdd` en CUDA).
- **`moe_topk_router`, `moe_swiglu_ffn`, `latent_moe_ffn`, `moe_load_balance_loss`, `moe_update_router_bias`** (`crates/synop-compute/src/ops.rs`): Kernels MoE fusionados de Capa 1 en CPU + CUDA que soportan enrutamiento Softmax/Sigmoid con sesgo, FFN SwiGLU agrupado, proyección descendente/ascendente LatentMoE con RMSNorm latente opcional, pérdida de equilibrio de Switch y actualización de sesgo basada en signo.
- **`MoeTokenProjector`, `IdentityProjector`, `LatentBottleneckProjector`** (`crates/synop-nn/src/moe/router.rs`): SPI 1 que alterna sin fisuras entre MoE estándar de dimensión $D$ y NVIDIA LatentMoE (`w_down`, `w_up`, `latent_norm` opcional, `compression_ratio()`, compatible con *overlays*).
- **`AffinityKind`, `RoutingSelection`, `AuxLossFreeBiasState`, `MoeBalancePolicy`, `MoeRoutingTelemetry`, `TokenDropPolicy`, `MoeDispatchPolicy`, `MoeRoutingPlan`, `UniversalMoeRouter`** (`crates/synop-nn/src/moe/router.rs`): SPIs 2–4 que implementan afinidades `Softmax`/`Sigmoid`, `StandardTopK` / `GroupLimitedTopK`, `AuxLossFreeBiasState::update_from_loads`, telemetría combinada de pérdidas Switch/Seq/Z (`load_cv`, `max_overload_ratio`, `drop_rate`) y planificación de despacho `Dropless` frente a `CapacityFactor { factor, drop_policy: FirstCome | HighestProb }`.
- **`SwiGluExpert`, `SwiGluExpertBank`, `SharedExpertBranch`, `UniversalMoeConfig`, `UniversalMoeBlock`** (`crates/synop-nn/src/moe/block.rs`): SPIs 5–6 que ejecutan porciones contiguas D2D agrupadas de expertos (`forward_grouped_with_overlay`), `SharedExpertBranch` opcional con compuerta sigmoide residente en dispositivo (`row_sigmoid_scale_fwd`) y orquestación `PortModule` de extremo a extremo (`forward_moe_with_overlay` + `update_load_balance_bias`).

---

## Sección 8: Visión espacial y atención geométrica 3D `SE(3)`-invariante

### 8.1 Atención axial, atención deformable multiescala y atención de ventanas desplazadas Swin

#### Citas bibliográficas
- **Axial Attention**: Jonathan Ho, Nal Kalchbrenner, Dirk Weissenborn, Tim Salimans. *"Axial Attention in Multidimensional Transformers"*. 2019. [`arXiv:1912.12180`](https://arxiv.org/abs/1912.12180)
- **Deformable DETR (`MSDeformAttn`)**: Xizhou Zhu, Weijie Su, Lewei Lu, Bin Li, Xiaogang Wang, Jifeng Dai. *"Deformable DETR: Deformable Transformers for End-to-End Object Detection"*. ICLR 2021. [`arXiv:2010.04159`](https://arxiv.org/abs/2010.04159)
- **Swin Transformer**: Ze Liu, Yutong Lin, Yue Cao, Han Hu, Yixuan Wei, Zheng Zhang, Stephen Lin, Baining Guo. *"Swin Transformer: Hierarchical Vision Transformer using Shifted Windows"*. ICCV 2021. [`arXiv:2103.14030`](https://arxiv.org/abs/2103.14030)

#### Idea central y formulación matemática
- **Axial Attention**: Factoriza la atención en rejilla 2D $O((HW)^2)$ o 3D $O((THW)^2)$ en pasadas 1D secuenciales a lo largo de altura, anchura (y tiempo causal/bidireccional opcional), reduciendo el coste a $O(HW(H+W))$ o $O(THW(T+H+W))$ mientras mantiene campos receptivos globales.
- **Multi-Scale Deformable Attention**: Atiende cada consulta $q$ exclusivamente a $P$ desplazamientos de muestreo 2D aprendidos $\Delta p_{hlp}$ alrededor del punto de referencia $\hat{p}_{q,l}$ a través de $L$ niveles de la pirámide de características mediante interpolación bilineal:

$$\operatorname{MSDeformAttn}(z_q, \hat{p}_q, \{x^l\}) = \sum_{h=1}^H W_h \left[\sum_{l=1}^L \sum_{p=1}^P A_{qhlp} \cdot W'_h\, x^l\!\left(\phi_l(\hat{p}_{ql}) + \Delta p_{qhlp}\right)\right]$$

- **Swin Window Attention**: Particiona los mapas de características 2D en ventanas no solapadas $M \times M$ (`W-MSA`) alternadas con ventanas desplazadas cíclicamente (`SW-MSA`) utilizando una tabla entrenable de sesgos de posición relativa 2D $B \in \mathbb{R}^{(2M-1)^2 \times H}$ indexada por $(\Delta y + M - 1)(2M - 1) + (\Delta x + M - 1)$.

#### Objetos implementados en SynOP (`synop-nn/src/spatial_attn.rs`, `#![forbid(unsafe_code)]`)
- **`AxialAttentionConfig` y `AxialAttention`**: Configura (`new_2d`, `new_3d`) y compone pasadas de `UniversalAttention` residentes en dispositivo (`time_attn`, `height_attn`, `width_attn`) usando `permute_nd` + `reshape` con cero D2H + saltos residuales opcionales en `forward_2d` (`[B, H, W, C]`) y `forward_3d` (`[B, T, H, W, C]`).
- **`ms_deform_attn_core_f32` y `ms_deform_attn_core_bwd_f32`**: Kernel funcional *forward* exacto con paridad PyTorch (`align_corners=False`, frontera con relleno de ceros) de muestreo bilineal en rejilla multiescala y *backward* analítico exacto que devuelve `(d_value, d_sampling_locations, d_attention_weights)`.
- **`MSDeformAttnConfig` y `MultiScaleDeformableAttention`**: Módulo completo de Capa 3 (`value_proj`, `sampling_offsets`, `attention_weights`, `output_proj`) que calcula los pesos softmax sobre $L \cdot P$ mediante `synop_math::softmax_slice_f32`, coordenadas escaladas por nivel `ref + offset / (W_l, H_l)` e invoca `ms_deform_attn_core_f32`.
- **`SwinWindowAttention`**: Combina `cyclic_shift_2d_tensor`, `window_partition_2d_tensor`, `UniversalAttention` configurado con `PositionEncodingKind::RelativeBias2D { window_h: window_size, window_w: window_size }`, `window_reverse_2d_tensor` y desplazamiento inverso en una ruta 100 % residente en dispositivo.

---

### 8.2 AlphaFold2: atención puntual `SE(3)`-invariante (IPA), actualizaciones triangulares de pares y FAPE

#### Cita bibliográfica
- **AlphaFold2**: John Jumper, Richard Evans, Alexander Pritzel, Tim Green, Michael Figurnov, Olaf Ronneberger, et al. (DeepMind). *"Highly accurate protein structure prediction with AlphaFold"*. *Nature*, Vol. 596, pp. 583–589, 2021. [`DOI: 10.1038/s41586-021-03819-2`](https://doi.org/10.1038/s41586-021-03819-2)

#### Idea central y formulación matemática
Los modelos de biología estructural operan sobre representaciones individuales de residuos $s \in \mathbb{R}^{N \times c_s}$, representaciones por pares de aristas $z \in \mathbb{R}^{N \times N \times c_z}$ y marcos de cuerpo rígido 3D por residuo $T_i = (R_i, t_i) \in \mathrm{SE}(3)$:
- **Invariant Point Attention (Algoritmo 22)**: Combina afinidad de producto escalar, sesgo de pares $b_{ij}^h$ y distancia euclidiana 3D al cuadrado entre puntos de consulta/clave transformados al espacio global mediante $T_i, T_j$:

$$a_{ij}^h = \operatorname{softmax}_j\!\left(w_L \left(\frac{(q_i^h)^\top k_j^h}{\sqrt{c}} + b_{ij}^h - \frac{\gamma_h w_C}{2} \sum_{p=1}^{N_{\text{qk}}} \left\|T_i(q_i^{h,p}) - T_j(k_j^{h,p})\right\|_2^2\right)\right)$$

  Los puntos de valor globales ponderados $\sum_j a_{ij}^h T_j(v_j^{h,p})$ se traen de vuelta al marco local $T_i^{-1}$ del residuo de consulta $i$ (concatenados con sus normas L2), garantizando invariancia exacta bajo $\mathrm{SE}(3)$ ante cualquier transformación rígida global $g \in \mathrm{SE}(3)$.
- **Actualización multiplicativa triangular (Algoritmos 11 y 12)**: Impone la desigualdad triangular métrica sobre pares mediante contracciones con compuerta salientes ($\sum_k a_{ik} \odot b_{jk}$) y entrantes ($\sum_k a_{ki} \odot b_{kj}$).
- **Autoatención triangular (Algoritmos 13 y 14)**: Realiza autoatención axial con sesgo de pares a lo largo de filas (`StartingNode`, sesgo $b_{jk}$) y columnas (`EndingNode`, sesgo $b_{ki}$) con compuerta sigmoide de salida.
- **Pérdida FAPE (Algoritmo 28)**: Error acotado de distancia atómica en marco local estrictamente invariante bajo $\mathrm{SE}(3)$: $\frac{1}{N_{\text{f}} N_{\text{p}}}\sum_{i,j}\min\!\left(\|T_{\text{pred},i}^{-1}(x_{\text{pred},j}) - T_{\text{true},i}^{-1}(x_{\text{true},j})\|_2,\ d_{\text{clamp}}\right) / Z$.

#### Objetos implementados en SynOP (`synop-nn/src/bio_attn.rs`, `#![forbid(unsafe_code)]`)
- **`Rigid3D`**: Lote de $N$ marcos rígidos `SE(3)` (`rot: Vec<[f32; 9]>`, `trans: Vec<[f32; 3]>`) respaldado por primitivas de grupos de Lie `synop_math::algebra::{SE3, SO3}` (`identity`, `rot_from_quat`, `frame_se3`, `from_se3_frames`, `apply_point`, `invert_apply_point`, `left_compose_global`).
- **`fape_loss`**: Error puntual alineado por marco (Frame Aligned Point Error) exacto acotado e invariante bajo `SE(3)` que utiliza `synop_math::analysis::vector_distance(..., NormKind::L2)`.
- **`IpaConfig` y `InvariantPointAttention`**: Módulo completo del Algoritmo 22 de AlphaFold2 (`linear_q`, `linear_kv`, `linear_q_points`, `linear_kv_points`, `linear_b`, `head_weights` inicializados en `0.54132485` para que $\operatorname{softplus}(w) \approx 1.0$, `linear_out`) con factores de escala exactos $w_L = \sqrt{1/3}$, $w_C = \sqrt{2 / (9 N_{\text{qk}})}$, paralelización en pool de hilos de CPU multinúcleo (`parallel_for_chunks_mut`) y concatenación exacta de coordenadas en marco local + normas.
- **`TriangleDirection` (`Outgoing`, `Incoming`) y `TriangleMultiplicativeUpdate`**: Actualización de pares con compuerta 100 % residente en dispositivo (`norm_in`, `linear_a_p/g`, `linear_b_p/g`, `norm_out`, `linear_z`, `linear_g`) que ejecuta contracciones salientes (`a_c @ b_c^T`) y entrantes (`a_c^T @ b_c`) como GEMMs por lotes sobre `[c_hidden, N, N]` con cero D2H.
- **`TriangleAttnAxis` (`StartingNode`, `EndingNode`) y `TriangleAttention`**: Autoatención triangular con sesgo de pares 100 % residente en dispositivo (`norm`, `linear_q/k/v/b/g`, `linear_out`) que ejecuta permutaciones de ejes de fila/columna (`permute_nd`), GEMM por lotes escalado + sesgo de pares + softmax y compuerta sigmoide de salida con cero D2H.
