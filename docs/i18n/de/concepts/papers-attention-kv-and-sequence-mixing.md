# Forschungspapier-zu-Implementierungs-Enzyklopädie — Band 1: Attention, Sequence Mixing, Long-Context-KV-Kompression & Sparse/Quantized Compute

:::tldr
- **Umfang** | Maßgebliche Forschung-zu-Code-Enzyklopädie, die **66 verifizierte Forschungspapiere und offizielle technische Veröffentlichungen** auf **250 implementierte Rust-Symbole** (`struct`, `enum`, `trait`, `const`, `type`, `fn`) über Schicht 1 (`synop-compute`), Schicht 3 (`synop-nn`), Schicht 5 (`synop-serve`) sowie die Serving-Laufzeit (`SynOP-Serve`) abbildet.
- **Architekturachsen** | Deckt alle acht Säulen moderner Sequenzberechnung ab: (1) IO-bewusste FlashAttention & programmierbare Attention-Kernel, (2) GQA/MLA-Projektionen, RoPE/YaRN/M-RoPE/ALiBi & RMSNorm/SwiGLU-Grundlagen, (3) native block-dünnbesetzte, quantisierte & multimodale Frontier-Attention, (4) PagedAttention, RadixAttention, StreamingLLM, SnapKV, FastKV, DuoAttention, Quest & TurboQuant/QJL-KV-Systeme, (5) lineare Attention, SSMs, Delta-Regel-RNNs & TTT/Titans-Fast-Weight-Speicher, (6) Hyper-Connections, Birkhoff-Mannigfaltigkeits-mHC, AttnRes, Engram & dynamisches H-Net-Chunking, (7) komponierbares 6-SPI-Mixture-of-Experts sowie (8) Vision-/räumliche & `SE(3)`-invariante geometrische 3D-Attention.
- **Abhängigkeitsfreier Ausführungsvertrag** | Jedes Objekt überführt Papiergleichungen direkt in Rust ohne externe Crates + NVRTC-CUDA-Kernel + C-ABI-`dlopen`-Portierungs-SPIs unter Wahrung strikter numerischer Invarianten und backendübergreifender CPU/GPU-Parität.
:::

---

## Architektur-Genealogiekarte: Forschungspapiere zu SynOP-Schichten

```mermaid
flowchart LR
    subgraph PAPERS["Forschungspapier-Linien (66 verifizierte Zitationen)"]
        P_FA["IO-bewusstes Softmax: FA1 / FA2 / FA3 / FA4 / FlashDecoding / FlashInfer / FlexAttn"]:::copper
        P_PROJ["Projektionen & PosEnc: GQA / MLA / SWA / RoPE / YaRN / M-RoPE / ALiBi / RMSNorm / SwiGLU"]:::copper
        P_SPARSE["Sparse & Quantized Attn: MSA2 / NSA / DSA / SageAttn1-2 / Radial / SVG2"]:::copper
        P_KV["Serving-KV & Kompression: PagedAttn / RadixAttn / StreamingLLM / SnapKV / FastKV / DuoAttn / Quest / QJL / TurboQuant"]:::copper
        P_REC["O(1)-Rekurrenz & Fast Weights: LinearAttn / RetNet / GLA / Mamba1-2 / DeltaNet / GDN / DeltaProduct / KDA / Lightning / RWKV7 / TTT / Titans"]:::copper
        P_RES["Residual-Highways & Speicher: HyperConn / mHC / Raon-mHC / AttnRes / Engram / H-Net"]:::copper
        P_MOE["Sparse MoE: Switch / ST-MoE / MegaBlocks / Mixtral / DeepSeekMoE / AuxLossFree / LatentMoE"]:::copper
        P_DOM["Räumliche & 3D-Geometrie: AxialAttn / MSDeformAttn / Swin / AlphaFold2 IPA & Triangle"]:::copper
    end

    subgraph L1["Schicht 1: synop-compute (CPU + fusionierte CUDA-NVRTC-Kernel)"]
        C_FA["flash_attn_port: FlashAttnTileConfig / flash_attn_dispatch / ExternalFlashAttnPort / flash_attn_varlen / cascade_merge_lse / flex_attention_fwd"]:::teal
        C_KV["turboquant & kv_compress_ops: turboquant_paged_attention_splitk / select_obs_window_indices / compute_head_retrieval_scores / quest_block_sparse_scores"]:::teal
        C_FRONT["frontier_ops & multimodal_frontier_ops: msa2_* / radial_spatiotemporal_attn / svg2_semantic_block_sparse_attn / sage_smooth_quant_attn / mhc_branch_mix_fwd / engram_multihead_lookup_fwd / moe_topk_permute_fwd"]:::teal
        C_HYB["hybrid_ops & specialized_ops: linear_attention_recurrence / gated_deltanet_recurrence / gated_deltaproduct_recurrence / causal_conv1d_silu / partial_mrope / ssm_scan / ttt_linear_inner_step / mamba1_s6_fwd / mamba2_ssd_fwd"]:::teal
    end

    subgraph L3["Schicht 3: synop-nn (Komponierbare Module & offene SPIs)"]
        N_ATTN["universal_attn & sparse_attn: UniversalAttention / AttentionProjectionKind / SparseAttentionBlock / KvSequenceCompressor"]:::copper
        N_MIX["linear_attn & specialized & scientific: SequenceMixer / LinearAttention (8 Varianten) / HybridSequenceBlock / SsmBlock / TttLinearBlock"]:::copper
        N_RES["connections & engram & hnet: ResidualConnection / BirkhoffProjector / ManifoldHyperConnection / AttentionResidualConnection / EngramMemoryBlock / HNetBlock"]:::copper
        N_MOE["moe & spatial_attn & bio_attn: UniversalMoeBlock / UniversalMoeRouter / AxialAttention / MultiScaleDeformableAttention / SwinWindowAttention / InvariantPointAttention / TriangleAttention"]:::copper
    end

    subgraph L5["Schicht 5: synop-serve & SynOP-Serve (Produktive Serving-Laufzeit)"]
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

## Schnellreferenz-Gesamtindex: Papier-zu-Objekt-Zuordnung

| Abschnitt | Papiere / Berichte (verifizierte IDs) | Primäre Crates & Quelldateien |
| :--- | :--- | :--- |
| **1. Hardware-IO-Softmax & programmierbare Attention** | FlashAttention (`2205.14135`), FlashAttention-2 (`2307.08691`), FlashAttention-3 (`2407.08608`), FlashAttention-4 (`2603.05451`), Flash-Decoding (2023 Blog), FlashInfer (`2501.01005`), FlexAttention (`2412.05496`) | `synop-compute/src/flash_attn_port/{mod.rs,port.rs,dispatch.rs}`, `serving_attn.rs`, `ops.rs` |
| **2. Projektionen, PosEnc & Grundlagen** | GQA (`2305.13245`), DeepSeek-V2 MLA (`2405.04434`), DeepSeek-V3 (`2412.19437`), Mistral 7B SWA (`2310.06825`), Gemma 2 (`2408.00118`), RoFormer/RoPE (`2104.09864`), YaRN (`2309.00071`), Qwen2-VL M-RoPE (`2409.12191`), ALiBi (`2108.12409`), RMSNorm (`1910.07467`), SwiGLU (`2002.05202`) | `synop-nn/src/universal_attn/{mod.rs,config.rs,forward.rs}`, `layers.rs`, `synop-compute/src/{ops.rs,hybrid_ops.rs,kv_compress_ops.rs}`, `synop-serve/src/exec/composable_kv/mla_cache.rs`, `SynOP-Serve/src/models/deepseek_mla.rs` |
| **3. Frontier-Sparse-, Quantized- & Video-Attention** | MSA (`2606.13392`), MSA2 (`2612.07395`), NSA (`2502.11089`), DeepSeek-V3.2 DSA (`2512.02556`), SageAttention (`2410.02367`), SageAttention2 (`2411.10958`), Radial Attention (`2506.19852`), SVG2 (`2505.18875`) | `synop-compute/src/{frontier_ops.rs,multimodal_frontier_ops.rs,ops.rs}`, `synop-nn/src/sparse_attn.rs`, `synop-serve/src/offload_kv.rs` |
| **4. Serving-KV-Speicher, Präfixbäume, Pruning & TurboQuant** | PagedAttention (`2309.06180`), SGLang/RadixAttention (`2312.07104`), StreamingLLM (`2309.17453`), SnapKV (`2404.14469`), FastKV (`2502.01068`), DuoAttention (`2410.10819`), Quest (`2406.10774`), QJL (`2406.03482`), TurboQuant (`2504.19874`) | `synop-serve/src/core/{kv/*,prefix_radix.rs}`, `synop-serve/src/exec/composable_kv/*`, `synop-compute/src/{turboquant.rs,kv_compress_ops.rs,serving_attn.rs}` |
| **5. Lineare Attention, SSMs, Delta-Regel-RNNs & TTT/Titans** | Linear Attention (`2006.16236`), RetNet (`2307.08621`), GLA (`2312.06635`), Mamba (`2312.00752`), Mamba-2 SSD (`2405.21060`), DeltaNet (`2406.06484`), Gated DeltaNet (`2412.06464`), DeltaProduct (`2502.10297`), Kimi Linear/KDA (`2510.26692`), MiniMax-01 Lightning (`2501.08313`), RWKV (`2305.13048`), RWKV-7 (`2503.14456`), TTT (`2407.04620`), Titans (`2501.00663`) | `synop-nn/src/{linear_attn/*,specialized.rs,scientific.rs}`, `synop-compute/src/{specialized_ops.rs,hybrid_ops.rs,ops.rs,special_domain_ops/scan_ttt.rs}`, `synop-serve/src/{core/state_and_online.rs,exec/composable_kv/recurrent_pool.rs}`, `SynOP-Serve/src/models/{hybrid_sequence.rs,pure_recurrent.rs}` |
| **6. Residual-Highways, bedingter Speicher & dynamisches Chunking** | Hyper-Connections (`2409.19606`), mHC (`2512.24880`), KRAFTON Raon-mHC (offizielle Veröffentlichung), Attention Residuals (`2603.15031`), Engram (`2601.07372`), H-Net (`2507.07955`) | `synop-nn/src/{connections.rs,engram.rs,hnet.rs}`, `synop-compute/src/frontier_ops.rs` |
| **7. Komponierbares Mixture-of-Experts (MoE)** | Switch Transformers (`2101.03961`), ST-MoE (`2202.08906`), MegaBlocks (`2211.15841`), Mixtral (`2401.04088`), DeepSeekMoE (`2401.06066`), Aux-Loss-Free Balancing (`2408.15664`), LatentMoE (`2601.18089`) | `synop-nn/src/moe/{mod.rs,router.rs,block.rs}`, `synop-compute/src/{frontier_ops.rs,ops.rs}` |
| **8. Räumliche Vision- & geometrische 3D-Attention** | Axial Attention (`1912.12180`), Deformable DETR (`2010.04159`), Swin Transformer (`2103.14030`), AlphaFold2 (`Nature 596:583-589`) | `synop-nn/src/{spatial_attn.rs,bio_attn.rs}` |

---

## Abschnitt 1: Hardware-IO-exakte Softmax-Attention & programmierbare Kernel

### 1.1 FlashAttention-Generationen (FA1, FA2, FA3, FA4) & externes Portierungs-SPI

#### Papierzitationen
- **FlashAttention**: Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré. *"FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness"*. NeurIPS 2022. [`arXiv:2205.14135`](https://arxiv.org/abs/2205.14135)
- **FlashAttention-2**: Tri Dao. *"FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning"*. ICLR 2024. [`arXiv:2307.08691`](https://arxiv.org/abs/2307.08691)
- **FlashAttention-3**: Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao. *"FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision"*. NeurIPS 2024. [`arXiv:2407.08608`](https://arxiv.org/abs/2407.08608)
- **FlashAttention-4**: Ted Zadouri, Markus Hoehnerbach, Jay Shah, Timmy Liu, Vijay Thakkar, Tri Dao. *"FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling"*. 2026. [`arXiv:2603.05451`](https://arxiv.org/abs/2603.05451)

#### Kernidee & mathematische Formulierung
Klassische skalierte Skalarprodukt-Attention materialisiert $S = \tau Q K^\top \in \mathbb{R}^{N \times N}$ und $P = \text{softmax}(S)$ im GPU-externen HBM und verursacht damit $\Theta(N^2)$ Speicherverkehr. Die FlashAttention-Familie zerlegt $Q$ in Blöcke von $B_r$ Zeilen sowie $(K, V)$ in Blöcke von $B_c$ Spalten innerhalb des On-Chip-SRAM und wendet über die Blöcke $j = 1, \dots, T_c$ hinweg exaktes **Online-Softmax** an:

$$m_i^{(j)} = \max\left(m_i^{(j-1)},\ \tilde{m}_{ij}\right), \qquad \ell_i^{(j)} = e^{m_i^{(j-1)} - m_i^{(j)}}\ell_i^{(j-1)} + \sum_{k \in B_j} e^{S_{ik} - m_i^{(j)}}$$

$$O_i^{(j)} = \operatorname{diag}\!\left(e^{m_i^{(j-1)} - m_i^{(j)}}\right) O_i^{(j-1)} + \tilde{P}_{ij} V_j, \qquad O_i = \operatorname{diag}(\ell_i^{(T_c)})^{-1} O_i^{(T_c)}, \qquad \text{LSE}_i = m_i^{(T_c)} + \ln \ell_i^{(T_c)}$$

- **FA1 → FA2**: Verschiebt die Division der Ausgabe durch $\ell_i$ in den Schleifen-Epilog, tauscht die Schleifenverschachtelung zur Parallelisierung über Query-Blöcke $Q$ über CTAs hinweg und teilt Warps entlang $Q$ statt $K$ auf, um warpübergreifende Shared-Memory-Reduktionen zu eliminieren.
- **FA3 (Hopper SM90a)**: Führt Producer-Consumer-Warp-Spezialisierung ein, die asynchrone TMA-Bulk-Kopien mit asynchronen `wgmma.mma_async`-Instruktionen der 4. Generation, verschachteltem Softmax/GEMM-Pipelining und inkohärenter FP8-Blockquantisierung überlappt.
- **FA4 (Blackwell SM100a/SM103a)**: Adressiert asymmetrische Hardware-Skalierung (2× Tensor-Durchsatz bei gleichbleibendem SRAM-/SFU-Durchsatz), indem Akkumulatoren im dedizierten On-Chip-**Tensor Memory (`TMEM`)** resident gehalten und durch Single-Thread-Instruktionen `tcgen05.mma` der 5. Generation mit Zero-Shuffle-Online-Softmax gespeist werden.

#### In SynOP implementierte Objekte (`synop-compute/src/flash_attn_port/`)
- **`FLASH_ATTN_TILED_CUDA_SRC`** (`crates/synop-compute/src/flash_attn_port/cuda_src.rs`, re-exportiert in `mod.rs`): Eingebetteter, abhängigkeitsfreier CUDA-NVRTC-Quellcode mit SM-abgestimmten Kachel-Kerneln (`synop_fa1_tiled_smem_fwd`, `synop_fa2_warp_mma_smem_fwd`, `synop_fa2_sm120_blockscaled_fwd`, `synop_fa3_hopper_async_fwd`, `synop_fa3_hopper_tc_bf16_fwd`, `synop_fa3_hopper_tc_bf16_native_fwd`, `synop_fa4_blackwell_sm100_fwd`, `synop_fa4_blackwell_tc_bf16_fwd`, `synop_fa4_blackwell_tc_bf16_native_fwd`).
- **`FlashAttnTileConfig`** (`crates/synop-compute/src/flash_attn_port/port.rs`): Kopierbarer Hardware-Tile-/Pipeline-Deskriptor (`version`, `br`, `bc`, `num_warps`, `pipeline_stages`, `use_cp_async`, `use_tma`, `use_wgmma`, `use_tcgen05_tmem`, `use_sm120_block_scaled_mma`, `recommended_kv_fp8`, `recommended_kv_nvfp4`, `splitk_min_ctx`, `cuda_kernel_entry`). Dessen `const fn for_profile` und `const fn for_version` bilden `GpuArchProfile` direkt auf exakte ISA-sichere Kachelgeometrien ab:
  - `Fa4BlackwellTcgen05Tmem`: `br=128, bc=128, num_warps=8, pipeline_stages=4`, `use_tcgen05_tmem=true`, `use_wgmma=false` (erzwingt SM100/103-ISA-Isolation), FP8- & NVFP4-KV aktiviert.
  - `Fa3HopperWgmmaTma`: `br=128, bc=64, num_warps=8, pipeline_stages=3`, `use_wgmma=true` (exklusiv für Hopper SM90), `use_tma=true`, FP8-KV aktiviert.
  - `Fa2Sm120BlockScaled`: `br=64, bc=64, num_warps=4, pipeline_stages=2`, `use_sm120_block_scaled_mma=true`, `use_wgmma=false`, `use_tcgen05_tmem=false` (Blackwell Consumer SM120 verfügt weder über Hopper-`wgmma` noch über Datacenter-`tcgen05`/TMEM).
  - `Fa2WarpMma`: `br=64`, `bc=64` auf Ampere SM80 (`CudaAmpereDcSm80`) bzw. `bc=32` auf Ada/Turing, `num_warps=4, pipeline_stages=2`.
  - `Fa1Tiled`: `br=32, bc=32, num_warps=4, pipeline_stages=1`.
  - `SdpaFallback`: `br=16, bc=16, num_warps=1, pipeline_stages=1`.
- **`FlashAttnCallDesc<'a>`** (`crates/synop-compute/src/flash_attn_port/port.rs`): Einheitlicher Forward-Aufrufdeskriptor über zusammenhängende `[B, H, S, D]`-Tensoren (`q`, `k`, `v`, `is_causal`, `scale`, `sliding_window: Option<usize>`, `logit_softcap: Option<f32>`, `requested_version: Option<FlashAttentionVersion>`).
- **`FlashAttnExecReceipt`** (`crates/synop-compute/src/flash_attn_port/port.rs`): Telemetrie-Quittung, die bei jedem Aufruf zurückgegeben wird (`backend_name`, `version`, `arch_family`, `sm_arch`, `used_external_port`).
- **`ExternalFlashAttnPort`** (`crates/synop-compute/src/flash_attn_port/port.rs`): Dyn-kompatibles (`Send + Sync`, zur Kompilierzeit geprüft via `const _: Option<&dyn ExternalFlashAttnPort> = None`) SPI zur Anbindung externer FA2/FA3/FA4-, FlashInfer-, cuDNN-SDPA-, ROCm-CK- oder Metal-Attention-Plugins über `port_name`, `supported_version`, `supports_profile` und `forward_sdpa -> (DenseTensor, DenseTensor)`.
- **`ExternalFlashAttnCFn`** (`crates/synop-compute/src/flash_attn_port/port.rs`): Standard-C-ABI-Funktionszeigersignatur für das Symbol `synop_ext_flash_attn_fwd_v1` mit `(stream_ptr, q_ptr, k_ptr, v_ptr, out_ptr, lse_ptr, b, h_q, h_kv, s_q, s_k, head_dim, is_causal, sliding_window, scale, softcap, fa_version) -> i32`.
- **`DynamicLibFlashAttnPort`** (`crates/synop-compute/src/flash_attn_port/port.rs`): Abhängigkeitsfreier `dlopen`-Adapter rund um `Arc<DynamicLib>` (`synop-hal::pal`) über `load_c_abi(path, name, version, min_sm, max_sm)`. Validiert den SM-Bereich `[min_sm..=max_sm]` sowie die ISA-Kompatibilität vor dem Aufruf des C-ABI-Symbols auf dem aktiven `CudaStream`.
- **`FlashAttnBackendRegistry`** (`crates/synop-compute/src/flash_attn_port/port.rs`): Prozessglobale `OnceLock<RwLock<Vec<Arc<dyn ExternalFlashAttnPort>>>>`-Registry mit `global()`, `register()` (fügt mit höchster Dispatch-Priorität vorn ein), `unregister()` und `find_matching()`.
- **`resolve_flash_attention_version`** (`crates/synop-compute/src/flash_attn_port/dispatch.rs`): Erzwingt harte ISA-Schutzgrenzen — lehnt `Fa3HopperWgmmaTma` auf SM100/SM120 sowie `Fa4BlackwellTcgen05Tmem` auf SM120 mit `ComputeError::InvalidArgument` ab oder fällt standardmäßig auf `profile.preferred_fa` zurück.
- **`flash_attn_dispatch`** (`crates/synop-compute/src/flash_attn_port/dispatch.rs`): Oberster Schicht-1-Dispatcher: prüft zunächst `FlashAttnBackendRegistry`; leitet bei nativen BF16-Eingaben mit `1 <= head_dim <= 128` automatisch an Hopper-WGMMA (`flash_attn_fa3_hopper_wgmma_bf16`) oder Blackwell-`tcgen05` (`flash_attn_fa4_blackwell_tcgen05_bf16`) weiter; startet andernfalls den SM-abgestimmten NVRTC-Kernel mit exakter Ping-Pong-SMEM-Dimensionierung (`4 * bc_tile * head_dim * 4` für 8-Warp-CTAs bei FA3/FA4) oder die exakte CPU-Online-Softmax-Referenz (`cpu_flash_attn_exact`) mit Unterstützung für GQA, `s_k - s_q`-Kausalversatz, Sliding Window und Softcap.
- **`flash_attn_fa3_hopper_wgmma_bf16`** (`crates/synop-compute/src/flash_attn_port/dispatch.rs`): Direkter Hopper-SM90a-Einstiegspunkt (`compute_90a`) für Tensor Cores der 4. Generation mit 2 Warp-Gruppen (`256` Threads, `Br=128, Bc=64`), der `wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16` ausführt und je nach I/O-Format `synop_fa3_hopper_tc_bf16_native_fwd` (BF16) oder `synop_fa3_hopper_tc_bf16_fwd` (FP32) wählt.
- **`flash_attn_fa4_blackwell_tcgen05_bf16`** (`crates/synop-compute/src/flash_attn_port/dispatch.rs`): Direkter Blackwell-SM100a/SM103a-Einstiegspunkt (`compute_100a`) für Tensor Cores der 5. Generation mit 4 Warps (`128` Threads = 128 TMEM-Zeilen, `Br=128, Bc=64`), der `tcgen05.mma.cta_group::1.kind::f16` + `tcgen05.alloc`/`ld`/`st`/`dealloc` mit $\le 80\text{ KiB}$ SMEM und Zero-Shuffle-Online-Softmax nutzt.
- **`sdpa`, `sdpa_cached`, `sdpa_bwd`** (`crates/synop-compute/src/ops.rs`): Allgemeine Schicht-1-Skalarprodukt-Attention für Forward (Rückgabe `(out, lse)`), KV-gecachten Forward sowie exakten Recomputations-Backward für das Autograd-`Tape`.

---

### 1.2 Flash-Decoding Split-K, FlashInfer Cascade LSE & Ragged Varlen Attention

#### Papierzitationen
- **Flash-Decoding**: Tri Dao, Daniel Haziza, Francisco Massa, Grigory Sizov. *"Flash-Decoding for long-context inference"*. PyTorch & Stanford CRFM Technical Blog, October 2023. [`pytorch.org/blog/flash-decoding/`](https://pytorch.org/blog/flash-decoding/) · [`crfm.stanford.edu/2023/10/12/flashdecoding.html`](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)
- **FlashInfer**: Zihao Ye, Lequn Chen, Ruihang Lai, Wuwei Lin, Yineng Zhang, Stephanie Wang, Tianqi Chen, Baris Kasikci, Vinod Grover, Arvind Krishnamurthy, Luis Ceze. *"FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving"*. 2025. [`arXiv:2501.01005`](https://arxiv.org/abs/2501.01005)

#### Kernidee & mathematische Formulierung
Beim autoregressiven Decoding ($S_q = 1$, kleiner Batch $B$) lastet eine Parallelisierung allein über $(B, H)$ moderne GPUs stark unter. **Flash-Decoding** teilt die KV-Sequenz in $P$ Partitionen (`num_splits`) auf, berechnet Teilergebnisse $(O^{(p)}, \text{LSE}^{(p)})$ parallel über SMs hinweg und führt sie per exakter **Log-Sum-Exp-Reduktion** zusammen. **FlashInfer** verallgemeinert diese Algebra zu **Cascade-/Shared-Prefix-Attention** und **Ragged Variable-Length (`cu_seqlens`) Packing**, indem eine geteilte Präfixstufe $(O_1, L_1)$ identisch zur vollflächigen Einzeldurchlauf-Attention mit einer anfragespezifischen Suffixstufe $(O_2, L_2)$ kombiniert wird:

$$L_{\text{merged}} = \max(L_1, L_2) + \ln\!\left(e^{L_1 - \max(L_1, L_2)} + e^{L_2 - \max(L_1, L_2)}\right)$$

$$O_{\text{merged}} = e^{L_1 - L_{\text{merged}}} O_1 + e^{L_2 - L_{\text{merged}}} O_2$$

#### In SynOP implementierte Objekte (`synop-compute/src/serving_attn.rs`)
- **`VarlenFlashAttnParams`**: Kopierbares Konfigurations-Struct (`scale`, `is_causal`, `sliding_window: Option<usize>`, `logit_softcap: Option<f32>`) mit den Konstruktoren `causal(head_dim)` und `bidirectional(head_dim)`.
- **`flash_attn_varlen`**: Padding-freie Ragged-FlashAttention über gepackte `[total_q, H_q, D]`-Queries und `[total_k, H_kv, D]`-Keys/Values, indiziert über `cu_seqlens_q[B+1]` und `cu_seqlens_k[B+1]` (`I32`, erstellt mit `i32_tensor_from_slice`). Unterstützt GQA (`H_q % H_kv == 0`, `1 <= head_dim <= 256`), Sliding Window sowie Softcap und liefert `(out, lse)` nativ auf CPU oder CUDA NVRTC. Bildet die Grundlage für Continuous Batching, gemischtes Chunked Prefill+Decode und `HNetRaggedBackbone`.
- **`cascade_merge_lse`**: Exakter zweistufiger LSE-Merger für `(o1, lse1, o2, lse2)` (automatisches Upcasting von Nicht-F32-Ausgaben nach FP32 zur Akkumulation und Rückkonvertierung) nativ auf CPU oder CUDA NVRTC. Eingesetzt im Cascade-Shared-Prefix-Serving (`ComposableKvCache::attend_cascade_prefix_batch`), beim StreamingLLM-Zweipfad-Sink-Decoding (`attention_sink_decode_ex`, `turboquant_sink_attention_ex`) sowie bei Ring-Attention-Context-Parallelism.

---

### 1.3 FlexAttention (Programmierbare Score-Modifikation & Blockmasken)

#### Papierzitation
- **FlexAttention**: Juechu Dong, Boyuan Feng, Driss Guessous, Yanbo Liang, Horace He. *"FlexAttention: A Programming Model for Generating Optimized Attention Kernels"*. 2024. [`arXiv:2412.05496`](https://arxiv.org/abs/2412.05496)

#### Kernidee & mathematische Formulierung
Statt für jede Kombination aus Maske und Bias (Causal, Sliding Window, ALiBi, Softcap, gepackte Dokumentmasken) maßgeschneiderte fusionierte Kernel zu schreiben, definiert FlexAttention eine programmierbare **Score-Modifikationsfunktion** $f_{\text{mod}}$, die innerhalb der inneren Kachelschleife von FlashAttention zusammen mit einer grobgranularen **`block_mask`** zum Überspringen vollständig maskierter Kacheln angewendet wird:

$$\tilde{S}_{b,h,q,k} = f_{\text{mod}}\!\left(\tau\, q_{b,h,q}^\top k_{b,h,k},\ b,\ h,\ q,\ k\right)$$

#### In SynOP implementiertes Objekt (`synop-compute/src/ops.rs`)
- **`flex_attention_fwd`**: Schicht-1-CPU- + CUDA-NVRTC-Kernel über 4D-`[B, H, S, D]`-Tensoren (`F32`/`BF16`/`F16`) mit `score_mod: FlexScoreMod` (`none`, `causal`, `sliding_window`, `alibi`, `softcap`, `causal_softcap`, `sliding_window_softcap`, `document_mask`), `window_size`, `scale`, `softcap` sowie optionalen Tensoren `alibi_slopes`, `doc_ids` und `block_mask`.

---

## Abschnitt 2: Attention-Projektionen, Positionskodierungen & Transformer-Grundlagen

### 2.1 Grouped-Query Attention (GQA), Sliding Window Attention (SWA) & Logit-Soft-Capping

#### Papierzitationen
- **GQA**: Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, Sumit Sanghai. *"GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints"*. EMNLP 2023. [`arXiv:2305.13245`](https://arxiv.org/abs/2305.13245)
- **Sliding Window Attention (Mistral 7B)**: Albert Q. Jiang, Alexandre Sablayrolles, Arthur Mensch, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, et al. (Mistral AI). *"Mistral 7B"*. 2023. [`arXiv:2310.06825`](https://arxiv.org/abs/2310.06825)
- **Local-Global Interleaving & Logit Soft-Capping (Gemma 2)**: Gemma Team (Google DeepMind). *"Gemma 2: Improving Open Language Models at a Practical Size"*. 2024. [`arXiv:2408.00118`](https://arxiv.org/abs/2408.00118)

#### Kernidee & mathematische Formulierung
- **GQA**: Partitioniert $H_q$ Query-Heads in $H_{kv}$ Gruppen ($g = H_q / H_{kv}$), wobei sich jede Gruppe einen $(K, V)$-Head teilt (`MHA` für $H_{kv} = H_q$, `MQA` für $H_{kv} = 1$). Dies senkt den KV-Cache-Speicher und die Decode-Speicherbandbreite um $g\times$ bei Erhalt der MHA-Qualität.
- **SWA**: Begrenzt die Attention-Sichtbarkeit auf $q - W < k \le q$ und hält den KV-Bedarf pro Schicht bei $O(W)$, während $L$ gestapelte Schichten ein effektives Rezeptivfeld von $O(L \cdot W)$ bewahren.
- **Logit-Soft-Capping**: Begrenzt rohe Attention-Scores vor Softmax glatt über $S' = c \cdot \tanh(S / c)$ ($c > 0$), um eine Explosion der Attention-Logits in tiefen und breiten Netzen zu verhindern.

#### In SynOP implementierte Objekte (`synop-nn/src/universal_attn/`)
- **`AttentionMaskMode`** (`config.rs`): Vollständiges 6-Varianten-Enum für:
  - `Causal` ($k \le q$)
  - `Bidirectional` (unmaskierter Encoder/DiT/ViT)
  - `SlidingWindow { window_size }` ($q - W < k \le q$)
  - `CrossAttention` (Q aus `PORT_HIDDEN`, KV aus `PORT_ENCODER_KV`/`PORT_COND`)
  - `BlockDiffusion { block_size }` (kausal zwischen Blöcken $\lfloor k/B \rfloor \le \lfloor q/B \rfloor$, bidirektional innerhalb jedes Blocks)
  - `HybridPrefixBidirectional { prefix_len, block_len }` (kausales sauberes TiDAR-Präfix + block-bidirektionales Draft-/Verify-Suffix in einem Durchlauf)
- **`AttentionProjectionKind`** (`config.rs`): Enum zur Auswahl zwischen `StandardGqa { wq, wk, wv, n_heads, n_kv_heads, head_dim }` (erzwingt `n_heads % n_kv_heads == 0`) und `MultiHeadLatent { wq_a, wq_b, wkv_a, wk_b, wv_b, n_heads, q_lora_rank, kv_lora_rank, qk_head_dim, v_head_dim }`.
- **`UniversalAttentionConfig`** (`config.rs`): Vollständiges Konfigurations-Struct (`d_model`, `kv_in_dim`, `n_heads`, `n_kv_heads`, `head_dim`, `mask_mode`, `pos_encoding`, `qk_norm`, `qk_norm_eps`, `logit_softcap`, `use_bias`) mit den Voreinstellungen `causal_gqa`, `bidirectional` und `cross_attention`.
- **`UniversalAttention`** (`config.rs`, `forward.rs`): Einheitliches Schicht-3-Attention-Modul, das `Module`, `PortModule` und `SequenceMixer` (`mixer_kind() == SequenceMixerKind::SoftmaxAttention`) mit vollständiger `ParamOverlay`-Weitergabe (LoRA/Adapter/Quant) implementiert. Führt in `general_sdpa` einen dreistufigen Zero-D2H-Dispatch aus: (1) fusioniertes L1-`sdpa` für Standard-Causal/Bidirectional/CrossAttention; (2) fusioniertes L1-`block_diffusion_attn_fwd` für SWA, Softcap, BlockDiffusion und HybridPrefixBidirectional; (3) allgemeines Device-residentes Batched-GEMM + `softmax` für ALiBi, 2D-Relativ-Bias, asymmetrisches MLA-`v_head_dim` sowie beliebige additive Masken.

---

### 2.2 Multi-Head Latent Attention (MLA — DeepSeek-V2 & DeepSeek-V3)

#### Papierzitationen
- **DeepSeek-V2**: DeepSeek-AI. *"DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model"*. 2024. [`arXiv:2405.04434`](https://arxiv.org/abs/2405.04434)
- **DeepSeek-V3**: DeepSeek-AI. *"DeepSeek-V3 Technical Report"*. 2024. [`arXiv:2412.19437`](https://arxiv.org/abs/2412.19437)

#### Kernidee & mathematische Formulierung
MLA ersetzt vollständiges Multi-Head-KV-Caching durch eine gemeinsame Niedrigrang-Key-Value-Kompression in einen geteilten Latentvektor $c_t^{KV} \in \mathbb{R}^{d_c}$ ($d_c \ll H \cdot d_h$), gekoppelt mit einem kleinen **entkoppelten RoPE-Key** $k_t^R \in \mathbb{R}^{d_r}$:

$$c_t^{KV} = W^{DKV} h_t, \qquad k_t^C = W^{UK} c_t^{KV}, \qquad v_t^C = W^{UV} c_t^{KV}, \qquad k_t^R = \operatorname{RoPE}(W^{KR} h_t)$$

Während des Decodings faltet die **Matrix-Absorption** $W^{UK}$ direkt in die Query-Projektion ($q_{\text{abs}} = q^C (W^{UK})^\top$), sodass Attention-Scores unmittelbar gegen gecachte Latentvektoren berechnet werden, ohne jemals vollständige Keys oder Values zu materialisieren:

$$(q_t^C)^\top (W^{UK} c_j^{KV}) + (q_t^R)^\top k_j^R = \left((W^{UK})^\top q_t^C\right)^\top c_j^{KV} + (q_t^R)^\top k_j^R$$

#### In SynOP implementierte Objekte (`synop-nn`, `synop-compute`, `synop-serve`)
- **`UniversalAttention::new_mla` & `AttentionProjectionKind::MultiHeadLatent`** (`crates/synop-nn/src/universal_attn/config.rs`, `forward.rs`): Besitzt `wq_a` (`d_model -> q_lora_rank`), `wq_b` (`q_lora_rank -> n_heads * qk_head_dim`), `wkv_a` (`d_model -> kv_lora_rank`), `wk_b` (`kv_lora_rank -> n_heads * qk_head_dim`), `wv_b` (`kv_lora_rank -> n_heads * v_head_dim`) und `wo` (`n_heads * v_head_dim -> d_model`) samt vollständigen LoRA-`ParamOverlay`-Pfaden (`q_a_proj`, `q_b_proj`, `kv_a_proj`, `k_b_proj`, `v_b_proj`, `o_proj`).
- **`mla_dense_fwd`** (`crates/synop-compute/src/ops.rs`): Schicht-1-Kernel für absorbierte dichte MLA über `q_nope [B, H, S_q, d_c]`, `q_pe [B, H, S_q, d_r]`, `c_kv [B, S_kv, d_c]` und `k_pe [B, S_kv, d_r]` (CUDA-Fast-Path für `d_c <= 512, d_r <= 128`, `F32`/`BF16`/`F16`).
- **`absorbed_mla_paged_attention`** (`crates/synop-compute/src/serving_attn.rs`): Schicht-1-Kernel für gepagtes absorbiertes MLA-Decoding, das über `block_tables` und `context_lens` direkt auf physischen Latentseiten `c_kv_cache [num_blocks, block_size, r]` (`1 <= r <= 512`) operiert und `(out_latent [B, H, r], lse [B, H])` auf CPU & CUDA NVRTC liefert.
- **`MlaLatentKvCache`**, **`MlaLatentKvStats`**, **`OffloadedMlaSequence`** (`crates/synop-serve/src/exec/composable_kv/mla_cache.rs`): Produktiver gepagter Schicht-5-Latent-Cache mit drei automatischen Speicherregimen: (1) `FusedF32` (`[B_phys, blk, r + d_pe]` für `r + d_pe <= 512` mit fusioniertem `absorbed_mla_paged_attention`), (2) `SplitF32` (getrennte `c_kv` und `k_pe` für `r + d_pe > 512`) und (3) `TurboQuantLatent` (Kompaktierung von `c_kv` über `TurboQuantPagedKvBuffers`, gepaddet auf eine Zweierpotenz `storage_r <= 512`, während `k_pe` exakt in FP32 verbleibt). Unterstützt dynamisches Quest-Block-Sparse-Decoding (`set_block_sparse`), Zero-Copy-CoW-`fork_sequence`, spekulatives `rewind_sequence` sowie vollständige D2H/H2D-Präemption (`offload_sequence_to_host` / `restore_sequence_from_host`).

---

### 2.3 RoPE, YaRN, multimodales 3D-M-RoPE & ALiBi

#### Papierzitationen
- **RoPE**: Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, Yunfeng Liu. *"RoFormer: Enhanced Transformer with Rotary Position Embedding"*. 2021. [`arXiv:2104.09864`](https://arxiv.org/abs/2104.09864)
- **YaRN**: Bowen Peng, Jeffrey Quesnelle, Honglu Fan, Enrico Shippole. *"YaRN: Efficient Context Window Extension of Large Language Models"*. ICLR 2024. [`arXiv:2309.00071`](https://arxiv.org/abs/2309.00071)
- **3D Multimodal M-RoPE**: Peng Wang, Shuai Bai, Sinan Tan, Shijie Wang, Zhihao Fan, Jinze Bai, et al. (Qwen Team). *"Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution"*. 2024. [`arXiv:2409.12191`](https://arxiv.org/abs/2409.12191)
- **ALiBi**: Ofir Press, Noah A. Smith, Mike Lewis. *"Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation"*. ICLR 2022. [`arXiv:2108.12409`](https://arxiv.org/abs/2108.12409)

#### Kernidee & mathematische Formulierung
- **RoPE**: Wendet positionsabhängige 2D-Rotationen $R_{\Theta, m}^d$ auf Dimensionspaare $(x_i, x_{i+d/2})$ (NeoX Split-Half) oder $(x_{2i}, x_{2i+1})$ (Interleaved) mit inversen Frequenzen $\theta_i = \theta_{\text{base}}^{-2i/d}$ an, sodass $(R_m q)^\top (R_n k) = q^\top R_{n-m} k$ strikt vom relativen Abstand $n - m$ abhängt.
- **YaRN (NTK-by-parts + Temperaturskalierung)**: Mischt interpolierte ($\theta_i / s$) und extrapolierte ($\theta_i$) Frequenzen über eine Wellenlängenrampe $[\beta_{\text{fast}}, \beta_{\text{slow}}]$ und skaliert Attention-Logits mit $t^{-1} = m(s)^2$, wobei $m(s) = 0.1\,\text{mscale}\ln(s) + 1.0$.
- **3D-M-RoPE**: Unterteilt die Rotationskanäle in drei geradzahlige Abschnitte $(d_T, d_H, d_W)$, gesteuert durch 3-Achsen-Koordinaten `pos_thw[3, B, S]` (fällt für Text-Token bei $T = H = W$ auf 1D-RoPE zurück).
- **ALiBi**: Verzichtet vollständig auf Positionsembeddings und addiert eine statische, parameterfreie lineare Strafe $-m_h |q - k|$ mit geometrischen Steigungen $m_h = 2^{-8h / H}$ pro Head (sowie verschachtelten Halbschritt-Steigungen, falls $H$ keine Zweierpotenz ist).

#### In SynOP implementierte Objekte (`synop-compute`, `synop-nn`, `SynOP-Serve`)
- **`rope` & `rope_bwd`** (`crates/synop-compute/src/ops.rs`): Device-residentes NeoX-Half-Split-1D-RoPE-Forward und analytischer Backward auf `[B, H, S, D]` mit `theta` und `pos_offset`.
- **`rope_with_pos_ids`** (`crates/synop-compute/src/kv_compress_ops.rs`): Allgemeines 1D-/Partial-RoPE (`0 < rope_dim <= D`, gerade) mit beliebigen `I32`-`pos_ids` (`[S]` oder `[B, S]`) und nativer Umschaltung zwischen Split-Half- (`interleaved = false`) und Meta-/DeepSeek-Interleaved-Layout (`interleaved = true`) auf CPU und CUDA.
- **`partial_mrope`** (`crates/synop-compute/src/hybrid_ops.rs`): Fusioniertes CPU- + CUDA-NVRTC-Interleaved-3D-Multimodal-RoPE über `q [B, H_q, S, D]`, `k [B, H_kv, S, D]` und `pos_thw [3, B, S]` (`I32`), mit Unterstützung für partielle Rotationsfaktoren (z. B. `mrope_section = [11, 11, 10]`, `rotary_dim = 64`, `pass_dim = 192`).
- **`PositionEncodingKind`** (`crates/synop-nn/src/universal_attn/config.rs`, `forward.rs`): 5-Varianten-Enum (`None`, `Rope { theta, pos_offset }`, `MultiAxisRope { theta, axis_dims: [usize; 3] }`, `Alibi`, `RelativeBias2D { window_h, window_w }`). Enthält Device-residentes `UniversalAttention::apply_multiaxis_rope`, exaktes `UniversalAttention::alibi_slopes(n_heads)` (für Zweierpotenz- und Nicht-Zweierpotenz-Head-Anzahlen) sowie `UniversalAttention::build_relative_position_index_2d`.
- **`YarnScalingConfig`, `yarn_get_mscale`, `apply_yarn_rope_bhsd`** (`SynOP-Serve/src/models/deepseek_mla.rs`): Exakte HuggingFace-kompatible YaRN-Implementierung (`factor`, `original_max_position_embeddings`, `beta_fast`, `beta_slow`, `mscale`, `mscale_all_dim`) zur Berechnung der exakten Rampenmaske, der `mscale / mscale_all_dim`-Amplitudenskalierung sowie `DeepSeekMlaConfig::attn_scale()` ($d_{qk}^{-1/2} \cdot \text{yarn\_get\_mscale}(s, \text{mscale\_all\_dim})^2$).

---

### 2.4 RMSNorm- & SwiGLU-Grundlagen

#### Papierzitationen
- **RMSNorm**: Biao Zhang, Rico Sennrich. *"Root Mean Square Layer Normalization"*. NeurIPS 2019. [`arXiv:1910.07467`](https://arxiv.org/abs/1910.07467)
- **SwiGLU**: Noam Shazeer. *"GLU Variants Improve Transformer"*. 2020. [`arXiv:2002.05202`](https://arxiv.org/abs/2002.05202)

#### Kernidee & mathematische Formulierung
- **RMSNorm** verzichtet gegenüber LayerNorm auf die Mittelwert-Rezentrierung und behält die Skalierungsinvarianz bei geringeren Rechenkosten bei: $\operatorname{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \varepsilon}} \odot w$. Moderne Varianten ergänzen nullzentrierte Residualgewichte $(1 + w)$ (Gemma/Qwen3-Next), SiLU-Ausgabegating $\operatorname{RMSNorm}(x) \odot \operatorname{SiLU}(g)$ (Mamba-2/GDN) oder affine AdaLN-Modulation $\operatorname{RMSNorm}(x) \odot (1 + \gamma) + \beta$ (DiT/MMDiT).
- **SwiGLU** ersetzt Standard-MLP-Nichtlinearitäten durch eine gegatete bilineare Projektion: $\operatorname{SwiGLU}(x) = \left(\operatorname{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\right) W_{\text{down}}$.

#### In SynOP implementierte Objekte (`synop-compute`, `synop-nn`)
- **`rmsnorm` & `rmsnorm_bwd`** (`crates/synop-compute/src/ops.rs`): Schema-validiertes (`RMS_NORM 0x0108`) CPU- + CUDA-RMSNorm mit Ausgabe `(normalized, rstd [F32])` und exaktem Backward-Durchlauf.
- **`RmsNorm`** (`crates/synop-nn/src/layers.rs`): Schicht-3-Modul mit `weight: DenseTensor [d_model]` (einheitsinitialisiert) und `eps: f32`, das `forward_train` (im Tape aufgezeichnet), `forward_infer` und `forward_infer_with_overlay` implementiert.
- **`rmsnorm_zero_centered`, `rmsnorm_gated`, `adaln_rmsnorm`, `embedding_gather_f32`** (`crates/synop-compute/src/hybrid_ops.rs`): Fusionierte CPU- + CUDA-NVRTC-Kernel für nullzentriertes RMSNorm ($x \cdot \text{rsqrt}(\overline{x^2}+\varepsilon)\cdot(1+w)$), SiLU-gegatetes RMSNorm, broadcastbares AdaLN-moduliertes RMSNorm sowie direktes BF16/F32-Vokabular-Gather ohne Hochkonvertierung mehrerer Gigabyte großer Embedding-Tabellen.
- **`swiglu` & `swiglu_bwd`** (`crates/synop-compute/src/ops.rs`): Fusionierte elementweise $\operatorname{SiLU}(\text{gate}) \odot \text{up}$-Forward- und Backward-Kernel über CPU und CUDA hinweg.

---

## Abschnitt 3: Native dünnbesetzte, quantisierte & multimodale Frontier-Attention

### 3.1 MiniMax Sparse Attention 2 (MSA2), DeepSeek NSA & DeepSeek-V3.2 DSA

#### Papierzitationen
- **MiniMax Sparse Attention (MSA)**: MiniMax. *"MiniMax Sparse Attention"*. 2026. [`arXiv:2606.13392`](https://arxiv.org/abs/2606.13392)
- **MiniMax Sparse Attention 2 (MSA2)**: MiniMax. *"MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale"*. 2026. [`arXiv:2612.07395`](https://arxiv.org/abs/2612.07395)
- **Native Sparse Attention (NSA)**: Jingyang Yuan, Huazuo Gao, Damai Dai, Junyu Luo, Liang Zhao, Zhengyan Zhang, et al. (DeepSeek-AI). *"Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention"*. 2025. [`arXiv:2502.11089`](https://arxiv.org/abs/2502.11089)
- **DeepSeek-V3.2 / DSA**: DeepSeek-AI. *"DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models"*. 2025. [`arXiv:2512.02556`](https://arxiv.org/abs/2512.02556)

#### Kernidee & mathematische Formulierung
Hardware-ausgerichtete native Sparse Attention ersetzt $O(S^2)$-dichte Attention durch ein Zweipfad-Co-Design: Ein leichtgewichtiger **Index-Zweig** selektiert die Top-$K$ kausal sichtbaren Key-Value-Blöcke, und ein **Hauptzweig** führt exakte Attention ausschließlich über diese ausgewählten Blöcke aus (wobei der lokale Block des Queries stets erzwungen wird).
- **MSA2-Innovationen**:
  1. **Shared-KV-MQA mit rotationsfreiem Value**: Speichert pro Token einen einzigen geteilten KV-Vektor $c_j = [R_j c_j^R;\ c_j^N] \in \mathbb{R}^{d_h}$ (`16 tokens × 256 dims × 1B FP8 = 4,096 B` = exakte 4-KB-OS-/PCIe-Seite). Keys nutzen das volle $c_j[0..d_h]$, während Values nur den unrotierten Suffix $v_j = c_j[d_R..d_h]$ ($d_v = d_h - d_R$) verwenden. Im Backward verschmelzen $dK$ und $dV$ On-Chip in einen EINZIGEN `dKVAccm`-Puffer.
  2. **Learned-Probe-4×-Softmax-Pool-Index-Keys**: Komprimiert aufeinanderfolgende Post-RoPE-Index-Keys $k_j^I$ in Fenstern $W_g$ der Größe $C$ mittels eines kalibrierten Probe-Vektors $\hat{q} \in \mathbb{R}^{d_I}$, initialisiert auf $\mathbb{E}[q^I]$: $\tilde{k}_g = \sum_{j \in W_g} \operatorname{softmax}_j(\hat{q}^\top k_j^I / \sqrt{d_I})\, k_j^I$.
  3. **Exp-freies Roh-Logit-Max-Max-Block-Scoring**: Berechnet Block-Scores über $s_{i,b} = \max_{h \in [H_I]} \max_{w \in b} (q_{i,h}^I)^\top \tilde{k}_w / \sqrt{d_I}$ mit **null SFU-`exp()`-Instruktionen** und packt jeden Kandidaten in einen ordnungserhaltenden 32-Bit-Schlüssel `(ordered_f16_score << 16) | block_id` (unterstützt 65,536 Blöcke = 1M+ Token).
  4. **Shared-LSE-Fenster-KL-Distillation**: Richtet komprimierte Indexer-Logits $\bar{s}_{h,g}$ über einen einzelnen headübergreifenden gemeinsamen Log-Normalisierer $\bar{L} = \ln\left(\frac{1}{H_I}\sum_r e^{L_r}\right)$ an losgelösten Teacher-Fensterwahrscheinlichkeiten $P_{h,g}$ des Hauptzweigs aus, zerlegt in $\mathcal{L}_{\text{distill}} + \mathcal{L}_{\text{head}}$ unter Ausschluss des lokalen Blocks zur Vermeidung kausaler Leckagen.
  5. **2-Schichten-Lookahead-Prefetch**: Speist den verborgenen Zustand $x'_{n-2}$ von Schicht $n-2$ durch `lookahead_norm` + Indexer von Schicht $n$, um 4-KB-FP8-KV-Seiten zwei Schichten im Voraus aus dem Host-RAM vorabzuladen.
- **NSA**: Kombiniert drei gegatete Zweige (grob komprimierte Token, Top-$N$ ausgewählte feingranulare Blöcke sowie ein lokales Sliding Window), die End-to-End trainiert werden.

#### In SynOP implementierte Objekte (`synop-compute`, `synop-nn`, `synop-serve`)
- **`msa2_softmax_pool_keys_fwd`** (`crates/synop-compute/src/frontier_ops.rs`): CPU- + CUDA-NVRTC-Kernel (`synop_msa2_softmax_pool_keys_fwd`), der registergekacheltes Learned-Probe-Softmax-Pooling über `k_idx [B, S, d_I]` mit `1 <= win_c <= 16` ausführt.
- **`pack_msa2_score_block_u32` & `unpack_msa2_block_id`** (`crates/synop-compute/src/frontier_ops.rs`): IEEE-754-F16-Vorzeichen-Betrags-Bitflip-Encoder/-Decoder, der monoton sortierbare `u32`-Schlüssel `(score_code << 16) | block_id` erzeugt.
- **`msa2_exp_free_block_score_topk`** (`crates/synop-compute/src/frontier_ops.rs`): CPU- + CUDA-NVRTC-Kernel (`synop_msa2_exp_free_block_score_fwd`) zur Berechnung `exp()`-freier kausaler Max-Max-Block-Scores und Top-K-Blockauswahl über gepackte `u32`-Schlüssel mit garantiertem Einschluss des lokalen Blocks.
- **`msa2_shared_kv_sparse_attn_fwd` & `msa2_shared_kv_sparse_attn_bwd`** (`crates/synop-compute/src/frontier_ops.rs`): Q-außen / KV-innen Shared-KV-MQA-Sparse-Forward- und Backward-Kernel (`synop_msa2_shared_kv_sparse_attn_fwd` / `_bwd`), die rotationsfreie Values `kv_shared[d_r..d_h]` ausschneiden und $dK$ + $dV$ in einem einzigen On-Chip-Atomakkumulator `dkv_accm` zusammenführen.
- **`msa2_shared_lse_window_kl_loss`** (`crates/synop-compute/src/frontier_ops.rs`): Exakter Shared-LSE-Fenster-KL-Distillationsverlust mit Rückgabe `(l_kl, l_head)` unter Ausmaskierung des lokalen Blocks des Queries.
- **`KvSequenceCompressor`** (`crates/synop-nn/src/sparse_attn.rs`): Dyn-kompatibles SPI (`compressor_name`, `compression_ratio`, `compress_keys`) mit 5 konkreten Implementierungen:
  - **`IdentityCompressor`**: 1:1-Token-Indexer (DeepSeek DSA).
  - **`AvgPoolCompressor`**: Gefenstertes Average-Pooling über `avg_pool_keys_fwd` (Qwen QSA).
  - **`SoftmaxPoolCompressor`**: Hält lernbares `probe_q [d_idx]` mit `calibrate_from_queries` ($\hat{q} = \mathbb{E}[q^I]$) und dispatcht an `msa2_softmax_pool_keys_fwd` (MSA2).
  - **`FpsL2KMeansCompressor`**: Unbalanciertes Farthest-Point-Sampling (initialisiert vom Key mit maximaler L2-Norm) + Lloyd-L2-K-Means pro Block zum Erhalt von Ausreißer-Keys (MSA2 Appendix G / CSA).
  - **`HeavyKvCompressor`**: Heavy-Hitter-Key maximaler Norm, gemischt mit dem Fenstermittelwert über `residual_blend` (DeepSeek HCA).
- **`SparseAttentionVariant`, `SparseAttentionConfig`, `SparseAttentionBlock`** (`crates/synop-nn/src/sparse_attn.rs`): Einheitliches `Module + PortModule + SequenceMixer` für `Msa2`, `Dsa`, `Csa`, `Hca`, `Qsa` und `GatedMla` (SiLU-Ausgabegate `o_gate_proj`). Stellt Lookahead- und Distillations-Paketports `PORT_LOOKAHEAD_HIDDEN`, `PORT_PRECOMPUTED_TOPK`, `PORT_SELECTED_TOPK` und `PORT_AUX_KL_LOSS` sowie `compute_indexer_topk` und `forward_detailed` bereit.
- **`OffloadedKvPage`, `OffloadPrefetchStats`, `LookaheadPrefetchTicket`, `OffloadedSparseKvPrefetcher`** + Konstanten `MSA2_OFFLOAD_BLOCK_TOKENS` (`16`), `MSA2_OFFLOAD_HEAD_DIM` (`256`), `MSA2_OFFLOAD_PAGE_BYTES` (`4096`) (`crates/synop-serve/src/offload_kv.rs`): Host-RAM-Speicher für 4-KB-FP8-E4M3-Seiten (`quantize_from_f32` / `dequantize_to_f32`, skaliert durch `max_abs / 240.0`), begrenzter HBM-LRU-Cache, 2-Schichten-Lookahead `schedule_lookahead_prefetch` und Zero-D2H-D2D-Assemblierung über `consume_prefetched_blocks`.
- **`nsa_attention_fwd`, `dilated_sparse_attn_fwd`, `hca_attention_fwd`, `csa_attention_fwd`, `gdla_attention_fwd`** (`crates/synop-compute/src/ops.rs`): Direkte Schicht-1-CPU- + CUDA-Kernel für 3-Zweig-DeepSeek-NSA, dilatierte Attention im LongNet-Stil, Heavily/Compressed Sparse Attention (HCA/CSA) und Grouped Differential Latent Attention (GDLA).

---

### 3.2 Quantisierte & multimodale Video-Sparse-Attention (SageAttention, Radial Attention, SVG2)

#### Papierzitationen
- **SageAttention**: Jintao Zhang, Jia Wei, Pengle Zhang, Jun Zhu, Jianfei Chen. *"SageAttention: Accurate 8-Bit Attention for Plug-and-play Inference Acceleration"*. ICLR 2025. [`arXiv:2410.02367`](https://arxiv.org/abs/2410.02367)
- **SageAttention2**: Jintao Zhang, Haofeng Huang, Pengle Zhang, Jia Wei, Jun Zhu, Jianfei Chen. *"SageAttention2: Efficient Attention with Thorough Outlier Smoothing and Per-thread INT4 Quantization"*. ICML 2025. [`arXiv:2411.10958`](https://arxiv.org/abs/2411.10958)
- **Radial Attention**: Xingyang Li, Muyang Li, Tianle Cai, Haocheng Xi, Shuo Yang, Yujun Lin, et al. *"Radial Attention: O(n log n) Sparse Attention with Energy Decay for Long Video Generation"*. 2025. [`arXiv:2506.19852`](https://arxiv.org/abs/2506.19852)
- **Sparse VideoGen2 (SVG2)**: Shuo Yang, Haocheng Xi, Yilong Zhao, Muyang Li, Jintao Zhang, Han Cai, et al. *"Sparse VideoGen2: Accelerate Video Generation with Sparse Attention via Semantic-Aware Permutation"*. 2025. [`arXiv:2505.18875`](https://arxiv.org/abs/2505.18875)

#### Kernidee & mathematische Formulierung
- **SageAttention (Key-Ausreißerglättung + Block-INT8)**: Nutzt die Verschiebungsinvarianz von Softmax ($\operatorname{softmax}(q^\top (K - \mathbf{1}\bar{k}^\top)) = \operatorname{softmax}(q^\top K)$), indem vor der symmetrischen blockweisen INT8-Quantisierung ($\hat{Q}, \hat{K} \in [-127, 127]$) der kanalweise Key-Mittelwert $\bar{k}_d = \frac{1}{N}\sum_t K_{t,d}$ subtrahiert wird, um massive Kanalausreißer zu unterdrücken, während Softmax und Value-Akkumulation in hoher Präzision verbleiben.
- **Radial Attention ($O(N \log N)$ raumzeitlicher Energieabfall)**: Die Attention-Energie von Video-DiTs fällt geometrisch mit dem zeitlichen Abstand $\Delta t = |t_q - t_k|$ ab. Die Zuweisung der räumlichen Halbfensterbreite $b(\Delta t) = \max\!\left(1,\ \lfloor W_0 / 2^{\lfloor \log_2(\Delta t + 1) \rfloor} \rfloor\right)$ senkt die Komplexität von $O(N^2)$ auf $O(N \log N)$.
- **SVG2 (Semantikbewusste K-Means-Permutation)**: Anstatt Token anhand fester räumlicher Koordinaten zu maskieren (was Speicherzugriffe in verstreute Lesevorgänge fragmentiert), clustert SVG2 die Keys mittels Lloyd-K-Means, permutiert $(K, V)$ in zusammenhängende semantische Blöcke, routet Queries gegen Cluster-Zentroide (`top_k_clusters`), führt dichte Block-Attention aus und streut die Ausgaben zurück.

#### In SynOP implementierte Objekte (`synop-compute/src/multimodal_frontier_ops.rs`)
- **`sage_smooth_quant_attn`**: CPU- + CUDA-NVRTC-Kernel über `[B, H_q, N, D]` / `[B, H_kv, N, D]` (`H_q % H_kv == 0`) mit kanalweiser Key-Mittelwertsubtraktion, symmetrischer INT8-Quantisierung je `block_size` (`[-127, 127]`), dequantisiertem Integer-Skalarprodukt-Scoring, online-stabilisiertem Softmax und FP32-Value-Aggregation (mit optionaler `causal`-Maskierung).
- **`radial_spatiotemporal_attn`**: CPU- + CUDA-NVRTC-Kernel, der 3D-`(T, S)`-Sequenzen als `i = t * spatial_tokens + s` mit exaktem hierarchischem räumlichem Abfall `band(dt) = (base_band_width >> floor_log2(dt + 1)).max(1)` und optionaler `causal_temporal`-Zukunftsframe-Maskierung indiziert. Liefert `(out [B, H, N, D], active_density)`, wobei breite Einzelframe-Bänder exakt der dichten SDPA entsprechen.
- **`svg2_semantic_block_sparse_attn`**: CPU- + CUDA-NVRTC-Kernel, der deterministisches Lloyd-K-Means mit gestufter Initialisierung (`num_clusters`, `kmeans_iters`) pro `(batch, h_kv)`, zusammenhängende Cluster-Permutation, Zentroid-Scoring mit `top_k_clusters`-Auswahl (wobei stets das eigene Cluster jedes Queries erzwungen wird, um eine strikt positive Softmax-Normierung zu garantieren), block-dünnbesetzte Attention sowie inverse Rückstreuung ausführt. Liefert `(out, active_density)` und stellt für `top_k_clusters == num_clusters` exakt die dichte SDPA wieder her.

---

## Abschnitt 4: Long-Context-Serving-KV-Speicher, Präfixbäume, Pruning & Online-Quantisierung

### 4.1 PagedAttention (vLLM) & RadixAttention (SGLang)

#### Papierzitationen
- **PagedAttention (vLLM)**: Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica. *"Efficient Memory Management for Large Language Model Serving with PagedAttention"*. SOSP 2023. [`arXiv:2309.06180`](https://arxiv.org/abs/2309.06180)
- **RadixAttention (SGLang)**: Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, Ying Sheng. *"SGLang: Efficient Execution of Structured Language Model Programs"*. NeurIPS 2024. [`arXiv:2312.07104`](https://arxiv.org/abs/2312.07104)

#### Kernidee & mathematische Formulierung
- **PagedAttention**: Unterteilt den KV-Cache jeder Sequenz in logische Blöcke fester Größe von $B_{\text{tok}}$ Token, die über eine sequenzspezifische Blocktabelle $\pi_s[j] \in \{0, \dots, M-1\}$ auf nicht zusammenhängende physische Seiten abgebildet werden. Eliminiert interne wie externe Fragmentierung und ermöglicht Copy-on-Write (CoW) in $O(1)$ pro Seite für Beam Search und geteilte Präfixe.
- **RadixAttention**: Organisiert gecachte KV-Seiten in einem LRU-**Radix-Baum** mit Token-Seiten-Sequenzen als Schlüsseln und ermöglicht so automatische Präfix-Wiederverwendung über Multi-Turn-Chats, Agenten und Few-Shot-Prompts hinweg ohne erneuten Prefill.

#### In SynOP implementierte Objekte (`synop-compute/src/serving_attn.rs`, `synop-serve/src/core/kv/`, `synop-serve/src/core/prefix_radix.rs`)
- **`KvCacheStorageMode`** (`serving_attn.rs`): Speicherformat-Enum (`F32`, `Int8PerToken`, `Fp8E4M3PerToken`).
- **`PagedAttentionParams`** (`serving_attn.rs`): Decode-Konfiguration (`scale`, `num_splits`, `kv_mode`, `sliding_window`, `num_sink_tokens`, `logit_softcap`) mit `default_for_head_dim`.
- **`paged_kv_scatter` & `paged_attention_splitk`** (`serving_attn.rs`): Schicht-1-CPU- + CUDA-NVRTC-Kernel, die neue Token `[N, H_kv, D]` in physische `[num_blocks, block_size, H_kv, D]`-Slabs (mit fusionierter INT8-/FP8-Quantisierung) streuen und nicht zusammenhängendes Split-K-FlashDecoding mit Online-Softmax-LSE-Reduktion, GQA, Sliding Window, Sink-Sichtbarkeit (`t < num_sink_tokens || t >= ctx_len - window`), Softcap und On-the-Fly-Dequantisierung ausführen.
- **`PagedBlockId`, `PageLeaseKind`, `KvQuantKind`** (`core/kv/types.rs`): Fixed-Layout-POD-Identifikatoren — 4B `PagedBlockId(u32)`, 1B `PageLeaseKind` (`DmaRead`/`DmaWrite`/`HostSwapDma`) und 1B `KvQuantKind` (`UnquantizedDense`, `Fp8E4M3Fn`, `Fp8E5M2`, `Fp8E4M3Fnuz`, `Int4SymmetricGroup`, `Int4AsymmetricGroup`, `MlaCompressedLatent`, `TurboQuant3Bit`, `TurboQuant4Bit`).
- **`KvPageEntry` (16B), `KvRewindReceipt` (32B), `KvBlockQuantDesc` (48B), `SeqLayerReady` (64B)** (`core/kv/types.rs`): Zur Kompilierzeit auf Größe und Ausrichtung verifizierte reine C99-PODs. `KvBlockQuantDesc` berechnet exakte `block_bytes` für dichte F32- und TurboQuant-3/4-Bit-Layouts, erzeugt einen 32-Bit-FNV-1a-`quant_fingerprint()` zum Schutz vor präzisionsübergreifender Radix-Cache-Kontamination und prüft Hardware-Dtype-Kompatibilität über `resolve_dtype_for_profile`. `SeqLayerReady` bettet eine 24B-`HalEventToken`-DMA-Fence für latenzfreie Scheduler-Wakeups (`deliver_to`) ein.
- **`PagedKvPool`, `PagedBlockLease`, `PageLeaseGuard`** (`core/kv/pool.rs`): Physischer Seitenpool mit einem einzigen bitgepackten `AtomicU64`-Zustandswort pro Block (`[ref:24 | dma_pin:24 | gen:12 | flags:4]`). `PagedBlockLease` bietet RAII-referenzgezählte Eigentümerschaft, `clone_ref()` ($O(1)$-CoW) und `acquire_dma_pin()`. `PageLeaseGuard` versiegelt physische Seiten bis zum DMA-Abschluss (`dma_pin_cnt == 0`) gegen Präemption, Verdrängung und spekulatives UAF-Rewind.
- **`KvBlockTable` (`PagedKvBlockTable`) & `KvCacheManager`** (`core/kv/manager.rs`): Sequenzspezifische logisch-zu-physische Abbildung mit `attach_prefix_leases`, `cow_fork` und `truncate_to_tokens` (gibt ungepinnte Endseiten sofort frei und markiert DMA-gepinnte Seiten mit `FLAG_DEFERRED_RECLAIM`). `KvCacheManager` orchestriert Multi-Sequenz-Allokation, Reserve-Vorwärmung, OOM-Wiederherstellung (`OOM_PRIORITY = 48`, strikt sperrfreie Drops außerhalb von Locks), Fork-Epochen-Sicherheit (`ForkEpochStamp`) sowie Host-Swap-Out/In.
- **`RadixEdgeKey`** (`core/prefix_radix.rs`): Kollisionssicherer 4-Tupel-Isolationsschlüssel `(page_tokens, adapter_slot_id, mm_hash: ModalityHash, quant_fingerprint)` mit vorberechnetem 64-Bit-FNV-1a-Hash — verhindert strukturell LoRA-übergreifende, modalitätsübergreifende und präzisionsübergreifende KV-Cache-Kontamination.
- **`PrefixCacheMetrics` (64B POD), `RadixEvictionGuard`, `PrefixMatchResult`, `PrefixRadixCache`** (`core/prefix_radix.rs`): Arena-gestützter LRU-Radix-Präfix-Cache (`OOM_PRIORITY = 8`, wird in der OOM-Leiter zuerst freigegeben) mit `match_prefix_and_fork` ($O(1)$/Seite CoW + RAII-Zweig-Verdrängungssiegel), `insert_committed_prefix`, `release_sequence_prefix_refs` und DMA-Pin-sicherem `evict_lru_pages` (überspringt gepinnte Seiten und gibt Leases strikt außerhalb von Locks frei).

---

### 4.2 StreamingLLM, SnapKV, FastKV (TSP), DuoAttention & dynamische Quest-Block-Sparsity

#### Papierzitationen
- **StreamingLLM**: Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, Mike Lewis. *"Efficient Streaming Language Models with Attention Sinks"*. ICLR 2024. [`arXiv:2309.17453`](https://arxiv.org/abs/2309.17453)
- **SnapKV**: Yuhong Li, Yingbing Huang, Bowen Yang, Bharat Venkitesh, Acyr Locatelli, Hanchen Ye, Tianle Cai, Patrick Lewis, Deming Chen. *"SnapKV: LLM Knows What You are Looking for Before Generation"*. NeurIPS 2024. [`arXiv:2404.14469`](https://arxiv.org/abs/2404.14469)
- **FastKV (TSP)**: Dongwon Jo, Jiwon Song, Yulhwa Kim, Jae-Joon Kim. *"FastKV: KV Cache Compression for Fast Long-Context Processing with Token-Selective Propagation"*. ACL Findings 2025. [`arXiv:2502.01068`](https://arxiv.org/abs/2502.01068)
- **DuoAttention**: Guangxuan Xiao, Jiaming Tang, Jingwei Zuo, Junxian Guo, Shang Yang, Haotian Tang, Yao Fu, Song Han. *"DuoAttention: Efficient Long-Context LLM Inference with Retrieval and Streaming Heads"*. ICLR 2025. [`arXiv:2410.10819`](https://arxiv.org/abs/2410.10819)
- **Quest**: Jiaming Tang, Yilong Zhao, Kan Zhu, Guangxuan Xiao, Baris Kasikci, Song Han. *"Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference"*. ICML 2024. [`arXiv:2406.10774`](https://arxiv.org/abs/2406.10774)

#### Kernidee & mathematische Formulierung
- **StreamingLLM**: Behält $S_{\text{sink}}$ anfängliche Token (zur Absorption überschüssiger Softmax-Wahrscheinlichkeitsmasse) plus ein gleitendes Fenster aus $W$ aktuellen Token bei und hält den KV-Speicher über unendlich lange Generierungsströme hinweg bei $O(1)$.
- **SnapKV**: Nutzt das abschließende Beobachtungsfenster $W_{\text{obs}}$ des Prompts zur Bewertung historischer Token-Wichtigkeit $I_{h, j} = \frac{1}{W_{\text{obs}} g}\sum_{q \in W_{\text{obs}}}\sum_{h_q \in G(h)} \operatorname{softmax}(q_{h_q}^\top K_h / \sqrt{d})_j$, glättet $I_{h,\cdot}$ mittels 1D-Pooling (`Max` oder `Avg` mit Kernel $k$) zum Erhalt zusammenhängender semantischer Cluster, fixiert Sinks + Beobachtungsfenster und behält pro Head die Top-$K$ mittleren Token bei.
- **FastKV (TSP)**: Bewertet die Wichtigkeit in einer gewählten mittleren Schicht $\ell_{\text{TSP}}$ und propagiert nur einen Bruchteil $\rho_{\text{TSP}}$ der verborgenen Zustände in tiefere Schichten (reduziert Prefill-FLOPs), wodurch die Token-Propagation im Prefill sauber von den schichtweisen SnapKV-Decode-Retention-Budgets **entkoppelt** wird.
- **DuoAttention**: Trennt KV-Heads global in **Retrieval-Heads** (mit vollem oder SnapKV-budgetiertem KV) und **Streaming-Heads** (mit begrenztem Sink- + Fenster-KV) und ordnet Projektionsgewichte so um, dass beide Teilmengen ohne Gather-Overhead zusammenhängende Head-Slices belegen.
- **Quest**: Bewahrt sämtliche physischen KV-Blöcke verlustfrei auf, pflegt blockweise Koordinaten-Bounding-Boxes $(k_{\min}[b,h,d], k_{\max}[b,h,d])$ und bewertet jeden Kandidatenblock gegen den aktuellen Decode-Query anhand seiner exakten oberen Skalarprodukt-Schranke:

$$U_{b, h_{kv}} = \max_{h_q \in G(h_{kv})} \tau \sum_{d=0}^{D-1} \max\!\left(q_{h_q,d} \cdot k_{\min}[b,h_{kv},d],\ q_{h_q,d} \cdot k_{\max}[b,h_{kv},d]\right)$$

#### In SynOP implementierte Objekte (`synop-compute/src/kv_compress_ops.rs`, `serving_attn.rs`, `synop-serve/src/exec/composable_kv/`)
- **`KvPoolKind` & `ObsWindowSelectParams`** (`kv_compress_ops.rs`): 1D-Pooling-Enum (`Max`/`Avg`) und Auswahlparameter-Bündel (`obs_window`, `num_sink_tokens`, `kv_budget`, `pool_kernel`, `pool_kind`, `scale`, `logit_softcap`, `shared_across_heads`).
- **`obs_window_attn_scores`, `pool1d_importance_scores`, `select_obs_window_indices`, `gather_kv_by_head_indices`** (`kv_compress_ops.rs`): Vollständige Schicht-1-CPU- + CUDA-NVRTC-Pipeline zur Berechnung GQA-gemittelter kausaler Beobachtungsfenster-Attention-Scores `[H_kv, S]`, symmetrischen 1D-Poolings, streng aufsteigender deterministischer Auswahl beibehaltener Indizes (`[K]` geteilt oder `[H_kv, K]` pro Head) sowie dichter KV-Kompaktierung nach `[K, H_kv, D]`.
- **`compute_head_retrieval_scores`, `reorder_weight_rows_by_heads`, `reorder_weight_cols_by_heads`** (`kv_compress_ops.rs`): Schicht-1-DuoAttention-Kalibrierungsprimitiv zur Berechnung der Attention-Masse im mittleren Kontext `[H_kv]` ($S_{\text{sink}} \le t_k < t_q - W_{\text{recent}}$) sowie dtype-erhaltende (`F32`/`BF16`/`F16`) Head-Permutationshilfen für Gather-freie zusammenhängende Retrieval-/Streaming-Aufteilungen.
- **`paged_kv_block_minmax_reset`, `paged_kv_block_minmax_update`, `quest_block_sparse_scores`** (`kv_compress_ops.rs`): Lock-freie CUDA- (`atomicCAS`-Float-Min/Max) & CPU-Pflege physischer Block-Bounding-Boxes sowie exakter GQA-Oberschranken-Block-Scorer mit Rückgabe `[B, H_kv, max_blocks]` (`-1e30` außerhalb des Bereichs, `+1e30` für nicht indizierte Sentinels).
- **`attention_sink_decode` & `attention_sink_decode_ex`** (`serving_attn.rs`): Entkoppelter StreamingLLM-Decoder, der `flash_attn_varlen` getrennt über fixierten Sink-KV und Sliding-Window-KV ausführt und beide per exaktem `cascade_merge_lse` zusammenführt (mit optionalem `logit_softcap`).
- **`KvCompressionCodec`, `AttentionExecutionMode`, `RecurrentKvCacheMode`, `LayerKvConfig`, `ServingComboSpec`** (`composable_kv/spec.rs`): Orthogonale Kompositionsmatrix aus 5 Ausführungslayouts (`FlashAttention`, `PagedAttention`, `AttentionSink`, `PagedAttentionSink`, `CascadePrefixPaged`) und 8 Codecs (`F32`, `Int8PerToken`, `Fp8E4M3PerToken`, `TurboQuant2BitQjl`, `TurboQuant3BitFast`, `TurboQuant3BitQjl`, `TurboQuant4BitFast`, `TurboQuant4BitQjl`), ergänzt um `RecurrentKvCacheMode` (`PerLoop` vs. `LastLoop`) für Modelle mit rekursiver Tiefe sowie heterogene `LayerKvConfig` (`qk_head_dim != v_head_dim`, schichtspezifisches `sliding_window`, `logit_softcap`, `attn_scale`).
- **`BlockSparseConfig`, `KvScorePoolMode`, `SnapKvConfig`, `FastKvTspConfig`, `KvPruningPolicy`** (`composable_kv/policy.rs`): Validierte Konfigurations-Structs mit exakten Budget-Invarianten (`obs_window + num_sink_tokens <= kv_budget`, `target_tsp_len`, `effective_layer_prefill_kv_len`).
- **`DuoLayerHeadSpec`, `DuoHeadProfile`, `DuoSplitRuntime`** (`composable_kv/policy.rs`, `duo_cache.rs`): Globales schichtübergreifendes Retrieval-Head-Ranking (`from_scores`), GQA-Query-Head-Reihenfolge-Expansion (`q_head_order` / `inverse_q_head_order`), abhängigkeitsfreier JSON-Roundtrip (`to_json` / `from_json`) sowie zusammenhängende geteilte Sub-Cache-Laufzeit (`ret_cache` + `str_cache`, die `slice_dim` / `cat_dim` nur auf gemischten Schichten verwendet).
- **`ComposableKvCache`, `ComposableKvStats`, `OffloadedKvSequence`** (`composable_kv/cache.rs`): Einheitliche Schicht-5-Serving-KV-Fassade, die alle `ServingComboSpec`-Kombinationen, SnapKV-/FastKV-Prefill-Pruning, dynamisches Quest-Block-Sparse-Decoding (`set_block_sparse`), DuoAttention-Kalibrierungs-Taps (`start_duo_calibration` / `finish_duo_calibration`) und Split-Ausführung (`new_with_duo_profile`), Cascade-Präfix-Batching (`attend_cascade_prefix_batch`), spekulative Verifikation (`verify_layer_causal`) und Rollback (`rewind_sequence`), D2D-CoW-`fork_sequence` sowie Host-Präemption (`offload_sequence_to_host` / `restore_sequence_from_host`) integriert.

---

### 4.3 TurboQuant & erwartungstreue 1-Bit-QJL-Skalarprodukt-Residualkorrektur

#### Papierzitationen
- **QJL**: Amir Zandieh, Majid Daliri, Insu Han. *"QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead"*. AAAI 2025. [`arXiv:2406.03482`](https://arxiv.org/abs/2406.03482)
- **TurboQuant**: Amir Zandieh, Majid Daliri, Majid Hadian, Vahab Mirrokni. *"TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate"*. ICLR 2026. [`arXiv:2504.19874`](https://arxiv.org/abs/2504.19874)

#### Kernidee & mathematische Formulierung
Datenunabhängige Online-Vektorquantisierung macht Kalibrierungsdurchläufe sowie blockweise Min-/Max-Metadaten überflüssig:
1. **Orthogonale zufällige Vorkonditionierung**: Wendet eine orthogonale randomisierte Hadamard-Rotation $R = \frac{1}{\sqrt{D}} H_D D_{\text{sign}}$ ($O(D \log D)$ In-Register-Fast-Walsh-Hadamard-Transformation, exakt $R^\top R = I$) auf normierte Vektoren $u = x / \|x\|_2$ an, sodass die Koordinaten näherungsweise i.i.d. $\mathcal{N}(0, 1/D)$-verteilt sind.
2. **Stufe 1 — Optimale Lloyd-Max-Skalarquantisierung (PolarQuant)**: Quantisiert jede rotierte Koordinate von $u$ mithilfe exakter gaußscher Max-Lloyd-Zentroide (skaliert mit $1/\sqrt{D}$) auf 2, 3 oder 4 Bit und speichert lediglich die bitgepackten Codes sowie eine FP32-Norm $r = \|x\|_2$.
3. **Stufe 2 — Erwartungstreue 1-Bit-QJL-Skalarprodukt-Residualkorrektur**: Da MSE-optimale Quantisierer auf Keys einen Skalarprodukt-Bias einführen, wird das Einheitskugel-Residuum $e = u - \hat{u}$ durch eine unabhängige randomisierte Transformation $S$ projiziert; gespeichert werden $\gamma = \|e\|_2$ und 1-Bit-Vorzeichen $z = \operatorname{sign}(S e) \in \{\pm 1\}^D$. Der Skalarprodukt-Schätzer $\hat{y} = r \left(\langle R q, \hat{u} \rangle + \gamma \sqrt{\frac{\pi}{2}}\frac{1}{D}\langle S q, z \rangle\right)$ ist **strikt erwartungstreu** ($\mathbb{E}[\hat{y}] = \langle q, x \rangle$).
4. **Decoding ohne inverse Rotation pro Seite**: Da $R$ orthogonal ist, gelten $\langle q, k \rangle = \langle R_k q, R_k k \rangle$ und $\sum_j p_j v_j = R_v^\top \left(\sum_j p_j (R_v v_j)\right)$: Jeder Query wird genau einmal rotiert, alle K/V-Seiten werden direkt im rotierten Raum bewertet und akkumuliert, und eine einzige inverse Transformation $R_v^\top$ läuft auf dem endgültigen reduzierten Ergebnis.

#### In SynOP implementierte Objekte (`synop-compute/src/turboquant.rs`)
- **`TurboQuantBits`**: `#[repr(u8)]`-Enum (`Bits2 = 2`, `Bits3 = 3`, `Bits4 = 4`) mit `from_u8`, `bits()` und `packed_bytes(head_dim)`.
- **`TurboQuantConfig`**: Schichtspezifische Quantisierungskonfiguration (`bits_k`, `bits_v`, `enable_qjl_k`, deterministische SplitMix64-Seeds `seed_k`, `seed_v`, `seed_qjl`) mit benannten Voreinstellungen `balanced_3bit_qjl`, `fast_3bit`, `ultra_2bit_qjl`, `high_4bit`, `for_layer` sowie exaktem `effective_bits_per_elem` und `compression_ratio_vs_bf16`.
- **`LLOYD_MAX_2BIT`, `LLOYD_MAX_2BIT_THRESH`, `LLOYD_MAX_3BIT`, `LLOYD_MAX_3BIT_THRESH`, `LLOYD_MAX_4BIT`, `LLOYD_MAX_4BIT_THRESH`**: Exakte vorberechnete gaußsche Max-Lloyd-`N(0, 1)`-Zentroide und Entscheidungsschwellen (4, 8 und 16 Stufen).
- **`validate_turboquant_head_dim`**: Erzwingt eine Zweierpotenz für `head_dim` in `[16, 512]`, wie sie für In-Register-WHT-Butterfly-Stufen erforderlich ist.
- **`TurboQuantPagedKvBuffers`**: Physischer gepagter Pool mit `k_packed`, `v_packed` (`U8`), `k_norms`, `v_norms` (`F32`) sowie optionalem `k_qjl_signs` (`[B_phys, blk, H_kv, D/8]` `U8`) & `k_qjl_gammas` (`F32`), samt `allocate` und `total_bytes`.
- **`turboquant_paged_kv_scatter`, `turboquant_paged_attention_splitk`, `turboquant_dequantize_slots`**: CPU- + CUDA-NVRTC-Kernel für On-the-Fly-WHT-Rotation + Lloyd-Max + QJL-Scatter in physische Seiten, Split-K-FlashDecoding ohne pro-Seiten-Rückrotation über gepackte Seiten sowie exakte Slot-Dequantisierung.
- **`TurboQuantCompressedTensor`, `turboquant_quantize_kv`, `turboquant_dequantize_kv`**: Layout-agnostische zusammenhängende komprimierte KV-Repräsentation (`packed`, `norms`, optional `qjl_signs`/`qjl_gammas`), die über Zero-Copy-1-Block-Reshape (`as_single_block_k_v`) exakt dieselben WHT- + Lloyd-Max- + QJL-Kernel nutzt.
- **`turboquant_flash_attention`, `turboquant_flash_attention_ex`, `turboquant_sink_attention`, `turboquant_sink_attention_ex`**: Zusammenhängende TurboQuant-FlashAttention ohne Zwischen-Rückrotation (mit `sliding_window` und `logit_softcap`) sowie hybrides StreamingLLM Attention Sink × TurboQuant (behält Sink-Token exakt in FP32 bei, komprimiert das Sliding Window mit TurboQuant und führt beide über `cascade_merge_lse` zusammen).

---

## Abschnitt 5: Lineare Attention, Zustandsraummodelle, Delta-Regel-RNNs & Test-Time-Speicher

### 5.1 Lineare Attention, RetNet, GLA & MiniMax-01 Lightning Attention (additiver & gegateter Zerfall)

#### Papierzitationen
- **Linear Attention**: Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, François Fleuret. *"Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention"*. ICML 2020. [`arXiv:2006.16236`](https://arxiv.org/abs/2006.16236)
- **RetNet**: Yutao Sun, Li Dong, Shaohan Huang, Shuming Ma, Yuqing Xia, Jilong Xue, Jianyong Wang, Furu Wei. *"Retentive Network: A Successor to Transformer for Large Language Models"*. 2023. [`arXiv:2307.08621`](https://arxiv.org/abs/2307.08621)
- **Gated Linear Attention (GLA)**: Songlin Yang, Bailin Wang, Yikang Shen, Rameswar Panda, Yoon Kim. *"Gated Linear Attention Transformers with Hardware-Efficient Training"*. ICML 2024. [`arXiv:2312.06635`](https://arxiv.org/abs/2312.06635)
- **MiniMax-01 Lightning Attention**: MiniMax. *"MiniMax-01: Scaling Foundation Models with Lightning Attention"*. 2025. [`arXiv:2501.08313`](https://arxiv.org/abs/2501.08313)

#### Kernidee & mathematische Formulierung
Der Verzicht auf Softmax legt die Assoziativität der Matrixmultiplikation frei und komprimiert die Historie in einen Matrixzustand fester Größe $S_t \in \mathbb{R}^{D_k \times D_v}$ mit $O(T)$ Laufzeit und $O(1)$ Inferenzspeicher:

$$S_t = \operatorname{Diag}(\alpha_t)\, S_{t-1} + \beta_t\, k_t v_t^\top, \qquad y_t = S_t^\top q_t$$

- **StandardLinear**: Kernel-Feature-Map $\phi(x) = \operatorname{ELU}(x) + 1$, $\alpha_t = \mathbf{1}$, $\beta_t = 1$.
- **RetNet**: Fester multiskaliger geometrischer Zerfall pro Head $\gamma_h = 1 - 2^{-5 - h}$, $\beta_t = 1$.
- **GLA**: Datenabhängiges kanalweises Vergessens-Gate $\alpha_t = \sigma(W_\alpha x_t) \in (0, 1)^{D_k}$ mit gegateter RMSNorm-Ausgabe.
- **Lightning Attention**: Tiefen- und headskalierter fester exponentieller Steigungszerfall $\gamma_{l,h} = \exp\!\left(-2^{-8(h+1)/H}\cdot\max(1 - l/L, 0.1)\right)$ gepaart mit SiLU-aktivierten Q/K/V und gegatetem RMSNorm-Readout in hybriden Linear+GQA-Stacks.

#### In SynOP implementierte Objekte (`synop-nn/src/linear_attn/`, `synop-compute/src/specialized_ops.rs`, `SynOP-Serve/src/models/hybrid_sequence.rs`)
- **`LinearAttnRecurrenceMode`** (`crates/synop-compute/src/specialized_ops.rs`): Enum zur Trennung von `Additive` ($S_t = \operatorname{Diag}(\alpha_t)S_{t-1} + \beta_t k_t v_t^\top$) und `GatedDelta` ($S_{\text{dec}} = \operatorname{Diag}(\alpha_t)S_{t-1},\ u_t = S_{\text{dec}}^\top k_{\text{erase},t},\ S_t = S_{\text{dec}} + \beta_t k_t(v_t - u_t)^\top$).
- **`linear_attention_recurrence`** (`crates/synop-compute/src/specialized_ops.rs`): Einheitlicher Schicht-1-CPU- + CUDA-NVRTC-Kernel (`synop_s_linear_attn_fwd`) über `q/k [B, H, T, D_k]` (`1 <= D_k <= 256`), optional entkoppeltes `k_erase`, `v [B, H, T, D_v]`, skalaren `[B, H, T, 1]` oder vektoriellen `[B, H, T, D_k]` Zerfall `alpha`, `beta [B, H, T]` sowie optionales `init_state [B, H, D_k, D_v]`, mit Rückgabe `(y, final_state)`.
- **`LinearAttentionVariant`** (`crates/synop-nn/src/linear_attn/mixer.rs`): 8-Varianten-Enum, das `StandardLinear`, `RetNet`, `Gla`, `Mamba2Ssd`, `DeltaNet`, `Gdn`, `Gdn2` und `Kda` vereint.
- **`SequenceMixerKind` & `SequenceMixer`** (`crates/synop-nn/src/linear_attn/mixer.rs`): Dyn-kompatibles Klassenäquivalenz-SPI (`mixer_kind`, `d_model`, `is_recurrent_o1`, `recurrent_state_shape`, `forward_sequence_with_state`), einheitlich implementiert durch `UniversalAttention`, `LinearAttention`, `SsmBlock` und `SparseAttentionBlock`.
- **`LinearAttentionConfig` & `LinearAttention`** (`crates/synop-nn/src/linear_attn/layer.rs`): Schicht-3-Modul mit `Module + PortModule + SequenceMixer` (samt `PORT_STATE_IN` / `PORT_STATE_OUT` und vollständigem `ParamOverlay`), das variantenspezifische Projektionen (`wq`, `wk`, optional `wk_erase`, `wv`, optionales Niedrigrang-`w_alpha_in`/`w_alpha_out`, optional `w_beta`, optional `w_g_in`/`w_g_out`, `out_norm`, `wo`), Device-residente L2-QK-Normalisierung (`eps=1e-6`) und `exp(-softplus(x))`-Clamping besitzt.
- **`HybridSequenceBlock`** (`crates/synop-nn/src/linear_attn/mixer.rs`): Polymorpher Transformer-/Hybrid-Block mit `norm1`, `mixer: Arc<dyn SequenceMixer>`, `norm2` und SwiGLU-FFN (`w_gate`, `w_up`, `w_down`), der beliebige Hybridverhältnisse (z. B. 3:1 GDN:GQA, 3:1 KDA:MLA, Jamba/Zamba) über eine einzige `PortModule`-Schnittstelle ermöglicht.
- **`LightningLinearLayer`** (`SynOP-Serve/src/models/hybrid_sequence.rs`): Produktive MiniMax-01/M1-Schicht mit `q_proj`, `k_proj`, `v_proj`, `g_proj`, `o_proj`, `norm_w` und tiefenskaliertem `head_decay [num_heads]`, die rekurrente Updates mit $O(1)$-Zustandsübertrag dispatcht.

---

### 5.2 Mamba (S6) & Mamba-2 State Space Duality (SSD)

#### Papierzitationen
- **Mamba (S6)**: Albert Gu, Tri Dao. *"Mamba: Linear-Time Sequence Modeling with Selective State Spaces"*. COLM 2024. [`arXiv:2312.00752`](https://arxiv.org/abs/2312.00752)
- **Mamba-2 (SSD)**: Tri Dao, Albert Gu. *"Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality"*. ICML 2024. [`arXiv:2405.21060`](https://arxiv.org/abs/2405.21060)

#### Kernidee & mathematische Formulierung
- **Mamba (Selektives SSM / S6)**: Ersetzt zeitinvariante LTI-SSM-Parameter durch eingabeabhängige Projektionen $(\Delta_t, B_t, C_t)$, diskretisiert per Zero-Order-Hold $\bar{A}_t = \exp(\Delta_t A)$, $\bar{B}_t = \Delta_t B_t$ zur selektiven Rekurrenz $h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t$, $y_t = C_t^\top h_t + D x_t$, vorangestellt von einer kurzen kausalen tiefenweisen `Conv1d + SiLU` und gefolgt von multiplikativem SiLU-Gating.
- **Mamba-2 (State Space Duality)**: Zeigt, dass skalar-identische strukturierte SSMs ($A_t = a_t I$) dual zu maskierter linearer Attention über $N$-semiseparable Matrizen sind, was blockweise Tensor-Core-Matrixmultiplikationen sowie die direkte Ausführung über die einheitliche additive lineare Attention-Rekurrenz (`alpha = exp(-softplus(g))`, `beta = softplus(dt)`) ermöglicht.

#### In SynOP implementierte Objekte (`synop-compute`, `synop-nn`, `synop-serve`, `SynOP-Serve`)
- **`ssm_scan` & `ssm_scan_bwd`** (`crates/synop-compute/src/specialized_ops.rs`): Allgemeiner CPU- + CUDA-Selective-Scan (`n_state <= 32`) mit Rückgabe `(y, h_states)` und analytischem Backward `(dx, da, db, dc)`, integriert in `synop-math::Tape`.
- **`mamba1_s6_fwd`, `mamba2_ssd_fwd`, `mamba3_fwd`, `s4_fwd`, `lmu_fwd`, `hippo_matrix`** (`crates/synop-compute/src/ops.rs`): Dedizierte Schicht-1-CPU- + CUDA-Kernel für Mamba-1 S6 (`N <= 64`, optionales `d_skip` & `z_gate`), Mamba-2 SSD (`N <= 256`, Rückgabe `(out, final_state)`), Mamba-3 (5D-MIMO exponentiell-trapezförmig + komplexer RoPE-Zustand), komplexe diagonale globale S4-FFT-Faltung (`cuFFT` auf CUDA), Legendre Memory Unit (`lmu_fwd`) sowie HiPPO-Zustandsmatrixkonstruktion (`"legs"`/`"legt"`).
- **`causal_conv1d_silu`** (`crates/synop-compute/src/hybrid_ops.rs`): Einheitlicher tiefenweiser kausaler Conv1d-+SiLU-Kernel für Prefill / Chunked-Prefill / $O(1)$-Decode (`x [B, C, S]`, `weight [C, K]` oder `[C, 1, K]`, `K >= 2`), der den `[B, C, K-1]`-Ringpuffer `conv_state` direkt In-Place auf CPU & CUDA NVRTC aktualisiert.
- **`SsmBlock`** (`crates/synop-nn/src/specialized.rs` & `linear_attn/mixer.rs`): Schicht-3-Modul für selektive SSMs (`w_a`, `w_b`, `w_c`, `w_out`), das `Module + UnaryModule + PortModule + SequenceMixer` (`SequenceMixerKind::StateSpaceModel`, `is_recurrent_o1() == true`) implementiert.
- **`parallel_associative_scan` & `parallel_associative_scan_bwd`** (`crates/synop-compute/src/special_domain_ops/scan_ttt.rs`): Arbeitseffizienter baumparalleler Blelloch-Präfix-Scan für allgemeine lineare Rekurrenzen $h_t = a_t h_{t-1} + b_t$ mit dem assoziativen Operator $(a_2, b_2) \circ (a_1, b_1) = (a_2 a_1,\ a_2 b_1 + b_2)$ auf CPU und CUDA NVRTC (`synop_parallel_assoc_scan_f32`), samt exaktem Reverse-Mode-Backward.

---

### 5.3 DeltaNet, Gated DeltaNet (GDN), DeltaProduct, Kimi Delta Attention (KDA) & RWKV-7 "Goose"

#### Papierzitationen
- **DeltaNet**: Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, Yoon Kim. *"Parallelizing Linear Transformers with the Delta Rule over Sequence Length"*. NeurIPS 2024. [`arXiv:2406.06484`](https://arxiv.org/abs/2406.06484)
- **Gated DeltaNet (GDN)**: Songlin Yang, Jan Kautz, Ali Hatamizadeh. *"Gated Delta Networks: Improving Mamba2 with Delta Rule"*. ICLR 2025. [`arXiv:2412.06464`](https://arxiv.org/abs/2412.06464)
- **DeltaProduct**: Julien Siems, Timur Carstensen, Arber Zela, Frank Hutter, Massimiliano Pontil, Riccardo Grazzi. *"DeltaProduct: Increasing the Expressivity of DeltaNet Through Products of Householders"*. 2025. [`arXiv:2502.10297`](https://arxiv.org/abs/2502.10297)
- **Kimi Linear / Kimi Delta Attention (KDA)**: Kimi Team (Moonshot AI). *"Kimi Linear: An Expressive, Efficient Attention Architecture"*. 2025. [`arXiv:2510.26692`](https://arxiv.org/abs/2510.26692)
- **RWKV**: Bo Peng, Eric Alcaide, Quentin Anthony, Alon Albalak, Samuel Arcadinho, Stella Biderman, et al. *"RWKV: Reinventing RNNs for the Transformer Era"*. EMNLP 2023. [`arXiv:2305.13048`](https://arxiv.org/abs/2305.13048)
- **RWKV-7 "Goose"**: Bo Peng, Ruichong Zhang, Daniel Goldstein, Eric Alcaide, Haowen Hou, Janna Lu, et al. *"RWKV-7 "Goose" with Expressive Dynamic State Evolution"*. 2025. [`arXiv:2503.14456`](https://arxiv.org/abs/2503.14456)

#### Kernidee & mathematische Formulierung
Additive lineare Attention leidet unter Interferenz im Assoziativspeicher, da sich neue Key-Value-Paare einfach auf $S_t$ aufaddieren. **Lineare Delta-Regel-RNNs** führen gezielte Löschungen und fehlergetriebene Speicheraktualisierungen über verallgemeinerte Householder-Übergänge aus:

$$S_{\text{dec}} = \operatorname{Diag}(\alpha_t)\, S_{t-1}, \qquad S_t = S_{\text{dec}}\!\left(I - \beta_t k_{\text{erase},t} k_t^\top\right) + \beta_t v_t k_t^\top = S_{\text{dec}} + \beta_t \left(v_t - S_{\text{dec}}^\top k_{\text{erase},t}\right) k_t^\top$$

- **DeltaNet**: $\alpha_t = 1$, $k_{\text{erase}} = k$ (L2-normiert), $\beta_t \in (0, 2)$, was vollständige Spiegelungen ($\beta = 2$) und exakte Löschungen ($\beta = 1$) erlaubt.
- **Gated DeltaNet (GDN)**: Kombiniert Mamba-2s skalares Head-Vergessens-Gate $g_t = -\exp(A_{\log})\,\operatorname{softplus}(a_t + \text{dt\_bias})$, $\alpha_t = \exp(g_t)$ mit der Delta-Regel und Grouped-Value Attention ($H_v / H_k$).
- **DeltaProduct**: Wendet pro Token $n_h \ge 1$ sequenzielle Rang-1-Householder-Mikroschritte ($H_t = \prod_{j=1}^{n_h} (I - \beta_{t,j} \hat{k}_{t,j}\hat{k}_{t,j}^\top)$) mit optionalen negativen Eigenwerten (`allow_neg_eigval => beta = 2 * sigmoid(b)`) an und überwindet damit die $\mathsf{TC}^0$-Grenzen der Zustandsverfolgung.
- **Kimi Delta Attention (KDA)**: Führt feingranularen Niedrigrang-Zerfall pro Kanal $\alpha_t = \exp(-\operatorname{softplus}(W_b\,\operatorname{SiLU}(W_a x_t))) \in (0,1)^{D_k}$, $\beta_t \in (0, 1)$, L2-normierte Q/K und Niedrigrang-SiLU-Ausgabegating im Verhältnis 3:1 gepaart mit MLA ein.
- **RWKV-7 "Goose" & GDN-2**: Verallgemeinert den Delta-Übergang mit kanalweisem Zerfall sowie entkoppelten Lösch- und Ersetzungs-Keys ($k_{\text{erase},t} \neq k_t$) und erkennt nachweislich alle regulären Sprachen in $O(1)$ Speicher pro Schritt.

#### In SynOP implementierte Objekte (`synop-compute`, `synop-nn`, `synop-serve`, `SynOP-Serve`)
- **`gated_deltanet_recurrence`** (`crates/synop-compute/src/hybrid_ops.rs`): Exakter CPU- + CUDA-NVRTC-Kernel für Gated DeltaNet mit GVA-Unterstützung (`H_v % H_k == 0`), fusionierter L2-Normalisierung (`eps = 1e-6`), `q / sqrt(D_k)`, $g = -\exp(a_{\log})\operatorname{softplus}(a + \text{dt\_bias})$, $\beta = \sigma(b)$ und In-Place-FP32-Zustandsaktualisierung `[B, H_v, D_k, D_v]`.
- **`gated_deltaproduct_recurrence`** (`crates/synop-compute/src/hybrid_ops.rs`): Exakter CPU- + CUDA-NVRTC-Householder-Produkt-Kernel, der `n_h >= 1` Mikroschritte pro Token über 5D-`k [B, S, n_h, H_k, D_k]` und `v [B, S, n_h, H_v, D_v]`, `allow_neg_eigval` (`beta = 2 * sigmoid(b)` vs. `sigmoid(b)`), GVA und In-Place-FP32-Zustand `[B, H_v, D_k, D_v]` ausführt.
- **`adaptive_delta_state_update`** (`crates/synop-compute/src/hybrid_ops.rs`): Fusionierter CPU- + CUDA-Kernel zur Berechnung von $\text{state} + \sigma(\text{gate\_logits}) \cdot \operatorname{softplus}(\text{base\_alpha\_raw}) \cdot (\text{proposal} - \text{state})$ mit numerisch geclamptem Softplus für Looped-/Adaptive-Delta-Zustände.
- **`delta_seq_fwd` & `gdp_fwd`** (`crates/synop-compute/src/ops.rs`): Allgemeine Schicht-1-Dispatcher für `DeltaSeqMode` (`GLA`, `GatedDeltaNet`, `KDA`, `ComplexKDA`, `SolarDelta`, `Muir`) sowie Rang-$n_h$-`gdp_fwd`.
- **`LinearAttentionVariant::{DeltaNet, Gdn, Gdn2, Kda}`** (`crates/synop-nn/src/linear_attn/`): Konkrete Schicht-3-Konfigurationen, die L2-QK-Norm, entkoppeltes `wk_erase` (`Gdn2` / RWKV-7), Niedrigrang-`w_alpha_in -> w_alpha_out` und `w_g_in -> w_g_out` (`Kda`) sowie `beta`-Skalierung direkt auf `linear_attention_recurrence(GatedDelta)` verdrahten.
- **`PureRecurrentVariant` & `PureRecurrentConfig`** (`SynOP-Serve/src/models/pure_recurrent.rs`): KV-Cache-freie Serving-Modellfamilie über alle 8 rein rekurrenten Varianten (`Mamba1`, `Mamba2`, `Rwkv`, `Rwkv6`, `Rwkv7`, `Gla`, `RetNet`, `DeltaNet`) mit Token-Shift-WKV / entkoppelten RWKV-7-Goose-Keys und `ReLU^2`-ChannelMix.
- **`RecurrentLayerState`, `RecurrentSeqSnapshot`, `OffloadedRecurrentSequence`, `RecurrentStatePool`** (`crates/synop-serve/src/exec/composable_kv/recurrent_pool.rs`): Modellagnostischer Schicht-5-$O(1)$-Zustandspool zur Verwaltung schichtweiser `conv_state [1, conv_dim, conv_window]` und `rec_state [1, num_v_heads, head_k_dim, head_v_dim]` mit streamgeordnetem CoW-`snapshot`/`restore` (für Rollback bei spekulativem Decoding) sowie transaktionaler D2H/H2D-Präemption (`offload_sequence_to_host` / `restore_sequence_from_host`).
- **`RecurrentStateKind`, `StateSlotHandle` (16B POD), `StateSnapshotToken` (32B POD), `HybridSequenceState`, `PagedStatePool`** (`crates/synop-serve/src/core/state_and_online.rs`): Kern-Schicht-5-CoW-Zustandspool mit ABA-Generationenschutz rund um Schicht-4-`ModelStateSlot` über `SsmMambaSsd`, `LinearAttnFastWeight`, `RnnLstmGru`, `SpikingLifAlif`, `HybridKvPlusSsm` und `HybridKvPlusSnn` mit $O(1)$-`Arc`-CoW-Snapshots (`0B` HBM-Kopie).

---

### 5.4 Test-Time Training (TTT-Linear) & Titans-Fast-Weight-Neuronaler-Speicher

#### Papierzitationen
- **TTT**: Yu Sun, Xinhao Li, Karan Dalal, Jiarui Xu, Arjun Vikram, Genghan Zhang, Yann Dubois, Xinlei Chen, Xiaolong Wang, Sanmi Koyejo, Tatsunori Hashimoto, Carlos Guestrin. *"Learning to (Learn at Test Time): RNNs with Expressive Hidden States"*. ICML 2025. [`arXiv:2407.04620`](https://arxiv.org/abs/2407.04620)
- **Titans**: Ali Behrouz, Peilin Zhong, Vahab Mirrokni. *"Titans: Learning to Memorize at Test Time"*. NeurIPS 2025. [`arXiv:2501.00663`](https://arxiv.org/abs/2501.00663)

#### Kernidee & mathematische Formulierung
Anstatt den Kontext in einen festen linearen Vektor oder eine Außenproduktmatrix zu komprimieren, behandeln TTT und Titans den rekurrenten verborgenen Zustand selbst als **schnelle neuronale Netzwerkgewichte (Fast Weights)** $(W_t, b_t)$, die zur Inferenzzeit On-the-Fly mittels selbstüberwachtem Mini-Batch-Gradientenabstieg zur Minimierung des Rekonstruktionsfehlers $\ell(W, b; x_k, x_v) = \frac{1}{2}\|x_k W + b - x_v\|_2^2$ aktualisiert werden:

$$W_{\text{next}} = W_{\text{fast}} - \frac{1}{M}\sum_{r=1}^{M} \eta_r\, x_{k,r}^\top \!\left(x_{k,r} W_{\text{fast}} + b_{\text{fast}} - x_{v,r}\right), \qquad b_{\text{next}} = b_{\text{fast}} - \frac{1}{M}\sum_{r=1}^{M} \eta_r \!\left(x_{k,r} W_{\text{fast}} + b_{\text{fast}} - x_{v,r}\right)$$

$$y_r = x_{q,r} + \operatorname{LayerNorm}\!\left(x_{q,r} W_{\text{next}} + b_{\text{next}}\right)$$

#### In SynOP implementierte Objekte (`synop-compute`, `synop-nn`)
- **`ttt_linear_inner_step`** (`crates/synop-compute/src/special_domain_ops/scan_ttt.rs`): Schicht-1-CPU- + fusioniertes CUDA-NVRTC (`synop_ttt_fast_weight_update_f32` + `synop_ttt_query_ln_residual_f32`), das einen Mini-Batch-(`[M, D]`)-Inner-Loop-SGD-Schritt auf `(w_fast [D, D], b_fast [D])` mit tokenweisen adaptiven Lernraten `eta [M]` gefolgt von einem LayerNorm-Residual-Query-Readout ausführt und `(output, w_fast_next, b_fast_next)` zurückgibt.
- **`TttLinearBlock`** (`crates/synop-nn/src/scientific.rs`): Schicht-3-`Module + PortModule` mit `wk`, `wv`, `wq`, `w_lr` (erzeugt pro Token $\eta_t = \text{base\_lr} \cdot \sigma(\text{lr\_logits}_t)$), `wo`, meta-gelernten initialen Fast Weights `w_fast_init [D, D]` und `b_fast_init [D]` sowie `norm: RmsNorm`. `forward_adapt_with_overlay` zerlegt `[seq_len, hidden_size]` in `mini_batch_size`-Fenster, adaptiert `(w_fast, b_fast)` iterativ über `ttt_linear_inner_step` und liefert `(residual_out, final_w_fast, final_b_fast)`.

---

## Abschnitt 6: Residual-Highways, bedingter Speicher & dynamisches Chunking

### 6.1 Hyper-Connections (HC), Birkhoff-Mannigfaltigkeits-mHC, Raon-mHC, Gated Residual & Attention Residuals (AttnRes)

#### Papierzitationen
- **Hyper-Connections (HC)**: Defa Zhu, Hongzhi Huang, Zihao Huang, Yutao Zeng, Yunyao Mao, Banggu Wu, Qiyang Min, Xun Zhou (ByteDance Seed). *"Hyper-Connections"*. ICLR 2025. [`arXiv:2409.19606`](https://arxiv.org/abs/2409.19606)
- **Manifold-Constrained Hyper-Connections (mHC)**: DeepSeek-AI. *"mHC: Manifold-Constrained Hyper-Connections"*. 2025. [`arXiv:2512.24880`](https://arxiv.org/abs/2512.24880)
- **KRAFTON Raon-mHC**: KRAFTON AI. *"Raon-1 / Raon-mHC Closed-Form Helmert-Radial Birkhoff Parameterization"*. Offizielle Open-Veröffentlichung. [`github.com/krafton-ai/Raon-1-mini`](https://github.com/krafton-ai/Raon-1-mini) · [`huggingface.co/KRAFTON/Raon-1-mini`](https://huggingface.co/KRAFTON/Raon-1-mini)
- **Attention Residuals (AttnRes)**: Kimi Team (Moonshot AI). *"Attention Residuals"*. 2026. [`arXiv:2603.15031`](https://arxiv.org/abs/2603.15031)

#### Kernidee & mathematische Formulierung
- **Hyper-Connections**: Erweitert den einzelnen Residual-Strom $x \in \mathbb{R}^{D}$ auf $n$ parallele Zweige $X \in \mathbb{R}^{n \times D}$ mit gelernter Vor-Reduktion $\alpha_{\text{pre}}$, zweigübergreifender Mischmatrix $H \in \mathbb{R}^{n \times n}$ und Nach-Injektionsgewichten $\beta_{\text{post}}$:

$$u = \sum_{j=1}^n \alpha_{\text{pre}, j} X_j, \qquad X'_i = \sum_{j=1}^n H_{ij} X_j + \beta_{\text{post}, i}\, F(u)$$

- **mHC (Birkhoff-Polytop-Nebenbedingung)**: Ein unbeschränktes $H$ bricht die Identitätserhaltung und lässt Signalnormen über die Tiefe hinweg explodieren. Die Beschränkung $H \in \mathcal{B}_n$ (doppelt stochastisch: $H_{ij} \ge 0$, $H \mathbf{1} = \mathbf{1}$, $\mathbf{1}^\top H = \mathbf{1}^\top$) garantiert die Spektralnorm $\|H\|_2 \le 1$ sowie exakte konvexe Erhaltung:
  - **DeepSeek-V4 Sinkhorn-Knopp**: Alternierende Zeilen-/Spaltennormalisierungen von $\exp(M - \max M)$ über $K$ Iterationen.
  - **KRAFTON Raon Helmert-Radial (exakte geschlossene Form ohne Iterationen)**: Konstruiert die $(n \times (n-1))$-orthogonale **Helmert-Basis** $Q$ ($Q^\top \mathbf{1} = 0$, $Q^\top Q = I_{n-1}$), bildet unbeschränktes $Z \in \mathbb{R}^{(n-1)\times(n-1)}$ auf eine exakte Nullsummen-Störung $E = Q Z Q^\top$ ab, schrumpft radial um das strikt positive innere Zentrum $B = \frac{1}{2}(I + \frac{1}{n}\mathbf{1}\mathbf{1}^\top)$ mit $\rho = \max(0, \max_{i,j} -E_{ij}/B_{ij})$ zu $\Phi = B + \frac{E}{1+\rho} \in \mathcal{B}_n$ und mischt mit der Identität $H = (1 - \gamma)I + \gamma\Phi$, $\gamma = \sigma(\eta)$.
- **Attention Residuals (Full & Block AttnRes)**: Beseitigt PreNorm-Verdünnung, indem uniforme $+1$-Tiefenakkumulation durch tiefenweise Softmax-Attention über vorherige Schicht-/Block-Zusammenfassungen $\{v_i\}$ mittels einer gelernten Pseudo-Query $w_l \in \mathbb{R}^D$ ersetzt wird:

$$h_l = \sum_i \operatorname{softmax}_i\!\left(\frac{\langle w_l,\ \operatorname{RMSNorm}(v_i)\rangle}{\sqrt{D}}\right) v_i$$

  Block AttnRes versiegelt laufende Summen alle $B_{\text{blk}}$ Schichten und begrenzt den Tiefenspeicher auf $O(N_{\text{blocks}})$ statt $O(L)$.

#### In SynOP implementierte Objekte (`synop-compute/src/frontier_ops.rs`, `synop-nn/src/connections.rs`)
- **`mhc_branch_mix_fwd`** (`crates/synop-compute/src/frontier_ops.rs`): Fusionierter CPU- + CUDA-NVRTC-Kernel (`synop_mhc_branch_mix_fwd`), der `out[t, i, d] = sum_j H[i, j] * streams[t, j, d] + beta_post[i] * sub_out[t, d]` über `[N, n_branches, D]` ohne Host-Roundtrips ausführt.
- **`ResidualStreamState`** (`crates/synop-nn/src/connections.rs`): Getaggter Zustandscontainer für `Single(DenseTensor)`, `MultiBranch { streams, batch, seq_len, num_branches, d_model }` (Device-initialisiert über `init_multi_branch` / `multi_branch_init_fwd`) sowie `DepthHistory { current, block_summaries, partial_block, layers_in_current_block, block_size }` (`init_depth_history`).
- **`BirkhoffProjector`** (`crates/synop-nn/src/connections.rs`): Offenes SPI (`method_name`, `num_branches`, `param_len`, `project(&[f32]) -> Vec<f32>`) mit zwei Implementierungen:
  - **`SinkhornKnoppProjector`**: Stabilisiertes iteratives Sinkhorn-Knopp über $n^2$ Rohparameter (`"mhc_sinkhorn_knopp"`).
  - **`RaonHelmertRadialProjector`** + **`build_helmert_basis`** + **`RaonProjectionDetail`**: Exakter geschlossener Birkhoff-Projektor ohne Iterationen über $(n-1)^2$ Parameter (`"mhc_raon_helmert_radial"`), mit `project_detailed` zur Rückgabe von `(H, Phi, E, rho, gamma)`.
- **`ResidualConnection`** (`crates/synop-nn/src/connections.rs`): Offenes SPI (`connection_name`, `num_branches`, `prepare_sublayer_input`, `merge_sublayer_output`, `merge_sublayer_output_with_overlay`, `collapse_to_single`, Parameter-Introspektion) mit 5 konkreten Implementierungen für 6 Modi:
  - **`StandardResidual`**: Klassischer Einzelstrom `x + F(x)`.
  - **`HyperConnection`**: Unbeschränkter, auf $n$ Zweige verbreiterter Residual-Strom.
  - **`ManifoldHyperConnection`**: Birkhoff-beschränktes mHC, parametrisiert durch `Arc<dyn BirkhoffProjector>` (`new_sinkhorn` / `new_raon_helmert`) mit simplexnormierten `alpha_pre_logits` und `2 * sigmoid(beta_post_logits)`.
  - **`GatedResidualConnection`**: Auf $n$ Zweige verbreiterter Strom mit sanft geglätteter doppelt stochastischer Basis `0.85 I + (0.15/n) 11^T` und tokenweise dynamischem `gate_proj: Linear`, dispatcht an Device-residentes `gated_residual_mix_fwd` (mit vollständigem `ParamOverlay`).
  - **`AttentionResidualConnection`**: Einheitliches Full- (`full_attn_res`, `block_size = 1`) und Block-AttnRes (`block_attn_res`, `block_size >= 2`), das Tiefenkandidaten per `copy_async` direkt auf dem Device stapelt und `attn_res_depth_mix_fwd` ohne Host-Tensor-Readbacks ausführt.

---

### 6.2 Engram-bedingter Speicher ($O(1)$-statisches N-Gramm-Lookup)

#### Papierzitation
- **Engram**: Xin Cheng, Wangding Zeng, Damai Dai, Qinyu Chen, Bingxuan Wang, Zhenda Xie, et al. (DeepSeek-AI & Peking University). *"Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models"*. 2026. [`arXiv:2601.07372`](https://arxiv.org/abs/2601.07372)

#### Kernidee & mathematische Formulierung
Komplementär zur *bedingten Berechnung* von MoE stellt **Engram** ein natives $O(1)$-*bedingtes Speicher-Lookup* für statische sprachliche und faktische Muster bereit:
1. **Tokenizer-Kanonisierung**: Führt Groß-/Kleinschreibung, Whitespace und Tokenizer-Präfixvarianten (`Ġ`, `▁`) auf kanonische Token-IDs zusammen, sodass semantisch äquivalente N-Gramme Tabellenslots teilen.
2. **Multi-Head-Primzahl-Bucket-N-Gramm-Hashing**: Hasht nachfolgende $n$-Gramme ($n \in \{2, 3, \dots\}$) über $K$ unabhängige Heads mit unterschiedlichen Primzahl-Bucket-Größen zur Unterdrückung von Hash-Kollisionen und mittelt die abgerufenen Embeddings $e_t = \frac{1}{K}\sum_{h=1}^K E[\text{hash}_h(c_{t-n+1..t})]$.
3. **Kontextbewusstes Speicher-Gate**: Unterdrückt abgerufene Speicherinhalte mittels RMSNorm-Skalarprodukt-Gating, wenn der lokale Kontext im Widerspruch zu statischen N-Gramm-Priors steht:

$$g_t = \sigma\!\left(\frac{\langle \operatorname{RMSNorm}(h_t),\ \operatorname{RMSNorm}(W_k e_t)\rangle}{\sqrt{D}}\right), \qquad h'_t = h_t + g_t \cdot (W_v e_t)$$

Da Hash-Adressen ausschließlich von Token-IDs abhängen, können mehrere Gigabyte große statische Tabellen im Host-/CXL-DRAM (`HostOffload`) mit deterministischem Zero-VRAM-Prefetching vorgehalten werden.

#### In SynOP implementierte Objekte (`synop-compute/src/frontier_ops.rs`, `synop-nn/src/engram.rs`)
- **`engram_multihead_lookup_fwd`** (`crates/synop-compute/src/frontier_ops.rs`): CPU- + CUDA-NVRTC-Kernel (`synop_engram_multihead_lookup_fwd`) für bereichsgeprüftes Multi-Head-Tabellen-Gather und $1/K$-Mittelung über `table [E, d_mem]` und `indices [T, K] (I32)`.
- **`TokenCanonicalizer` & `LutTokenCanonicalizer`** (`crates/synop-nn/src/engram.rs`): Offenes SPI und vorberechneter LUT-Kanonisierer (`from_vocab_surfaces`, `identity`, `unique_canonical_count`), der Whitespace / `Ġ` / `▁` entfernt und ASCII-Token in Kleinschreibung überführt.
- **`MultiHeadNgramHasher`** (`crates/synop-nn/src/engram.rs`): Deterministischer $O(T \cdot K)$-Multi-Order-N-Gramm-Hasher, der verschiedene aufeinanderfolgende Primzahl-Bucket-Größen (`next_prime(base_buckets + h * 7)`) sowie flache Tabellen-Offsets zuweist und BOS-Padding-Sentinels in `hash_sequence` sauber behandelt.
- **`MemoryTableResidency`, `EngramConfig`, `EngramMemoryBlock`** (`crates/synop-nn/src/engram.rs`): Schicht-3-`Module + PortModule` (`PORT_HIDDEN`, `PORT_TOKEN_IDS`), das sowohl `DeviceHbm` (HBM-residentes CUDA-Gather) als auch `HostOffload` (`permanent_table_device_bytes() == 0`, lädt nur aktive Batch-Zeilen aus dem Host-RAM) unterstützt. Besitzt `w_k`, `w_v`, `norm_h`, `norm_k`, propagiert `ParamOverlay` und führt Device-residentes Kontext-Gating über `engram_context_gate_fwd` aus.

---

### 6.3 H-Net: Tokenizer-freies hierarchisches Netzwerk mit dynamischem Chunking

#### Papierzitation
- **H-Net**: Sukjun Hwang, Brandon Wang, Albert Gu. *"Dynamic Chunking for End-to-End Hierarchical Sequence Modeling"*. 2025. [`arXiv:2507.07955`](https://arxiv.org/abs/2507.07955)

#### Kernidee & mathematische Formulierung
Ersetzt feste BPE-Tokenizer durch End-to-End gelernte hierarchische Segmentierung direkt auf rohen UTF-8-Bytes:
1. **Byte-Encoder**: Ein feingranularer rekurrenter $O(S)$-Encoder (`LinearAttention` GDN/KDA oder SSM) bildet rohe Bytes auf kontextuelle Repräsentationen $h_t$ ab.
2. **Kosinus-Unähnlichkeits-Grenzrouter**: Sagt die Chunk-Startwahrscheinlichkeit aus benachbarten Repräsentationen voraus: $p_t = \frac{1}{2}\!\left(1 - \cos(W_q h_t,\ W_k h_{t-1})\right)$ und erzeugt das Grenzbit $b_t = \mathbb{I}[p_t \ge \tau]$ (mit $b_0 = 1$).
3. **Ragged Packing & Haupt-Backbone**: Extrahiert ausschließlich Grenzpositionen in Padding-freie Ragged-Chunks `[total_chunks, D_main]`, indiziert über `cu_seqlens`, und führt ein kapazitätsstarkes Transformer-Backbone über `flash_attn_varlen` aus.
4. **EMA-Glättung & konfidenzgewichtetes DeChunking**: Glättet Chunk-Ausgaben $\bar{z}_m = p_m z_m + (1 - p_m)\bar{z}_{m-1}$, überträgt sie mittels Straight-Through-Konfidenzgewichtung $c_t = b_t p_t + (1 - b_t)(1 - p_t)$ zurück auf Byte-Auflösung, addiert das Encoder-Residuum $h_t + c_t \bar{z}_{m(t)}$ und dekodiert über einen feingranularen Byte-Decoder.

#### In SynOP implementierte Objekte (`synop-nn/src/hnet.rs`)
- **`HNetConfig`**: Konfigurations-Struct (`d_byte`, `d_main`, `n_main_heads`, `n_main_kv_heads`, `d_ff_byte`, `d_ff_main`, `boundary_threshold`, `norm_eps`) mit `byte_level_default`.
- **`DynamicChunkRouter`**: Hält `wq`, `wk` (`Linear`) sowie das geclampte `threshold` und implementiert `Module` sowie `route` mit Rückgabe `(probs: Vec<f32>, mask: Vec<bool>)` über `synop_math::cosine_similarity_f64`.
- **`HNetRaggedBackbone`**: Vollständiger GQA-Transformer- + SwiGLU-Block (`norm1`, `wq/wk/wv/wo`, `norm2`, `w_gate/w_up/w_down`), der nativ und ohne Padding auf Ragged-Chunks `[total_chunks, d_main]` über Schicht-1-`flash_attn_varlen(VarlenFlashAttnParams::causal)` arbeitet.
- **`HNetBlock`**: Vollständiges End-to-End-`Module + PortModule` mit `byte_embed [256, d_byte]`, `byte_encoder: HybridSequenceBlock` (GDN-`LinearAttention`), `router`, `up_proj`, `main_backbone`, `down_proj` und `byte_decoder: HybridSequenceBlock`. Bietet `embed_utf8_batch` (Tokenizer-freie Roh-UTF-8-Aufnahme), `forward_hnet_with_overlay` sowie den Ausgabeport `PORT_CHUNK_RATIOS`.

---

## Abschnitt 7: Komponierbares dünnbesetztes Mixture-of-Experts (MoE)

### 7.1 Switch, ST-MoE, MegaBlocks, Mixtral, DeepSeekMoE, Aux-Loss-Free Balancing & LatentMoE

#### Papierzitationen
- **Switch Transformers**: William Fedus, Barret Zoph, Noam Shazeer. *"Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity"*. JMLR 2022. [`arXiv:2101.03961`](https://arxiv.org/abs/2101.03961)
- **ST-MoE (Router Z-Loss)**: Barret Zoph, Irwan Bello, Sameer Kumar, Nan Du, Yanping Huang, Jeff Dean, Noam Shazeer, William Fedus. *"ST-MoE: Designing Stable and Transferable Sparse Expert Models"*. 2022. [`arXiv:2202.08906`](https://arxiv.org/abs/2202.08906)
- **MegaBlocks (Dropless MoE)**: Trevor Gale, Deepak Narayanan, Cliff Young, Matei Zaharia. *"MegaBlocks: Efficient Sparse Training with Mixture-of-Experts"*. MLSys 2023. [`arXiv:2211.15841`](https://arxiv.org/abs/2211.15841)
- **Mixtral of Experts**: Albert Q. Jiang, Alexandre Sablayrolles, Antoine Roux, Arthur Mensch, Blanche Savary, Chris Bamford, et al. (Mistral AI). *"Mixtral of Experts"*. 2024. [`arXiv:2401.04088`](https://arxiv.org/abs/2401.04088)
- **DeepSeekMoE**: Damai Dai, Chengqi Deng, Chenggang Zhao, R. X. Xu, Huazuo Gao, Deli Chen, et al. (DeepSeek-AI). *"DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models"*. ACL 2024. [`arXiv:2401.06066`](https://arxiv.org/abs/2401.06066)
- **Auxiliary-Loss-Free Load Balancing**: Lean Wang, Huazuo Gao, Chenggang Zhao, Xu Sun, Damai Dai (DeepSeek-AI). *"Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts"*. 2024. [`arXiv:2408.15664`](https://arxiv.org/abs/2408.15664)
- **LatentMoE (NVIDIA Nemotron 3)**: Pradeep Elango et al. (NVIDIA). *"LatentMoE: Toward Optimal Accuracy per FLOP and Parameter in Mixture of Experts"*. 2026. [`arXiv:2601.18089`](https://arxiv.org/abs/2601.18089)

#### Kernidee & mathematische Formulierung
SynOP zerlegt den gesamten MoE-Designraum in **6 orthogonale SPIs**, die sämtliche wesentlichen Routing-, Stabilisierungs-, Dispatch- und Kompressionsmechanismen erfassen:
- **Affinität & Auswahl**: Berechnet Router-Affinitäten $s_{t,e} = \operatorname{softmax}(W_g x_t)_e$ (Mixtral/Switch) oder $\sigma(W_g x_t)_e$ (DeepSeek-V3) und beschränkt die Top-$K$-Auswahl optional auf die Top-`topk_groups` Expertengruppen — bewertet anhand der Summe der jeweils zwei höchsten Affinitäten jeder Gruppe (`GroupLimitedTopK`) —, um knotenübergreifende Expert-Parallelism-(EP)-Kommunikation zu begrenzen.
- **Hilfsverlustfreier Lastausgleich (Auxiliary-Loss-Free Load Balancing)**: Addiert einen nicht-differenzierbaren Experten-Bias $b_e$ *ausschließlich* bei der Top-$K$-Auswahl ($s_{t,e}^{\text{sel}} = s_{t,e} + b_e$), während Ausgabe-Gate-Gewichte strikt aus dem biasfreien $s_{t,e}$ berechnet werden, und aktualisiert $b_e \leftarrow \operatorname{clamp}(b_e + \gamma\,\operatorname{sign}(\bar{L} - L_e))$ nach jedem Schritt, ohne die Gradienten des Hauptverlusts zu stören.
- **Komplementäre Verluste**: Unterstützt den globalen Switch-Lastausgleichsverlust $\mathcal{L}_{\text{switch}} = E \sum_e f_e P_e$, den komplementären sequenzweisen DeepSeek-V3-Balanceverlust $\mathcal{L}_{\text{seq}}$ sowie den ST-MoE-Router-Z-Loss $\mathcal{L}_z = \frac{1}{T}\sum_t (\operatorname{logsumexp}(z_t))^2$.
- **Feingranulare + geteilte Experten**: Kombiniert stets aktive geteilte Experten (`SharedExpertBranch`, optional Sigmoid-gegatet) mit feingranularen gerouteten SwiGLU-Experten, die entweder verlustfrei ohne Token-Drop (MegaBlocks-Slices variabler Länge) oder unter einem harten Kapazitätsfaktor $\lceil c \cdot T \cdot K / E \rceil$ ausgeführt werden.
- **LatentMoE-Engpass**: Projiziert Token vor Expertenausführung und EP-All-to-All über $W_{\text{down}}: D \to d_{\text{lat}}$ (mit optionalem `RmsNorm`) und expandiert anschließend per $W_{\text{up}}: d_{\text{lat}} \to D$ zurück — was Kommunikation und Expertengewichts-Bandbreite um den Faktor $D / d_{\text{lat}}$ reduziert.

#### In SynOP implementierte Objekte (`synop-compute`, `synop-nn/src/moe/`)
- **`moe_topk_permute_fwd` & `moe_unpermute_combine_fwd`** (`crates/synop-compute/src/frontier_ops.rs`): Dünnbesetzte CPU- + CUDA-NVRTC-Gather-/Scatter-Atomic-Kernel, die Token in expertenzusammenhängende Buckets `[M, D]` packen und gewichtete Expertenausgaben zurück in `[T, D]` akkumulieren (`atomicAdd` auf CUDA).
- **`moe_topk_router`, `moe_swiglu_ffn`, `latent_moe_ffn`, `moe_load_balance_loss`, `moe_update_router_bias`** (`crates/synop-compute/src/ops.rs`): Fusionierte Schicht-1-CPU- + CUDA-MoE-Kernel für Softmax-/Sigmoid-Routing mit Bias, gruppiertes SwiGLU-FFN, LatentMoE-Down-/Up-Projektion mit optionalem latentem RMSNorm, Switch-Balanceverlust und vorzeichenbasiertes Bias-Update.
- **`MoeTokenProjector`, `IdentityProjector`, `LatentBottleneckProjector`** (`crates/synop-nn/src/moe/router.rs`): SPI 1 für nahtlosen Wechsel zwischen standardmäßigem $D$-dim-MoE und NVIDIA LatentMoE (`w_down`, `w_up`, optional `latent_norm`, `compression_ratio()`, Overlay-bewusst).
- **`AffinityKind`, `RoutingSelection`, `AuxLossFreeBiasState`, `MoeBalancePolicy`, `MoeRoutingTelemetry`, `TokenDropPolicy`, `MoeDispatchPolicy`, `MoeRoutingPlan`, `UniversalMoeRouter`** (`crates/synop-nn/src/moe/router.rs`): SPIs 2–4 für `Softmax`/`Sigmoid`-Affinitäten, `StandardTopK` / `GroupLimitedTopK`, `AuxLossFreeBiasState::update_from_loads`, kombinierte Switch-/Seq-/Z-Loss-Telemetrie (`load_cv`, `max_overload_ratio`, `drop_rate`) sowie `Dropless`- vs. `CapacityFactor { factor, drop_policy: FirstCome | HighestProb }`-Dispatch-Planung.
- **`SwiGluExpert`, `SwiGluExpertBank`, `SharedExpertBranch`, `UniversalMoeConfig`, `UniversalMoeBlock`** (`crates/synop-nn/src/moe/block.rs`): SPIs 5–6 zur Ausführung gruppierter zusammenhängender D2D-Expertenslices (`forward_grouped_with_overlay`), optionalem Device-residentem Sigmoid-gegatetem `SharedExpertBranch` (`row_sigmoid_scale_fwd`) sowie End-to-End-`PortModule`-Orchestrierung (`forward_moe_with_overlay` + `update_load_balance_bias`).

---

## Abschnitt 8: Räumliche Vision- & `SE(3)`-invariante geometrische 3D-Attention

### 8.1 Axial Attention, Multi-Scale Deformable Attention & Swin Shifted-Window Attention

#### Papierzitationen
- **Axial Attention**: Jonathan Ho, Nal Kalchbrenner, Dirk Weissenborn, Tim Salimans. *"Axial Attention in Multidimensional Transformers"*. 2019. [`arXiv:1912.12180`](https://arxiv.org/abs/1912.12180)
- **Deformable DETR (`MSDeformAttn`)**: Xizhou Zhu, Weijie Su, Lewei Lu, Bin Li, Xiaogang Wang, Jifeng Dai. *"Deformable DETR: Deformable Transformers for End-to-End Object Detection"*. ICLR 2021. [`arXiv:2010.04159`](https://arxiv.org/abs/2010.04159)
- **Swin Transformer**: Ze Liu, Yutong Lin, Yue Cao, Han Hu, Yixuan Wei, Zheng Zhang, Stephen Lin, Baining Guo. *"Swin Transformer: Hierarchical Vision Transformer using Shifted Windows"*. ICCV 2021. [`arXiv:2103.14030`](https://arxiv.org/abs/2103.14030)

#### Kernidee & mathematische Formulierung
- **Axial Attention**: Faktorisiert 2D-$O((HW)^2)$- oder 3D-$O((THW)^2)$-Gitter-Attention in sequenzielle 1D-Durchläufe entlang Höhe, Breite (und optional kausaler/bidirektionaler Zeit) und senkt so die Kosten auf $O(HW(H+W))$ bzw. $O(THW(T+H+W))$ bei Erhalt globaler Rezeptivfelder.
- **Multi-Scale Deformable Attention**: Bezieht jeden Query $q$ ausschließlich auf $P$ gelernte 2D-Sampling-Offsets $\Delta p_{hlp}$ um den Referenzpunkt $\hat{p}_{q,l}$ über $L$ Feature-Pyramidenstufen mittels bilinearer Interpolation:

$$\operatorname{MSDeformAttn}(z_q, \hat{p}_q, \{x^l\}) = \sum_{h=1}^H W_h \left[\sum_{l=1}^L \sum_{p=1}^P A_{qhlp} \cdot W'_h\, x^l\!\left(\phi_l(\hat{p}_{ql}) + \Delta p_{qhlp}\right)\right]$$

- **Swin Window Attention**: Zerlegt 2D-Feature-Maps in nicht überlappende $M \times M$-Fenster (`W-MSA`) im Wechsel mit zyklisch verschobenen Fenstern (`SW-MSA`) unter Verwendung einer lernbaren relativen 2D-Positions-Bias-Tabelle $B \in \mathbb{R}^{(2M-1)^2 \times H}$, indiziert über $(\Delta y + M - 1)(2M - 1) + (\Delta x + M - 1)$.

#### In SynOP implementierte Objekte (`synop-nn/src/spatial_attn.rs`, `#![forbid(unsafe_code)]`)
- **`AxialAttentionConfig` & `AxialAttention`**: Konfiguriert (`new_2d`, `new_3d`) und komponiert Device-residente `UniversalAttention`-Durchläufe (`time_attn`, `height_attn`, `width_attn`) mittels Zero-D2H-`permute_nd` + `reshape` + optionaler Residual-Skips in `forward_2d` (`[B, H, W, C]`) und `forward_3d` (`[B, T, H, W, C]`).
- **`ms_deform_attn_core_f32` & `ms_deform_attn_core_bwd_f32`**: Exakter funktionaler Forward-Kernel für mehrskaliges bilineares Grid-Sampling mit PyTorch-Parität (`align_corners=False`, nullgepaddeter Rand) sowie exakter analytischer Backward mit Rückgabe `(d_value, d_sampling_locations, d_attention_weights)`.
- **`MSDeformAttnConfig` & `MultiScaleDeformableAttention`**: Vollständiges Schicht-3-Modul (`value_proj`, `sampling_offsets`, `attention_weights`, `output_proj`) zur Berechnung von Softmax-Gewichten über $L \cdot P$ via `synop_math::softmax_slice_f32`, stufenskalierten Koordinaten `ref + offset / (W_l, H_l)` und Aufruf von `ms_deform_attn_core_f32`.
- **`SwinWindowAttention`**: Kombiniert `cyclic_shift_2d_tensor`, `window_partition_2d_tensor`, `UniversalAttention` konfiguriert mit `PositionEncodingKind::RelativeBias2D { window_h: window_size, window_w: window_size }`, `window_reverse_2d_tensor` und inverse Verschiebung auf einem zu 100 % Device-residenten Pfad.

---

### 8.2 AlphaFold2: `SE(3)`-Invariante Point Attention (IPA), Triangle-Paar-Updates & FAPE

#### Papierzitation
- **AlphaFold2**: John Jumper, Richard Evans, Alexander Pritzel, Tim Green, Michael Figurnov, Olaf Ronneberger, et al. (DeepMind). *"Highly accurate protein structure prediction with AlphaFold"*. *Nature*, Vol. 596, pp. 583–589, 2021. [`DOI: 10.1038/s41586-021-03819-2`](https://doi.org/10.1038/s41586-021-03819-2)

#### Kernidee & mathematische Formulierung
Modelle der Strukturbiologie operieren über Einzelresiduum-Repräsentationen $s \in \mathbb{R}^{N \times c_s}$, paarweise Kantenrepräsentationen $z \in \mathbb{R}^{N \times N \times c_z}$ sowie starre 3D-Koordinatensysteme (Frames) je Residuum $T_i = (R_i, t_i) \in \mathrm{SE}(3)$:
- **Invariant Point Attention (Algorithm 22)**: Kombiniert skalare Skalarprodukt-Affinität, Paar-Bias $b_{ij}^h$ und quadrierte euklidische 3D-Distanz zwischen Query-/Key-Punkten, die per $T_i, T_j$ in den globalen Raum transformiert wurden:

$$a_{ij}^h = \operatorname{softmax}_j\!\left(w_L \left(\frac{(q_i^h)^\top k_j^h}{\sqrt{c}} + b_{ij}^h - \frac{\gamma_h w_C}{2} \sum_{p=1}^{N_{\text{qk}}} \left\|T_i(q_i^{h,p}) - T_j(k_j^{h,p})\right\|_2^2\right)\right)$$

  Gewichtete globale Value-Punkte $\sum_j a_{ij}^h T_j(v_j^{h,p})$ werden in das lokale Koordinatensystem $T_i^{-1}$ des Query-Residuums $i$ zurücktransformiert (verkettet mit ihren L2-Normen), was exakte $\mathrm{SE}(3)$-Invarianz unter jeder globalen Starrkörpertransformation $g \in \mathrm{SE}(3)$ garantiert.
- **Triangle Multiplicative Update (Algorithms 11 & 12)**: Erzwingt metrische Dreiecksungleichung über Paare hinweg mittels gegateter ausgehender ($\sum_k a_{ik} \odot b_{jk}$) und eingehender ($\sum_k a_{ki} \odot b_{kj}$) Kontraktionen.
- **Triangle Self-Attention (Algorithms 13 & 14)**: Führt paar-gebiaste axiale Self-Attention entlang von Zeilen (`StartingNode`, Bias $b_{jk}$) und Spalten (`EndingNode`, Bias $b_{ki}$) mit Sigmoid-Ausgabegating aus.
- **FAPE Loss (Algorithm 28)**: Strikt $\mathrm{SE}(3)$-invarianter geclampter Atomdistanzfehler im lokalen Koordinatensystem $\frac{1}{N_{\text{f}} N_{\text{p}}}\sum_{i,j}\min\!\left(\|T_{\text{pred},i}^{-1}(x_{\text{pred},j}) - T_{\text{true},i}^{-1}(x_{\text{true},j})\|_2,\ d_{\text{clamp}}\right) / Z$.

#### In SynOP implementierte Objekte (`synop-nn/src/bio_attn.rs`, `#![forbid(unsafe_code)]`)
- **`Rigid3D`**: Batch aus $N$ `SE(3)`-Starrkörper-Frames (`rot: Vec<[f32; 9]>`, `trans: Vec<[f32; 3]>`) auf Basis der Lie-Gruppen-Primitive `synop_math::algebra::{SE3, SO3}` (`identity`, `rot_from_quat`, `frame_se3`, `from_se3_frames`, `apply_point`, `invert_apply_point`, `left_compose_global`).
- **`fape_loss`**: Exakter geclampter `SE(3)`-invarianter Frame Aligned Point Error mittels `synop_math::analysis::vector_distance(..., NormKind::L2)`.
- **`IpaConfig` & `InvariantPointAttention`**: Vollständiges AlphaFold2-Algorithm-22-Modul (`linear_q`, `linear_kv`, `linear_q_points`, `linear_kv_points`, `linear_b`, `head_weights` initialisiert bei `0.54132485`, sodass $\operatorname{softplus}(w) \approx 1.0$, `linear_out`) mit exakten Skalierungsfaktoren $w_L = \sqrt{1/3}$, $w_C = \sqrt{2 / (9 N_{\text{qk}})}$, Multi-Core-CPU-Threadpool-Parallelisierung (`parallel_for_chunks_mut`) sowie exakter Verkettung lokaler Koordinaten + Normen.
- **`TriangleDirection` (`Outgoing`, `Incoming`) & `TriangleMultiplicativeUpdate`**: Zu 100 % Device-residentes gegatetes Paar-Update (`norm_in`, `linear_a_p/g`, `linear_b_p/g`, `norm_out`, `linear_z`, `linear_g`), das ausgehende (`a_c @ b_c^T`) und eingehende (`a_c^T @ b_c`) Kontraktionen als Batched-GEMMs über `[c_hidden, N, N]` ohne D2H ausführt.
- **`TriangleAttnAxis` (`StartingNode`, `EndingNode`) & `TriangleAttention`**: Zu 100 % Device-residente paar-gebiaste Triangle Self-Attention (`norm`, `linear_q/k/v/b/g`, `linear_out`) mit Zeilen-/Spalten-Achsenpermutationen (`permute_nd`), skaliertem Batched-GEMM + Paar-Bias + Softmax sowie Sigmoid-Ausgabegating ohne D2H.
