# Encyclopédie des articles de recherche vers l'implémentation — Volume 1 : Attention, mélange de séquences, compression KV à contexte long et calcul épars/quantifié

:::tldr
- **Périmètre** | Encyclopédie de référence recherche-vers-code associant **66 articles vérifiés et publications techniques officielles** à **250 symboles Rust implémentés** (`struct`, `enum`, `trait`, `const`, `type`, `fn`) à travers la Couche 1 (`synop-compute`), la Couche 3 (`synop-nn`), la Couche 5 (`synop-serve`) et le moteur d'exécution de service (`SynOP-Serve`).
- **Axe architectural** | Couvre les huit piliers du calcul moderne de séquences : (1) FlashAttention sensible aux E/S et noyaux d'attention programmables, (2) projections GQA/MLA, RoPE/YaRN/M-RoPE/ALiBi et fondations RMSNorm/SwiGLU, (3) attention de pointe native éparse par blocs, quantifiée et multimodale, (4) systèmes KV PagedAttention, RadixAttention, StreamingLLM, SnapKV, FastKV, DuoAttention, Quest et TurboQuant/QJL, (5) attention linéaire, SSM, RNN à règle delta et mémoire à poids rapides TTT/Titans, (6) Hyper-Connections, mHC sur variété de Birkhoff, AttnRes, Engram et découpage dynamique H-Net, (7) mélange d'experts (MoE) composable à 6 SPI, et (8) attention visuelle/spatiale et géométrique 3D invariante sous `SE(3)`.
- **Contrat d'exécution sans dépendance** | Chaque objet associe directement les équations des articles à du Rust sans crate externe + des noyaux CUDA NVRTC + des SPI de portage ABI C `dlopen`, tout en maintenant des invariants numériques stricts et une parité inter-backends CPU/GPU.
:::

---

## Carte généalogique architecturale : des articles de recherche aux couches SynOP

```mermaid
flowchart LR
    subgraph PAPERS["Lignées d'articles de recherche (66 citations vérifiées)"]
        P_FA["Softmax sensible aux E/S : FA1 / FA2 / FA3 / FA4 / FlashDecoding / FlashInfer / FlexAttn"]:::copper
        P_PROJ["Projections & PosEnc : GQA / MLA / SWA / RoPE / YaRN / M-RoPE / ALiBi / RMSNorm / SwiGLU"]:::copper
        P_SPARSE["Attention éparse & quantifiée : MSA2 / NSA / DSA / SageAttn1-2 / Radial / SVG2"]:::copper
        P_KV["KV de service & compression : PagedAttn / RadixAttn / StreamingLLM / SnapKV / FastKV / DuoAttn / Quest / QJL / TurboQuant"]:::copper
        P_REC["Récurrent O(1) & poids rapides : LinearAttn / RetNet / GLA / Mamba1-2 / DeltaNet / GDN / DeltaProduct / KDA / Lightning / RWKV7 / TTT / Titans"]:::copper
        P_RES["Autoroutes résiduelles & mémoire : HyperConn / mHC / Raon-mHC / AttnRes / Engram / H-Net"]:::copper
        P_MOE["MoE épars : Switch / ST-MoE / MegaBlocks / Mixtral / DeepSeekMoE / AuxLossFree / LatentMoE"]:::copper
        P_DOM["Spatial & géométrique 3D : AxialAttn / MSDeformAttn / Swin / AlphaFold2 IPA & Triangle"]:::copper
    end

    subgraph L1["Couche 1 : synop-compute (CPU + noyaux CUDA NVRTC fusionnés)"]
        C_FA["flash_attn_port: FlashAttnTileConfig / flash_attn_dispatch / ExternalFlashAttnPort / flash_attn_varlen / cascade_merge_lse / flex_attention_fwd"]:::teal
        C_KV["turboquant & kv_compress_ops: turboquant_paged_attention_splitk / select_obs_window_indices / compute_head_retrieval_scores / quest_block_sparse_scores"]:::teal
        C_FRONT["frontier_ops & multimodal_frontier_ops: msa2_* / radial_spatiotemporal_attn / svg2_semantic_block_sparse_attn / sage_smooth_quant_attn / mhc_branch_mix_fwd / engram_multihead_lookup_fwd / moe_topk_permute_fwd"]:::teal
        C_HYB["hybrid_ops & specialized_ops: linear_attention_recurrence / gated_deltanet_recurrence / gated_deltaproduct_recurrence / causal_conv1d_silu / partial_mrope / ssm_scan / ttt_linear_inner_step / mamba1_s6_fwd / mamba2_ssd_fwd"]:::teal
    end

    subgraph L3["Couche 3 : synop-nn (Modules composables & SPI ouvertes)"]
        N_ATTN["universal_attn & sparse_attn: UniversalAttention / AttentionProjectionKind / SparseAttentionBlock / KvSequenceCompressor"]:::copper
        N_MIX["linear_attn & specialized & scientific: SequenceMixer / LinearAttention (8 variantes) / HybridSequenceBlock / SsmBlock / TttLinearBlock"]:::copper
        N_RES["connections & engram & hnet: ResidualConnection / BirkhoffProjector / ManifoldHyperConnection / AttentionResidualConnection / EngramMemoryBlock / HNetBlock"]:::copper
        N_MOE["moe & spatial_attn & bio_attn: UniversalMoeBlock / UniversalMoeRouter / AxialAttention / MultiScaleDeformableAttention / SwinWindowAttention / InvariantPointAttention / TriangleAttention"]:::copper
    end

    subgraph L5["Couche 5 : synop-serve & SynOP-Serve (Moteur d'exécution de service en production)"]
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

## Index maître de consultation rapide Articles → Objets

| Section | Articles / Rapports (Identifiants vérifiés) | Crates principaux et fichiers source |
| :--- | :--- | :--- |
| **1. Softmax sensible aux E/S matérielles et attention programmable** | FlashAttention (`2205.14135`), FlashAttention-2 (`2307.08691`), FlashAttention-3 (`2407.08608`), FlashAttention-4 (`2603.05451`), Flash-Decoding (blog 2023), FlashInfer (`2501.01005`), FlexAttention (`2412.05496`) | `synop-compute/src/flash_attn_port/{mod.rs,port.rs,dispatch.rs}`, `serving_attn.rs`, `ops.rs` |
| **2. Projections, encodage de position et fondations** | GQA (`2305.13245`), DeepSeek-V2 MLA (`2405.04434`), DeepSeek-V3 (`2412.19437`), Mistral 7B SWA (`2310.06825`), Gemma 2 (`2408.00118`), RoFormer/RoPE (`2104.09864`), YaRN (`2309.00071`), Qwen2-VL M-RoPE (`2409.12191`), ALiBi (`2108.12409`), RMSNorm (`1910.07467`), SwiGLU (`2002.05202`) | `synop-nn/src/universal_attn/{mod.rs,config.rs,forward.rs}`, `layers.rs`, `synop-compute/src/{ops.rs,hybrid_ops.rs,kv_compress_ops.rs}`, `synop-serve/src/exec/composable_kv/mla_cache.rs`, `SynOP-Serve/src/models/deepseek_mla.rs` |
| **3. Attention de pointe éparse, quantifiée et vidéo** | MSA (`2606.13392`), MSA2 (`2612.07395`), NSA (`2502.11089`), DeepSeek-V3.2 DSA (`2512.02556`), SageAttention (`2410.02367`), SageAttention2 (`2411.10958`), Radial Attention (`2506.19852`), SVG2 (`2505.18875`) | `synop-compute/src/{frontier_ops.rs,multimodal_frontier_ops.rs,ops.rs}`, `synop-nn/src/sparse_attn.rs`, `synop-serve/src/offload_kv.rs` |
| **4. Mémoire KV de service, arbres de préfixes, élagage et TurboQuant** | PagedAttention (`2309.06180`), SGLang/RadixAttention (`2312.07104`), StreamingLLM (`2309.17453`), SnapKV (`2404.14469`), FastKV (`2502.01068`), DuoAttention (`2410.10819`), Quest (`2406.10774`), QJL (`2406.03482`), TurboQuant (`2504.19874`) | `synop-serve/src/core/{kv/*,prefix_radix.rs}`, `synop-serve/src/exec/composable_kv/*`, `synop-compute/src/{turboquant.rs,kv_compress_ops.rs,serving_attn.rs}` |
| **5. Attention linéaire, SSM, RNN à règle delta et TTT/Titans** | Linear Attention (`2006.16236`), RetNet (`2307.08621`), GLA (`2312.06635`), Mamba (`2312.00752`), Mamba-2 SSD (`2405.21060`), DeltaNet (`2406.06484`), Gated DeltaNet (`2412.06464`), DeltaProduct (`2502.10297`), Kimi Linear/KDA (`2510.26692`), MiniMax-01 Lightning (`2501.08313`), RWKV (`2305.13048`), RWKV-7 (`2503.14456`), TTT (`2407.04620`), Titans (`2501.00663`) | `synop-nn/src/{linear_attn/*,specialized.rs,scientific.rs}`, `synop-compute/src/{specialized_ops.rs,hybrid_ops.rs,ops.rs,special_domain_ops/scan_ttt.rs}`, `synop-serve/src/{core/state_and_online.rs,exec/composable_kv/recurrent_pool.rs}`, `SynOP-Serve/src/models/{hybrid_sequence.rs,pure_recurrent.rs}` |
| **6. Autoroutes résiduelles, mémoire conditionnelle et découpage dynamique** | Hyper-Connections (`2409.19606`), mHC (`2512.24880`), KRAFTON Raon-mHC (publication officielle), Attention Residuals (`2603.15031`), Engram (`2601.07372`), H-Net (`2507.07955`) | `synop-nn/src/{connections.rs,engram.rs,hnet.rs}`, `synop-compute/src/frontier_ops.rs` |
| **7. Mélange d'experts (MoE) composable** | Switch Transformers (`2101.03961`), ST-MoE (`2202.08906`), MegaBlocks (`2211.15841`), Mixtral (`2401.04088`), DeepSeekMoE (`2401.06066`), Aux-Loss-Free Balancing (`2408.15664`), LatentMoE (`2601.18089`) | `synop-nn/src/moe/{mod.rs,router.rs,block.rs}`, `synop-compute/src/{frontier_ops.rs,ops.rs}` |
| **8. Vision spatiale et attention géométrique 3D** | Axial Attention (`1912.12180`), Deformable DETR (`2010.04159`), Swin Transformer (`2103.14030`), AlphaFold2 (`Nature 596:583-589`) | `synop-nn/src/{spatial_attn.rs,bio_attn.rs}` |

---

## Section 1 : Attention Softmax exacte sensible aux E/S matérielles et noyaux programmables

### 1.1 Générations FlashAttention (FA1, FA2, FA3, FA4) et SPI de portage externe

#### Citations des articles
- **FlashAttention** : Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré. *"FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness"*. NeurIPS 2022. [`arXiv:2205.14135`](https://arxiv.org/abs/2205.14135)
- **FlashAttention-2** : Tri Dao. *"FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning"*. ICLR 2024. [`arXiv:2307.08691`](https://arxiv.org/abs/2307.08691)
- **FlashAttention-3** : Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao. *"FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision"*. NeurIPS 2024. [`arXiv:2407.08608`](https://arxiv.org/abs/2407.08608)
- **FlashAttention-4** : Ted Zadouri, Markus Hoehnerbach, Jay Shah, Timmy Liu, Vijay Thakkar, Tri Dao. *"FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling"*. 2026. [`arXiv:2603.05451`](https://arxiv.org/abs/2603.05451)

#### Idée centrale et formulation mathématique
L'attention standard par produit scalaire mis à l'échelle matérialise $S = \tau Q K^\top \in \mathbb{R}^{N \times N}$ et $P = \text{softmax}(S)$ dans la mémoire HBM externe du GPU, ce qui entraîne un trafic mémoire en $\Theta(N^2)$. La famille FlashAttention découpe $Q$ en tuiles de $B_r$ lignes et $(K, V)$ en tuiles de $B_c$ colonnes au sein de la SRAM sur puce, en appliquant un **Softmax en ligne** exact à travers les blocs $j = 1, \dots, T_c$ :

$$m_i^{(j)} = \max\left(m_i^{(j-1)},\ \tilde{m}_{ij}\right), \qquad \ell_i^{(j)} = e^{m_i^{(j-1)} - m_i^{(j)}}\ell_i^{(j-1)} + \sum_{k \in B_j} e^{S_{ik} - m_i^{(j)}}$$

$$O_i^{(j)} = \operatorname{diag}\!\left(e^{m_i^{(j-1)} - m_i^{(j)}}\right) O_i^{(j-1)} + \tilde{P}_{ij} V_j, \qquad O_i = \operatorname{diag}(\ell_i^{(T_c)})^{-1} O_i^{(T_c)}, \qquad \text{LSE}_i = m_i^{(T_c)} + \ln \ell_i^{(T_c)}$$

- **FA1 → FA2** : Diffère la division de sortie par $\ell_i$ jusqu'à l'épilogue de la boucle, inverse l'imbrication des boucles pour paralléliser sur les blocs de requêtes $Q$ à travers les CTA, et répartit les warps le long de $Q$ plutôt que de $K$ afin d'éliminer les réductions inter-warps en mémoire partagée.
- **FA3 (Hopper SM90a)** : Introduit la spécialisation de warps producteur-consommateur recouvrant les copies en bloc asynchrones TMA avec les instructions asynchrones `wgmma.mma_async` de 4e génération, un pipeline entrelacé softmax/GEMM et la quantification par blocs incohérente FP8.
- **FA4 (Blackwell SM100a/SM103a)** : Répond au passage à l'échelle matériel asymétrique (débit tensoriel 2× face à un débit SRAM/SFU constant) en maintenant les accumulateurs résidents dans la **mémoire tensorielle sur puce dédiée (`TMEM`)**, pilotée par des instructions `tcgen05.mma` mono-thread de 5e génération avec un softmax en ligne sans shuffle.

#### Objets implémentés dans SynOP (`synop-compute/src/flash_attn_port/`)
- **`FLASH_ATTN_TILED_CUDA_SRC`** (`crates/synop-compute/src/flash_attn_port/cuda_src.rs`, réexporté dans `mod.rs`) : Code source CUDA NVRTC embarqué sans dépendance contenant des noyaux pavés optimisés par SM (`synop_fa1_tiled_smem_fwd`, `synop_fa2_warp_mma_smem_fwd`, `synop_fa2_sm120_blockscaled_fwd`, `synop_fa3_hopper_async_fwd`, `synop_fa3_hopper_tc_bf16_fwd`, `synop_fa3_hopper_tc_bf16_native_fwd`, `synop_fa4_blackwell_sm100_fwd`, `synop_fa4_blackwell_tc_bf16_fwd`, `synop_fa4_blackwell_tc_bf16_native_fwd`).
- **`FlashAttnTileConfig`** (`crates/synop-compute/src/flash_attn_port/port.rs`) : Descripteur copiable de tuiles et de pipeline matériel (`version`, `br`, `bc`, `num_warps`, `pipeline_stages`, `use_cp_async`, `use_tma`, `use_wgmma`, `use_tcgen05_tmem`, `use_sm120_block_scaled_mma`, `recommended_kv_fp8`, `recommended_kv_nvfp4`, `splitk_min_ctx`, `cuda_kernel_entry`). Ses fonctions `const fn for_profile` et `const fn for_version` associent directement `GpuArchProfile` aux géométries de tuiles exactes et sûres pour l'ISA :
  - `Fa4BlackwellTcgen05Tmem` : `br=128, bc=128, num_warps=8, pipeline_stages=4`, `use_tcgen05_tmem=true`, `use_wgmma=false` (impose l'isolation ISA SM100/103), KV FP8 et NVFP4 activés.
  - `Fa3HopperWgmmaTma` : `br=128, bc=64, num_warps=8, pipeline_stages=3`, `use_wgmma=true` (exclusif à Hopper SM90), `use_tma=true`, KV FP8 activé.
  - `Fa2Sm120BlockScaled` : `br=64, bc=64, num_warps=4, pipeline_stages=2`, `use_sm120_block_scaled_mma=true`, `use_wgmma=false`, `use_tcgen05_tmem=false` (Blackwell grand public SM120 ne dispose ni de `wgmma` Hopper ni de `tcgen05`/TMEM datacenter).
  - `Fa2WarpMma` : `br=64`, `bc=64` sur Ampere SM80 (`CudaAmpereDcSm80`) ou `bc=32` sur Ada/Turing, `num_warps=4, pipeline_stages=2`.
  - `Fa1Tiled` : `br=32, bc=32, num_warps=4, pipeline_stages=1`.
  - `SdpaFallback` : `br=16, bc=16, num_warps=1, pipeline_stages=1`.
- **`FlashAttnCallDesc<'a>`** (`crates/synop-compute/src/flash_attn_port/port.rs`) : Descripteur unifié d'appel de passe avant sur tenseurs contigus `[B, H, S, D]` (`q`, `k`, `v`, `is_causal`, `scale`, `sliding_window: Option<usize>`, `logit_softcap: Option<f32>`, `requested_version: Option<FlashAttentionVersion>`).
- **`FlashAttnExecReceipt`** (`crates/synop-compute/src/flash_attn_port/port.rs`) : Reçu de télémétrie renvoyé à chaque appel (`backend_name`, `version`, `arch_family`, `sm_arch`, `used_external_port`).
- **`ExternalFlashAttnPort`** (`crates/synop-compute/src/flash_attn_port/port.rs`) : SPI compatible `dyn` (`Send + Sync`, vérifiée à la compilation via `const _: Option<&dyn ExternalFlashAttnPort> = None`) permettant l'intégration de plugins d'attention tiers FA2/FA3/FA4, FlashInfer, cuDNN SDPA, ROCm CK ou Metal via `port_name`, `supported_version`, `supports_profile` et `forward_sdpa -> (DenseTensor, DenseTensor)`.
- **`ExternalFlashAttnCFn`** (`crates/synop-compute/src/flash_attn_port/port.rs`) : Signature standard de pointeur de fonction ABI C pour le symbole `synop_ext_flash_attn_fwd_v1` prenant `(stream_ptr, q_ptr, k_ptr, v_ptr, out_ptr, lse_ptr, b, h_q, h_kv, s_q, s_k, head_dim, is_causal, sliding_window, scale, softcap, fa_version) -> i32`.
- **`DynamicLibFlashAttnPort`** (`crates/synop-compute/src/flash_attn_port/port.rs`) : Adaptateur `dlopen` sans crate externe encapsulant `Arc<DynamicLib>` (`synop-hal::pal`) via `load_c_abi(path, name, version, min_sm, max_sm)`. Valide la plage SM `[min_sm..=max_sm]` et la compatibilité ISA avant d'invoquer le symbole ABI C sur le `CudaStream` actif.
- **`FlashAttnBackendRegistry`** (`crates/synop-compute/src/flash_attn_port/port.rs`) : Registre global au processus `OnceLock<RwLock<Vec<Arc<dyn ExternalFlashAttnPort>>>>` avec `global()`, `register()` (insère en tête avec la plus haute priorité de routage), `unregister()` et `find_matching()`.
- **`resolve_flash_attention_version`** (`crates/synop-compute/src/flash_attn_port/dispatch.rs`) : Applique des garde-fous ISA stricts — rejette `Fa3HopperWgmmaTma` sur SM100/SM120 et `Fa4BlackwellTcgen05Tmem` sur SM120 avec `ComputeError::InvalidArgument`, ou bascule par défaut sur `profile.preferred_fa`.
- **`flash_attn_dispatch`** (`crates/synop-compute/src/flash_attn_port/dispatch.rs`) : Répartiteur de plus haut niveau de la Couche 1 : consulte d'abord `FlashAttnBackendRegistry` ; pour des entrées BF16 natives avec `1 <= head_dim <= 128`, route automatiquement vers Hopper WGMMA (`flash_attn_fa3_hopper_wgmma_bf16`) ou Blackwell `tcgen05` (`flash_attn_fa4_blackwell_tcgen05_bf16`) ; sinon lance le noyau NVRTC optimisé pour le SM avec dimensionnement exact de la SMEM ping-pong (`4 * bc_tile * head_dim * 4` pour les CTA FA3/FA4 à 8 warps) ou la référence CPU exacte à softmax en ligne (`cpu_flash_attn_exact`) prenant en charge GQA, le décalage causal `s_k - s_q`, la fenêtre glissante et le softcap.
- **`flash_attn_fa3_hopper_wgmma_bf16`** (`crates/synop-compute/src/flash_attn_port/dispatch.rs`) : Point d'entrée direct Tensor Core 4e génération Hopper SM90a (`compute_90a`) lançant 2 warp-groups (`256` threads, `Br=128, Bc=64`) exécutant `wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16`, en sélectionnant `synop_fa3_hopper_tc_bf16_native_fwd` pour les E/S BF16 ou `synop_fa3_hopper_tc_bf16_fwd` pour les E/S FP32.
- **`flash_attn_fa4_blackwell_tcgen05_bf16`** (`crates/synop-compute/src/flash_attn_port/dispatch.rs`) : Point d'entrée direct Tensor Core 5e génération Blackwell SM100a/SM103a (`compute_100a`) lançant 4 warps (`128` threads = 128 lignes TMEM, `Br=128, Bc=64`) utilisant `tcgen05.mma.cta_group::1.kind::f16` + `tcgen05.alloc`/`ld`/`st`/`dealloc` avec $\le 80\text{ KiB}$ de SMEM et un softmax en ligne sans shuffle.
- **`sdpa`, `sdpa_cached`, `sdpa_bwd`** (`crates/synop-compute/src/ops.rs`) : Passe avant générale d'attention par produit scalaire mis à l'échelle de la Couche 1 (renvoyant `(out, lse)`), passe avant avec cache KV et passe arrière à recalcul exact utilisée par `Tape` d'autograd.

---

### 1.2 Flash-Decoding Split-K, Cascade LSE FlashInfer et attention irrégulière à longueur variable (Varlen)

#### Citations des articles
- **Flash-Decoding** : Tri Dao, Daniel Haziza, Francisco Massa, Grigory Sizov. *"Flash-Decoding for long-context inference"*. Blog technique PyTorch & Stanford CRFM, octobre 2023. [`pytorch.org/blog/flash-decoding/`](https://pytorch.org/blog/flash-decoding/) · [`crfm.stanford.edu/2023/10/12/flashdecoding.html`](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)
- **FlashInfer** : Zihao Ye, Lequn Chen, Ruihang Lai, Wuwei Lin, Yineng Zhang, Stephanie Wang, Tianqi Chen, Baris Kasikci, Vinod Grover, Arvind Krishnamurthy, Luis Ceze. *"FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving"*. 2025. [`arXiv:2501.01005`](https://arxiv.org/abs/2501.01005)

#### Idée centrale et formulation mathématique
Lors du décodage autorégressif ($S_q = 1$, petite taille de lot $B$), ne paralléliser que sur $(B, H)$ sous-utilise fortement les GPU modernes. **Flash-Decoding** partitionne la séquence KV en $P$ tranches (`num_splits`), calcule les sorties partielles $(O^{(p)}, \text{LSE}^{(p)})$ en parallèle sur les SM, puis les fusionne par une **réduction Log-Sum-Exp** exacte. **FlashInfer** généralise cette algèbre à l'**attention en cascade / à préfixe partagé (Cascade / Shared-Prefix Attention)** et à l'**empaquetage irrégulier à longueur variable (`cu_seqlens`)**, combinant une étape de préfixe partagé $(O_1, L_1)$ avec une étape de suffixe propre à chaque requête $(O_2, L_2)$ de manière strictement identique à une attention complète en une seule passe :

$$L_{\text{merged}} = \max(L_1, L_2) + \ln\!\left(e^{L_1 - \max(L_1, L_2)} + e^{L_2 - \max(L_1, L_2)}\right)$$

$$O_{\text{merged}} = e^{L_1 - L_{\text{merged}}} O_1 + e^{L_2 - L_{\text{merged}}} O_2$$

#### Objets implémentés dans SynOP (`synop-compute/src/serving_attn.rs`)
- **`VarlenFlashAttnParams`** : Structure de configuration copiable (`scale`, `is_causal`, `sliding_window: Option<usize>`, `logit_softcap: Option<f32>`) dotée des constructeurs `causal(head_dim)` et `bidirectional(head_dim)`.
- **`flash_attn_varlen`** : FlashAttention irrégulière sans remplissage (zero-padding) sur des requêtes empaquetées `[total_q, H_q, D]` et des clés/valeurs `[total_k, H_kv, D]` indexées par `cu_seqlens_q[B+1]` et `cu_seqlens_k[B+1]` (`I32`, construit avec `i32_tensor_from_slice`). Prend en charge GQA (`H_q % H_kv == 0`, `1 <= head_dim <= 256`), la fenêtre glissante et le softcap, et renvoie `(out, lse)` en natif sur CPU ou CUDA NVRTC. Alimente la mise en lots continue (continuous batching), le pré-remplissage par segments mixte pré-remplissage+décodage et `HNetRaggedBackbone`.
- **`cascade_merge_lse`** : Fusionneur LSE exact en deux étapes prenant `(o1, lse1, o2, lse2)` (convertissant automatiquement les sorties non-F32 en FP32 pour l'accumulation avant reconversion) en natif sur CPU ou CUDA NVRTC. Utilisé par le service Cascade à préfixe partagé (`ComposableKvCache::attend_cascade_prefix_batch`), le décodage à puits d'attention double branche StreamingLLM (`attention_sink_decode_ex`, `turboquant_sink_attention_ex`) et le parallélisme de contexte Ring Attention.

---

### 1.3 FlexAttention (Modification programmable des scores et masques par blocs)

#### Citation de l'article
- **FlexAttention** : Juechu Dong, Boyuan Feng, Driss Guessous, Yanbo Liang, Horace He. *"FlexAttention: A Programming Model for Generating Optimized Attention Kernels"*. 2024. [`arXiv:2412.05496`](https://arxiv.org/abs/2412.05496)

#### Idée centrale et formulation mathématique
Plutôt que d'écrire des noyaux fusionnés sur mesure pour chaque combinaison de masque et de biais (causal, fenêtre glissante, ALiBi, softcap, masques de documents empaquetés), FlexAttention définit une fonction programmable de **modification des scores** $f_{\text{mod}}$ appliquée à l'intérieur de la boucle interne pavée de FlashAttention, conjointement à un **`block_mask`** à gros grain qui saute les tuiles entièrement masquées :

$$\tilde{S}_{b,h,q,k} = f_{\text{mod}}\!\left(\tau\, q_{b,h,q}^\top k_{b,h,k},\ b,\ h,\ q,\ k\right)$$

#### Objet implémenté dans SynOP (`synop-compute/src/ops.rs`)
- **`flex_attention_fwd`** : Noyau CPU + CUDA NVRTC de la Couche 1 sur tenseurs 4D `[B, H, S, D]` (`F32`/`BF16`/`F16`) acceptant `score_mod: FlexScoreMod` (`none`, `causal`, `sliding_window`, `alibi`, `softcap`, `causal_softcap`, `sliding_window_softcap`, `document_mask`), `window_size`, `scale`, `softcap`, ainsi que les tenseurs optionnels `alibi_slopes`, `doc_ids` et `block_mask`.

---

## Section 2 : Projections d'attention, encodages de position et fondations Transformer

### 2.1 Attention à requêtes groupées (GQA), attention à fenêtre glissante (SWA) et écrêtage doux des logits (Logit Soft-Capping)

#### Citations des articles
- **GQA** : Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, Sumit Sanghai. *"GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints"*. EMNLP 2023. [`arXiv:2305.13245`](https://arxiv.org/abs/2305.13245)
- **Sliding Window Attention (Mistral 7B)** : Albert Q. Jiang, Alexandre Sablayrolles, Arthur Mensch, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, et al. (Mistral AI). *"Mistral 7B"*. 2023. [`arXiv:2310.06825`](https://arxiv.org/abs/2310.06825)
- **Entrelacement local-global et écrêtage doux des logits (Gemma 2)** : Gemma Team (Google DeepMind). *"Gemma 2: Improving Open Language Models at a Practical Size"*. 2024. [`arXiv:2408.00118`](https://arxiv.org/abs/2408.00118)

#### Idée centrale et formulation mathématique
- **GQA** : Partitionne $H_q$ têtes de requêtes en $H_{kv}$ groupes ($g = H_q / H_{kv}$), partageant une tête $(K, V)$ par groupe (`MHA` lorsque $H_{kv} = H_q$, `MQA` lorsque $H_{kv} = 1$), ce qui réduit d'un facteur $g\times$ la mémoire du cache KV et la bande passante de décodage tout en préservant la qualité de MHA.
- **SWA** : Restreint la visibilité de l'attention à $q - W < k \le q$, bornant l'empreinte KV par couche à $O(W)$ tandis que $L$ couches empilées conservent un champ réceptif effectif en $O(L \cdot W)$.
- **Écrêtage doux des logits (Logit Soft-Capping)** : Borne de façon lisse les scores d'attention bruts avant le softmax via $S' = c \cdot \tanh(S / c)$ ($c > 0$) afin de prévenir l'explosion des logits d'attention dans les réseaux profonds ou larges.

#### Objets implémentés dans SynOP (`synop-nn/src/universal_attn/`)
- **`AttentionMaskMode`** (`config.rs`) : Énumération exhaustive à 6 variantes couvrant :
  - `Causal` ($k \le q$)
  - `Bidirectional` (encodeur/DiT/ViT non masqué)
  - `SlidingWindow { window_size }` ($q - W < k \le q$)
  - `CrossAttention` (Q depuis `PORT_HIDDEN`, KV depuis `PORT_ENCODER_KV`/`PORT_COND`)
  - `BlockDiffusion { block_size }` (causal entre blocs $\lfloor k/B \rfloor \le \lfloor q/B \rfloor$, bidirectionnel à l'intérieur de chaque bloc)
  - `HybridPrefixBidirectional { prefix_len, block_len }` (préfixe propre causal TiDAR + suffixe d'ébauche/vérification bidirectionnel par blocs en une seule passe)
- **`AttentionProjectionKind`** (`config.rs`) : Énumération sélectionnant `StandardGqa { wq, wk, wv, n_heads, n_kv_heads, head_dim }` (imposant `n_heads % n_kv_heads == 0`) ou `MultiHeadLatent { wq_a, wq_b, wkv_a, wk_b, wv_b, n_heads, q_lora_rank, kv_lora_rank, qk_head_dim, v_head_dim }`.
- **`UniversalAttentionConfig`** (`config.rs`) : Structure de configuration complète (`d_model`, `kv_in_dim`, `n_heads`, `n_kv_heads`, `head_dim`, `mask_mode`, `pos_encoding`, `qk_norm`, `qk_norm_eps`, `logit_softcap`, `use_bias`) avec les préréglages `causal_gqa`, `bidirectional` et `cross_attention`.
- **`UniversalAttention`** (`config.rs`, `forward.rs`) : Module d'attention unifié de la Couche 3 implémentant `Module`, `PortModule` et `SequenceMixer` (`mixer_kind() == SequenceMixerKind::SoftmaxAttention`) avec propagation complète de `ParamOverlay` (LoRA/Adaptateur/Quantification). Exécute un routage zéro D2H en trois niveaux dans `general_sdpa` : (1) `sdpa` L1 fusionné pour les modes standard `Causal`/`Bidirectional`/`CrossAttention` ; (2) `block_diffusion_attn_fwd` L1 fusionné pour SWA, softcap, `BlockDiffusion` et `HybridPrefixBidirectional` ; (3) GEMM par lots résidant sur périphérique + `softmax` général pour ALiBi, biais relatif 2D, `v_head_dim` asymétrique MLA et masques additifs arbitraires.

---

### 2.2 Attention latente multi-têtes (MLA — DeepSeek-V2 et DeepSeek-V3)

#### Citations des articles
- **DeepSeek-V2** : DeepSeek-AI. *"DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model"*. 2024. [`arXiv:2405.04434`](https://arxiv.org/abs/2405.04434)
- **DeepSeek-V3** : DeepSeek-AI. *"DeepSeek-V3 Technical Report"*. 2024. [`arXiv:2412.19437`](https://arxiv.org/abs/2412.19437)

#### Idée centrale et formulation mathématique
MLA remplace la mise en cache KV multi-têtes complète par une compression conjointe clé-valeur de bas rang dans un vecteur latent partagé $c_t^{KV} \in \mathbb{R}^{d_c}$ ($d_c \ll H \cdot d_h$), associé à une petite **clé RoPE découplée** $k_t^R \in \mathbb{R}^{d_r}$ :

$$c_t^{KV} = W^{DKV} h_t, \qquad k_t^C = W^{UK} c_t^{KV}, \qquad v_t^C = W^{UV} c_t^{KV}, \qquad k_t^R = \operatorname{RoPE}(W^{KR} h_t)$$

Lors du décodage, l'**absorption matricielle** replie directement $W^{UK}$ dans la projection des requêtes ($q_{\text{abs}} = q^C (W^{UK})^\top$) afin que les scores d'attention soient calculés directement sur les vecteurs latents mis en cache sans jamais matérialiser les clés ni les valeurs complètes :

$$(q_t^C)^\top (W^{UK} c_j^{KV}) + (q_t^R)^\top k_j^R = \left((W^{UK})^\top q_t^C\right)^\top c_j^{KV} + (q_t^R)^\top k_j^R$$

#### Objets implémentés dans SynOP (`synop-nn`, `synop-compute`, `synop-serve`)
- **`UniversalAttention::new_mla` et `AttentionProjectionKind::MultiHeadLatent`** (`crates/synop-nn/src/universal_attn/config.rs`, `forward.rs`) : Détient `wq_a` (`d_model -> q_lora_rank`), `wq_b` (`q_lora_rank -> n_heads * qk_head_dim`), `wkv_a` (`d_model -> kv_lora_rank`), `wk_b` (`kv_lora_rank -> n_heads * qk_head_dim`), `wv_b` (`kv_lora_rank -> n_heads * v_head_dim`) et `wo` (`n_heads * v_head_dim -> d_model`) avec chemins `ParamOverlay` LoRA complets (`q_a_proj`, `q_b_proj`, `kv_a_proj`, `k_b_proj`, `v_b_proj`, `o_proj`).
- **`mla_dense_fwd`** (`crates/synop-compute/src/ops.rs`) : Noyau MLA dense absorbé de la Couche 1 prenant `q_nope [B, H, S_q, d_c]`, `q_pe [B, H, S_q, d_r]`, `c_kv [B, S_kv, d_c]` et `k_pe [B, S_kv, d_r]` (chemin rapide CUDA pour `d_c <= 512, d_r <= 128`, `F32`/`BF16`/`F16`).
- **`absorbed_mla_paged_attention`** (`crates/synop-compute/src/serving_attn.rs`) : Noyau de décodage MLA paginé absorbé de la Couche 1 calculant l'attention directement sur des pages latentes physiques `c_kv_cache [num_blocks, block_size, r]` (`1 <= r <= 512`) via `block_tables` et `context_lens`, et renvoyant `(out_latent [B, H, r], lse [B, H])` sur CPU et CUDA NVRTC.
- **`MlaLatentKvCache`**, **`MlaLatentKvStats`**, **`OffloadedMlaSequence`** (`crates/synop-serve/src/exec/composable_kv/mla_cache.rs`) : Cache latent paginé de production de la Couche 5 prenant en charge trois régimes de stockage automatiques : (1) `FusedF32` (`[B_phys, blk, r + d_pe]` lorsque `r + d_pe <= 512`, exécutant `absorbed_mla_paged_attention` fusionné), (2) `SplitF32` (`c_kv` et `k_pe` séparés lorsque `r + d_pe > 512`), et (3) `TurboQuantLatent` (compactant `c_kv` via `TurboQuantPagedKvBuffers` complété à une puissance de 2 `storage_r <= 512` tout en conservant `k_pe` en FP32 exact). Prend en charge le décodage dynamique épars par blocs Quest (`set_block_sparse`), `fork_sequence` CoW zéro-copie, `rewind_sequence` spéculatif et la préemption complète D2H/H2D (`offload_sequence_to_host` / `restore_sequence_from_host`).

---

### 2.3 RoPE, YaRN, M-RoPE multimodal 3D et ALiBi

#### Citations des articles
- **RoPE** : Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, Yunfeng Liu. *"RoFormer: Enhanced Transformer with Rotary Position Embedding"*. 2021. [`arXiv:2104.09864`](https://arxiv.org/abs/2104.09864)
- **YaRN** : Bowen Peng, Jeffrey Quesnelle, Honglu Fan, Enrico Shippole. *"YaRN: Efficient Context Window Extension of Large Language Models"*. ICLR 2024. [`arXiv:2309.00071`](https://arxiv.org/abs/2309.00071)
- **3D Multimodal M-RoPE** : Peng Wang, Shuai Bai, Sinan Tan, Shijie Wang, Zhihao Fan, Jinze Bai, et al. (Qwen Team). *"Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution"*. 2024. [`arXiv:2409.12191`](https://arxiv.org/abs/2409.12191)
- **ALiBi** : Ofir Press, Noah A. Smith, Mike Lewis. *"Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation"*. ICLR 2022. [`arXiv:2108.12409`](https://arxiv.org/abs/2108.12409)

#### Idée centrale et formulation mathématique
- **RoPE** : Applique des rotations 2D dépendantes de la position $R_{\Theta, m}^d$ aux paires de dimensions $(x_i, x_{i+d/2})$ (NeoX split-half) ou $(x_{2i}, x_{2i+1})$ (interleaved) avec des fréquences inverses $\theta_i = \theta_{\text{base}}^{-2i/d}$, garantissant que $(R_m q)^\top (R_n k) = q^\top R_{n-m} k$ dépend strictement du décalage relatif $n - m$.
- **YaRN (NTK par parties + mise à l'échelle de température)** : Mélange les fréquences interpolées ($\theta_i / s$) et extrapolées ($\theta_i$) le long d'une rampe de longueurs d'onde $[\beta_{\text{fast}}, \beta_{\text{slow}}]$ et remet à l'échelle les logits d'attention par $t^{-1} = m(s)^2$ où $m(s) = 0.1\,\text{mscale}\ln(s) + 1.0$.
- **M-RoPE 3D** : Partitionne les canaux rotatifs en trois sections paires $(d_T, d_H, d_W)$ pilotées par des coordonnées à 3 axes `pos_thw[3, B, S]` (se réduisant au RoPE 1D lorsque $T = H = W$ pour les tokens textuels).
- **ALiBi** : Supprime entièrement les plongements positionnels et ajoute une pénalité linéaire statique sans paramètre $-m_h |q - k|$ dotée de pentes géométriques par tête $m_h = 2^{-8h / H}$ (et de pentes entrelacées par demi-pas lorsque $H$ n'est pas une puissance de 2).

#### Objets implémentés dans SynOP (`synop-compute`, `synop-nn`, `SynOP-Serve`)
- **`rope` et `rope_bwd`** (`crates/synop-compute/src/ops.rs`) : Passe avant et passe arrière analytique RoPE 1D NeoX half-split résidant sur périphérique sur `[B, H, S, D]` avec `theta` et `pos_offset`.
- **`rope_with_pos_ids`** (`crates/synop-compute/src/kv_compress_ops.rs`) : RoPE 1D/partiel général (`0 < rope_dim <= D`, pair) acceptant des `pos_ids` `I32` arbitraires (`[S]` ou `[B, S]`), commutant nativement sur CPU et CUDA entre les dispositions split-half (`interleaved = false`) et entrelacée Meta/DeepSeek (`interleaved = true`).
- **`partial_mrope`** (`crates/synop-compute/src/hybrid_ops.rs`) : Noyau fusionné CPU + CUDA NVRTC de RoPE multimodal 3D entrelacé sur `q [B, H_q, S, D]`, `k [B, H_kv, S, D]` et `pos_thw [3, B, S]` (`I32`), prenant en charge les facteurs rotatifs partiels (par ex. `mrope_section = [11, 11, 10]`, `rotary_dim = 64`, `pass_dim = 192`).
- **`PositionEncodingKind`** (`crates/synop-nn/src/universal_attn/config.rs`, `forward.rs`) : Énumération à 5 variantes (`None`, `Rope { theta, pos_offset }`, `MultiAxisRope { theta, axis_dims: [usize; 3] }`, `Alibi`, `RelativeBias2D { window_h, window_w }`). Inclut `UniversalAttention::apply_multiaxis_rope` résidant sur périphérique, `UniversalAttention::alibi_slopes(n_heads)` exact (gérant les nombres de têtes puissances de 2 et non puissances de 2) et `UniversalAttention::build_relative_position_index_2d`.
- **`YarnScalingConfig`, `yarn_get_mscale`, `apply_yarn_rope_bhsd`** (`SynOP-Serve/src/models/deepseek_mla.rs`) : Implémentation YaRN exacte compatible HuggingFace (`factor`, `original_max_position_embeddings`, `beta_fast`, `beta_slow`, `mscale`, `mscale_all_dim`) calculant le masque de rampe exact, la mise à l'échelle d'amplitude rotative `mscale / mscale_all_dim` et `DeepSeekMlaConfig::attn_scale()` ($d_{qk}^{-1/2} \cdot \text{yarn\_get\_mscale}(s, \text{mscale\_all\_dim})^2$).

---

### 2.4 Fondations RMSNorm et SwiGLU

#### Citations des articles
- **RMSNorm** : Biao Zhang, Rico Sennrich. *"Root Mean Square Layer Normalization"*. NeurIPS 2019. [`arXiv:1910.07467`](https://arxiv.org/abs/1910.07467)
- **SwiGLU** : Noam Shazeer. *"GLU Variants Improve Transformer"*. 2020. [`arXiv:2002.05202`](https://arxiv.org/abs/2002.05202)

#### Idée centrale et formulation mathématique
- **RMSNorm** supprime le recentrage par la moyenne de LayerNorm, conservant l'invariance par remise à l'échelle pour un coût de calcul moindre : $\operatorname{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \varepsilon}} \odot w$. Les variantes modernes ajoutent des poids résiduels centrés en zéro $(1 + w)$ (Gemma/Qwen3-Next), un portillonnage SiLU en sortie $\operatorname{RMSNorm}(x) \odot \operatorname{SiLU}(g)$ (Mamba-2/GDN) ou une modulation affine AdaLN $\operatorname{RMSNorm}(x) \odot (1 + \gamma) + \beta$ (DiT/MMDiT).
- **SwiGLU** remplace les non-linéarités MLP standard par une projection bilinéaire portillonnée : $\operatorname{SwiGLU}(x) = \left(\operatorname{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\right) W_{\text{down}}$.

#### Objets implémentés dans SynOP (`synop-compute`, `synop-nn`)
- **`rmsnorm` et `rmsnorm_bwd`** (`crates/synop-compute/src/ops.rs`) : RMSNorm CPU + CUDA validé par schéma (`RMS_NORM 0x0108`) produisant `(normalized, rstd [F32])` et sa passe arrière exacte.
- **`RmsNorm`** (`crates/synop-nn/src/layers.rs`) : Module de la Couche 3 détenant `weight: DenseTensor [d_model]` (initialisé à l'unité) et `eps: f32`, implémentant `forward_train` (enregistré sur bande), `forward_infer` et `forward_infer_with_overlay`.
- **`rmsnorm_zero_centered`, `rmsnorm_gated`, `adaln_rmsnorm`, `embedding_gather_f32`** (`crates/synop-compute/src/hybrid_ops.rs`) : Noyaux fusionnés CPU + CUDA NVRTC implémentant le RMSNorm centré en zéro ($x \cdot \text{rsqrt}(\overline{x^2}+\varepsilon)\cdot(1+w)$), le RMSNorm portillonné SiLU, le RMSNorm modulé AdaLN diffusable (broadcastable) et la collecte directe de vocabulaire BF16/F32 sans conversion ascendante de tables de plongement de plusieurs Go.
- **`swiglu` et `swiglu_bwd`** (`crates/synop-compute/src/ops.rs`) : Noyaux fusionnés élément par élément $\operatorname{SiLU}(\text{gate}) \odot \text{up}$ en passe avant et passe arrière sur CPU et CUDA.

---

## Section 3 : Attention de pointe native éparse, quantifiée et multimodale

### 3.1 MiniMax Sparse Attention 2 (MSA2), DeepSeek NSA et DeepSeek-V3.2 DSA

#### Citations des articles
- **MiniMax Sparse Attention (MSA)** : MiniMax. *"MiniMax Sparse Attention"*. 2026. [`arXiv:2606.13392`](https://arxiv.org/abs/2606.13392)
- **MiniMax Sparse Attention 2 (MSA2)** : MiniMax. *"MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale"*. 2026. [`arXiv:2612.07395`](https://arxiv.org/abs/2612.07395)
- **Native Sparse Attention (NSA)** : Jingyang Yuan, Huazuo Gao, Damai Dai, Junyu Luo, Liang Zhao, Zhengyan Zhang, et al. (DeepSeek-AI). *"Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention"*. 2025. [`arXiv:2502.11089`](https://arxiv.org/abs/2502.11089)
- **DeepSeek-V3.2 / DSA** : DeepSeek-AI. *"DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models"*. 2025. [`arXiv:2512.02556`](https://arxiv.org/abs/2512.02556)

#### Idée centrale et formulation mathématique
L'attention éparse native alignée sur le matériel remplace l'attention dense en $O(S^2)$ par une co-conception à deux branches : une **branche d'indexation** légère sélectionne les top-$K$ blocs clé-valeur causalement visibles, et une **branche principale** exécute une attention exacte exclusivement sur ces blocs sélectionnés (en incluant toujours le bloc local de la requête).
- **Innovations de MSA2** :
  1. **MQA à KV partagé avec valeur sans rotation** : Stocke un unique vecteur KV partagé $c_j = [R_j c_j^R;\ c_j^N] \in \mathbb{R}^{d_h}$ par token (`16 tokens × 256 dims × 1B FP8 = 4,096 B` = exactement une page OS/PCIe de 4 Ko). Les clés utilisent l'intégralité de $c_j[0..d_h]$ tandis que les valeurs n'utilisent que le suffixe non tourné $v_j = c_j[d_R..d_h]$ ($d_v = d_h - d_R$). En passe arrière, $dK$ et $dV$ fusionnent sur puce en UN SEUL tampon `dKVAccm`.
  2. **Clés d'index Softmax Pool 4× à sonde apprise** : Compresse les clés d'index consécutives post-RoPE $k_j^I$ par fenêtres $W_g$ de taille $C$ à l'aide d'un vecteur sonde calibré $\hat{q} \in \mathbb{R}^{d_I}$ initialisé à $\mathbb{E}[q^I]$ : $\tilde{k}_g = \sum_{j \in W_g} \operatorname{softmax}_j(\hat{q}^\top k_j^I / \sqrt{d_I})\, k_j^I$.
  3. **Notation de blocs Max-Max sur logits bruts sans `exp()`** : Calcule les scores de blocs via $s_{i,b} = \max_{h \in [H_I]} \max_{w \in b} (q_{i,h}^I)^\top \tilde{k}_w / \sqrt{d_I}$ avec **zéro instruction SFU `exp()`**, en empaquetant chaque candidat dans une clé 32 bits préservant l'ordre `(ordered_f16_score << 16) | block_id` (prenant en charge 65 536 blocs = 1M+ tokens).
  4. **Distillation KL sur fenêtres à LSE partagé** : Aligne les logits compressés de l'indexeur $\bar{s}_{h,g}$ sur les probabilités de fenêtres de l'enseignant détaché de la branche principale $P_{h,g}$ via un unique log-normaliseur partagé inter-têtes $\bar{L} = \ln\left(\frac{1}{H_I}\sum_r e^{L_r}\right)$, se décomposant en $\mathcal{L}_{\text{distill}} + \mathcal{L}_{\text{head}}$ tout en excluant le bloc local pour éviter toute fuite causale.
  5. **Préchargement anticipé sur 2 couches** : Transmet l'état caché $x'_{n-2}$ de la couche $n-2$ à travers `lookahead_norm` + l'indexeur de la couche $n$ afin de précharger des pages KV FP8 de 4 Ko depuis la RAM hôte deux couches à l'avance.
- **NSA** : Combine trois branches portillonnées (tokens compressés à gros grain, top-$N$ blocs sélectionnés à grain fin et fenêtre glissante locale) entraînées de bout en bout.

#### Objets implémentés dans SynOP (`synop-compute`, `synop-nn`, `synop-serve`)
- **`msa2_softmax_pool_keys_fwd`** (`crates/synop-compute/src/frontier_ops.rs`) : Noyau CPU + CUDA NVRTC (`synop_msa2_softmax_pool_keys_fwd`) exécutant un Softmax Pool à sonde apprise pavé en registres sur `k_idx [B, S, d_I]` avec `1 <= win_c <= 16`.
- **`pack_msa2_score_block_u32` et `unpack_msa2_block_id`** (`crates/synop-compute/src/frontier_ops.rs`) : Encodeur/décodeur par inversion de bits signe-magnitude IEEE-754 F16 produisant des clés `u32` `(score_code << 16) | block_id` triables de façon monotone.
- **`msa2_exp_free_block_score_topk`** (`crates/synop-compute/src/frontier_ops.rs`) : Noyau CPU + CUDA NVRTC (`synop_msa2_exp_free_block_score_fwd`) calculant les scores de blocs causaux Max-Max sans `exp()` et la sélection Top-K sur `u32` empaquetés avec inclusion garantie du bloc local.
- **`msa2_shared_kv_sparse_attn_fwd` et `msa2_shared_kv_sparse_attn_bwd`** (`crates/synop-compute/src/frontier_ops.rs`) : Noyaux épars MQA à KV partagé Q-externe / KV-interne en passe avant et passe arrière (`synop_msa2_shared_kv_sparse_attn_fwd` / `_bwd`) découpant les valeurs sans rotation `kv_shared[d_r..d_h]` et fusionnant $dK$ + $dV$ dans un unique accumulateur atomique sur puce `dkv_accm`.
- **`msa2_shared_lse_window_kl_loss`** (`crates/synop-compute/src/frontier_ops.rs`) : Perte exacte de distillation KL sur fenêtres à LSE partagé renvoyant `(l_kl, l_head)` tout en masquant le bloc local de la requête.
- **`KvSequenceCompressor`** (`crates/synop-nn/src/sparse_attn.rs`) : SPI compatible `dyn` (`compressor_name`, `compression_ratio`, `compress_keys`) dotée de 5 implémentations concrètes :
  - **`IdentityCompressor`** : Indexeur de tokens 1:1 (DeepSeek DSA).
  - **`AvgPoolCompressor`** : Pooling moyen par fenêtres via `avg_pool_keys_fwd` (Qwen QSA).
  - **`SoftmaxPoolCompressor`** : Détient `probe_q [d_idx]` apprenable avec `calibrate_from_queries` ($\hat{q} = \mathbb{E}[q^I]$) et dispatche vers `msa2_softmax_pool_keys_fwd` (MSA2).
  - **`FpsL2KMeansCompressor`** : Échantillonnage du point le plus éloigné (Farthest-Point-Sampling) déséquilibré (initialisé depuis la clé de norme L2 maximale) + K-Means L2 de Lloyd par bloc préservant les clés aberrantes (MSA2 Annexe G / CSA).
  - **`HeavyKvCompressor`** : Clé « heavy-hitter » de norme maximale mélangée à la moyenne de la fenêtre via `residual_blend` (DeepSeek HCA).
- **`SparseAttentionVariant`, `SparseAttentionConfig`, `SparseAttentionBlock`** (`crates/synop-nn/src/sparse_attn.rs`) : Module unifié `Module + PortModule + SequenceMixer` prenant en charge `Msa2`, `Dsa`, `Csa`, `Hca`, `Qsa` et `GatedMla` (porte de sortie SiLU `o_gate_proj`). Expose les ports de paquets de préchargement anticipé et de distillation `PORT_LOOKAHEAD_HIDDEN`, `PORT_PRECOMPUTED_TOPK`, `PORT_SELECTED_TOPK` et `PORT_AUX_KL_LOSS`, avec `compute_indexer_topk` et `forward_detailed`.
- **`OffloadedKvPage`, `OffloadPrefetchStats`, `LookaheadPrefetchTicket`, `OffloadedSparseKvPrefetcher`** + constantes `MSA2_OFFLOAD_BLOCK_TOKENS` (`16`), `MSA2_OFFLOAD_HEAD_DIM` (`256`), `MSA2_OFFLOAD_PAGE_BYTES` (`4096`) (`crates/synop-serve/src/offload_kv.rs`) : Stockage en RAM hôte de pages FP8 E4M3 de 4 Ko (`quantize_from_f32` / `dequantize_to_f32` mis à l'échelle par `max_abs / 240.0`), cache LRU HBM borné, préchargement anticipé sur 2 couches `schedule_lookahead_prefetch` et assemblage D2D zéro D2H via `consume_prefetched_blocks`.
- **`nsa_attention_fwd`, `dilated_sparse_attn_fwd`, `hca_attention_fwd`, `csa_attention_fwd`, `gdla_attention_fwd`** (`crates/synop-compute/src/ops.rs`) : Noyaux directs CPU + CUDA de la Couche 1 pour DeepSeek NSA à 3 branches, l'attention dilatée de style LongNet, Heavily/Compressed Sparse Attention (HCA/CSA) et Grouped Differential Latent Attention (GDLA).

---

### 3.2 Attention éparse quantifiée et vidéo multimodale (SageAttention, Radial Attention, SVG2)

#### Citations des articles
- **SageAttention** : Jintao Zhang, Jia Wei, Pengle Zhang, Jun Zhu, Jianfei Chen. *"SageAttention: Accurate 8-Bit Attention for Plug-and-play Inference Acceleration"*. ICLR 2025. [`arXiv:2410.02367`](https://arxiv.org/abs/2410.02367)
- **SageAttention2** : Jintao Zhang, Haofeng Huang, Pengle Zhang, Jia Wei, Jun Zhu, Jianfei Chen. *"SageAttention2: Efficient Attention with Thorough Outlier Smoothing and Per-thread INT4 Quantization"*. ICML 2025. [`arXiv:2411.10958`](https://arxiv.org/abs/2411.10958)
- **Radial Attention** : Xingyang Li, Muyang Li, Tianle Cai, Haocheng Xi, Shuo Yang, Yujun Lin, et al. *"Radial Attention: O(n log n) Sparse Attention with Energy Decay for Long Video Generation"*. 2025. [`arXiv:2506.19852`](https://arxiv.org/abs/2506.19852)
- **Sparse VideoGen2 (SVG2)** : Shuo Yang, Haocheng Xi, Yilong Zhao, Muyang Li, Jintao Zhang, Han Cai, et al. *"Sparse VideoGen2: Accelerate Video Generation with Sparse Attention via Semantic-Aware Permutation"*. 2025. [`arXiv:2505.18875`](https://arxiv.org/abs/2505.18875)

#### Idée centrale et formulation mathématique
- **SageAttention (Lissage des valeurs aberrantes de clés + INT8 par blocs)** : Exploite l'invariance par translation du softmax ($\operatorname{softmax}(q^\top (K - \mathbf{1}\bar{k}^\top)) = \operatorname{softmax}(q^\top K)$) en soustrayant la moyenne par canal des clés $\bar{k}_d = \frac{1}{N}\sum_t K_{t,d}$ pour supprimer les valeurs aberrantes massives de canaux avant la quantification INT8 symétrique par blocs ($\hat{Q}, \hat{K} \in [-127, 127]$), tout en conservant le softmax et l'accumulation des valeurs en haute précision.
- **Radial Attention (Décroissance d'énergie spatio-temporelle en $O(N \log N)$)** : L'énergie d'attention d'un DiT vidéo décroît géométriquement avec la distance temporelle $\Delta t = |t_q - t_k|$. Attribuer une demi-largeur de fenêtre spatiale $b(\Delta t) = \max\!\left(1,\ \lfloor W_0 / 2^{\lfloor \log_2(\Delta t + 1) \rfloor} \rfloor\right)$ réduit la complexité de $O(N^2)$ à $O(N \log N)$.
- **SVG2 (Permutation par K-Means sensible à la sémantique)** : Plutôt que de masquer les tokens selon des coordonnées spatiales fixes (ce qui fragmente la mémoire en lectures dispersées), SVG2 regroupe les clés par K-Means de Lloyd, permute $(K, V)$ en blocs sémantiques contigus, route les requêtes par rapport aux centroïdes des clusters (`top_k_clusters`), exécute une attention par blocs dense et disperse les sorties en retour.

#### Objets implémentés dans SynOP (`synop-compute/src/multimodal_frontier_ops.rs`)
- **`sage_smooth_quant_attn`** : Noyau CPU + CUDA NVRTC sur `[B, H_q, N, D]` / `[B, H_kv, N, D]` (`H_q % H_kv == 0`) effectuant la soustraction de la moyenne par canal des clés, la quantification INT8 symétrique par `block_size` (`[-127, 127]`), le calcul des scores par produit scalaire entier déquantifié, le softmax stabilisé en ligne et l'agrégation des valeurs en FP32 (avec masquage `causal` optionnel).
- **`radial_spatiotemporal_attn`** : Noyau CPU + CUDA NVRTC indexant les séquences 3D `(T, S)` comme `i = t * spatial_tokens + s` avec décroissance spatiale hiérarchique exacte `band(dt) = (base_band_width >> floor_log2(dt + 1)).max(1)` et masquage optionnel des trames futures `causal_temporal`. Renvoie `(out [B, H, N, D], active_density)`, les bandes larges sur trame unique coïncidant exactement avec le SDPA dense.
- **`svg2_semantic_block_sparse_attn`** : Noyau CPU + CUDA NVRTC exécutant un K-Means de Lloyd déterministe à initialisation par pas régulier (`num_clusters`, `kmeans_iters`) par `(batch, h_kv)`, la permutation contiguë par clusters, la notation des centroïdes avec sélection `top_k_clusters` (forçant l'inclusion du propre cluster de chaque requête afin de garantir une normalisation softmax strictement positive), l'attention éparse par blocs et la dispersion inverse. Renvoie `(out, active_density)` et retrouve exactement le SDPA dense lorsque `top_k_clusters == num_clusters`.

---

## Section 4 : Mémoire KV de service à contexte long, arbres de préfixes, élagage et quantification en ligne

### 4.1 PagedAttention (vLLM) et RadixAttention (SGLang)

#### Citations des articles
- **PagedAttention (vLLM)** : Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica. *"Efficient Memory Management for Large Language Model Serving with PagedAttention"*. SOSP 2023. [`arXiv:2309.06180`](https://arxiv.org/abs/2309.06180)
- **RadixAttention (SGLang)** : Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, Ying Sheng. *"SGLang: Efficient Execution of Structured Language Model Programs"*. NeurIPS 2024. [`arXiv:2312.07104`](https://arxiv.org/abs/2312.07104)

#### Idée centrale et formulation mathématique
- **PagedAttention** : Partitionne le cache KV de chaque séquence en blocs logiques de taille fixe de $B_{\text{tok}}$ tokens associés par une table de blocs par séquence $\pi_s[j] \in \{0, \dots, M-1\}$ à des pages physiques non contiguës. Élimine la fragmentation interne et externe et permet la copie sur écriture (CoW) en $O(1)$ par page pour la recherche par faisceau et les préfixes partagés.
- **RadixAttention** : Organise les pages KV mises en cache dans un **arbre radix** LRU indexé par des séquences de pages de tokens, permettant la réutilisation automatique des préfixes dans les dialogues multi-tours, les agents et les invites few-shot sans recalculer le pré-remplissage.

#### Objets implémentés dans SynOP (`synop-compute/src/serving_attn.rs`, `synop-serve/src/core/kv/`, `synop-serve/src/core/prefix_radix.rs`)
- **`KvCacheStorageMode`** (`serving_attn.rs`) : Énumération de format de stockage (`F32`, `Int8PerToken`, `Fp8E4M3PerToken`).
- **`PagedAttentionParams`** (`serving_attn.rs`) : Configuration de décodage (`scale`, `num_splits`, `kv_mode`, `sliding_window`, `num_sink_tokens`, `logit_softcap`) avec `default_for_head_dim`.
- **`paged_kv_scatter` et `paged_attention_splitk`** (`serving_attn.rs`) : Noyaux CPU + CUDA NVRTC de la Couche 1 dispersant les nouveaux tokens `[N, H_kv, D]` dans des dalles physiques `[num_blocks, block_size, H_kv, D]` (avec quantification INT8/FP8 fusionnée) et exécutant un FlashDecoding Split-K non contigu avec réduction LSE softmax en ligne, GQA, fenêtre glissante, visibilité des puits (`t < num_sink_tokens || t >= ctx_len - window`), softcap et déquantification à la volée.
- **`PagedBlockId`, `PageLeaseKind`, `KvQuantKind`** (`core/kv/types.rs`) : Identifiants POD à disposition fixe — `PagedBlockId(u32)` sur 4 octets, `PageLeaseKind` sur 1 octet (`DmaRead`/`DmaWrite`/`HostSwapDma`) et `KvQuantKind` sur 1 octet (`UnquantizedDense`, `Fp8E4M3Fn`, `Fp8E5M2`, `Fp8E4M3Fnuz`, `Int4SymmetricGroup`, `Int4AsymmetricGroup`, `MlaCompressedLatent`, `TurboQuant3Bit`, `TurboQuant4Bit`).
- **`KvPageEntry` (16B), `KvRewindReceipt` (32B), `KvBlockQuantDesc` (48B), `SeqLayerReady` (64B)** (`core/kv/types.rs`) : POD C99 purs dont la taille et l'alignement sont vérifiés à la compilation. `KvBlockQuantDesc` calcule exactement `block_bytes` pour les dispositions F32 dense et TurboQuant 3/4 bits, émet une empreinte FNV-1a 32 bits `quant_fingerprint()` empêchant l'empoisonnement du cache radix inter-précisions, et vérifie la compatibilité matérielle de dtype via `resolve_dtype_for_profile`. `SeqLayerReady` embarque une barrière DMA `HalEventToken` de 24 octets pour les réveils d'ordonnanceur à latence nulle (`deliver_to`).
- **`PagedKvPool`, `PagedBlockLease`, `PageLeaseGuard`** (`core/kv/pool.rs`) : Pool de pages physiques utilisant un unique mot d'état `AtomicU64` compacté par bits par bloc (`[ref:24 | dma_pin:24 | gen:12 | flags:4]`). `PagedBlockLease` fournit une possession RAII à comptage de références, `clone_ref()` (CoW en $O(1)$) et `acquire_dma_pin()`. `PageLeaseGuard` verrouille les pages physiques contre la préemption, l'éviction et le retour arrière spéculatif UAF jusqu'à la fin du DMA (`dma_pin_cnt == 0`).
- **`KvBlockTable` (`PagedKvBlockTable`) et `KvCacheManager`** (`core/kv/manager.rs`) : Correspondance logique-vers-physique par séquence avec `attach_prefix_leases`, `cow_fork` et `truncate_to_tokens` (libérant immédiatement les pages de queue non épinglées tout en marquant `FLAG_DEFERRED_RECLAIM` les pages épinglées DMA). `KvCacheManager` orchestre l'allocation multi-séquences, le préchauffage de réserve, la récupération OOM (`OOM_PRIORITY = 48`, libérations strictement hors verrou), la sûreté par époque de fork (`ForkEpochStamp`) et l'échange entrée/sortie avec l'hôte.
- **`RadixEdgeKey`** (`core/prefix_radix.rs`) : Clé d'isolation 4-uplet sans collision `(page_tokens, adapter_slot_id, mm_hash: ModalityHash, quant_fingerprint)` avec hachage FNV-1a 64 bits précalculé — empêchant structurellement l'empoisonnement du cache KV inter-LoRA, inter-modalités et inter-précisions.
- **`PrefixCacheMetrics` (64B POD), `RadixEvictionGuard`, `PrefixMatchResult`, `PrefixRadixCache`** (`core/prefix_radix.rs`) : Cache de préfixes radix LRU adossé à une arène (`OOM_PRIORITY = 8`, récupéré en premier dans l'échelle OOM) offrant `match_prefix_and_fork` (CoW en $O(1)$/page + verrou d'éviction de branche RAII), `insert_committed_prefix`, `release_sequence_prefix_refs` et `evict_lru_pages` sûr vis-à-vis de l'épinglage DMA (sautant les pages épinglées et libérant les baux strictement hors verrous).

---

### 4.2 StreamingLLM, SnapKV, FastKV (TSP), DuoAttention et parcimonie dynamique par blocs Quest

#### Citations des articles
- **StreamingLLM** : Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, Mike Lewis. *"Efficient Streaming Language Models with Attention Sinks"*. ICLR 2024. [`arXiv:2309.17453`](https://arxiv.org/abs/2309.17453)
- **SnapKV** : Yuhong Li, Yingbing Huang, Bowen Yang, Bharat Venkitesh, Acyr Locatelli, Hanchen Ye, Tianle Cai, Patrick Lewis, Deming Chen. *"SnapKV: LLM Knows What You are Looking for Before Generation"*. NeurIPS 2024. [`arXiv:2404.14469`](https://arxiv.org/abs/2404.14469)
- **FastKV (TSP)** : Dongwon Jo, Jiwon Song, Yulhwa Kim, Jae-Joon Kim. *"FastKV: KV Cache Compression for Fast Long-Context Processing with Token-Selective Propagation"*. ACL Findings 2025. [`arXiv:2502.01068`](https://arxiv.org/abs/2502.01068)
- **DuoAttention** : Guangxuan Xiao, Jiaming Tang, Jingwei Zuo, Junxian Guo, Shang Yang, Haotian Tang, Yao Fu, Song Han. *"DuoAttention: Efficient Long-Context LLM Inference with Retrieval and Streaming Heads"*. ICLR 2025. [`arXiv:2410.10819`](https://arxiv.org/abs/2410.10819)
- **Quest** : Jiaming Tang, Yilong Zhao, Kan Zhu, Guangxuan Xiao, Baris Kasikci, Song Han. *"Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference"*. ICML 2024. [`arXiv:2406.10774`](https://arxiv.org/abs/2406.10774)

#### Idée centrale et formulation mathématique
- **StreamingLLM** : Conserve $S_{\text{sink}}$ tokens initiaux (absorbant l'excédent de masse de probabilité softmax) plus une fenêtre glissante de $W$ tokens récents, maintenant la mémoire KV en $O(1)$ sur des flux de génération infinis.
- **SnapKV** : Utilise la fenêtre d'observation finale $W_{\text{obs}}$ de l'invite pour voter sur l'importance historique des tokens $I_{h, j} = \frac{1}{W_{\text{obs}} g}\sum_{q \in W_{\text{obs}}}\sum_{h_q \in G(h)} \operatorname{softmax}(q_{h_q}^\top K_h / \sqrt{d})_j$, lisse $I_{h,\cdot}$ via un pooling 1D (`Max` ou `Avg` de noyau $k$) pour préserver les grappes sémantiques contiguës, épingle les puits + la fenêtre d'observation et conserve les top-$K$ tokens intermédiaires par tête.
- **FastKV (TSP)** : Évalue l'importance à une couche choisie à mi-profondeur $\ell_{\text{TSP}}$ et ne propage qu'une fraction $\rho_{\text{TSP}}$ des états cachés aux couches plus profondes (réduisant les FLOP de pré-remplissage), **découplant** proprement la propagation des tokens en pré-remplissage des budgets de rétention SnapKV par couche en décodage.
- **DuoAttention** : Sépare globalement les têtes KV en **têtes de récupération (Retrieval heads)** (conservant le KV complet ou budgété SnapKV) et **têtes de flux continu (Streaming heads)** (utilisant un KV borné puits + fenêtre), en réordonnant les poids de projection afin que les deux sous-ensembles occupent des tranches de têtes contiguës sans aucun surcoût de rassemblement (gather).
- **Quest** : Conserve intacts et sans perte tous les blocs KV physiques tout en maintenant des boîtes englobantes par coordonnée pour chaque bloc $(k_{\min}[b,h,d], k_{\max}[b,h,d])$ et en notant chaque bloc candidat face à la requête de décodage courante via sa borne supérieure exacte de produit scalaire :

$$U_{b, h_{kv}} = \max_{h_q \in G(h_{kv})} \tau \sum_{d=0}^{D-1} \max\!\left(q_{h_q,d} \cdot k_{\min}[b,h_{kv},d],\ q_{h_q,d} \cdot k_{\max}[b,h_{kv},d]\right)$$

#### Objets implémentés dans SynOP (`synop-compute/src/kv_compress_ops.rs`, `serving_attn.rs`, `synop-serve/src/exec/composable_kv/`)
- **`KvPoolKind` et `ObsWindowSelectParams`** (`kv_compress_ops.rs`) : Énumération de pooling 1D (`Max`/`Avg`) et ensemble de paramètres de sélection (`obs_window`, `num_sink_tokens`, `kv_budget`, `pool_kernel`, `pool_kind`, `scale`, `logit_softcap`, `shared_across_heads`).
- **`obs_window_attn_scores`, `pool1d_importance_scores`, `select_obs_window_indices`, `gather_kv_by_head_indices`** (`kv_compress_ops.rs`) : Pipeline complet CPU + CUDA NVRTC de la Couche 1 calculant les scores d'attention de fenêtre d'observation causale moyennés GQA `[H_kv, S]`, le pooling 1D symétrique, la sélection déterministe strictement croissante des indices conservés (`[K]` partagé ou `[H_kv, K]` par tête) et le compactage KV dense dans `[K, H_kv, D]`.
- **`compute_head_retrieval_scores`, `reorder_weight_rows_by_heads`, `reorder_weight_cols_by_heads`** (`kv_compress_ops.rs`) : Primitive de calibration DuoAttention de la Couche 1 calculant la masse d'attention sur le contexte médian `[H_kv]` ($S_{\text{sink}} \le t_k < t_q - W_{\text{recent}}$) et utilitaires de permutation de têtes préservant le dtype (`F32`/`BF16`/`F16`) pour les partitions contiguës récupération/flux continu sans gather.
- **`paged_kv_block_minmax_reset`, `paged_kv_block_minmax_update`, `quest_block_sparse_scores`** (`kv_compress_ops.rs`) : Maintenance sans verrou CUDA (`atomicCAS` min/max flottant) et CPU des boîtes englobantes de blocs physiques, et évaluateur exact de borne supérieure GQA par bloc renvoyant `[B, H_kv, max_blocks]` (`-1e30` hors plage, `+1e30` pour les sentinelles non indexées).
- **`attention_sink_decode` et `attention_sink_decode_ex`** (`serving_attn.rs`) : Décodeur StreamingLLM découplé exécutant `flash_attn_varlen` séparément sur le KV de puits épinglé et le KV de fenêtre glissante, puis fusionnant les deux via `cascade_merge_lse` exact (avec `logit_softcap` optionnel).
- **`KvCompressionCodec`, `AttentionExecutionMode`, `RecurrentKvCacheMode`, `LayerKvConfig`, `ServingComboSpec`** (`composable_kv/spec.rs`) : Matrice de composition orthogonale appariant 5 dispositions d'exécution (`FlashAttention`, `PagedAttention`, `AttentionSink`, `PagedAttentionSink`, `CascadePrefixPaged`) avec 8 codecs (`F32`, `Int8PerToken`, `Fp8E4M3PerToken`, `TurboQuant2BitQjl`, `TurboQuant3BitFast`, `TurboQuant3BitQjl`, `TurboQuant4BitFast`, `TurboQuant4BitQjl`), ainsi que `RecurrentKvCacheMode` (`PerLoop` vs `LastLoop`) pour les modèles à profondeur bouclée et `LayerKvConfig` hétérogène (`qk_head_dim != v_head_dim`, `sliding_window` par couche, `logit_softcap`, `attn_scale`).
- **`BlockSparseConfig`, `KvScorePoolMode`, `SnapKvConfig`, `FastKvTspConfig`, `KvPruningPolicy`** (`composable_kv/policy.rs`) : Structures de configuration validées dotées d'invariants de budget exacts (`obs_window + num_sink_tokens <= kv_budget`, `target_tsp_len`, `effective_layer_prefill_kv_len`).
- **`DuoLayerHeadSpec`, `DuoHeadProfile`, `DuoSplitRuntime`** (`composable_kv/policy.rs`, `duo_cache.rs`) : Classement global inter-couches des têtes de récupération (`from_scores`), expansion d'ordre des têtes de requêtes GQA (`q_head_order` / `inverse_q_head_order`), aller-retour JSON sans dépendance (`to_json` / `from_json`) et runtime de sous-caches partitionnés contigus (`ret_cache` + `str_cache` n'utilisant `slice_dim` / `cat_dim` que sur les couches mixtes).
- **`ComposableKvCache`, `ComposableKvStats`, `OffloadedKvSequence`** (`composable_kv/cache.rs`) : Façade KV de service unifiée de la Couche 5 intégrant toutes les combinaisons `ServingComboSpec`, l'élagage en pré-remplissage SnapKV/FastKV, le décodage dynamique épars par blocs Quest (`set_block_sparse`), les sondes de calibration DuoAttention (`start_duo_calibration` / `finish_duo_calibration`) et l'exécution partitionnée (`new_with_duo_profile`), la mise en lots par préfixe Cascade (`attend_cascade_prefix_batch`), la vérification spéculative (`verify_layer_causal`) et le retour arrière (`rewind_sequence`), `fork_sequence` CoW D2D et la préemption hôte (`offload_sequence_to_host` / `restore_sequence_from_host`).

---

### 4.3 TurboQuant et correction résiduelle de produit scalaire sans biais QJL 1 bit

#### Citations des articles
- **QJL** : Amir Zandieh, Majid Daliri, Insu Han. *"QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead"*. AAAI 2025. [`arXiv:2406.03482`](https://arxiv.org/abs/2406.03482)
- **TurboQuant** : Amir Zandieh, Majid Daliri, Majid Hadian, Vahab Mirrokni. *"TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate"*. ICLR 2026. [`arXiv:2504.19874`](https://arxiv.org/abs/2504.19874)

#### Idée centrale et formulation mathématique
La quantification vectorielle en ligne indépendante des données élimine les passes de calibration et le surcoût de métadonnées min/max par bloc :
1. **Préconditionnement orthogonal aléatoire** : Applique une rotation de Hadamard aléatoire orthogonale $R = \frac{1}{\sqrt{D}} H_D D_{\text{sign}}$ (transformée rapide de Walsh-Hadamard en registres en $O(D \log D)$, exacte $R^\top R = I$) aux vecteurs normalisés $u = x / \|x\|_2$, rendant les coordonnées approximativement i.i.d. $\mathcal{N}(0, 1/D)$.
2. **Étape 1 — Quantification scalaire optimale de Lloyd-Max (PolarQuant)** : Quantifie chaque coordonnée tournée de $u$ sur 2, 3 ou 4 bits à l'aide des centroïdes gaussiens exacts de Max-Lloyd mis à l'échelle par $1/\sqrt{D}$, en ne stockant que les codes empaquetés en bits et une seule norme FP32 $r = \|x\|_2$.
3. **Étape 2 — Correction résiduelle de produit scalaire sans biais QJL 1 bit** : Comme les quantificateurs optimaux au sens MSE introduisent un biais de produit scalaire sur les clés, le résidu sur la sphère unité $e = u - \hat{u}$ est projeté par une transformée aléatoire indépendante $S$, en stockant $\gamma = \|e\|_2$ et des signes 1 bit $z = \operatorname{sign}(S e) \in \{\pm 1\}^D$. L'estimateur de produit scalaire $\hat{y} = r \left(\langle R q, \hat{u} \rangle + \gamma \sqrt{\frac{\pi}{2}}\frac{1}{D}\langle S q, z \rangle\right)$ est **strictement sans biais** ($\mathbb{E}[\hat{y}] = \langle q, x \rangle$).
4. **Décodage sans rotation inverse** : Comme $R$ est orthogonale, $\langle q, k \rangle = \langle R_k q, R_k k \rangle$ et $\sum_j p_j v_j = R_v^\top \left(\sum_j p_j (R_v v_j)\right)$ : chaque requête est tournée une seule fois, toutes les pages K/V sont notées et accumulées directement dans l'espace tourné, et une unique transformée inverse $R_v^\top$ s'exécute sur la sortie finale réduite.

#### Objets implémentés dans SynOP (`synop-compute/src/turboquant.rs`)
- **`TurboQuantBits`** : Énumération `#[repr(u8)]` (`Bits2 = 2`, `Bits3 = 3`, `Bits4 = 4`) dotée de `from_u8`, `bits()` et `packed_bytes(head_dim)`.
- **`TurboQuantConfig`** : Configuration de quantification par couche (`bits_k`, `bits_v`, `enable_qjl_k`, graines déterministes SplitMix64 `seed_k`, `seed_v`, `seed_qjl`) avec les préréglages nommés `balanced_3bit_qjl`, `fast_3bit`, `ultra_2bit_qjl`, `high_4bit`, `for_layer`, ainsi que `effective_bits_per_elem` et `compression_ratio_vs_bf16` exacts.
- **`LLOYD_MAX_2BIT`, `LLOYD_MAX_2BIT_THRESH`, `LLOYD_MAX_3BIT`, `LLOYD_MAX_3BIT_THRESH`, `LLOYD_MAX_4BIT`, `LLOYD_MAX_4BIT_THRESH`** : Centroïdes gaussiens `N(0, 1)` de Max-Lloyd précalculés exacts et frontières de décision (4, 8 et 16 niveaux).
- **`validate_turboquant_head_dim`** : Impose une puissance de 2 pour `head_dim` dans `[16, 512]` requise par les étages papillon WHT en registres.
- **`TurboQuantPagedKvBuffers`** : Pool paginé physique détenant `k_packed`, `v_packed` (`U8`), `k_norms`, `v_norms` (`F32`) et optionnellement `k_qjl_signs` (`[B_phys, blk, H_kv, D/8]` `U8`) et `k_qjl_gammas` (`F32`), avec `allocate` et `total_bytes`.
- **`turboquant_paged_kv_scatter`, `turboquant_paged_attention_splitk`, `turboquant_dequantize_slots`** : Noyaux CPU + CUDA NVRTC exécutant la rotation WHT + Lloyd-Max + dispersion QJL à la volée dans les pages physiques, le FlashDecoding Split-K sans rotation inverse sur pages empaquetées et la déquantification exacte d'emplacements.
- **`TurboQuantCompressedTensor`, `turboquant_quantize_kv`, `turboquant_dequantize_kv`** : Représentation KV compressée contiguë indépendante de la disposition (`packed`, `norms`, optionnellement `qjl_signs`/`qjl_gammas`) partageant exactement les mêmes noyaux WHT + Lloyd-Max + QJL via un remodelage zéro-copie à 1 bloc (`as_single_block_k_v`).
- **`turboquant_flash_attention`, `turboquant_flash_attention_ex`, `turboquant_sink_attention`, `turboquant_sink_attention_ex`** : FlashAttention TurboQuant contigu sans rotation inverse (avec `sliding_window` et `logit_softcap`) et mode hybride StreamingLLM Attention Sink × TurboQuant (conservant les tokens de puits en FP32 exact tout en compressant la fenêtre glissante avec TurboQuant et en fusionnant via `cascade_merge_lse`).

---

## Section 5 : Attention linéaire, modèles à espace d'états, RNN à règle delta et mémoire au moment du test

### 5.1 Attention linéaire, RetNet, GLA et MiniMax-01 Lightning Attention (Décroissance additive et portillonnée)

#### Citations des articles
- **Linear Attention** : Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, François Fleuret. *"Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention"*. ICML 2020. [`arXiv:2006.16236`](https://arxiv.org/abs/2006.16236)
- **RetNet** : Yutao Sun, Li Dong, Shaohan Huang, Shuming Ma, Yuqing Xia, Jilong Xue, Jianyong Wang, Furu Wei. *"Retentive Network: A Successor to Transformer for Large Language Models"*. 2023. [`arXiv:2307.08621`](https://arxiv.org/abs/2307.08621)
- **Gated Linear Attention (GLA)** : Songlin Yang, Bailin Wang, Yikang Shen, Rameswar Panda, Yoon Kim. *"Gated Linear Attention Transformers with Hardware-Efficient Training"*. ICML 2024. [`arXiv:2312.06635`](https://arxiv.org/abs/2312.06635)
- **MiniMax-01 Lightning Attention** : MiniMax. *"MiniMax-01: Scaling Foundation Models with Lightning Attention"*. 2025. [`arXiv:2501.08313`](https://arxiv.org/abs/2501.08313)

#### Idée centrale et formulation mathématique
Supprimer le softmax expose l'associativité de la multiplication matricielle, compressant l'historique dans un état matriciel de taille fixe $S_t \in \mathbb{R}^{D_k \times D_v}$ en temps $O(T)$ et mémoire d'inférence $O(1)$ :

$$S_t = \operatorname{Diag}(\alpha_t)\, S_{t-1} + \beta_t\, k_t v_t^\top, \qquad y_t = S_t^\top q_t$$

- **StandardLinear** : Application de caractéristiques noyau $\phi(x) = \operatorname{ELU}(x) + 1$, $\alpha_t = \mathbf{1}$, $\beta_t = 1$.
- **RetNet** : Décroissance géométrique fixe multi-échelle par tête $\gamma_h = 1 - 2^{-5 - h}$, $\beta_t = 1$.
- **GLA** : Porte d'oubli par canal dépendante des données $\alpha_t = \sigma(W_\alpha x_t) \in (0, 1)^{D_k}$ avec sortie RMSNorm portillonnée.
- **Lightning Attention** : Décroissance fixe à pente exponentielle mise à l'échelle selon la profondeur et la tête $\gamma_{l,h} = \exp\!\left(-2^{-8(h+1)/H}\cdot\max(1 - l/L, 0.1)\right)$ associée à des Q/K/V activés par SiLU et une lecture RMSNorm portillonnée au sein de piles hybrides linéaire+GQA.

#### Objets implémentés dans SynOP (`synop-nn/src/linear_attn/`, `synop-compute/src/specialized_ops.rs`, `SynOP-Serve/src/models/hybrid_sequence.rs`)
- **`LinearAttnRecurrenceMode`** (`crates/synop-compute/src/specialized_ops.rs`) : Énumération distinguant `Additive` ($S_t = \operatorname{Diag}(\alpha_t)S_{t-1} + \beta_t k_t v_t^\top$) de `GatedDelta` ($S_{\text{dec}} = \operatorname{Diag}(\alpha_t)S_{t-1},\ u_t = S_{\text{dec}}^\top k_{\text{erase},t},\ S_t = S_{\text{dec}} + \beta_t k_t(v_t - u_t)^\top$).
- **`linear_attention_recurrence`** (`crates/synop-compute/src/specialized_ops.rs`) : Noyau unifié CPU + CUDA NVRTC de la Couche 1 (`synop_s_linear_attn_fwd`) sur `q/k [B, H, T, D_k]` (`1 <= D_k <= 256`), `k_erase` découplé optionnel, `v [B, H, T, D_v]`, décroissance scalaire `[B, H, T, 1]` ou vectorielle `[B, H, T, D_k]` `alpha`, `beta [B, H, T]` et `init_state [B, H, D_k, D_v]` optionnel, renvoyant `(y, final_state)`.
- **`LinearAttentionVariant`** (`crates/synop-nn/src/linear_attn/mixer.rs`) : Énumération à 8 variantes unifiant `StandardLinear`, `RetNet`, `Gla`, `Mamba2Ssd`, `DeltaNet`, `Gdn`, `Gdn2` et `Kda`.
- **`SequenceMixerKind` et `SequenceMixer`** (`crates/synop-nn/src/linear_attn/mixer.rs`) : SPI d'équivalence de classe compatible `dyn` (`mixer_kind`, `d_model`, `is_recurrent_o1`, `recurrent_state_shape`, `forward_sequence_with_state`) implémentée uniformément par `UniversalAttention`, `LinearAttention`, `SsmBlock` et `SparseAttentionBlock`.
- **`LinearAttentionConfig` et `LinearAttention`** (`crates/synop-nn/src/linear_attn/layer.rs`) : Module de la Couche 3 implémentant `Module + PortModule + SequenceMixer` (avec `PORT_STATE_IN` / `PORT_STATE_OUT` et `ParamOverlay` complet), détenant les projections propres à chaque variante (`wq`, `wk`, `wk_erase` optionnel, `wv`, `w_alpha_in`/`w_alpha_out` de bas rang optionnels, `w_beta` optionnel, `w_g_in`/`w_g_out` optionnels, `out_norm`, `wo`), la normalisation L2 QK résidant sur périphérique (`eps=1e-6`) et l'écrêtage `exp(-softplus(x))`.
- **`HybridSequenceBlock`** (`crates/synop-nn/src/linear_attn/mixer.rs`) : Bloc Transformer/Hybride polymorphe contenant `norm1`, `mixer: Arc<dyn SequenceMixer>`, `norm2` et FFN SwiGLU (`w_gate`, `w_up`, `w_down`), permettant des ratios hybrides arbitraires (par ex. 3:1 GDN:GQA, 3:1 KDA:MLA, Jamba/Zamba) à travers une unique interface `PortModule`.
- **`LightningLinearLayer`** (`SynOP-Serve/src/models/hybrid_sequence.rs`) : Couche MiniMax-01/M1 de production détenant `q_proj`, `k_proj`, `v_proj`, `g_proj`, `o_proj`, `norm_w` et `head_decay [num_heads]` mis à l'échelle selon la profondeur, exécutant des mises à jour récurrentes avec report d'état en $O(1)$.

---

### 5.2 Mamba (S6) et dualité d'espace d'états Mamba-2 (SSD)

#### Citations des articles
- **Mamba (S6)** : Albert Gu, Tri Dao. *"Mamba: Linear-Time Sequence Modeling with Selective State Spaces"*. COLM 2024. [`arXiv:2312.00752`](https://arxiv.org/abs/2312.00752)
- **Mamba-2 (SSD)** : Tri Dao, Albert Gu. *"Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality"*. ICML 2024. [`arXiv:2405.21060`](https://arxiv.org/abs/2405.21060)

#### Idée centrale et formulation mathématique
- **Mamba (SSM sélectif / S6)** : Remplace les paramètres SSM LTI par des projections dépendantes de l'entrée $(\Delta_t, B_t, C_t)$, discrétisées par bloqueur d'ordre zéro $\bar{A}_t = \exp(\Delta_t A)$, $\bar{B}_t = \Delta_t B_t$ dans la récurrence sélective $h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t$, $y_t = C_t^\top h_t + D x_t$, précédée d'une courte `Conv1d + SiLU` causale en profondeur et suivie d'un portillonnage multiplicatif SiLU.
- **Mamba-2 (Dualité d'espace d'états)** : Démontre que les SSM structurés à identité scalaire ($A_t = a_t I$) sont duaux à l'attention linéaire masquée sur des matrices $N$-semi-séparables, permettant des multiplications matricielles par segments sur Tensor Cores et une exécution directe via la récurrence unifiée d'attention linéaire additive (`alpha = exp(-softplus(g))`, `beta = softplus(dt)`).

#### Objets implémentés dans SynOP (`synop-compute`, `synop-nn`, `synop-serve`, `SynOP-Serve`)
- **`ssm_scan` et `ssm_scan_bwd`** (`crates/synop-compute/src/specialized_ops.rs`) : Balayage sélectif général CPU + CUDA (`n_state <= 32`) renvoyant `(y, h_states)` et sa passe arrière analytique `(dx, da, db, dc)` intégrée à `synop-math::Tape`.
- **`mamba1_s6_fwd`, `mamba2_ssd_fwd`, `mamba3_fwd`, `s4_fwd`, `lmu_fwd`, `hippo_matrix`** (`crates/synop-compute/src/ops.rs`) : Noyaux dédiés CPU + CUDA de la Couche 1 couvrant Mamba-1 S6 (`N <= 64`, `d_skip` et `z_gate` optionnels), Mamba-2 SSD (`N <= 256`, renvoyant `(out, final_state)`), Mamba-3 (état exponentiel-trapézoïdal MIMO 5D + RoPE complexe), la convolution FFT globale diagonale complexe S4 (`cuFFT` sur CUDA), Legendre Memory Unit (`lmu_fwd`) et la construction de matrices d'état HiPPO (`"legs"`/`"legt"`).
- **`causal_conv1d_silu`** (`crates/synop-compute/src/hybrid_ops.rs`) : Noyau unifié Conv1d causal en profondeur + SiLU pour pré-remplissage / pré-remplissage par segments / décodage en $O(1)$ (`x [B, C, S]`, `weight [C, K]` ou `[C, 1, K]`, `K >= 2`) mettant à jour sur place le tampon circulaire `[B, C, K-1]` `conv_state` sur CPU et CUDA NVRTC.
- **`SsmBlock`** (`crates/synop-nn/src/specialized.rs` & `linear_attn/mixer.rs`) : Module SSM sélectif de la Couche 3 (`w_a`, `w_b`, `w_c`, `w_out`) implémentant `Module + UnaryModule + PortModule + SequenceMixer` (`SequenceMixerKind::StateSpaceModel`, `is_recurrent_o1() == true`).
- **`parallel_associative_scan` et `parallel_associative_scan_bwd`** (`crates/synop-compute/src/special_domain_ops/scan_ttt.rs`) : Balayage de préfixes parallèle en arbre de Blelloch efficace en travail pour les récurrences linéaires générales $h_t = a_t h_{t-1} + b_t$ utilisant l'opérateur associatif $(a_2, b_2) \circ (a_1, b_1) = (a_2 a_1,\ a_2 b_1 + b_2)$ sur CPU et CUDA NVRTC (`synop_parallel_assoc_scan_f32`), avec passe arrière exacte en mode inverse.

---

### 5.3 DeltaNet, Gated DeltaNet (GDN), DeltaProduct, Kimi Delta Attention (KDA) et RWKV-7 "Goose"

#### Citations des articles
- **DeltaNet** : Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, Yoon Kim. *"Parallelizing Linear Transformers with the Delta Rule over Sequence Length"*. NeurIPS 2024. [`arXiv:2406.06484`](https://arxiv.org/abs/2406.06484)
- **Gated DeltaNet (GDN)** : Songlin Yang, Jan Kautz, Ali Hatamizadeh. *"Gated Delta Networks: Improving Mamba2 with Delta Rule"*. ICLR 2025. [`arXiv:2412.06464`](https://arxiv.org/abs/2412.06464)
- **DeltaProduct** : Julien Siems, Timur Carstensen, Arber Zela, Frank Hutter, Massimiliano Pontil, Riccardo Grazzi. *"DeltaProduct: Increasing the Expressivity of DeltaNet Through Products of Householders"*. 2025. [`arXiv:2502.10297`](https://arxiv.org/abs/2502.10297)
- **Kimi Linear / Kimi Delta Attention (KDA)** : Kimi Team (Moonshot AI). *"Kimi Linear: An Expressive, Efficient Attention Architecture"*. 2025. [`arXiv:2510.26692`](https://arxiv.org/abs/2510.26692)
- **RWKV** : Bo Peng, Eric Alcaide, Quentin Anthony, Alon Albalak, Samuel Arcadinho, Stella Biderman, et al. *"RWKV: Reinventing RNNs for the Transformer Era"*. EMNLP 2023. [`arXiv:2305.13048`](https://arxiv.org/abs/2305.13048)
- **RWKV-7 "Goose"** : Bo Peng, Ruichong Zhang, Daniel Goldstein, Eric Alcaide, Haowen Hou, Janna Lu, et al. *"RWKV-7 "Goose" with Expressive Dynamic State Evolution"*. 2025. [`arXiv:2503.14456`](https://arxiv.org/abs/2503.14456)

#### Idée centrale et formulation mathématique
L'attention linéaire additive souffre d'interférences de mémoire associative car les nouvelles paires clé-valeur s'empilent simplement sur $S_t$. Les **RNN linéaires à règle delta** effectuent un effacement ciblé et des mises à jour mémoire pilotées par l'erreur via des transitions de Householder généralisées :

$$S_{\text{dec}} = \operatorname{Diag}(\alpha_t)\, S_{t-1}, \qquad S_t = S_{\text{dec}}\!\left(I - \beta_t k_{\text{erase},t} k_t^\top\right) + \beta_t v_t k_t^\top = S_{\text{dec}} + \beta_t \left(v_t - S_{\text{dec}}^\top k_{\text{erase},t}\right) k_t^\top$$

- **DeltaNet** : $\alpha_t = 1$, $k_{\text{erase}} = k$ (normalisé L2), $\beta_t \in (0, 2)$ autorisant des réflexions complètes ($\beta = 2$) et des effacements exacts ($\beta = 1$).
- **Gated DeltaNet (GDN)** : Combine la porte d'oubli scalaire par tête de Mamba-2 $g_t = -\exp(A_{\log})\,\operatorname{softplus}(a_t + \text{dt\_bias})$, $\alpha_t = \exp(g_t)$ avec la règle delta et la Grouped-Value Attention ($H_v / H_k$).
- **DeltaProduct** : Applique $n_h \ge 1$ micro-étapes de Householder séquentielles de rang 1 par token ($H_t = \prod_{j=1}^{n_h} (I - \beta_{t,j} \hat{k}_{t,j}\hat{k}_{t,j}^\top)$) avec valeurs propres négatives optionnelles (`allow_neg_eigval => beta = 2 * sigmoid(b)`), dépassant les limites de suivi d'état de $\mathsf{TC}^0$.
- **Kimi Delta Attention (KDA)** : Introduit une décroissance fine par canal de bas rang $\alpha_t = \exp(-\operatorname{softplus}(W_b\,\operatorname{SiLU}(W_a x_t))) \in (0,1)^{D_k}$, $\beta_t \in (0, 1)$, Q/K normalisés L2 et un portillonnage de sortie SiLU de bas rang, apparié en 3:1 avec MLA.
- **RWKV-7 "Goose" et GDN-2** : Généralise la transition delta avec une décroissance par canal et des clés de suppression/remplacement découplées ($k_{\text{erase},t} \neq k_t$), reconnaissant de manière démontrable tous les langages réguliers en mémoire $O(1)$ par étape.

#### Objets implémentés dans SynOP (`synop-compute`, `synop-nn`, `synop-serve`, `SynOP-Serve`)
- **`gated_deltanet_recurrence`** (`crates/synop-compute/src/hybrid_ops.rs`) : Noyau exact CPU + CUDA NVRTC pour Gated DeltaNet prenant en charge GVA (`H_v % H_k == 0`), la normalisation L2 fusionnée (`eps = 1e-6`), `q / sqrt(D_k)`, $g = -\exp(a_{\log})\operatorname{softplus}(a + \text{dt\_bias})$, $\beta = \sigma(b)$ et la mise à jour sur place de l'état FP32 `[B, H_v, D_k, D_v]`.
- **`gated_deltaproduct_recurrence`** (`crates/synop-compute/src/hybrid_ops.rs`) : Noyau exact CPU + CUDA NVRTC de produit de Householder exécutant `n_h >= 1` micro-étapes par token sur `k [B, S, n_h, H_k, D_k]` et `v [B, S, n_h, H_v, D_v]` 5D, `allow_neg_eigval` (`beta = 2 * sigmoid(b)` vs `sigmoid(b)`), GVA et état FP32 mis à jour sur place `[B, H_v, D_k, D_v]`.
- **`adaptive_delta_state_update`** (`crates/synop-compute/src/hybrid_ops.rs`) : Noyau fusionné CPU + CUDA calculant $\text{state} + \sigma(\text{gate\_logits}) \cdot \operatorname{softplus}(\text{base\_alpha\_raw}) \cdot (\text{proposal} - \text{state})$ avec softplus écrêté numériquement pour les états bouclés ou delta-adaptatifs.
- **`delta_seq_fwd` et `gdp_fwd`** (`crates/synop-compute/src/ops.rs`) : Répartiteurs généraux de la Couche 1 couvrant `DeltaSeqMode` (`GLA`, `GatedDeltaNet`, `KDA`, `ComplexKDA`, `SolarDelta`, `Muir`) et `gdp_fwd` de rang $n_h$.
- **`LinearAttentionVariant::{DeltaNet, Gdn, Gdn2, Kda}`** (`crates/synop-nn/src/linear_attn/`) : Configurations concrètes de la Couche 3 câblant la norme L2 QK, `wk_erase` découplé (`Gdn2` / RWKV-7), `w_alpha_in -> w_alpha_out` et `w_g_in -> w_g_out` de bas rang (`Kda`), ainsi que la mise à l'échelle `beta` directement sur `linear_attention_recurrence(GatedDelta)`.
- **`PureRecurrentVariant` et `PureRecurrentConfig`** (`SynOP-Serve/src/models/pure_recurrent.rs`) : Famille de modèles de service sans cache KV couvrant les 8 variantes purement récurrentes (`Mamba1`, `Mamba2`, `Rwkv`, `Rwkv6`, `Rwkv7`, `Gla`, `RetNet`, `DeltaNet`) avec WKV à décalage de tokens / RWKV-7 Goose à clés découplées et ChannelMix `ReLU^2`.
- **`RecurrentLayerState`, `RecurrentSeqSnapshot`, `OffloadedRecurrentSequence`, `RecurrentStatePool`** (`crates/synop-serve/src/exec/composable_kv/recurrent_pool.rs`) : Pool d'états $O(1)$ de la Couche 5 indépendant du modèle gérant par couche `conv_state [1, conv_dim, conv_window]` et `rec_state [1, num_v_heads, head_k_dim, head_v_dim]` avec `snapshot`/`restore` CoW ordonné sur flux (pour le retour arrière du décodage spéculatif) et préemption transactionnelle D2H/H2D (`offload_sequence_to_host` / `restore_sequence_from_host`).
- **`RecurrentStateKind`, `StateSlotHandle` (16B POD), `StateSnapshotToken` (32B POD), `HybridSequenceState`, `PagedStatePool`** (`crates/synop-serve/src/core/state_and_online.rs`) : Pool d'états CoW cœur de la Couche 5 protégé par génération ABA encapsulant `ModelStateSlot` de la Couche 4 sur `SsmMambaSsd`, `LinearAttnFastWeight`, `RnnLstmGru`, `SpikingLifAlif`, `HybridKvPlusSsm` et `HybridKvPlusSnn` avec instantanés CoW `Arc` en $O(1)$ (`0B` de copie HBM).

---

### 5.4 Test-Time Training (TTT-Linear) et mémoire neuronale à poids rapides Titans

#### Citations des articles
- **TTT** : Yu Sun, Xinhao Li, Karan Dalal, Jiarui Xu, Arjun Vikram, Genghan Zhang, Yann Dubois, Xinlei Chen, Xiaolong Wang, Sanmi Koyejo, Tatsunori Hashimoto, Carlos Guestrin. *"Learning to (Learn at Test Time): RNNs with Expressive Hidden States"*. ICML 2025. [`arXiv:2407.04620`](https://arxiv.org/abs/2407.04620)
- **Titans** : Ali Behrouz, Peilin Zhong, Vahab Mirrokni. *"Titans: Learning to Memorize at Test Time"*. NeurIPS 2025. [`arXiv:2501.00663`](https://arxiv.org/abs/2501.00663)

#### Idée centrale et formulation mathématique
Plutôt que de compresser le contexte en un vecteur linéaire fixe ou une matrice de produit extérieur, TTT et Titans traitent l'état caché récurrent lui-même comme des **poids rapides de réseau de neurones** $(W_t, b_t)$ mis à jour à la volée au moment de l'inférence par descente de gradient auto-supervisée sur mini-lots minimisant l'erreur de reconstruction $\ell(W, b; x_k, x_v) = \frac{1}{2}\|x_k W + b - x_v\|_2^2$ :

$$W_{\text{next}} = W_{\text{fast}} - \frac{1}{M}\sum_{r=1}^{M} \eta_r\, x_{k,r}^\top \!\left(x_{k,r} W_{\text{fast}} + b_{\text{fast}} - x_{v,r}\right), \qquad b_{\text{next}} = b_{\text{fast}} - \frac{1}{M}\sum_{r=1}^{M} \eta_r \!\left(x_{k,r} W_{\text{fast}} + b_{\text{fast}} - x_{v,r}\right)$$

$$y_r = x_{q,r} + \operatorname{LayerNorm}\!\left(x_{q,r} W_{\text{next}} + b_{\text{next}}\right)$$

#### Objets implémentés dans SynOP (`synop-compute`, `synop-nn`)
- **`ttt_linear_inner_step`** (`crates/synop-compute/src/special_domain_ops/scan_ttt.rs`) : Noyau CPU + CUDA NVRTC fusionné de la Couche 1 (`synop_ttt_fast_weight_update_f32` + `synop_ttt_query_ln_residual_f32`) exécutant un pas SGD de boucle interne sur mini-lot (`[M, D]`) sur `(w_fast [D, D], b_fast [D])` avec taux d'apprentissage adaptatifs par token `eta [M]`, suivi d'une lecture de requête LayerNorm-résiduelle, et renvoyant `(output, w_fast_next, b_fast_next)`.
- **`TttLinearBlock`** (`crates/synop-nn/src/scientific.rs`) : Module `Module + PortModule` de la Couche 3 détenant `wk`, `wv`, `wq`, `w_lr` (émettant $\eta_t = \text{base\_lr} \cdot \sigma(\text{lr\_logits}_t)$ par token), `wo`, les poids rapides initiaux méta-appris `w_fast_init [D, D]` et `b_fast_init [D]`, et `norm: RmsNorm`. `forward_adapt_with_overlay` découpe `[seq_len, hidden_size]` en fenêtres `mini_batch_size`, adapte itérativement `(w_fast, b_fast)` via `ttt_linear_inner_step` et renvoie `(residual_out, final_w_fast, final_b_fast)`.

---

## Section 6 : Autoroutes résiduelles, mémoire conditionnelle et découpage dynamique

### 6.1 Hyper-Connections (HC), mHC sur variété de Birkhoff, Raon-mHC, résidu portillonné et Attention Residuals (AttnRes)

#### Citations des articles
- **Hyper-Connections (HC)** : Defa Zhu, Hongzhi Huang, Zihao Huang, Yutao Zeng, Yunyao Mao, Banggu Wu, Qiyang Min, Xun Zhou (ByteDance Seed). *"Hyper-Connections"*. ICLR 2025. [`arXiv:2409.19606`](https://arxiv.org/abs/2409.19606)
- **Manifold-Constrained Hyper-Connections (mHC)** : DeepSeek-AI. *"mHC: Manifold-Constrained Hyper-Connections"*. 2025. [`arXiv:2512.24880`](https://arxiv.org/abs/2512.24880)
- **KRAFTON Raon-mHC** : KRAFTON AI. *"Raon-1 / Raon-mHC Closed-Form Helmert-Radial Birkhoff Parameterization"*. Publication ouverte officielle. [`github.com/krafton-ai/Raon-1-mini`](https://github.com/krafton-ai/Raon-1-mini) · [`huggingface.co/KRAFTON/Raon-1-mini`](https://huggingface.co/KRAFTON/Raon-1-mini)
- **Attention Residuals (AttnRes)** : Kimi Team (Moonshot AI). *"Attention Residuals"*. 2026. [`arXiv:2603.15031`](https://arxiv.org/abs/2603.15031)

#### Idée centrale et formulation mathématique
- **Hyper-Connections** : Étend l'unique flux résiduel $x \in \mathbb{R}^{D}$ en $n$ branches parallèles $X \in \mathbb{R}^{n \times D}$ dotées d'une pré-réduction apprise $\alpha_{\text{pre}}$, d'une matrice de mélange inter-branches $H \in \mathbb{R}^{n \times n}$ et de poids de post-injection $\beta_{\text{post}}$ :

$$u = \sum_{j=1}^n \alpha_{\text{pre}, j} X_j, \qquad X'_i = \sum_{j=1}^n H_{ij} X_j + \beta_{\text{post}, i}\, F(u)$$

- **mHC (Contrainte du polytope de Birkhoff)** : Une matrice $H$ sans contrainte rompt la préservation de l'identité et fait exploser les normes de signal avec la profondeur. Contraindre $H \in \mathcal{B}_n$ (doublement stochastique : $H_{ij} \ge 0$, $H \mathbf{1} = \mathbf{1}$, $\mathbf{1}^\top H = \mathbf{1}^\top$) garantit une norme spectrale $\|H\|_2 \le 1$ et une conservation convexe exacte :
  - **Sinkhorn-Knopp DeepSeek-V4** : Normalisations alternées des lignes et des colonnes de $\exp(M - \max M)$ pendant $K$ itérations.
  - **Helmert-Radial KRAFTON Raon (forme fermée exacte sans itération)** : Construit la **base de Helmert** orthogonale $(n \times (n-1))$ $Q$ ($Q^\top \mathbf{1} = 0$, $Q^\top Q = I_{n-1}$), associe un paramètre libre $Z \in \mathbb{R}^{(n-1)\times(n-1)}$ à une perturbation exacte à somme nulle $E = Q Z Q^\top$, contracte radialement autour du centre intérieur strictement positif $B = \frac{1}{2}(I + \frac{1}{n}\mathbf{1}\mathbf{1}^\top)$ avec $\rho = \max(0, \max_{i,j} -E_{ij}/B_{ij})$ pour obtenir $\Phi = B + \frac{E}{1+\rho} \in \mathcal{B}_n$, puis mélange avec l'identité $H = (1 - \gamma)I + \gamma\Phi$, $\gamma = \sigma(\eta)$.
- **Attention Residuals (Full & Block AttnRes)** : Élimine la dilution PreNorm en remplaçant l'accumulation uniforme $+1$ en profondeur par une attention softmax en profondeur sur les résumés de couches ou de blocs précédents $\{v_i\}$ à l'aide d'une pseudo-requête apprise $w_l \in \mathbb{R}^D$ :

$$h_l = \sum_i \operatorname{softmax}_i\!\left(\frac{\langle w_l,\ \operatorname{RMSNorm}(v_i)\rangle}{\sqrt{D}}\right) v_i$$

  Block AttnRes scelle les sommes courantes toutes les $B_{\text{blk}}$ couches, bornant la mémoire en profondeur à $O(N_{\text{blocks}})$ au lieu de $O(L)$.

#### Objets implémentés dans SynOP (`synop-compute/src/frontier_ops.rs`, `synop-nn/src/connections.rs`)
- **`mhc_branch_mix_fwd`** (`crates/synop-compute/src/frontier_ops.rs`) : Noyau fusionné CPU + CUDA NVRTC (`synop_mhc_branch_mix_fwd`) exécutant `out[t, i, d] = sum_j H[i, j] * streams[t, j, d] + beta_post[i] * sub_out[t, d]` sur `[N, n_branches, D]` sans aucun aller-retour hôte.
- **`ResidualStreamState`** (`crates/synop-nn/src/connections.rs`) : Conteneur d'état étiqueté prenant en charge `Single(DenseTensor)`, `MultiBranch { streams, batch, seq_len, num_branches, d_model }` (initialisé sur périphérique via `init_multi_branch` / `multi_branch_init_fwd`) et `DepthHistory { current, block_summaries, partial_block, layers_in_current_block, block_size }` (`init_depth_history`).
- **`BirkhoffProjector`** (`crates/synop-nn/src/connections.rs`) : SPI ouverte (`method_name`, `num_branches`, `param_len`, `project(&[f32]) -> Vec<f32>`) dotée de deux implémentations :
  - **`SinkhornKnoppProjector`** : Sinkhorn-Knopp itératif stabilisé sur $n^2$ paramètres bruts (`"mhc_sinkhorn_knopp"`).
  - **`RaonHelmertRadialProjector`** + **`build_helmert_basis`** + **`RaonProjectionDetail`** : Projecteur de Birkhoff exact en forme fermée sans itération sur $(n-1)^2$ paramètres (`"mhc_raon_helmert_radial"`) exposant `project_detailed` qui renvoie `(H, Phi, E, rho, gamma)`.
- **`ResidualConnection`** (`crates/synop-nn/src/connections.rs`) : SPI ouverte (`connection_name`, `num_branches`, `prepare_sublayer_input`, `merge_sublayer_output`, `merge_sublayer_output_with_overlay`, `collapse_to_single`, introspection des paramètres) dotée de 5 implémentations concrètes couvrant 6 modes :
  - **`StandardResidual`** : Flux unique classique `x + F(x)`.
  - **`HyperConnection`** : Flux résiduel élargi à $n$ branches sans contrainte.
  - **`ManifoldHyperConnection`** : mHC contraint sur Birkhoff paramétré par `Arc<dyn BirkhoffProjector>` (`new_sinkhorn` / `new_raon_helmert`) avec `alpha_pre_logits` normalisés sur le simplexe et `2 * sigmoid(beta_post_logits)`.
  - **`GatedResidualConnection`** : Flux élargi à $n$ branches avec base doublement stochastique légèrement lissée `0.85 I + (0.15/n) 11^T` et `gate_proj: Linear` dynamique par token dispatché vers `gated_residual_mix_fwd` résidant sur périphérique (avec `ParamOverlay` complet).
  - **`AttentionResidualConnection`** : AttnRes unifié complet (`full_attn_res`, `block_size = 1`) et par blocs (`block_attn_res`, `block_size >= 2`) empilant les candidats de profondeur sur périphérique via `copy_async` et exécutant `attn_res_depth_mix_fwd` sans aucune relecture de tenseurs vers l'hôte.

---

### 6.2 Mémoire conditionnelle Engram (Recherche statique de N-grammes en $O(1)$)

#### Citation de l'article
- **Engram** : Xin Cheng, Wangding Zeng, Damai Dai, Qinyu Chen, Bingxuan Wang, Zhenda Xie, et al. (DeepSeek-AI & Peking University). *"Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models"*. 2026. [`arXiv:2601.07372`](https://arxiv.org/abs/2601.07372)

#### Idée centrale et formulation mathématique
Complémentaire au *calcul conditionnel* du MoE, **Engram** fournit une *recherche en mémoire conditionnelle* native en $O(1)$ pour les motifs linguistiques et factuels statiques :
1. **Canonicalisation du tokenizer** : Regroupe les variantes de casse, d'espaces blancs et de préfixes de tokenizer (`Ġ`, `▁`) en identifiants de tokens canoniques afin que les N-grammes sémantiquement équivalents partagent les mêmes entrées de table.
2. **Hachage de N-grammes multi-têtes à compartiments premiers** : Hache les $n$-grammes finaux ($n \in \{2, 3, \dots\}$) à travers $K$ têtes indépendantes dotées de nombres premiers distincts de compartiments afin de supprimer les collisions de hachage, en moyennant les plongements récupérés $e_t = \frac{1}{K}\sum_{h=1}^K E[\text{hash}_h(c_{t-n+1..t})]$.
3. **Porte mémoire sensible au contexte** : Atténue la mémoire récupérée lorsque le contexte local entre en conflit avec les a priori statiques de N-grammes via un portillonnage par produit scalaire RMSNorm :

$$g_t = \sigma\!\left(\frac{\langle \operatorname{RMSNorm}(h_t),\ \operatorname{RMSNorm}(W_k e_t)\rangle}{\sqrt{D}}\right), \qquad h'_t = h_t + g_t \cdot (W_v e_t)$$

Comme les adresses de hachage dépendent uniquement des identifiants de tokens, des tables statiques de plusieurs Go peuvent résider en DRAM hôte/CXL (`HostOffload`) avec un préchargement déterministe à zéro VRAM.

#### Objets implémentés dans SynOP (`synop-compute/src/frontier_ops.rs`, `synop-nn/src/engram.rs`)
- **`engram_multihead_lookup_fwd`** (`crates/synop-compute/src/frontier_ops.rs`) : Noyau CPU + CUDA NVRTC (`synop_engram_multihead_lookup_fwd`) effectuant la collecte multi-têtes avec vérification de bornes et moyennage par $1/K$ sur `table [E, d_mem]` et `indices [T, K] (I32)`.
- **`TokenCanonicalizer` et `LutTokenCanonicalizer`** (`crates/synop-nn/src/engram.rs`) : SPI ouverte et canonicaliseur par table de correspondance (LUT) précalculée (`from_vocab_surfaces`, `identity`, `unique_canonical_count`) supprimant les espaces blancs / `Ġ` / `▁` et mettant en minuscules les tokens ASCII.
- **`MultiHeadNgramHasher`** (`crates/synop-nn/src/engram.rs`) : Hacheur de N-grammes multi-ordre déterministe en $O(T \cdot K)$ attribuant des tailles de compartiments premiers consécutifs distincts (`next_prime(base_buckets + h * 7)`) et des décalages plats de table, gérant proprement les sentinelles de remplissage BOS dans `hash_sequence`.
- **`MemoryTableResidency`, `EngramConfig`, `EngramMemoryBlock`** (`crates/synop-nn/src/engram.rs`) : Module `Module + PortModule` de la Couche 3 (`PORT_HIDDEN`, `PORT_TOKEN_IDS`) prenant en charge à la fois `DeviceHbm` (collecte CUDA résidant en HBM) et `HostOffload` (`permanent_table_device_bytes() == 0`, ne collectant que les lignes du lot actif depuis la RAM hôte). Détient `w_k`, `w_v`, `norm_h`, `norm_k`, propage `ParamOverlay` et exécute le portillonnage contextuel résidant sur périphérique via `engram_context_gate_fwd`.

---

### 6.3 H-Net : Réseau hiérarchique à découpage dynamique sans tokenizer

#### Citation de l'article
- **H-Net** : Sukjun Hwang, Brandon Wang, Albert Gu. *"Dynamic Chunking for End-to-End Hierarchical Sequence Modeling"*. 2025. [`arXiv:2507.07955`](https://arxiv.org/abs/2507.07955)

#### Idée centrale et formulation mathématique
Remplace les tokenizers BPE figés par une segmentation hiérarchique apprise de bout en bout directement sur les octets UTF-8 bruts :
1. **Encodeur d'octets** : Un encodeur récurrent à grain fin en $O(S)$ (`LinearAttention` GDN/KDA ou SSM) transforme les octets bruts en représentations contextuelles $h_t$.
2. **Routeur de frontières par dissimilarité cosinus** : Prédit la probabilité de début de segment à partir de représentations adjacentes : $p_t = \frac{1}{2}\!\left(1 - \cos(W_q h_t,\ W_k h_{t-1})\right)$, émettant le bit de frontière $b_t = \mathbb{I}[p_t \ge \tau]$ (avec $b_0 = 1$).
3. **Empaquetage irrégulier (Ragged Packing) et backbone principal** : Extrait uniquement les positions frontières en segments irréguliers sans remplissage `[total_chunks, D_main]` indexés par `cu_seqlens`, en exécutant un backbone Transformer haute capacité via `flash_attn_varlen`.
4. **Lissage EMA et redéploiement (DeChunking) pondéré par la confiance** : Lisse les sorties de segments $\bar{z}_m = p_m z_m + (1 - p_m)\bar{z}_{m-1}$, les rediffuse à la résolution des octets avec une pondération de confiance straight-through $c_t = b_t p_t + (1 - b_t)(1 - p_t)$, ajoute le résidu d'encodeur $h_t + c_t \bar{z}_{m(t)}$ et décode à travers un décodeur d'octets à grain fin.

#### Objets implémentés dans SynOP (`synop-nn/src/hnet.rs`)
- **`HNetConfig`** : Structure de configuration (`d_byte`, `d_main`, `n_main_heads`, `n_main_kv_heads`, `d_ff_byte`, `d_ff_main`, `boundary_threshold`, `norm_eps`) avec `byte_level_default`.
- **`DynamicChunkRouter`** : Détient `wq`, `wk` (`Linear`) et un `threshold` borné, implémentant `Module` et `route` renvoyant `(probs: Vec<f32>, mask: Vec<bool>)` via `synop_math::cosine_similarity_f64`.
- **`HNetRaggedBackbone`** : Bloc Transformer GQA + SwiGLU complet (`norm1`, `wq/wk/wv/wo`, `norm2`, `w_gate/w_up/w_down`) opérant nativement sur des segments irréguliers `[total_chunks, d_main]` sans remplissage via `flash_attn_varlen(VarlenFlashAttnParams::causal)` de la Couche 1.
- **`HNetBlock`** : Module `Module + PortModule` complet de bout en bout détenant `byte_embed [256, d_byte]`, `byte_encoder: HybridSequenceBlock` (`LinearAttention` GDN), `router`, `up_proj`, `main_backbone`, `down_proj` et `byte_decoder: HybridSequenceBlock`. Expose `embed_utf8_batch` (ingestion UTF-8 brute sans tokenizer), `forward_hnet_with_overlay` et le port de sortie `PORT_CHUNK_RATIOS`.

---

## Section 7 : Mélange d'experts épars composable (MoE)

### 7.1 Switch, ST-MoE, MegaBlocks, Mixtral, DeepSeekMoE, équilibrage sans perte auxiliaire et LatentMoE

#### Citations des articles
- **Switch Transformers** : William Fedus, Barret Zoph, Noam Shazeer. *"Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity"*. JMLR 2022. [`arXiv:2101.03961`](https://arxiv.org/abs/2101.03961)
- **ST-MoE (Router Z-Loss)** : Barret Zoph, Irwan Bello, Sameer Kumar, Nan Du, Yanping Huang, Jeff Dean, Noam Shazeer, William Fedus. *"ST-MoE: Designing Stable and Transferable Sparse Expert Models"*. 2022. [`arXiv:2202.08906`](https://arxiv.org/abs/2202.08906)
- **MegaBlocks (Dropless MoE)** : Trevor Gale, Deepak Narayanan, Cliff Young, Matei Zaharia. *"MegaBlocks: Efficient Sparse Training with Mixture-of-Experts"*. MLSys 2023. [`arXiv:2211.15841`](https://arxiv.org/abs/2211.15841)
- **Mixtral of Experts** : Albert Q. Jiang, Alexandre Sablayrolles, Antoine Roux, Arthur Mensch, Blanche Savary, Chris Bamford, et al. (Mistral AI). *"Mixtral of Experts"*. 2024. [`arXiv:2401.04088`](https://arxiv.org/abs/2401.04088)
- **DeepSeekMoE** : Damai Dai, Chengqi Deng, Chenggang Zhao, R. X. Xu, Huazuo Gao, Deli Chen, et al. (DeepSeek-AI). *"DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models"*. ACL 2024. [`arXiv:2401.06066`](https://arxiv.org/abs/2401.06066)
- **Auxiliary-Loss-Free Load Balancing** : Lean Wang, Huazuo Gao, Chenggang Zhao, Xu Sun, Damai Dai (DeepSeek-AI). *"Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts"*. 2024. [`arXiv:2408.15664`](https://arxiv.org/abs/2408.15664)
- **LatentMoE (NVIDIA Nemotron 3)** : Pradeep Elango et al. (NVIDIA). *"LatentMoE: Toward Optimal Accuracy per FLOP and Parameter in Mixture of Experts"*. 2026. [`arXiv:2601.18089`](https://arxiv.org/abs/2601.18089)

#### Idée centrale et formulation mathématique
SynOP décompose l'ensemble de l'espace de conception MoE en **6 SPI orthogonales** capturant chaque mécanisme majeur de routage, de stabilisation, de répartition et de compression :
- **Affinité et sélection** : Calcule les affinités du routeur $s_{t,e} = \operatorname{softmax}(W_g x_t)_e$ (Mixtral/Switch) ou $\sigma(W_g x_t)_e$ (DeepSeek-V3), en restreignant optionnellement la sélection Top-$K$ aux `topk_groups` meilleurs groupes d'experts notés par la somme des deux meilleures affinités de chaque groupe (`GroupLimitedTopK`) afin de borner la communication inter-nœuds du parallélisme d'experts (EP).
- **Équilibrage de charge sans perte auxiliaire (Auxiliary-Loss-Free)** : Ajoute un biais non différentiable par expert $b_e$ *exclusivement* lors de la sélection Top-$K$ ($s_{t,e}^{\text{sel}} = s_{t,e} + b_e$) tout en calculant les poids de porte de sortie strictement à partir de $s_{t,e}$ sans biais, mettant à jour $b_e \leftarrow \operatorname{clamp}(b_e + \gamma\,\operatorname{sign}(\bar{L} - L_e))$ après chaque pas sans perturber les gradients de la perte principale.
- **Pertes complémentaires** : Prend en charge la perte globale d'équilibrage de charge Switch $\mathcal{L}_{\text{switch}} = E \sum_e f_e P_e$, la perte complémentaire d'équilibrage par séquence de DeepSeek-V3 $\mathcal{L}_{\text{seq}}$ et la perte Z du routeur ST-MoE $\mathcal{L}_z = \frac{1}{T}\sum_t (\operatorname{logsumexp}(z_t))^2$.
- **Experts à grain fin + partagés** : Combine des experts partagés toujours actifs (`SharedExpertBranch`, optionnellement portillonnés par sigmoïde) avec des experts SwiGLU routés à grain fin exécutés soit sans perte de tokens (tranches contiguës à longueur variable de type MegaBlocks), soit sous un facteur de capacité strict $\lceil c \cdot T \cdot K / E \rceil$.
- **Goulot d'étranglement LatentMoE** : Projette les tokens via $W_{\text{down}}: D \to d_{\text{lat}}$ (avec `RmsNorm` optionnel) avant l'exécution des experts et le All-to-All EP, puis ré-étend via $W_{\text{up}}: d_{\text{lat}} \to D$ ensuite — réduisant d'un facteur $D / d_{\text{lat}}$ la communication et la bande passante des poids d'experts.

#### Objets implémentés dans SynOP (`synop-compute`, `synop-nn/src/moe/`)
- **`moe_topk_permute_fwd` et `moe_unpermute_combine_fwd`** (`crates/synop-compute/src/frontier_ops.rs`) : Noyaux CPU + CUDA NVRTC de collecte éparse et de dispersion atomique empaquetant les tokens dans des compartiments contigus par expert `[M, D]` et accumulant en retour les sorties pondérées des experts dans `[T, D]` (`atomicAdd` sur CUDA).
- **`moe_topk_router`, `moe_swiglu_ffn`, `latent_moe_ffn`, `moe_load_balance_loss`, `moe_update_router_bias`** (`crates/synop-compute/src/ops.rs`) : Noyaux MoE fusionnés CPU + CUDA de la Couche 1 prenant en charge le routage Softmax/Sigmoid avec biais, le FFN SwiGLU groupé, la projection descendante/ascendante LatentMoE avec RMSNorm latent optionnel, la perte d'équilibrage Switch et la mise à jour du biais basée sur le signe.
- **`MoeTokenProjector`, `IdentityProjector`, `LatentBottleneckProjector`** (`crates/synop-nn/src/moe/router.rs`) : SPI 1 basculant de manière transparente entre le MoE standard de dimension $D$ et NVIDIA LatentMoE (`w_down`, `w_up`, `latent_norm` optionnel, `compression_ratio()`, compatible overlay).
- **`AffinityKind`, `RoutingSelection`, `AuxLossFreeBiasState`, `MoeBalancePolicy`, `MoeRoutingTelemetry`, `TokenDropPolicy`, `MoeDispatchPolicy`, `MoeRoutingPlan`, `UniversalMoeRouter`** (`crates/synop-nn/src/moe/router.rs`) : SPI 2 à 4 implémentant les affinités `Softmax`/`Sigmoid`, `StandardTopK` / `GroupLimitedTopK`, `AuxLossFreeBiasState::update_from_loads`, la télémétrie combinée Switch/Seq/Z-loss (`load_cv`, `max_overload_ratio`, `drop_rate`) et la planification de répartition `Dropless` vs `CapacityFactor { factor, drop_policy: FirstCome | HighestProb }`.
- **`SwiGluExpert`, `SwiGluExpertBank`, `SharedExpertBranch`, `UniversalMoeConfig`, `UniversalMoeBlock`** (`crates/synop-nn/src/moe/block.rs`) : SPI 5 et 6 exécutant des tranches d'experts contiguës D2D groupées (`forward_grouped_with_overlay`), `SharedExpertBranch` optionnel portillonné par sigmoïde résidant sur périphérique (`row_sigmoid_scale_fwd`) et l'orchestration `PortModule` de bout en bout (`forward_moe_with_overlay` + `update_load_balance_bias`).

---

## Section 8 : Vision spatiale et attention géométrique 3D invariante sous `SE(3)`

### 8.1 Axial Attention, attention déformable multi-échelle (`MSDeformAttn`) et attention à fenêtres décalées Swin

#### Citations des articles
- **Axial Attention** : Jonathan Ho, Nal Kalchbrenner, Dirk Weissenborn, Tim Salimans. *"Axial Attention in Multidimensional Transformers"*. 2019. [`arXiv:1912.12180`](https://arxiv.org/abs/1912.12180)
- **Deformable DETR (`MSDeformAttn`)** : Xizhou Zhu, Weijie Su, Lewei Lu, Bin Li, Xiaogang Wang, Jifeng Dai. *"Deformable DETR: Deformable Transformers for End-to-End Object Detection"*. ICLR 2021. [`arXiv:2010.04159`](https://arxiv.org/abs/2010.04159)
- **Swin Transformer** : Ze Liu, Yutong Lin, Yue Cao, Han Hu, Yixuan Wei, Zheng Zhang, Stephen Lin, Baining Guo. *"Swin Transformer: Hierarchical Vision Transformer using Shifted Windows"*. ICCV 2021. [`arXiv:2103.14030`](https://arxiv.org/abs/2103.14030)

#### Idée centrale et formulation mathématique
- **Axial Attention** : Factorise l'attention de grille 2D en $O((HW)^2)$ ou 3D en $O((THW)^2)$ en passes 1D séquentielles selon la hauteur, la largeur (et optionnellement le temps causal ou bidirectionnel), réduisant le coût à $O(HW(H+W))$ ou $O(THW(T+H+W))$ tout en conservant des champs réceptifs globaux.
- **Multi-Scale Deformable Attention** : Fait porter l'attention de chaque requête $q$ exclusivement sur $P$ décalages d'échantillonnage 2D appris $\Delta p_{hlp}$ autour du point de référence $\hat{p}_{q,l}$ à travers $L$ niveaux de pyramide de caractéristiques via une interpolation bilinéaire :

$$\operatorname{MSDeformAttn}(z_q, \hat{p}_q, \{x^l\}) = \sum_{h=1}^H W_h \left[\sum_{l=1}^L \sum_{p=1}^P A_{qhlp} \cdot W'_h\, x^l\!\left(\phi_l(\hat{p}_{ql}) + \Delta p_{qhlp}\right)\right]$$

- **Swin Window Attention** : Partitionne les cartes de caractéristiques 2D en fenêtres non chevauchantes $M \times M$ (`W-MSA`) alternant avec des fenêtres décalées cycliquement (`SW-MSA`), à l'aide d'une table apprenable de biais de position relative 2D $B \in \mathbb{R}^{(2M-1)^2 \times H}$ indexée par $(\Delta y + M - 1)(2M - 1) + (\Delta x + M - 1)$.

#### Objets implémentés dans SynOP (`synop-nn/src/spatial_attn.rs`, `#![forbid(unsafe_code)]`)
- **`AxialAttentionConfig` et `AxialAttention`** : Configure (`new_2d`, `new_3d`) et compose les passes `UniversalAttention` résidant sur périphérique (`time_attn`, `height_attn`, `width_attn`) à l'aide de `permute_nd` zéro D2H + `reshape` + connexions résiduelles optionnelles dans `forward_2d` (`[B, H, W, C]`) et `forward_3d` (`[B, T, H, W, C]`).
- **`ms_deform_attn_core_f32` et `ms_deform_attn_core_bwd_f32`** : Noyau fonctionnel exact de passe avant d'échantillonnage bilinéaire multi-échelle sur grille à parité PyTorch (`align_corners=False`, bordure complétée par zéros) et passe arrière analytique exacte renvoyant `(d_value, d_sampling_locations, d_attention_weights)`.
- **`MSDeformAttnConfig` et `MultiScaleDeformableAttention`** : Module complet de la Couche 3 (`value_proj`, `sampling_offsets`, `attention_weights`, `output_proj`) calculant les poids softmax sur $L \cdot P$ via `synop_math::softmax_slice_f32`, les coordonnées mises à l'échelle par niveau `ref + offset / (W_l, H_l)` et invoquant `ms_deform_attn_core_f32`.
- **`SwinWindowAttention`** : Combine `cyclic_shift_2d_tensor`, `window_partition_2d_tensor`, `UniversalAttention` configuré avec `PositionEncodingKind::RelativeBias2D { window_h: window_size, window_w: window_size }`, `window_reverse_2d_tensor` et le décalage inverse sur un chemin 100 % résidant sur périphérique.

---

### 8.2 AlphaFold2 : Attention par points invariante sous `SE(3)` (IPA), mises à jour triangulaires de paires et FAPE

#### Citation de l'article
- **AlphaFold2** : John Jumper, Richard Evans, Alexander Pritzel, Tim Green, Michael Figurnov, Olaf Ronneberger, et al. (DeepMind). *"Highly accurate protein structure prediction with AlphaFold"*. *Nature*, Vol. 596, pp. 583–589, 2021. [`DOI: 10.1038/s41586-021-03819-2`](https://doi.org/10.1038/s41586-021-03819-2)

#### Idée centrale et formulation mathématique
Les modèles de biologie structurale opèrent sur des représentations individuelles de résidus $s \in \mathbb{R}^{N \times c_s}$, des représentations d'arêtes par paires $z \in \mathbb{R}^{N \times N \times c_z}$ et des repères rigides 3D par résidu $T_i = (R_i, t_i) \in \mathrm{SE}(3)$ :
- **Invariant Point Attention (Algorithme 22)** : Combine l'affinité scalaire par produit scalaire, le biais de paire $b_{ij}^h$ et la distance euclidienne 3D au carré entre points de requête et de clé transformés dans l'espace global via $T_i, T_j$ :

$$a_{ij}^h = \operatorname{softmax}_j\!\left(w_L \left(\frac{(q_i^h)^\top k_j^h}{\sqrt{c}} + b_{ij}^h - \frac{\gamma_h w_C}{2} \sum_{p=1}^{N_{\text{qk}}} \left\|T_i(q_i^{h,p}) - T_j(k_j^{h,p})\right\|_2^2\right)\right)$$

  Les points de valeur globaux pondérés $\sum_j a_{ij}^h T_j(v_j^{h,p})$ sont ramenés dans le repère local $T_i^{-1}$ du résidu requête $i$ (concaténés avec leurs normes L2), garantissant une invariance exacte sous $\mathrm{SE}(3)$ pour toute transformation rigide globale $g \in \mathrm{SE}(3)$.
- **Mise à jour multiplicative triangulaire (Algorithmes 11 et 12)** : Impose l'inégalité triangulaire métrique sur les paires via des contractions portillonnées sortantes ($\sum_k a_{ik} \odot b_{jk}$) et entrantes ($\sum_k a_{ki} \odot b_{kj}$).
- **Auto-attention triangulaire (Algorithmes 13 et 14)** : Exécute une auto-attention axiale biaisée par paire le long des lignes (`StartingNode`, biais $b_{jk}$) et des colonnes (`EndingNode`, biais $b_{ki}$) avec portillonnage sigmoïde en sortie.
- **Perte FAPE (Algorithme 28)** : Erreur de distance atomique écrêtée en repère local strictement invariante sous $\mathrm{SE}(3)$ : $\frac{1}{N_{\text{f}} N_{\text{p}}}\sum_{i,j}\min\!\left(\|T_{\text{pred},i}^{-1}(x_{\text{pred},j}) - T_{\text{true},i}^{-1}(x_{\text{true},j})\|_2,\ d_{\text{clamp}}\right) / Z$.

#### Objets implémentés dans SynOP (`synop-nn/src/bio_attn.rs`, `#![forbid(unsafe_code)]`)
- **`Rigid3D`** : Lot de $N$ repères rigides `SE(3)` (`rot: Vec<[f32; 9]>`, `trans: Vec<[f32; 3]>`) adossé aux primitives de groupes de Lie `synop_math::algebra::{SE3, SO3}` (`identity`, `rot_from_quat`, `frame_se3`, `from_se3_frames`, `apply_point`, `invert_apply_point`, `left_compose_global`).
- **`fape_loss`** : Frame Aligned Point Error écrêtée exacte invariante sous `SE(3)` utilisant `synop_math::analysis::vector_distance(..., NormKind::L2)`.
- **`IpaConfig` et `InvariantPointAttention`** : Module complet de l'Algorithme 22 d'AlphaFold2 (`linear_q`, `linear_kv`, `linear_q_points`, `linear_kv_points`, `linear_b`, `head_weights` initialisés à `0.54132485` de sorte que $\operatorname{softplus}(w) \approx 1.0$, `linear_out`) avec facteurs d'échelle exacts $w_L = \sqrt{1/3}$, $w_C = \sqrt{2 / (9 N_{\text{qk}})}$, parallélisation CPU multi-cœurs sur pool de threads (`parallel_for_chunks_mut`) et concaténation exacte des coordonnées en repère local et de leurs normes.
- **`TriangleDirection` (`Outgoing`, `Incoming`) et `TriangleMultiplicativeUpdate`** : Mise à jour de paires portillonnée 100 % résidant sur périphérique (`norm_in`, `linear_a_p/g`, `linear_b_p/g`, `norm_out`, `linear_z`, `linear_g`) exécutant les contractions sortantes (`a_c @ b_c^T`) et entrantes (`a_c^T @ b_c`) sous forme de GEMM par lots sur `[c_hidden, N, N]` avec zéro D2H.
- **`TriangleAttnAxis` (`StartingNode`, `EndingNode`) et `TriangleAttention`** : Auto-attention triangulaire biaisée par paire 100 % résidant sur périphérique (`norm`, `linear_q/k/v/b/g`, `linear_out`) exécutant les permutations d'axes ligne/colonne (`permute_nd`), GEMM par lots mis à l'échelle + biais de paire + softmax et portillonnage sigmoïde en sortie avec zéro D2H.
