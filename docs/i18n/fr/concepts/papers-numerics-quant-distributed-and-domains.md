# Volume 6 : Numérique cœur, quantification bas-bit, Autograd/JIT, optimiseurs, parallélisme distribué (FSDP2), domaines scientifiques/GNN/SNN et diagnostics

:::tldr
- **Périmètre de l'encyclopédie** | Référence ancrée des articles de recherche vers l'implémentation associant **74 articles vérifiés sur le Web** à **488+ objets Rust textuels** à travers `synop-dtype`, `synop-compute`, `synop-math`, `synop-tensor`, `synop-graph`, `synop-dist`, `synop-nn`, `synop-serve`, `synop-inspect`, `synop-io` et `synop-translate` (ainsi que les frontières HAL dans `synop-hal`).
- **Ingénierie zéro approximation** | IEEE-754 SoftFloat en Rust pur `#![no_std]`/`#![forbid(unsafe_code)]` et 26 codecs de quantification intégrés (`MXFP4`/`MXFP6`/`MXFP8`, `NVFP4`, `NF4`, `AWQ`, `GPTQ`, `BitNet b1.58`, `HQQ`, K/I-quants `GGUF`, `TurboQuant`/`QJL`), disposition/swizzle CUTLASS 3.x CuTe natif + arbre de visiteurs PVT/EVT composable + moteur Strassen–Winograd SubCubic-LLM (`arXiv:2612.40290`), générateur pseudo-aléatoire déterministe `Philox4x32`, différentiation automatique double mode (`Tape`, `DualTensor`, `IrGraph` SSA statique + fusion générale de DAG + CUDA Graph), 13 optimiseurs + 9 planificateurs de taux d'apprentissage, collectives FSDP2/HSDP 2D et LLM 5D sur `libnccl.so.2` chargée à l'exécution via `dlopen`, modules GNN/SNN/SciML, diagnostics spectraux/jacobiens/CKA/SQNR, E/S `mmap` zéro-pickle et algèbre de poids en étoile (*Hub-and-Spoke*).
- **Ancrage strict et transparence du périmètre** | Chaque identifiant, chemin de module, disposition en octets et constante ci-dessous est vérifié directement dans l'arborescence source Rust ; la littérature comparative sans structure Rust autonome dédiée (`Shampoo`, `SOAP`, `Schedule-Free`, `KAN`) est explicitement positionnée par rapport aux primitives implémentées (`Muon`, `Lbfgs`, `Sam`, `LrScheduler`, `Fno2dBlock`, `NeuralOdeAdjoint`, `ImplicitIftSolver`, `pinn_pde_derivatives`) plutôt que fabriquée.
:::

---

## Vue d'ensemble architecturale : des articles de recherche aux objets du substrat

SynOP impose une hiérarchie de couches acyclique stricte, depuis le numérique au niveau bit sans dépendance (`synop-dtype`) et l'abstraction OS/matériel (`synop-hal`), jusqu'aux mathématiques pures (`synop-math`), l'algèbre linéaire tensorielle (`synop-tensor`), la compilation statique (`synop-graph`), le parallélisme distribué (`synop-dist`), les modules neuronaux de domaine (`synop-nn`), les diagnostics en lecture seule (`synop-inspect`), les E/S zéro-copie (`synop-io`) et la traduction inter-frameworks (`synop-translate`).

```mermaid
flowchart LR
    subgraph M["Fondations mathématiques (synop-math / synop-dtype)"]
        M1["SoftFloat et numérique bit-à-bit (FloatSpec / GenericSoftFloatEngine / Fp8Codec / Philox4x32)"]
        M2["Codecs de quantification (Mxfp4Codec / Nvfp4TwoLevelCodec / Nf4DoubleQuantCodec / AwqInt4Codec / GptqInt4Codec / BitNet158Codec / TurboQuantCodec)"]
        M3["Typestates et sûreté (FiniteF32 / UnitIntervalF32 / TypedTensor / DeviceNumericStatus / VerifiedGrads)"]
        M4["Géométrie et probabilités (Manifold / PoincareBall / StiefelManifold / SO3 / SE3 / AnalysisEngine / Dirichlet)"]
    end

    subgraph L["Numérique, algèbre linéaire et calcul SubCubic (synop-compute / synop-tensor / synop-hal)"]
        L1["Décompositions exactes (ExactDecompositionEngine / CusolverDnVTable / CudaLinalgBackend)"]
        L2["Fonctions matricielles (matrix_exp Pade-13 / matrix_sqrt_spd / newton_schulz_orthogonalize)"]
        L3["Krylov et spectral aléatoire (KrylovIterativeSolver / gpu_dot_f32 / RandomizedSpectralEngine)"]
        L4["Primitives creuses et spatiales (CooMatrix / CsrMatrix / knn_search / radius_search / scatter_reduce)"]
        L5["CUTLASS 3.x CuTe, EVT et SubCubic-LLM (CuteLayout / SwizzleAtom / EvtPlan / SubCubicPlan / SubCubicCommQueue / SubCubicWeightKvController)"]
    end

    subgraph G["Autograd, JIT, optimiseurs et distribué (synop-graph / synop-math / synop-dist)"]
        G1["Autograd double mode et IR SSA (Tape / DualTensor / IrGraph / GraphTracer / checkpoint)"]
        G2["Compilateur et JIT multi-niveaux (general_fusion_pass / MemoryPlanner / GraphExecutor / TieredJitEngine / SynopModelContainer)"]
        G3["Optimiseurs et planificateurs (AdamW / Muon / Lion / Adafactor / Lbfgs / Sam / AsyncGradOffloader / CosineWarmupScheduler)"]
        G4["Distribué et FSDP2 (DTypeCompatibilityResolver / DeviceMesh / DTensor / FullyShardedModel / RingAttentionCp / ZeroBubblePpSchedule / DualPipeSchedule)"]
    end

    subgraph D["GNN, SNN, SciML et initialisation (synop-nn / synop-math)"]
        D1["Réseaux de neurones sur graphes (GcnConv / GatV2Conv / GraphSageConv / GinConv / MpnnEdgeConv / RGcnConv / GraphTransformerGpsBlock)"]
        D2["Impulsionnel et neuromorphique (PlifNeuron / AlifNeuron / AelifNeuron / IzhikevichNeuron / BitPackedSpikeLinear / EpropLinear / SpikformerBlock)"]
        D3["ML scientifique et implicite (SpectralConv2d / Fno2dBlock / TttLinearBlock / NeuralOdeAdjoint / ImplicitIftSolver / pinn_pde_derivatives)"]
        D4["Initialisation des poids (xavier_uniform / kaiming_normal / orthogonal Haar-QR / trunc_normal)"]
    end

    subgraph I["Diagnostics, E/S et traduction (synop-inspect / synop-io / synop-translate)"]
        I1["Sondes spectrales et de gradients (JacobianLens / GradientChecker / NormChecker / DiagnosticsSuite / HessianSpectrumProbe)"]
        I2["Forensique et géométrie (ActivationDistributionProbe / RepresentationSimilarityProbe / QuantSensitivityForensics / ParamMatrixSpectralAnalyzer)"]
        I3["E/S zéro-Pickle et traduction (MmapFile / GgufFile / deserialize_safetensors / SynopTranslationHub / WeightTranslator)"]
    end

    M1 --> L1
    M2 --> L1
    M3 --> G1
    M4 --> L2
    M4 --> D3
    L1 --> G3
    L2 --> G3
    L3 --> I1
    L4 --> D1
    L5 --> G4
    G1 --> G2
    G2 --> G4
    G3 --> G4
    G4 --> D1
    G4 --> D2
    G4 --> D3
    D4 --> D1
    D4 --> D2
    D4 --> D3
    M2 --> I2
    G1 --> I1
    D1 --> I1
    D3 --> I1
    I2 --> I3
```

---

## Partie I : Numérique cœur, sûreté par typestate, SoftFloat, quantification bas-bit et PRNG basé sur compteur

Crates principaux : `crates/synop-dtype/src/` (`#![no_std]`, `#![forbid(unsafe_code)]`, zéro dépendance externe, zéro `libm`), `crates/synop-hal/src/core/types.rs`, `crates/synop-compute/src/` et `crates/synop-dist/src/dtype_compat.rs`.

### 1.1 SoftFloat IEEE-754 paramétré, arithmétique complexe et formats de stockage

**Citation de l'article**
- **R. L. Smith (1962)**, *"Algorithm 116: Complex division"*, *Communications of the ACM*, 5(8):435.

**Formulation mathématique fondamentale**
Pour éviter les débordements (*overflow*) ou soupassements (*underflow*) intermédiaires lors de l'évaluation de $\frac{a + bi}{c + di}$ près des bornes d'exposant IEEE-754, l'algorithme de Smith distingue $|c| \ge |d|$ de $|d| > |c|$ :
$$
r = \frac{d}{c}, \quad \text{denom} = c + d \cdot r, \quad \frac{a + bi}{c + di} = \frac{a + b r}{\text{denom}} + i \frac{b - a r}{\text{denom}} \quad (|c| \ge |d|)
$$
et procède symétriquement avec $r = c / d$ lorsque $|d| > |c|$, éliminant ainsi l'élévation au carré $c^2 + d^2$.

Pour des miniflottants arbitraires définis par une largeur totale en bits $W$, un bit de signe $S \in \{0, 1\}$, une largeur d'exposant $E$, une largeur de mantisse $M$ et un biais $B$, le décodage de type IEEE-754 calcule $(-1)^s \cdot 2^{e - B} \cdot (1 + m \cdot 2^{-M})$ pour les nombres normaux et $(-1)^s \cdot 2^{1 - B} \cdot (m \cdot 2^{-M})$ pour les subnormaux, avec arrondi exact au pair le plus proche, arrondi à l'impair (pour l'immunité contre le double arrondi) ou arrondi stochastique adossé à Philox :
$$
\mathrm{SR}(x) = \begin{cases} \lceil x \rceil_q & \text{with prob. } \frac{x - \lfloor x \rfloor_q}{\lceil x \rceil_q - \lfloor x \rfloor_q} \\ \lfloor x \rfloor_q & \text{otherwise.} \end{cases}
$$

**Détail objet par objet**
- **`StorageFormat`** (`crates/synop-dtype/src/format.rs`) : Descripteur `Copy` de 8 octets unifiant les scalaires denses (`Dense(ScalarDType)`), les descripteurs de flottants personnalisés compacts (`CompactFloat(CompactFloatSpec)`), les schémas intégrés de quantification par blocs (`Quant(QuantScheme)`) et les codecs de quantification ouverts hors arborescence (`CustomQuant(CustomQuantId)`).
- **`ScalarDType`** (`crates/synop-dtype/src/format.rs`) : `enum` de 1 octet optimisé par niche non nulle énumérant 33 formats scalaires : flottants (`F64`, `F32`, `F16`, `BF16`, `TF32`, `F128`), 9 variantes FP8 (`F8E4M3FN`, `F8E5M2`, `F8E4M3FNUZ`, `F8E5M2FNUZ`, `F8E8M0FNU`, `F8E5M3FNU`, `F8E3M4`, `F8E4M3`, `F8E4M3B11FNUZ`), flottants sous-octet (`F6E3M2`, `F6E2M3`, `F4E2M1`), scalaires complexes (`Complex64`, `Complex128`, `Complex256`), entiers signés/non signés (`I64`, `I32`, `I16`, `I8`, `I4`, `U64`, `U32`, `U16`, `U8`, `U4`) et `Bool`. Garantit `size_of::<Option<ScalarDType>>() == 1`.
- **`CompactFloatSpec`** (`crates/synop-dtype/src/format.rs`) : Descripteur compacté en bits `NonZeroU32` de 4 octets encodant des dispositions arbitraires de nombres flottants personnalisés sans allocation sur le tas.
- **`CustomQuantId`** (`crates/synop-dtype/src/format.rs`) : Descripteur typé de 2 octets indexant les codecs de quantification ouverts hors arborescence enregistrés dans `CustomQuantRegistry`.
- **`AccumulationPolicyTable`** (`crates/synop-dtype/src/format.rs`) : Table de politique évaluée à la compilation associant les paires `(input_dtype, weight_dtype)` à des largeurs minimales d'accumulateur sûres (p. ex., `F16`/`BF16`/`FP8` -> `F32`, `F64` -> `F64`), évitant l'annulation catastrophique lors des produits scalaires en basse précision.
- **`FloatSpec`**, **`GenericSoftFloatEngine`**, **`RoundingMode`**, **`OverflowPolicy`**, **`ZeroPolicy`**, **`NanEncoding`** (`crates/synop-dtype/src/softfloat.rs`) : `FloatSpec` est une spécification déclarative de format de 16 octets à 10 attributs (`total_bits`, `exp_bits`, `mantissa_bits`, `bias`, `has_sign`, `has_inf`, `nan_encoding`, `zero_policy`, `overflow_policy`, `subnormals`). `GenericSoftFloatEngine` exécute des opérations `encode_f64` / `decode_to_f64` bit-exactes en arithmétique entière pure `#![no_std]` à travers les 5 variantes de `RoundingMode` (`TowardZero`, `NearestEven`, `TiesAway`, `RoundToOdd`, `Stochastic(PhiloxKey)`), préservant un comportement bit-identique sur CPU, CUDA, ROCm, Metal et WASM sans `libm`.
- **`ScalarCodec`**, **`ComplexScalar`**, **`F16`**, **`BF16`**, **`TF32`**, **`Complex64`**, **`Complex128`**, **`F128`**, **`Complex256`** (`crates/synop-dtype/src/scalar.rs`) : Enveloppes *newtype* à coût nul sur des représentations binaires brutes implémentant `ScalarCodec` (conversions `f32`/`f64` bit-exactes) et `ComplexScalar` (division selon l'algorithme 116 de Smith, `abs` par hypoténuse mise à l'échelle évitant le débordement de $a^2 + b^2$, et quadruple précision logicielle IEEE-128 `F128` / `Complex256` pour les EDO raides et les solveurs aux valeurs propres mal conditionnés).

---

### 1.2 Formats FP8 et validation SWAR sans branchement

**Citation de l'article**
- **P. Micikevicius, D. Stosic, N. Burgess, M. Cornea, P. Dubey, R. Grisenthwaite, S. Ha, A. Heinecke, P. Judd, J. Kamalu, N. Mellempudi, S. Oberman, M. Shoeybi, M. Siu & H. Wu (NVIDIA, Arm, Intel, 2022)**, *"FP8 Formats for Deep Learning"*, `arXiv:2209.05433`.

**Formulation mathématique fondamentale**
Micikevicius et al. normalisent deux formats flottants 8 bits complémentaires :
- **E4M3FN** (1 bit de signe, 4 d'exposant, 3 de mantisse, biais 7, fini uniquement, normal maximal $448.0$, NaN en `0x7F`/`0xFF`) : privilégie la précision de la mantisse pour les activations et les poids en passe avant.
- **E5M2** (1 bit de signe, 5 d'exposant, 2 de mantisse, biais 15, Inf/NaN IEEE, normal maximal $57{,}344.0$) : correspond à la plage dynamique du FP16 pour les gradients en passe arrière.

**Détail objet par objet**
- **`Fp8Codec`** (`crates/synop-dtype/src/fp8.rs`) : Trait unifié fournissant `encode_f32`, `decode_f32`, `is_nan` et des codecs par tranches en lot grâce à des tables `DECODE_LUT: [f32; 256]` de 256 entrées résidentes en cache L1 évaluées à la compilation ($1\text{ KiB}$ par format), éliminant les erreurs de prédiction de branchement lors de la déquantification.
- **`F8E4M3FN`**, **`F8E5M2`**, **`F8E4M3FNUZ`**, **`F8E5M2FNUZ`**, **`F8E8M0FNU`**, **`F8E5M3FNU`**, **`F8E3M4`**, **`F8E4M3`**, **`F8E4M3B11FNUZ`** (`crates/synop-dtype/src/fp8.rs`) : Famille complète de 9 variantes FP8 couvrant NVIDIA Hopper/Ada/Blackwell (`E4M3FN`, `E5M2`), les formats sans zéro négatif AMD MI300 CDNA3 (`E4M3FNUZ`, `E5M2FNUZ`), les exposants d'échelle partagés en puissance de deux OCP MX (`E8M0FNU`) et Graphcore/Gaudi (`E4M3B11FNUZ`).
- **`swar_has_nan_u64`** (`crates/synop-dtype/src/fp8.rs`) : Détecteur de NaN SIMD-Within-A-Register (SWAR) sans branchement sur 8 voies opérant sur des mots `u64` compactés (8 éléments FP8 par cycle) à l'aide de comparaisons par masques de bits sans propagation de retenue, permettant une validation en O(1) branchement avant l'envoi vers le GPU/NPU.

---

### 1.3 Typestates à la compilation, domaines finis et garde matérielle de DType

**Formulation systèmes fondamentale**
Le matériel IEEE-754 ne peut pas empêcher la génération de `NaN`/`Inf` dans les unités arithmétiques (`0 / 0`, débordement d'exposant), tandis que les vérifications synchrones sur l'hôte après chaque noyau bloquent les files de commandes GPU. SynOP garantit la sûreté numérique à travers trois frontières sans surcoût :
1. Des *newtypes* de domaine scalaire (`#[repr(transparent)]`, canonisant `-0.0 -> +0.0` afin que `Eq`/`Hash`/`Ord` soient totaux).
2. Des typestates fantômes tensoriels (`Unverified` -> `MaskSafe` / `Finite`) couplés à un verrou atomique de défaut de 4 octets côté périphérique (`DeviceNumericStatus`), lu une seule fois par pas d'optimiseur.
3. Une négociation préalable des capacités matériel/toolkit/NCCL calculant indépendamment le DType de calcul et le DType de transfert sur le fil collectif pour un rang unique ou des grappes multi-GPU hétérogènes.

**Détail objet par objet**
- **`FiniteF32`**, **`FiniteF64`**, **`PositiveF32`**, **`NonNegativeF32`**, **`UnitIntervalF32`**, **`LogProbF32`** (`crates/synop-dtype/src/finite.rs`) : Typestates scalaires `#[repr(transparent)]` de 4/8 octets garantissant respectivement `is_finite()`, `> 0.0`, `>= 0.0`, `[0.0, 1.0]` et `(-inf, 0.0]` dès la construction. Surcoût mémoire nul et normalisation canonique de `-0.0`.
- **`NonFiniteError`**, **`DomainScalarError`**, **`validate_slice_f32`**, **`validate_slice_f64`** (`crates/synop-dtype/src/finite.rs`) : Validateurs de frontière rejetant les scalaires non finis aux points d'entrée FFI, de points de contrôle (*checkpoints*) et de configuration sans déclencher de panique.
- **`Access`**, **`Mutable`**, **`Immutable`**, **`MutKey`** (`crates/synop-dtype/src/finite.rs`) : Marqueurs fantômes scellés de taille nulle séparant à la compilation les vues en lecture seule des tampons exclusivement mutables.
- **`DeviceAddr` (`NonZeroU64`) et invariant d'allocation `NonZeroUsize`** (`crates/synop-hal/src/core/types.rs`) : Encodent les adresses virtuelles GPU non nulles et les capacités en octets strictement positives directement dans le système de types HAL (`size_of::<Option<DeviceAddr>>() == 8`), empêchant tout lancement de noyau périphérique sur pointeur nul.
- **`TypedTensor<S>` (`Unverified` / `MaskSafe` / `Finite`) et `DeviceNumericStatus`** (`crates/synop-compute/src/`) : Automate d'états fantômes de zéro octet distinguant les entrées externes non vérifiées, les tenseurs de masques additifs portant légitimement `-Inf` et les activations/poids strictement finis ; `DeviceNumericStatus` est un verrou périphérique de 4 octets enregistrant les masques de bits de défaut et l'étiquette de la première opération fautive sans synchronisation hôte par opération.
- **`DTypeCompatibilityResolver`**, **`RuntimeSystemProfile`**, **`DTypeFallbackPolicy`**, **`DTypeConflictReason`**, **`DTypeResolutionReport`** (`crates/synop-dist/src/dtype_compat.rs`) : Garde matérielle concrète de DType dans SynOP, superposée à `synop_hal::GpuArchProfile` et `NcclApiVTable::version_tuple()`. `resolve_rank` et `resolve_nvfp4` valident indépendamment `resolved_compute` (ISA SM/ROCm/Metal + version du toolkit CUDA/ROCm, p. ex., CUDA $\ge 11.8$ pour FP8, CUDA $\ge 12.8$ + SM100/SM120 pour NVFP4) et `resolved_collective_wire` (NCCL $\ge 2.24$ pour les réductions FP8 natives, sinon séparation sûre entre calcul FP8 et transfert filaire BF16/U8). `negotiate_cluster_dtype` calcule le plus grand dénominateur commun à l'échelle du cluster sur des GPU hétérogènes, retourne `bottleneck_rank`, recommande `GradScaler` en cas de repli `BF16 -> F16` et applique `AutoFallback` par opposition à `StrictError`.

---

### 1.4 Microscaling (OCP MX & Blackwell NVFP4), quantification LLM des poids seuls, K/I-quants GGUF et TurboQuant/QJL

**Citations d'articles**
- **B. Darvish Rouhani et al. (Microsoft, AMD, Intel, NVIDIA, Qualcomm et al., 2023)**, *"Microscaling Data Formats for Deep Learning"*, `arXiv:2310.10537` (OCP MX Specification v1.0).
- **T. Dettmers, A. Pagnoni, A. Holtzman & L. Zettlemoyer (NeurIPS 2023)**, *"QLoRA: Efficient Finetuning of Quantized LLMs"*, `arXiv:2305.14314`.
- **J. Lin, J. Tang, H. Tang, S. Yang, W.-M. Chen, W.-C. Wang, G. Xiao, X. Dang, C. Gan & S. Han (MLSys 2024)**, *"AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration"*, `arXiv:2306.00978`.
- **E. Frantar, S. Ashkboos, T. Hoefler & D. Alistarh (ICLR 2023)**, *"GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers"*, `arXiv:2210.17323`.
- **S. Ma, H. Wang, L. Ma et al. (Microsoft Research, 2024)**, *"The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits"*, `arXiv:2402.17764`.
- **H. Badri & A. Shaji (Mobius Labs, 2023)**, *"Half-Quadratic Quantization of Large Machine Learning Models"* (HQQ).
- **A. Zandieh, M. Daliri & I. Han (AAAI 2025)**, *"QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead"*, `arXiv:2406.03482`.
- **A. Zandieh, M. Daliri, M. Hadian & V. Mirrokni (Google Research, 2025)**, *"TurboQuant: Online Vector Quantization with Near-Optimal Distortion Rate"*, `arXiv:2504.19874`.
- *(Remarque : SmoothQuant — Xiao et al., ICML 2023, `arXiv:2211.10438` — est implémenté comme sonde de calibration en lecture seule `ActivationDistributionProbe::compute_channel_equalization` dans `synop-inspect`, détaillée en Partie VIII.)*

**Formulations mathématiques fondamentales**
- **OCP Microscaling (MX)** : Regroupe $k = 32$ éléments partageant un unique exposant non signé en puissance de deux $X = 2^{e_{\text{E8M0}} - 127}$, reconstruisant $x_i = X \cdot P_i$ avec $P_i \in \{\text{FP4 E2M1}, \text{FP6 E2M3}, \text{FP6 E3M2}, \text{FP8 E4M3}, \text{FP8 E5M2}\}$.
- **Mise à l'échelle à deux niveaux Blackwell NVFP4** : Resserre la taille de bloc à $k = 16$ éléments FP4 E2M1 (8 octets) associés à une échelle locale fine `F8E4M3FN` $s_{\text{block}}$ et à une échelle tensorielle globale grossière FP32 $s_{\text{global}}$ : $x_i = s_{\text{global}} \cdot s_{\text{block}} \cdot q_i$.
- **Double quantification NF4 (QLoRA)** : Quantifie les poids suivant une loi normale centrée réduite vers 16 centroïdes quantiles équiprobables $q_k = \Phi^{-1}\!\left(\frac{k + 0.5}{16}\right)$ (asymétriques autour du zéro exact), puis quantifie les échelles de blocs elles-mêmes à l'aide d'un flottant dynamique 8 bits (`BNB_DYNAMIC_FP8_LUT`).
- **Arithmétique ternaire BitNet b1.58** : Les poids $w \in \{-1, 0, +1\}$ ($\log_2 3 \approx 1.585$ bits) remplacent la multiplication-accumulation par de pures additions/soustractions : $y = \gamma \sum_{w_i = +1} x_i - \gamma \sum_{w_i = -1} x_i$.
- **TurboQuant + esquisse résiduelle QJL** : Applique une transformée de Hadamard aléatoire orthogonale $y = \frac{1}{\sqrt{d}} H D x$ (convertissant les coordonnées à queue lourde en entrées quasi gaussiennes i.i.d.), effectue une quantification scalaire MSE de Lloyd-Max $\hat{y}$ et stocke une esquisse résiduelle de Johnson-Lindenstrauss 1 bit $s = \mathrm{sign}(S (y - \hat{y}))$ produisant un estimateur sans biais du produit scalaire :
$$
\langle q, x \rangle \approx \langle \tilde{q}, \hat{y} \rangle + \sqrt{\frac{\pi}{2}} \frac{\|y - \hat{y}\|_2}{d} \langle S \tilde{q}, s \rangle.
$$

**Détail objet par objet**
- **`QuantScheme`**, **`QuantBlockSpec`**, **`ScaleGranularity`**, **`ScaleStorageMode`**, **`QuantCodecPair`**, **`QuantBlockRegistry`** (`crates/synop-dtype/src/quant/spec.rs`) : Registre unifiant **26 variantes intégrées de `QuantScheme`** derrière le trait sûr pour les objets `QuantCodecPair` (`encode_from_f32`, `decode_to_f32`, `block_elements`, `required_dst_bytes`, `required_scale_f32s`), permettant aux crates aval (`synop-compute`, `synop-inspect`, `synop-io`) d'opérer de manière polymorphe sur tous les schémas de quantification.
- **`Mxfp4Codec`**, **`Mxfp6E2M3Codec`**, **`Mxfp6E3M2Codec`**, **`Mxfp8E4M3Codec`**, **`Mxfp8E5M2Codec`** (`crates/synop-dtype/src/quant/microscaling/mxfp.rs`) : Encodeurs/décodeurs exacts par blocs de 32 éléments conformes à OCP MX v1.0 avec sélection d'exposant partagé E8M0 (`floor(log2(max_abs)) - max_normal_exp`), compactage 6 bits bit-exact (4 éléments / 3 octets) et propagation du mode d'arrondi.
- **`Nvfp4TwoLevelCodec`** (`crates/synop-dtype/src/quant/microscaling/nvfp4.rs`) : Codec natif Blackwell FP4 E2M1 par blocs de 16 éléments (8 octets de charge utile + 1 échelle locale `F8E4M3FN` par bloc + 1 échelle tensorielle globale `f32`) conçu pour correspondre à la disposition MMA à mise à l'échelle par bloc `tcgen05` des architectures SM100/SM120.
- **`Nf4DoubleQuantCodec`** (`crates/synop-dtype/src/quant/weight_only/nf4.rs`) : Implémente QLoRA NF4 au moyen des tables exactes `NF4_LUT: [f32; 16]` et `BNB_DYNAMIC_FP8_LUT: [f32; 256]` pour les échelles absmax doublement quantifiées.
- **`AwqInt4Codec`** (`crates/synop-dtype/src/quant/weight_only/awq.rs`) : Compactage/décompactage exact AutoAWQ INT4 8-en-1 sur `u32` suivant la permutation de bits entrelacée `PACK_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]` / `UNPACK_ORDER` pour une déquantification adaptée aux *warps*.
- **`GptqInt4Codec`** (`crates/synop-dtype/src/quant/weight_only/gptq.rs`) : Prend en charge à la fois les poids `u32` compactés GPTQ v1 (convention de biais `zero_point + 1`) et v2 (`zero_point`), ainsi que `decode_matrix_with_g_idx` pour les permutations d'indices de groupes par ordre d'activation (`desc_act`).
- **`BitNet158Codec`** (`crates/synop-dtype/src/quant/weight_only/bitnet.rs`) : Encode les poids ternaires $\{-1, 0, +1\}$ en mots compactés sur 2 bits et en disposition `interleaved_i2s` (compatible `bitnet.cpp`), incluant `dot_f32_add_only` (zéro multiplication flottante) avec une garde SWAR d'état interdit `0b11` empêchant tout motif 2 bits invalide de corrompre l'accumulation.
- **`BnbFp4Codec`**, **`HqqInt4Codec`**, **`HqqInt2Codec`** (`crates/synop-dtype/src/quant/extended_llm.rs`) : Codec poids-seul BitsAndBytes FP4 E2M1 et codecs asymétriques par groupes Half-Quadratic Quantization (HQQ) 4 bits / 2 bits avec résolution sous forme fermée du point zéro en norme $\ell_p$.
- **Codecs de blocs GGUF (`GgufBlockCodec`, `GgufScaleUnpacker`, `GgufQ4_0Block`, `GgufQ8_0Block`, `GgufQ4KBlock`, `GgufQ5KBlock`, `GgufQ6KBlock`, `GgufIq2XxsBlock`, `GgufIq4NlBlock`, `GgufQ4_1Codec`, `GgufQ2KCodec`, `GgufQ3KCodec`, `GgufIq4XsCodec`, `GgufIq3XxsCodec`, `GgufIq1SCodec`)** (`crates/synop-dtype/src/quant/gguf/`) : Décodeurs/encodeurs en Rust pur compatibles au niveau de la disposition binaire avec llama.cpp pour les blocs GGUF hérités (32 éléments `Q4_0`/`Q4_1`/`Q8_0`), les K-quants à super-blocs de 256 éléments (`Q2_K`–`Q6_K` avec décompactage des échelles/minima 6 bits dans `GgufScaleUnpacker`) et les I-quants à matrice d'importance (`IQ1_S`, `IQ2_XXS` avec table de grille du réseau E8, `IQ3_XXS`, `IQ4_NL`, `IQ4_XS`).
- **`TurboQuantBits`**, **`TurboQuantCodec`**, **`TurboQuantVector`**, **`rht_forward_inplace`**, **`rht_inverse_inplace`**, **`quantize_mse_into`**, **`dequantize_mse_into`**, **`qjl_sketch_residual_into`**, **`qjl_residual_inner_product`** (`crates/synop-dtype/src/turboquant.rs`) : Pile complète de quantification vectorielle TurboQuant + QJL `#![no_std]` sans allocation prenant en charge les livres de codes MSE 1/2/3/4 bits, la transformée de Hadamard aléatoire en place en $O(d \log d)$ pour les puissances de deux (initialisée par `PhiloxRng`) et la correction de biais de produit scalaire QJL 1 bit pour la compression du cache KV.

---

### 1.5 PRNG parallèle basé sur compteur, impulsions compactées en bits et gradients de substitution

**Citations d'articles**
- **J. K. Salmon, M. A. Moraes, R. O. Dror & D. E. Shaw (SC11 Best Paper, 2011)**, *"Parallel Random Numbers: As Easy as 1, 2, 3"*, *Proceedings of SC11*.
- **D. Lemire (ACM TOMACS 2019)**, *"Fast Random Integer Generation in an Interval"*, `arXiv:1805.10941`.
- **E. O. Neftci, H. Mostafa & F. Zenke (IEEE Signal Processing Magazine 2019)**, *"Surrogate Gradient Learning in Spiking Neural Networks"*, `arXiv:1901.09948`.

**Formulation mathématique fondamentale**
Philox4x32-10 est une bijection sans état basée sur compteur $E_k(c): \mathbb{Z}_{2^{32}}^4 \to \mathbb{Z}_{2^{32}}^4$ itérant 10 rondes de boîtes S de type Feistel à multiplication poids fort/poids faible avec incréments de clé de Weyl $(W_0 = \texttt{0x9E3779B9}, W_1 = \texttt{0xBB67AE85})$ et multiplicateurs $(M_0 = \texttt{0xD2511F53}, M_1 = \texttt{0xCD9E8D57})$. Les sorties dépendant purement de `(key, counter)`, un fil d'exécution $t$ sur n'importe quel cœur CPU ou *warp* CUDA calcule des flux pseudo-aléatoires identiques en $O(1)$ sans contention de verrou ni divergence d'état.

L'algorithme presque sans division de Lemire projette une variable uniforme $x \in [0, 2^{32})$ sur $[0, s)$ sans biais de modulo à l'aide d'une unique multiplication élargie `u64` $m = x \cdot s$ et d'un seul seuil de rejet $t = (-s) \bmod s$.

**Détail objet par objet**
- **`Philox4x32`**, **`PhiloxKey`**, **`PhiloxRng`**, **`RngDomain`**, **`fnv1a_64`** (`crates/synop-dtype/src/rng.rs`) : Moteur Philox4x32-10 en Rust pur doté de 13 étiquettes typées de séparation `RngDomain` (empêchant toute corrélation accidentelle entre le dropout, l'initialisation, la SVD aléatoire, les sondes de Hutchinson, l'arrondi stochastique et les rollouts RL), d'un branchement hiérarchique déterministe `.fork(substream_id)` via brassage de domaine FNV-1a 64 bits, d'entiers bornés débiaisés de Lemire, de gaussiennes `f32`/`f64` par Box-Muller et de tirages de Rademacher $\pm 1$ exacts.
- **`BitPackedWord`**, **`ActiveBitIter`**, **`BitPackedSliceCodec`** (`crates/synop-dtype/src/bitpacked.rs`) : Mot binaire d'impulsions compactées sur 64 bits (`u64`) offrant une compression mémoire de $32\times$ par rapport aux activations `f32` ; `ActiveBitIter` itère strictement sur les bits actifs via `trailing_zeros()` + effacement de bit de Brian Kernighan (`word &= word - 1`), transformant les multiplications matricielles SNN creuses en additions pilotées par événements en $O(\text{nnz})$.
- **`SurrogateKind`**, **`SurrogateParams`**, **`SurrogateEvaluator`** (`crates/synop-dtype/src/bitpacked.rs`) : Descripteur de gradient de substitution `#[repr(C)]` de 16 octets sûr pour FFI prenant en charge 6 pseudo-dérivées lisses de la fonction échelon de Heaviside (`FastSigmoid`, `Arctan`, `PiecewiseLinear`, `Gaussian`, `MultiGaussian`, `SuperSpike`) partagées entre les passes arrière SNN CPU et CUDA NVRTC.

---

## Partie II : Fondations mathématiques pures, variétés, groupes de Lie, probabilités et opérateurs différentiels

Crate principal : `crates/synop-math/src/` (`#![forbid(unsafe_code)]`, zéro dépendance mathématique externe).

### 2.1 Projection sur le simplexe, variétés riemanniennes, groupes de Lie et intégration analytique

**Citation de l'article**
- **J. C. Duchi, S. Shalev-Shwartz, Y. Singer & T. D. Chandra (ICML 2008)**, *"Efficient Projections onto the $\ell_1$-Ball for Learning in High Dimensions"*, *Proceedings of ICML 2008*.

**Formulations mathématiques fondamentales**
- **Projection euclidienne sur le simplexe des probabilités $\Delta^{n-1}$ (Duchi et al. 2008)** : Trier $u_1 \ge \dots \ge u_n$, localiser $\rho = \max\{j : u_j - \frac{1}{j}(\sum_{i=1}^j u_i - 1) > 0\}$, poser $\theta = \frac{1}{\rho}(\sum_{i=1}^\rho u_i - 1)$ et projeter $w_i = \max(v_i - \theta, 0)$.
- **Modèle de la boule de Poincaré $\mathbb{D}_c^n$** : Métrique conforme $g_x = \lambda_x^2 I$ avec $\lambda_x = \frac{2}{1 - c\|x\|^2}$, addition de Möbius $x \oplus_c y$, application exponentielle $\exp_x^c(v)$, application logarithmique $\log_x^c(y)$ et distance hyperbolique $d_c(x, y) = \frac{2}{\sqrt{c}} \operatorname{atanh}(\sqrt{c}\|-x \oplus_c y\|)$.
- **Courbure riemannienne** : Symboles de Christoffel de seconde espèce $\Gamma^k_{ij} = \frac{1}{2} g^{kl}(\partial_i g_{jl} + \partial_j g_{il} - \partial_l g_{ij})$, tenseur de Riemann $R^l_{ijk} = \partial_j \Gamma^l_{ik} - \partial_k \Gamma^l_{ij} + \Gamma^m_{ik}\Gamma^l_{mj} - \Gamma^m_{ij}\Gamma^l_{mk}$, tenseur de Ricci $R_{ik} = R^j_{ijk}$, courbure scalaire $R = g^{ik} R_{ik}$ et courbure sectionnelle $K(u, v)$.
- **Groupes de Lie $\mathrm{SO}(3)$ et $\mathrm{SE}(3)$** : Application exponentielle de Rodrigues $\exp([\omega]_\times) = I + \frac{\sin\theta}{\theta}[\omega]_\times + \frac{1-\cos\theta}{\theta^2}[\omega]_\times^2$ avec repli en série de Taylor lorsque $\theta \to 0$ éliminant la singularité $0/0$, ainsi que jacobien gauche sous forme fermée $V(\omega)$ pour les torseurs de corps rigides dans $\mathfrak{se}(3)$.

**Détail objet par objet**
- **`Manifold`** (`crates/synop-math/src/geometry/manifolds.rs`) : Énumération unifiée de projection/rétraction couvrant `Euclidean`, `Sphere` (projection sur $S^{n-1}$ et exp/log géodésiques), `Simplex` (projection euclidienne exacte de Duchi et al. 2008) et `Birkhoff` (polytope doublement stochastique via mise à l'échelle itérative stabilisée de Sinkhorn-Knopp).
- **`PoincareBall`** (`crates/synop-math/src/geometry/manifolds.rs`) : Variété hyperbolique paramétrée par sa courbure ($c > 0$) avec bornage de frontière $\|x\| \le (1 - \varepsilon)/\sqrt{c}$ protégeant contre la divergence de `atanh`, addition de Möbius, remise à l'échelle du gradient riemannien $\nabla_R = \lambda_x^{-2} \nabla_E$ et transport parallèle.
- **`StiefelManifold`** (`crates/synop-math/src/geometry/manifolds.rs`) : Variété des repères orthonormés $\mathrm{St}(n, p) = \{X \in \mathbb{R}^{n \times p} : X^T X = I_p\}$ prenant en charge la projection sur l'espace tangent $P_X(Z) = Z - X \operatorname{sym}(X^T Z)$ et la rétraction QR/Cayley.
- **`MetricTensor`**, **`christoffel_symbols`**, **`riemann_curvature_tensor`**, **`ricci_and_scalar_curvature`**, **`sectional_curvature`** (`crates/synop-math/src/geometry/manifolds.rs`) : Primitives de calcul tensoriel par différences finies / analytiques calculant les invariants de géométrie différentielle locaux en FP64 avec vérification de symétrie.
- **`SO3`**, **`SE3`** (`crates/synop-math/src/algebra/lie_groups.rs`) : Groupes de Lie de rotation 3D et de transformation de corps rigides implémentant `exp`, `log`, `hat`, `vee`, `adjoint`, `compose` et `inverse` avec gardes par série de Taylor aux petits angles ($\theta < 10^{-6}$) pour la robotique, les réseaux équivariants SE(3) et l'optimisation de pose.
- **`ModRing`**, **`PrimeField`** (`crates/synop-math/src/algebra/`) : Arithmétique exacte d'anneaux modulaires et de corps finis premiers (inversion modulo premier $p$ via algorithme d'Euclide étendu) pour le codage algébrique, les transformées de Fourier discrètes et les noyaux cryptographiques/combinatoires.
- **`QuadratureRule`**, **`AnalysisEngine`**, **`CalculusMeta`**, **`CalculusOpKind`**, **`DifferentialTransform`**, **`Differential`** (`crates/synop-math/src/calculus.rs`) : Moteur d'analyse numérique en Rust pur proposant `QuadratureRule::{Trapezoid, Simpson, GaussLegendre4}`, `AnalysisEngine::{integrate_1d, integrate_tensor, ode_solve_rk4}` et des métadonnées d'opérateurs différentiels composables (`DifferentialTransform`, `Differential`) reliant proprement le calcul symbolique à la répartition tensorielle.
- **`MathSpace`**, **`MathEngine`**, **`MathBridge`**, **`MathTensor`**, **`AnalyticScope`**, **`MathDomainController`** (`crates/synop-math/src/`) : Plan de contrôle de domaine isolant la composition d'opérateurs mathématiques et les portées analytiques des tampons de calcul bruts tout en garantissant zéro aller-retour de copie vers l'hôte lorsque des backends périphériques s'appliquent.

---

### 2.2 Fonctions spéciales, lois de probabilité et théorie de l'information

**Formulations mathématiques fondamentales**
- **Log-Gamma** : Approximation de Lanczos à 9 termes ($g = 7$) atteignant quasiment l'epsilon machine FP64 ($\approx 10^{-15}$) sur $\mathbb{R}_{>0}$ avec formule de réflexion pour le prolongement.
- **Fonction d'erreur $\operatorname{erf}(x)$** : Série de Maclaurin pour $|x| < 1.5$ raccordée de manière lisse à la fraction continue modifiée de Lentz pour $\operatorname{erfc}(x)$ lorsque $|x| \ge 1.5$, évitant l'annulation catastrophique des séries alternées dans les queues.
- **Distance de Wasserstein 1D** : Transport optimal exact par statistiques d'ordre $W_1(p, q) = \int_{-\infty}^{\infty} |F_p(x) - F_q(x)|\,dx$ calculé en $O(n \log n)$ via les fonctions de répartition empiriques triées.

**Détail objet par objet**
- **`ln_gamma`**, **`digamma`**, **`erf_f64`** (`crates/synop-math/src/probability/distributions.rs`) : Fonctions spéciales FP64 en Rust pur sans dépendance `libm`, employant les coefficients de Lanczos à 9 termes (`ln_gamma`), le décalage par récurrence + développement asymptotique de Bernoulli (`digamma`) et le schéma hybride série / fraction continue de Lentz (`erf_f64`).
- **`Categorical`**, **`Normal`**, **`Dirichlet`** (`crates/synop-math/src/probability/distributions.rs`) : Lois de probabilité différentiables fournissant log-probabilité, entropie, divergence KL et échantillonnage reparamétré initialisé par Philox (`Normal::rsample`, `Dirichlet` via tirages Gamma de Marsaglia-Tsang).
- **`shannon_entropy`**, **`cross_entropy`**, **`kl_divergence`**, **`js_divergence`**, **`wasserstein_1d`**, **`mutual_information_2d`** (`crates/synop-math/src/probability/information.rs`) : Fonctionnelles de théorie de l'information stabilisées numériquement bornant les termes de probabilité nulle ($0 \log 0 = 0$) et calculant la divergence de Jensen-Shannon bornée dans $[0, \ln 2]$.

---

## Partie III : Algèbre linéaire exacte, de Krylov, spectrale aléatoire et primitives creuses/spatiales

Crate principal : `crates/synop-tensor/src/linalg/` et `crates/synop-tensor/src/sparse_spatial/`.

### 3.1 Décompositions exactes, fonctions matricielles et liaison dynamique cuSOLVER

**Citation de l'article**
- **N. J. Higham (SIAM J. Matrix Anal. Appl. 2005 / SIAM Review 2009)**, *"The Scaling and Squaring Method for the Matrix Exponential Revisited"*, *SIAM J. Matrix Anal. Appl.* 26(4):1179–1193 (2005).

**Formulation mathématique fondamentale**
Higham (2005) calcule $\exp(A)$ par mise à l'échelle $B = 2^{-s} A$ avec $s = \max(0, \lceil \log_2(\|A\|_1 / \theta_{13}) \rceil)$ où $\theta_{13} = 5.371920351148152$, en évaluant l'approximant diagonal de Padé $[13/13]$ $r_{13}(B) = (V - U)^{-1}(V + U)$ en seulement 6 multiplications matricielles ($B_2 = B^2, B_4 = B_2^2, B_6 = B_2 B_4$), suivies de $s$ élévations au carré répétées $R \leftarrow R^2$. Cette méthode garantit une erreur rétrograde bornée par $u = 2^{-53}$ en FP64 sans sur-mise à l'échelle.

**Détail objet par objet**
- **`ExactDecompositionEngine`** (`crates/synop-tensor/src/linalg/exact/decompositions.rs` et `matrix_functions.rs`) : Suite complète d'algèbre linéaire dense fournissant `cholesky` (vérification SPD), `lu` (pivotage partiel), `qr` (réflexions de Householder), `eigh` (Jacobi cyclique / valeurs propres symétriques tridiagonales), `svd` (Jacobi bilatéral / Golub-Kahan), `triangular_solve`, `solve`, `inv`, `pinv` (pseudo-inverse de Moore-Penrose par SVD avec seuil relatif), `slogdet`, `det`, `matrix_norm`, `nuclear_norm`, `cond`, variantes en lots (`batched_cholesky`, `batched_solve`, `batched_svd`, `batched_eigh`), **`matrix_exp`** (Padé `[13/13]` de Higham 2005 avec `THETA_13 = 5.371920351148152` exact), **`matrix_sqrt_spd`** (spectral $Q \Lambda^{1/2} Q^T$ avec bornage des valeurs propres) et **`newton_schulz_orthogonalize`** (facteur polaire $X_{k+1} = \frac{1}{2} X_k (3I - X_k^T X_k)$).
- **`SvdResult`**, **`QrResult`**, **`EighResult`**, **`LuResult`** (`crates/synop-tensor/src/linalg/exact/decompositions.rs`) : Conteneurs typés de facteurs garantissant les invariants dimensionnels et la préservation du signe des pivots.
- **`LinalgBackend`**, **`LinalgBackendRegistry`**, **`CpuLinalgBackend`**, **`CudaLinalgBackend`**, **`CusolverDnVTable`**, **`CudaSolverHandle`** (`crates/synop-tensor/src/linalg/`) : Registre de backends enfichables associant `CpuLinalgBackend` FP64 en Rust pur à `CudaLinalgBackend`, qui charge dynamiquement `libcusolver.so.11` à l'exécution via `synop_hal::pal::DynamicLib` (`dlopen`/`LoadLibrary`, zéro dépendance d'édition de liens `-lcusolver` à la compilation) et encapsule `cusolverDnHandle_t` dans un garde RAII `CudaSolverHandle` pour une libération sûre.

---

### 3.2 Solveurs de Krylov sans matrice et primitives NVRTC résidentes sur GPU

**Citations d'articles**
- **M. R. Hestenes & E. Stiefel (1952)**, *"Methods of Conjugate Gradients for Solving Linear Systems"*, *Journal of Research of the National Bureau of Standards*, 49(6):409–436.
- **Y. Saad & M. H. Schultz (1986)**, *"GMRES: A Generalized Minimal Residual Algorithm for Solving Nonsymmetric Linear Systems"*, *SIAM J. Sci. Stat. Comput.*, 7(3):856–869.
- **C. Lanczos (1950)**, *"An Iteration Method for the Solution of the Eigenvalue Problem of Linear Differential and Integral Operators"*, *Journal of Research of the National Bureau of Standards*, 45(4):255–282.

**Formulation mathématique fondamentale**
Étant donné un opérateur linéaire implicite $A: \mathbb{R}^n \to \mathbb{R}^n$ accessible uniquement par produits matrice-vecteur $v \mapsto Av$, les méthodes de Krylov minimisent les résidus sur $\mathcal{K}_m(A, r_0) = \operatorname{span}\{r_0, A r_0, \dots, A^{m-1} r_0\}$ :
- **CG / PCG** : Exploite la $A$-conjugaison pour les systèmes SPD ($A = A^T \succ 0$) en espace vectoriel $O(1)$.
- **GMRES($m$)** : Construit une base orthonormée d'Arnoldi $A V_m = V_{m+1} \bar{H}_m$ par **Gram-Schmidt modifié en deux passes (MGS2)** pour l'immunité contre la perte d'orthogonalité, et résout $\min_y \|\beta e_1 - \bar{H}_m y\|_2$ progressivement par rotations planes de Givens.
- **MINRES** : Réduit les systèmes symétriques indéfinis à une récurrence tridiagonale de Lanczos résolue par factorisation QR incrémentale de Givens.

**Détail objet par objet**
- **`LinearOperator`**, **`DenseLinearOperator`** (`crates/synop-tensor/src/linalg/exact/krylov.rs`) : Abstraction d'opérateur sans matrice (`matvec`, `dim`) implémentée uniformément par `DenseLinearOperator`, `CsrMatrix` creuse et `HvpLinearOperator` d'autograd du second ordre.
- **`KrylovIterativeSolver`** (`crates/synop-tensor/src/linalg/exact/krylov.rs`) : Implémente **`solve_cg`** (SPD), **`solve_pcg`** (CG préconditionné), **`solve_gmres`** (GMRES redémarré avec double ré-orthogonalisation MGS + rotations de Givens), **`solve_bicgstab`** (gradient biconjugué stabilisé non symétrique) et **`solve_minres`** (Lanczos symétrique indéfini + Givens) avec tolérances de résidu explicites et gardes de rupture.
- **`gpu_axpy_f32`**, **`gpu_axpby_f32`**, **`gpu_sub_f32`**, **`gpu_scale_copy_f32`**, **`gpu_lincomb3_f32`**, **`gpu_dot_f32`** (`crates/synop-tensor/src/linalg/gpu_krylov.rs`) : Noyaux vectoriels CUDA compilés par NVRTC exécutant les mises à jour de Krylov entièrement en VRAM périphérique sans aller-retour PCIe ; `gpu_dot_f32` réalise une réduction en arbre par *warp-shuffle* + mémoire partagée vers des accumulateurs FP32/FP64.

---

### 3.3 Algèbre linéaire spectrale aléatoire et estimation stochastique de la trace

**Citations d'articles**
- **N. Halko, P.-G. Martinsson & J. A. Tropp (SIAM Review 2011)**, *"Finding Structure with Randomness: Probabilistic Algorithms for Constructing Approximate Matrix Decompositions"*, `arXiv:0909.4061`, DOI `10.1137/090771806`.
- **M. F. Hutchinson (1990)**, *"A stochastic estimator of the trace of the influence matrix for Laplacian smoothing splines"*, *Communications in Statistics — Simulation and Computation*, 19(2):433–450.

**Formulations mathématiques fondamentales**
- **Recherche d'image aléatoire + itération de sous-espace par puissances (Halko et al., Algorithm 4.4 / 5.1)** : Tirer une esquisse gaussienne $\Omega \in \mathbb{R}^{n \times (k + p)}$ ($p$ vecteurs de sur-échantillonnage), former $Y = (A A^T)^q A \Omega$ avec ré-orthonormalisation QR à chaque étape de puissance $q$ (empêchant le soupassement des valeurs singulières), projeter $B = Q^T A \in \mathbb{R}^{(k+p) \times n}$ et calculer la SVD exacte de la petite matrice $B = \tilde{U} \Sigma V^T \implies A \approx (Q \tilde{U}) \Sigma V^T$.
- **Estimateur de trace de Hutchinson** : Pour des vecteurs de Rademacher $z_i \in \{-1, +1\}^n$ ($\mathbb{E}[z z^T] = I$ de variance minimale parmi les sondes centrées de variance unitaire), $\operatorname{tr}(A) = \mathbb{E}[z^T A z] \approx \frac{1}{m} \sum_{i=1}^m z_i^T A z_i$.

**Détail objet par objet**
- **`RandomizedSpectralEngine`** (`crates/synop-tensor/src/linalg/randomized.rs`) : Moteur spectral aléatoire déterministe initialisé par `PhiloxRng` implémentant :
  - `randomized_svd` : Recherche d'image de Halko-Martinsson-Tropp avec itérations de puissances + stabilisation QR intermédiaire + SVD tronquée.
  - `randomized_eigh` : Décomposition spectrale symétrique aléatoire via projection de Rayleigh-Ritz $H = Q^T A Q$.
  - `hutchinson_trace` : Estimateur stochastique de trace de Rademacher sans matrice opérant directement sur n'importe quel `LinearOperator`.

---

### 3.4 Matrices creuses et primitives spatiales / de dispersion (*scatter*)

**Détail objet par objet**
- **`CooMatrix`**, **`CsrMatrix`**, **`CsrDeviceBuffers`** (`crates/synop-tensor/src/sparse_spatial/sparse.rs`) : Conteneurs d'algèbre linéaire creuse Coordinate (COO) et Compressed Sparse Row (CSR) prenant en charge la fusion/déduplication, `spmm` (multiplication matrice creuse-dense), `impl LinearOperator for CsrMatrix` (se branchant directement sur `KrylovIterativeSolver`) et `CsrDeviceBuffers` pour les téléversements zéro-copie de topologies creuses résidentes sur GPU.
- **`KnnResult`**, **`knn_search`**, **`radius_search`**, **`ScatterReduceOp`**, **`scatter_reduce`**, **`scatter_softmax`** (`crates/synop-tensor/src/sparse_spatial/spatial.rs`) : Construction de graphes géométriques et de nuages de points (`knn_search`, `radius_search`) associée à des réductions dispersées segmentées stabilisées numériquement (`Sum`, `Mean`, `Max`, `Min` et `scatter_softmax` stabilisé par log-sum-exp), formant l'épine dorsale de calcul de toutes les couches GNN dans `synop-nn`.

---

## Partie IV : Autograd double mode, compilateur SSA statique, fusion générale de DAG, checkpointing de gradients et JIT multi-niveaux

Crates principaux : `crates/synop-math/src/{tape,forward_dual}.rs` et `crates/synop-graph/src/` (`#![forbid(unsafe_code)]`).

### 4.1 Ruban en mode inverse immédiat (*eager*), jets de Taylor en mode avant et différentiation implicite

**Formulations mathématiques fondamentales**
- **VJP en mode inverse** : Pour $y = f(x)$, enregistre des instantanés primaux minimaux sur un ruban d'arène linéaire et propage les adjoints $\bar{x} = J_f(x)^T \bar{y}$ en ordre topologique inverse en $O(1)$ passe par perte scalaire.
- **Jets duaux / de Taylor d'ordre arbitraire en mode avant** : Propage des polynômes tronqués $x(\varepsilon) = \sum_{k=0}^K \frac{x^{(k)}}{k!} \varepsilon^k \pmod{\varepsilon^{K+1}}$ à travers les règles arithmétiques, permettant des dérivées directionnelles exactes $D_v^k f(x)$, des produits jacobien-vecteur (JVP) et des **produits hessien-vecteur mode avant sur mode inverse** sans matrice $H(x) v = \nabla_x (\nabla_x f(x) \cdot v)$ sans jamais matérialiser $H \in \mathbb{R}^{n \times n}$.

**Détail objet par objet**
- **`Tape`**, **`TrackedTensor`**, **`GradStore`**, **`NodeId`**, **`BoundaryVjpFn`** (`crates/synop-math/src/tape/mod.rs`) : Arène d'autograd immédiat en mode inverse stockant des arêtes compactes `NodeId` et des fermetures personnalisées `BoundaryVjpFn` (permettant aux couches implicites, substituts SNN et noyaux CUDA fusionnés d'enregistrer des règles analytiques arrière exactes sans polluer l'énumération d'opérateurs).
- **`DiffLevelId`**, **`ForwardDualGuard`**, **`DualTensor`**, **`jvp`**, **`kth_directional_derivative`**, **`HvpLinearOperator`** (`crates/synop-math/src/forward_dual.rs`) :
  - `DiffLevelId` : Étiquette de perturbation `NonZeroU32` de 4 octets évitant toute confusion de perturbation (*perturbation confusion*) lors de différentiations imbriquées d'ordre supérieur.
  - `ForwardDualGuard` : Garde RAII de portée `#[repr(C)]` de 12 octets, `!Send + !Sync`, imposant `MAX_NESTING_DEPTH = 32` pour les niveaux imbriqués en mode avant sur le fil appelant.
  - `DualTensor` : Jet de Taylor tronqué d'ordre arbitraire prenant en charge `jvp` et `kth_directional_derivative`.
  - `HvpLinearOperator` : Implémente `synop_tensor::linalg::LinearOperator`, alimentant directement en produits hessien-vecteur `KrylovIterativeSolver` (Newton-CG) ainsi que `RandomizedSpectralEngine` / `HessianSpectrumProbe`.

---

### 4.2 IR SSA statique, checkpointing de gradients, fusion générale de DAG et JIT multi-niveaux

**Citation de l'article**
- **T. Chen, B. Xu, C. Zhang & C. Guestrin (2016)**, *"Training Deep Nets with Sublinear Memory Cost"*, `arXiv:1604.06174`.

**Formulation mathématique et compilateur fondamentale**
La différentiation automatique standard en mode inverse stocke toutes les activations des $L$ couches (mémoire $O(L)$). Partitionner un graphe de calcul en $\sqrt{L}$ segments de checkpointing écarte les activations internes durant l'exécution avant et rematérialise chaque segment à la demande durant l'exécution arrière, réduisant le pic mémoire des activations à $O(\sqrt{L})$ au prix d'une évaluation avant supplémentaire par segment. Point critique : toute passe d'élimination de sous-expressions communes (CSE) DOIT respecter les frontières de rematérialisation ; refusionner un nœud recalculé avec la valeur avant d'origine annulerait silencieusement l'économie mémoire.

**Détail objet par objet**
- **`IrGraph`**, **`IrNode`**, **`IrOp`**, **`ValueId`**, **`NodeId`**, **`ValueMeta`**, **`GraphBuilder`**, **`GraphTracer`**, **`TracedTensor`** (`crates/synop-graph/src/ir.rs` et `tracer.rs`) : IR de graphe en forme SSA (*Static Single Assignment*) où chaque `IrNode` porte `checkpoint_group: Option<u32>` et `remat_epoch: u32`. `GraphTracer` et `TracedTensor` capturent directement les traces impératives de modèles Rust/Python, y compris les portées `checkpoint`, sous forme de graphes SSA canoniques.
- **`GradGraphResult`**, **`build_mse_backward_graph`**, **`build_ce_backward_graph`** (`crates/synop-graph/src/autodiff.rs`) : Différentiation en mode inverse au niveau du graphe transformant un `IrGraph` avant en un graphe SSA conjoint avant+arrière avec rematérialisation automatique de segments (attribuant de nouvelles valeurs `remat_epoch` aux segments de checkpointing recalculés).
- **`dce_pass`**, **`cse_pass`**, **`fusion_pass`**, **`general_fusion_pass`**, **`FusedRegionIr`**, **`FusedRegionKind`**, **`FusedMicroOp`**, **`FusionPolicy`**, **`GeneralFusionReport`**, **`optimize_graph`**, **`optimize_graph_general`**, **`PassReport`** (`crates/synop-graph/src/passes.rs` et `fusion/mod.rs`) :
  - `cse_pass` : CSE **bornée par époque** (clé `(op, inputs, remat_epoch)`) garantissant que les nœuds rematérialisés par checkpointing ne sont jamais illégalement refusionnés dans les activations avant.
  - `fusion_pass` : Fusion par motifs pour les schémas Transformer canoniques (`FusedAddRmsNorm`, `FusedBiasAct`).
  - `general_fusion_pass` : Fusion de régions multi-opérateurs sur DAG arbitraire abaissant les sous-graphes acycliques élément-par-élément / de réduction en `FusedRegionIr` (`Elementwise1D`, `Elementwise2D`, `RowRmsNormFused`) exprimés sous forme de programmes plats `FusedMicroOp` régis par les budgets de registres/mémoire partagée de `FusionPolicy`.
- **`MemoryPlanner`**, **`MemoryPlan`**, **`SlotSpec`**, **`StorageLoc`** (`crates/synop-graph/src/passes.rs`) : Planificateur statique de réutilisation de tampons par intervalles de durée de vie assignant des durées de vie SSA disjointes à des emplacements mémoire périphérique/hôte partagés (`StorageLoc`), minimisant le pic d'allocation VRAM avant exécution.
- **`GraphExecutor`**, **`PointsToAliasDb`**, **`GuardKey7Layer`**, **`SymbolicGuardCache`**, **`SynopModelContainer`** (`crates/synop-graph/src/`) :
  - `GraphExecutor` : Capture et rejoue des sous-graphes statiques entiers sous forme d'un seul CUDA Graph (`CUgraphExec`), éliminant le surcoût de lancement hôte.
  - `PointsToAliasDb` : Analyse statique d'aliasing empêchant toute réutilisation dangereuse de tampon en place.
  - `GuardKey7Layer` et `SymbolicGuardCache` : Garde de spécialisation à 7 dimensions (signature de forme, pas/*strides*, dtype, périphérique, disposition, aliasing, contraintes symboliques) mettant en cache les artefacts compilés sans aucun faux positif.
  - `SynopModelContainer` : Conteneur binaire de paquet AOT (en-tête magique `SYNPAOT3`) regroupant l'IR sérialisée, les plans mémoire et les binaires périphériques compilés pour un déploiement sans surcoût de compilation.
- **`SymEngine`**, **`SymVarId`**, **`SymExpr`**, **`SymConstraint`**, **`SymbolicJitExecutor`** (`crates/synop-graph/src/`) : Moteur d'algèbre symbolique entière (`SymVarId` / `SymExpr` / `SymConstraint`) autorisant des dimensions dynamiques de lot/séquence sans recompiler pour chaque forme.
- **`TieredJitEngine`**, **`JitTier`**, **`LoopedGraphRunner`**, **`CpuJitKernelCache`**, **`emit_x86_64_avx2_kernel`**, **`CodegenRegistry`**, **`CodegenTarget`**, **`verify_spirv_binary`** (`crates/synop-graph/src/tiered_jit.rs`) : Pipeline de compilation multi-niveaux faisant monter les graphes chauds depuis l'interprétation immédiate, à travers l'exécution fusionnée symbolique, jusqu'à la génération de code natif (`emit_x86_64_avx2_kernel` sur CPU x86-64, PTX CUDA NVRTC et binaires SPIR-V validés via `verify_spirv_binary`), plus `LoopedGraphRunner` pour le rejeu de graphes de modèles en boucle à profondeur fixe ou récurrente.

---

## Partie V : Optimiseurs résidents sur périphérique et déchargés, portes de sûreté et planificateurs de taux d'apprentissage

Crate principal : `crates/synop-math/src/optim/` et `crates/synop-math/src/scheduler.rs`.

### 5.1 Optimiseurs de premier ordre, adaptatifs, orthogonalisés et de second ordre

**Citations d'articles**
- **I. Loshchilov & F. Hutter (ICLR 2019)**, *"Decoupled Weight Decay Regularization"*, `arXiv:1711.05101`.
- **K. Jordan et al. (2024) & J. Liu, J. Su, X. Yao et al. (Moonshot AI, 2025)**, *"Muon is Scalable for LLM Training"*, `arXiv:2502.16982`.
- **X. Chen, C. Liang, D. Huang, E. Real, K. Wang, Y. Liu, H. Pham, X. Dong, T. Luong, C.-J. Hsieh, Y. Lu & Q. V. Le (NeurIPS 2023)**, *"Symbolic Discovery of Optimization Algorithms"* (Lion), `arXiv:2302.06675`.
- **N. Shazeer & M. Stern (ICML 2018)**, *"Adafactor: Adaptive Learning Rates with Sublinear Memory Cost"*, `arXiv:1804.04235`.
- **D. C. Liu & J. Nocedal (1989)**, *"On the limited memory BFGS method for large scale optimization"*, *Mathematical Programming*, 45:503–528.
- **P. Foret, A. Kleiner, H. Mobahi & B. Neyshabur (ICLR 2021)**, *"Sharpness-Aware Minimization for Efficiently Improving Generalization"* (SAM), `arXiv:2010.01412`.
- **J. Kwon, J. Kim, H. Park & I. K. Choi (ICML 2021)**, *"ASAM: Adaptive Sharpness-Aware Minimization for Scale-Invariant Learning of Deep Neural Networks"*, `arXiv:2102.11600`.
- **J. Ren, S. Rajbhandari, R. Yazdani Aminabadi, O. Ruwase, S. Yang, M. Zhang, D. Li & Y. He (USENIX ATC 2021)**, *"ZeRO-Offload: Democratizing Billion-Scale Model Training"*, `arXiv:2101.06840`.
- *Positionnement dans la littérature comparative (sans structure autonome distincte)* : **V. Gupta, T. Koren & Y. Singer (ICML 2018)**, *"Shampoo: Preconditioned Stochastic Tensor Optimization"*, `arXiv:1802.09568` ; **N. Vyas et al. (ICLR 2025)**, *"SOAP: Improving and Stabilizing Shampoo using Adam"*, `arXiv:2409.11321` ; **A. Defazio et al. (NeurIPS 2024)**, *"The Road Less Scheduled"* (Schedule-Free), `arXiv:2405.15682`.

**Formulations mathématiques fondamentales**
- **AdamW (Loshchilov & Hutter 2019)** : Découple la décroissance de poids du préconditionnement adaptatif :
$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \quad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2, \quad \theta_t = (1 - \eta \lambda)\theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}.
$$
- **Muon + Newton-Schulz quintique et mise à l'échelle RMS Moonshot (Jordan 2024 ; Liu et al. 2025)** : Orthogonalise la quantité de mouvement des matrices cachées 2D $B_t = \mu B_{t-1} + g_t$ vers son facteur polaire $U V^T$ par 5 itérations quintiques :
$$
X_0 = \frac{B_t}{\|B_t\|_F + \varepsilon}, \quad X_{k+1} = a X_k + b (X_k X_k^T) X_k + c (X_k X_k^T)^2 X_k
$$
avec les coefficients de pente optimaux $(a, b, c) = (3.4445, -4.7750, 2.0315)$, suivis d'une décroissance de poids découplée et d'un appariement RMS par rapport d'aspect Moonshot/Kimi $\eta_{\text{eff}} = \eta \cdot 0.2 \sqrt{\max(m, n)}$ afin que le transfert d'hyperparamètres tienne lors de la mise à l'échelle en largeur/profondeur (les paramètres 1D et de plongement sont routés vers AdamW).
- **Lion (Chen et al. 2023)** : Mise à jour par signe à moment unique divisant par deux la mémoire d'état d'optimiseur : $u_t = \operatorname{sign}(\beta_1 m_{t-1} + (1 - \beta_1) g_t)$, $m_t = \beta_2 m_{t-1} + (1 - \beta_2) g_t$, $\theta_t = (1 - \eta \lambda)\theta_{t-1} - \eta u_t$.
- **Adafactor (Shazeer & Stern 2018)** : Remplace la matrice des seconds moments $V$ en $O(mn)$ par des vecteurs facteurs ligne/colonne de rang 1 $R \in \mathbb{R}^m, C \in \mathbb{R}^n$ : $\hat{V}_{ij} = R_i C_j / (\mathbf{1}^T R)$, réduisant la mémoire d'état à $O(m + n)$ avec écrêtage RMS des mises à jour.
- **SAM / ASAM (Foret et al. 2021 ; Kwon et al. 2021)** : Résout l'objectif minimax de netteté $\min_\theta \max_{\|\epsilon\|_2 \le \rho} \mathcal{L}(\theta + \epsilon)$ via une perturbation en deux étapes $\epsilon = \rho \frac{T_\theta^2 \nabla \mathcal{L}(\theta)}{\|T_\theta \nabla \mathcal{L}(\theta)\|_2}$ ($T_\theta = I$ pour SAM, $T_\theta = \operatorname{diag}(|\theta|)$ pour ASAM invariant par changement d'échelle).
- **L-BFGS (Liu & Nocedal 1989)** : Récursion à double boucle reconstruisant $H_k \nabla f_k$ à partir des $m$ dernières paires de courbure $(s_i, y_i)$ avec recherche linéaire par rebroussement d'Armijo et garde de courbure $s_i^T y_i > 0$.

**Détail objet par objet**
- **`Optimizer`**, **`ParamGroup`**, **`OptimizerStateDict`** (`crates/synop-math/src/optim/mod.rs`) : Trait unifié définissant `step`, **`step_verified(&mut self, verified: VerifiedGrads<'_>)`**, les surcharges d'hyperparamètres par groupe (`ParamGroup`) et `OptimizerStateDict` sérialisable en point de contrôle.
- **`Sgd`**, **`Adam`**, **`AdamW`**, **`Rmsprop`**, **`Adagrad`**, **`Adadelta`**, **`NAdam`**, **`RAdam`** (`crates/synop-math/src/optim/sgd_adam.rs`) : Famille complète d'optimiseurs de premier ordre classiques et adaptatifs rectifiés (incluant la quantité de mouvement de Nesterov pour `Sgd`, la garde de second moment maximal AMSGrad pour `Adam`/`AdamW` et le terme de rectification de variance $\rho_t$ dans `RAdam`).
- **`Lion`**, **`Adafactor`**, **`Muon`**, **`muon_newton_schulz_5`**, **`Lbfgs`** (`crates/synop-math/src/optim/second_order_muon.rs`) :
  - `Lion` : Optimiseur à moment unique basé sur le signe.
  - `Adafactor` : Estimateur factorisé sous-linéaire du second moment avec écrêtage RMS et pas relatif.
  - `Muon` et `muon_newton_schulz_5` : Orthogonaliseur de Newton-Schulz quintique en 5 étapes (`a = 3.4445`, `b = -4.7750`, `c = 2.0315`) avec gestion de la transposition pour les matrices hautes ($m > n$), garde epsilon de normalisation de Frobenius et mise à l'échelle RMS par rapport d'aspect Moonshot/Kimi.
  - `Lbfgs` : Solveur quasi-Newton à historique borné avec récursion à double boucle et recherche linéaire d'Armijo.
- **`Sam`** (`crates/synop-math/src/optim/sam.rs`) : Encapsule n'importe quel optimiseur de base pour exécuter `first_step` (perturbation d'ascension) et `second_step` (mise à jour de descente à partir du gradient perturbé), prenant en charge à la fois `SAM` euclidien et `ASAM` mis à l'échelle par paramètres.
- **`AsyncGradOffloader`**, **`OffloadOptimizerKind`** (`crates/synop-math/src/optim/offload.rs`) : Moteur d'optimiseur CPU hétérogène inspiré de ZeRO-Offload prenant en charge 7 variantes d'optimiseurs déchargés (`Sgd`, `Adam`, `AdamW`, `Rmsprop`, `Lion`, `Adafactor`, `Muon`) sur mémoire hôte verrouillée en pages en ping-pong à 2 emplacements (`cuMemHostAlloc` via PAL `synop-hal`) recouvrant les copies de gradients PCIe D2H avec les passes arrière GPU.
- **Positionnement architectural sur Shampoo / SOAP / Schedule-Free** : SynOP ne livre pas de structures autonomes séparées `Shampoo`, `Soap` ou `ScheduleFree`. À la place, l'optimisation préconditionnée par matrices est assurée avec un surcoût mémoire et calcul nettement inférieur par `Muon` (orthogonalisation polaire de Newton-Schulz sans inversion de racine de Kronecker) et `Lbfgs`, la généralisation par aplanissement de la netteté est couverte par `Sam` (SAM/ASAM) et le contrôle adaptatif ou piloté par métrique du taux d'apprentissage est assuré par `ReduceLROnPlateau` aux côtés des 8 implémentations sous forme fermée de `LrScheduler` ci-dessous.

---

### 5.2 Portes de sûreté de gradients, mise à l'échelle dynamique de perte et planificateurs de taux d'apprentissage

**Détail objet par objet**
- **`VerifiedGrads<'a>`** (`crates/synop-math/src/optim/grad_utils.rs`) : Jeton de preuve affine à la compilation produit uniquement lorsqu'une vérification fusionnée en passe unique de finitude + norme L2 réussit sur tous les gradients de paramètres (et `DeviceNumericStatus == 0`). `Optimizer::step_verified` consomme `VerifiedGrads<'a>`, faisant de la corruption des tampons de moments d'optimiseur (`m`, `v`) par des gradients non vérifiés ou `NaN`/`Inf` une erreur de compilation.
- **`GradScaler`**, **`clip_grad_norm_`**, **`GradAccumulator`** (`crates/synop-math/src/optim/grad_utils.rs`) : Mise à l'échelle dynamique de la perte pour l'entraînement en précision mixte FP16 (repli automatique d'échelle en cas de débordement + intervalle de croissance), écrêtage fusionné de la norme L2 globale des gradients et accumulation de gradients sur micro-lots.
- **`LrScheduler`**, **`CosineWarmupScheduler`**, **`StepLR`**, **`MultiStepLR`**, **`ExponentialLR`**, **`LinearLR`**, **`PolynomialLR`**, **`OneCycleLR`**, **`CosineAnnealingWarmRestarts`**, **`ReduceLROnPlateau`** (`crates/synop-math/src/scheduler.rs`) : Suite déterministe complète de planificateurs implémentant des fonctions sans état pas-vers-LR (`CosineWarmupScheduler`, `OneCycleLR`, SGDR `CosineAnnealingWarmRestarts`, décroissance polynomiale/linéaire/par paliers) ainsi que `ReduceLROnPlateau` réactif aux métriques.

---

## Partie VI : Parallélisme distribué, DeviceMesh, DTensor, FSDP2/HSDP et collectives LLM N-D

Crate principal : `crates/synop-dist/src/`.

### 6.1 ABI NCCL 2.x chargée à l'exécution, DeviceMesh et DTensor

**Citations d'articles**
- **S. Rajbhandari, J. Rasley, O. Ruwase & Y. He (SC20)**, *"ZeRO: Memory Optimizations Toward Training Trillion Parameter Models"*, `arXiv:1910.02054`.
- **Y. Zhao, A. Gu, R. Varma, L. Luo, C.-C. Huang, M. Xu, L. Wright, H. Shojanazeri, M. Ott, S. Shleifer, A. Desmaison, C. Balioglu, P. Damania, B. Nguyen, G. Chauhan, Y. Hao, A. Mathews & S. Li (PVLDB 2023)**, *"PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel"*, `arXiv:2304.11277`.

**Formulation systèmes fondamentale**
ZeRO partitionne les trois composantes mémoire dominantes de l'entraînement à travers $N_d$ rangs de parallélisme de données — états d'optimiseur ($P_{\text{os}}$, ZeRO-1), gradients ($P_g$, ZeRO-2) et paramètres ($P_p$, ZeRO-3) — réduisant la mémoire persistante par rang de $(2 + 2 + 12)\Psi = 16\Psi$ octets (AdamW en précision mixte) à $16\Psi / N_d$. FSDP2 affine ZeRO-3 en stockant nativement chaque paramètre sous forme de `DTensor` par paramètre partitionné sur la dimension 0 sur un `DeviceMesh` 1D (`[shard]`) ou HSDP 2D (`[replicate, shard]`), en utilisant des flux collectifs asynchrones dédiés et des attentes d'événements (`cuStreamWaitEvent`) afin que le préchargement anticipé `AllGather` et le `ReduceScatter` en aval recouvrent le calcul sans aucun blocage du CPU hôte.

**Détail objet par objet**
- **`NcclApiVTable`**, **`NcclUniqueId`**, **`NcclDataType`**, **`NcclRedOp`** (`crates/synop-dist/src/nccl_sys.rs`) : Liaison d'exécution en Rust pur vers `libnccl.so.2` via `synop_hal::pal::DynamicLib` (zéro édition de liens `-lnccl` à la compilation, libération sûre RFC 1857). Résout les symboles NCCL 2.x dont `ncclCommSplit` (sous-communicateurs par axe de maillage) et les types FP8 NCCL 2.24+ (`Float8e4m3`, `Float8e5m2`), tandis que `NcclDataType::for_raw_transfer` associe de manière transparente les collectives FP8 sans réduction (`AllGather`, `Broadcast`, `AllToAll`) au type 1 octet `Uint8` afin que les transferts de poids FP8 fonctionnent sans accroc sur SM80/SM89 Ada comme sur SM90/SM100/SM120.
- **`CollectiveBackend`**, **`NcclCollectiveBackend`**, **`InProcessCollectiveBackend`**, **`NcclSpmdCommunicator`**, **`CommStreamPool`**, **`CommWorkHandle`**, **`ReduceOp`** (`crates/synop-dist/src/backend/`) : Trait collectif unifié prenant en charge `all_reduce`, `all_gather`, `all_gather_coalesced`, `reduce_scatter`, `all_to_all` et les échanges point-à-point `send`/`recv` sur NCCL multi-GPU réel (`NcclCollectiveBackend`) comme en tests déterministes mono-hôte/multi-fils (`InProcessCollectiveBackend`). `CommStreamPool` isole `AllGather` et `ReduceScatter` sur des flux CUDA non bloquants distincts ; `CommWorkHandle` suit les événements périphériques et maintient les tampons de transit vivants jusqu'à l'achèvement GPU sans bloquer le CPU hôte.
- **`DeviceMesh`**, **`init_device_mesh`**, **`MeshAxisGroup`** (`crates/synop-dist/src/mesh.rs`) : Topologie de groupes de processus N-dimensionnelle (p. ex., `[dp_replicate, dp_shard, cp, tp]` ou `[pp, dp, ep]`) créant des sous-communicateurs d'axes orthogonaux via `ncclCommSplit` et prenant en charge le découpage `.submesh(...)`.
- **`DTensor`**, **`DTensorSpec`**, **`Placement`**, **`distribute_tensor`** (`crates/synop-dist/src/dtensor.rs`) : Tenseur distribué associant une partition périphérique locale à des placements `DTensorSpec` (`Placement::Shard(dim)`, `Placement::Replicate`, `Placement::Partial(ReduceOp)`) et une redistribution automatique (`AllGather`, `ReduceScatter`, `AllReduce`, `AllToAll`) le long des axes du maillage.

---

### 6.2 FSDP1, FSDP2 et parallélisme de données hybride partitionné 2D (HSDP)

**Détail objet par objet**
- **`FsdpShardedParam`** (`crates/synop-dist/src/fsdp.rs`) : Primitive de partitionnement de paramètre ZeRO-3 1D avec gestion du cycle de vie départitionnement/repartitionnement (*unshard/reshard*).
- **`fully_shard`**, **`FullyShardedModel`**, **`FullyShardConfig`**, **`Fsdp2UnitState`**, **`MixedPrecisionPolicy`**, **`ReshardAfterForwardPolicy`**, **`CpuOffloadPolicy`**, **`ShardableUnit`**, **`MlpBlockUnit`**, **`Fsdp2StepTelemetry`** (`crates/synop-dist/src/fsdp2/`) :
  - `FullyShardedModel` : Orchestrateur racine FSDP2 / HSDP 2D acceptant un `DeviceMesh` 1D (`[shard]`) ou 2D (`[replicate, shard]`). Exécute `forward_backward_step` avec préchargement anticipé asynchrone `AllGather` de profondeur `prefetch_depth`, regroupement coalescé de paramètres (`coalesce_all_gather`), synchronisation par événements de flux côté périphérique (`wait_on_compute`) et rognage de queue D2D (`trim_and_shape_on_stream`).
  - `ReshardAfterForwardPolicy` : Bascule proprement entre ZeRO-3 (`Always`, libérant les poids départitionnés immédiatement après la passe avant) et ZeRO-2 (`Never`, conservant les poids départitionnés afin d'éviter les `AllGather` en passe arrière).
  - `MixedPrecisionPolicy` : Configure indépendamment `param_dtype`, `reduce_dtype` et `output_dtype`.
  - `CpuOffloadPolicy` : Bascule entre le stockage persistant en VRAM périphérique et le déchargement en mémoire hôte épinglée (`permanent_device_bytes_per_rank` contre `permanent_host_offload_bytes_per_rank`).
  - `Fsdp2StepTelemetry` : Rapporte le nombre exact d'octets permanents par rang, le pic transitoire d'octets départitionnés, le nombre de compartiments coalescés, les `AllGather` ZeRO-2 évités et l'indicateur de vérification zéro-copie hôte.

---

### 6.3 Parallélisme LLM 5D et nouvelle génération (TP, PP, Zero-Bubble, DualPipe, CP, Ring/Ulysses, MoE EP)

**Citations d'articles**
- **M. Shoeybi, M. Patwary, R. Puri, P. LeGresley, J. Casper & B. Catanzaro (NVIDIA, 2019)**, *"Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism"*, `arXiv:1909.08053`.
- **D. Narayanan, M. Shoeybi, J. Casper, P. LeGresley et al. (SC21)**, *"Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM"*, `arXiv:2104.04473`.
- **H. Liu, M. Zaharia & P. Abbeel (ICLR 2024)**, *"Ring Attention with Blockwise Transformers for Near-Infinite Context"*, `arXiv:2310.01889`.
- **S. A. Jacobs, M. Tanaka, C. Zhang, M. Zhang, S. L. Song, S. Rajbhandari & Y. He (Microsoft, 2023)**, *"DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models"*, `arXiv:2309.14509`.
- **J. Fang & S. Zhao (Tencent, 2024)**, *"USP: A Unified Sequence Parallelism Approach for Long Context Generative AI"*, `arXiv:2405.07719`.
- **P. Qi, X. Wan, G. Huang & M. Lin (ICLR 2024)**, *"Zero Bubble Pipeline Parallelism"*, `arXiv:2401.10241`.
- **DeepSeek-AI (2024)**, *"DeepSeek-V3 Technical Report"* (DualPipe), `arXiv:2412.19437`.

**Formulations systèmes fondamentales**
- **Parallélisme de tenseurs Megatron-LM** : Associe une couche linéaire parallèle par colonnes ($Y = [X A_1, X A_2]$, zéro communication en passe avant, `AllReduce` en passe arrière) à une couche linéaire parallèle par lignes ($Z = \sum_r Y_r B_r$, un seul `AllReduce` en passe avant, zéro communication en passe arrière), ne nécessitant que 2 `AllReduce` par bloc MLP/Attention.
- **Ring Attention vs DeepSpeed-Ulysses vs USP** : Ring Attention partitionne les jetons de séquence sur $P_{\text{ring}}$ rangs et fait circuler les blocs K/V via des échanges pair-à-pair en anneau `send`/`recv` recouverts par FlashAttention à softmax en ligne (équilibré en charge pour les masques causaux par permutation de jetons Zig-Zag). Ulysses exécute un `AllToAll` têtes-vers-séquence (nécessitant $P_{\text{ulysses}} \le H_{\text{kv}}$). USP (`HybridUlyssesRingCp`) compose un anneau interne Ulysses NVLink intra-nœud avec un axe externe Ring Attention inter-nœuds.
- **Parallélisme de pipeline Zero-Bubble et DualPipe** : Sépare la passe arrière $B$ en gradient d'activation $B_x$ (sur le chemin critique) et gradient de poids $W$ (ordonnançable dans les créneaux inactifs du pipeline), réduisant la fraction de bulle de $\frac{p-1}{m + p - 1}$ (1F1B) vers zéro (`ZB-H1`/`ZB-H2`/`ZB-V`), tandis que DualPipe exécute des flux de micro-lots bidirectionnels aux deux extrémités recouvrant le calcul avant/arrière avec la répartition `AllToAll` MoE inter-nœuds.

**Détail objet par objet**
- **`DdpGroup`** (`crates/synop-dist/src/parallel/mod.rs`) : Enveloppe classique `AllReduce` de gradients par compartiments pour le parallélisme de données distribué (DDP).
- **`ColwiseParallelLinear`**, **`RowwiseParallelLinear`**, **`TensorParallelMlp`**, **`AsyncTensorParallelLinear`** (`crates/synop-dist/src/parallel/tp.rs` et `llm_parallel/mod.rs`) : Couches linéaires partitionnées par colonnes/lignes Megatron-LM, bloc `TensorParallelMlp` apparié et `AsyncTensorParallelLinear` recouvert par tuiles superposant les tranches GEMM avec `AllGather`/`ReduceScatter`.
- **`RingAttentionCp`**, **`ZigZagRingAttentionCp`**, **`UlyssesAllToAllCp`**, **`HybridUlyssesRingCp`**, **`MagiSparseCpEngine`** (`crates/synop-dist/src/parallel/cp.rs` et `llm_parallel/mod.rs`) : Suite complète de parallélisme de contexte couvrant Ring Attention standard, Zig-Zag Ring Attention équilibré en charge causale, DeepSpeed-Ulysses `AllToAll`, USP hybride 2D Ulysses-Ring et répartition éparse ultra-long contexte (`MagiSparseCpEngine`).
- **`PipelineSchedule1F1B`**, **`PipelineAction`**, **`Interleaved1F1BSchedule`**, **`ZeroBubblePpSchedule`**, **`ZeroBubbleVariant`**, **`DualPipeSchedule`** (`crates/synop-dist/src/parallel/pp.rs` et `llm_parallel/mod.rs`) : Automates d'ordonnancement déterministes émettant des séquences ordonnées de `PipelineAction` pour 1F1B standard, Megatron Interleaved 1F1B (étages virtuels), Zero Bubble (variantes à séparation `B`/`W`) et `DualPipeSchedule` bidirectionnel de DeepSeek-V3.
- **`MoEAllToAllDispatcher`**, **`LatentMoEAllToAllDispatcher`**, **`DpAttnEpFfnRouter`** (`crates/synop-dist/src/parallel/ep.rs` et `llm_parallel/mod.rs`) : Moteurs de répartition/recombinaison `AllToAll` jetons-vers-experts sensibles à la capacité, routage MoE à espace latent compressé (`LatentMoEAllToAllDispatcher`) et routage découplé Attention en parallélisme de données / FFN en parallélisme d'experts (`DpAttnEpFfnRouter`).
- **`PdDisaggregationCoordinator`**, **`AutoShardingPropagator`**, **`DistriFusionPatchCache`**, **`SpatialHaloExchange`** (`crates/synop-dist/src/llm_parallel/mod.rs`) : Coordinateur de transfert KV de désagrégation Pré-remplissage–Décodage en service, propagation automatique de placements DTensor (`AutoShardingPropagator`), mise en cache de diffusion parallèle par patchs décalés (`DistriFusionPatchCache`) et échange de halos de frontière spatiale multi-GPU (`SpatialHaloExchange`) pour les EDP 2D/3D et la vision haute résolution.

---

## Partie VII : Réseaux de graphes, impulsionnels/neuromorphiques, ML scientifique et initialisation des poids

Crates principaux : `crates/synop-nn/src/{domains,gnn,snn,scientific,init}.rs` et `crates/synop-math/src/implicit.rs`.

### 7.1 Réseaux de neurones sur graphes (GNN) et Graph Transformers

**Citations d'articles**
- **T. N. Kipf & M. Welling (ICLR 2017)**, *"Semi-Supervised Classification with Graph Convolutional Networks"*, `arXiv:1609.02907`.
- **P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò & Y. Bengio (ICLR 2018)**, *"Graph Attention Networks"*, `arXiv:1710.10903`.
- **S. Brody, U. Alon & E. Yahav (ICLR 2022)**, *"How Attentive are Graph Attention Networks?"* (GATv2), `arXiv:2105.14491`.
- **W. L. Hamilton, R. Ying & J. Leskovec (NeurIPS 2017)**, *"Inductive Representation Learning on Large Graphs"* (GraphSAGE), `arXiv:1706.02216`.
- **K. Xu, W. Hu, J. Leskovec & S. Jegelka (ICLR 2019)**, *"How Powerful are Graph Neural Networks?"* (GIN), `arXiv:1810.00826`.
- **J. Gilmer, S. S. Schoenholz, P. F. Riley, O. Vinyals & G. E. Dahl (ICML 2017)**, *"Neural Message Passing for Quantum Chemistry"* (MPNN), `arXiv:1704.01212`.
- **M. Schlichtkrull, T. N. Kipf, P. Bloem, R. van den Berg, I. Titov & M. Welling (ESWC 2018)**, *"Modeling Relational Data with Graph Convolutional Networks"* (R-GCN), `arXiv:1703.06103`.
- **L. Rampášek, M. Galkin, V. P. Dwivedi, A. T. Luu, G. Wolf & D. Beaini (NeurIPS 2022)**, *"Recipe for a General, Powerful, Scalable Graph Transformer"* (GraphGPS), `arXiv:2205.12454`.

**Formulations mathématiques fondamentales**
- **GCN (Kipf & Welling 2017)** : Propagation par laplacien symétrique renormalisé $H^{(l+1)} = \sigma(\tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2} H^{(l)} W^{(l)})$ avec $\tilde{A} = A + I_N$.
- **GAT -> GATv2 (Veličković et al. 2018 ; Brody et al. 2022)** : Corrige l'effondrement en attention statique de GAT en déplaçant la non-linéarité LeakyReLU *avant* le produit scalaire du vecteur d'attention : $e(h_i, h_j) = a^T \operatorname{LeakyReLU}(W_l h_i + W_r h_j)$, suivi de `scatter_softmax` par voisinage.
- **GraphSAGE (Hamilton et al. 2017)** : Agrégation inductive de voisinage $h_v^{(k)} = \sigma(W \cdot [h_v^{(k-1)} \,\|\, \operatorname{AGG}(\{h_u^{(k-1)} : u \in \mathcal{N}(v)\})])$ avec normalisation L2.
- **GIN (Xu et al. 2019)** : Mise à jour injective de multi-ensemble prouvée maximalement discriminante au sens 1-WL $h_v^{(k)} = \operatorname{MLP}^{(k)}\!\left((1 + \varepsilon^{(k)}) h_v^{(k-1)} + \sum_{u \in \mathcal{N}(v)} h_u^{(k-1)}\right)$.
- **MPNN (Gilmer et al. 2017)** : Passage de messages conditionné par les arêtes $m_v = \sum_{u \in \mathcal{N}(v)} M(h_v, h_u, e_{uv})$, $h_v' = U(h_v, m_v)$.
- **R-GCN (Schlichtkrull et al. 2018)** : Agrégation typée par relation avec décomposition sur une base $W_r = \sum_{b=1}^B a_{rb} V_b$ contrôlant la croissance du nombre de paramètres sur les graphes de connaissances multi-relationnels.
- **GraphGPS (Rampášek et al. 2022)** : MPNN local et auto-attention multi-têtes globale exécutés en parallèle avec fusion résiduelle et encodages positionnels.

**Détail objet par objet**
- **`GcnConv`** (`crates/synop-nn/src/domains.rs`) : Couche GCN à normalisation symétrique par degré avec insertion de boucles propres et garde de degré nul ($\tilde{d}_i^{-1/2} = 0$ lorsque $\tilde{d}_i = 0$).
- **`GraphBatch`** (`crates/synop-nn/src/gnn.rs`) : Conteneur de graphes creux en lot stockant les caractéristiques de nœuds, l'index d'arêtes COO `(src, dst)`, les attributs d'arêtes ou identifiants de relations optionnels et les indices de segment d'appartenance au graphe.
- **`GatV2Conv`** (`crates/synop-nn/src/gnn.rs`) : Attention sur graphe dynamique multi-têtes implémentant Brody et al. (ICLR 2022) sur un `scatter_softmax` stabilisé.
- **`GraphSageConv`** (`crates/synop-nn/src/gnn.rs`) : Agrégateur inductif de voisinage moyenne/max avec projections concaténées du nœud propre et du voisinage.
- **`GinConv`** (`crates/synop-nn/src/gnn.rs`) : Couche Graph Isomorphism Network à agrégation par somme et $\varepsilon$ apprenable adossée à un MLP à 2 couches.
- **`MpnnEdgeConv`** (`crates/synop-nn/src/gnn.rs`) : Bloc général de passage de messages avec caractéristiques d'arêtes agrégeant `edge_mlp([h_src, h_dst, e_uv])` via `scatter_reduce`.
- **`RGcnConv`** (`crates/synop-nn/src/gnn.rs`) : Convolution sur graphe multi-relationnelle avec normalisation par degré par relation et partage optionnel de poids sur base.
- **`GlobalGraphPool`** (`crates/synop-nn/src/gnn.rs`) : Lecture au niveau du graphe (`Sum`, `Mean`, `Max`) réduisant les plongements de nœuds par segment de graphe.
- **`GraphTransformerGpsBlock`** (`crates/synop-nn/src/gnn.rs`) : Bloc hybride GraphGPS exécutant en parallèle une branche GNN locale et une branche d'attention Transformer globale avec connexions résiduelles Pre-Norm et FFN.

---

### 7.2 Réseaux de neurones impulsionnels et neuromorphiques (SNN)

**Citations d'articles**
- **E. O. Neftci, H. Mostafa & F. Zenke (IEEE SPM 2019)**, *"Surrogate Gradient Learning in Spiking Neural Networks"*, `arXiv:1901.09948`.
- **W. Fang, Z. Yu, Y. Chen, T. Masquelier, T. Huang & Y. Tian (ICCV 2021)**, *"Incorporating Learnable Membrane Time Constant to Enhance Learning of Spiking Neural Networks"* (PLIF), `arXiv:2007.05785`.
- **G. Bellec, D. Salaj, A. Subramoney, R. Legenstein & W. Maass (NeurIPS 2018)**, *"Long short-term memory and learning-to-learn in networks of spiking neurons"* (LSNN / ALIF), `arXiv:1803.09574`.
- **G. Bellec, F. Scherr, A. Subramoney, E. Hajek, D. Salaj, R. Legenstein & W. Maass (Nature Communications 2020)**, *"A solution to the learning dilemma for recurrent networks of spiking neurons"* (e-prop), *Nat. Commun.* 11:3625.
- **E. M. Izhikevich (IEEE TNN 2003)**, *"Simple Model of Spiking Neurons"*, *IEEE Trans. Neural Networks*, 14(6):1569–1572.
- **R. Brette & W. Gerstner (J. Neurophysiology 2005)**, *"Adaptive Exponential Integrate-and-Fire Model as an Effective Description of Neuronal Activity"* (AdEx), *J. Neurophysiol.* 94(5):3637–3642.
- **Z. Zhou, Y. Zhu, C. He, Y. Wang, S. Yan, Y. Tian & L. Yuan (ICLR 2023)**, *"Spikformer: When Spiking Neural Network Meets Transformer"*, `arXiv:2209.15425`.

**Formulations mathématiques fondamentales**
- **Dynamique membranaire PLIF** : $U[t] = U[t-1] + \frac{1}{\tau}(I[t] - (U[t-1] - U_{\text{reset}}))$ avec constante de temps apprenable $\tau = 1 / \sigma(a) \in (1, \infty)$ garantie stable sans écrêtage dur ; impulsion $S[t] = \Theta(U[t] - V_{\text{th}})$ avec gradient de substitution $\frac{\partial S}{\partial U} \approx \psi'(U - V_{\text{th}})$.
- **ALIF (LSNN)** : Couple le potentiel membranaire à un seuil de déclenchement adaptatif $A[t] = V_{\text{th}} + \beta b[t]$, $b[t+1] = \rho b[t] + S[t]$, conférant une mémoire temporelle longue de niveau LSTM.
- **AdEx (AELIF)** : $C \dot{V} = -g_L(V - E_L) + g_L \Delta_T \exp\!\left(\frac{V - V_T}{\Delta_T}\right) - w + I$, $\tau_w \dot{w} = a(V - E_L) - w$, avec argument exponentiel borné contre le débordement.
- **EDO 2D d'Izhikevich** : $\dot{v} = 0.04 v^2 + 5 v + 140 - u + I$, $\dot{u} = a(b v - u)$, reproduisant les régimes corticaux Regular Spiking (RS), Intrinsically Bursting (IB), Chattering (CH) et Fast Spiking (FS).
- **Apprentissage en ligne e-prop** : Factorise la BPTT en traces d'éligibilité locales $e_{ji}^t$ mises à jour vers l'avant en mémoire temporelle $O(1)$ et en signaux d'apprentissage descendants $L_j^t$ : $\Delta W_{ji} = -\eta \sum_t L_j^t e_{ji}^t$.
- **SSA Spikformer** : Remplace l'attention par produit scalaire softmax par une attention impulsionnelle binaire sans multiplication $\operatorname{SSA}(Q_s, K_s, V_s) = \operatorname{SN}(Q_s K_s^T V_s \cdot s)$.

**Détail objet par objet**
- **`PlifNeuron`** (`crates/synop-nn/src/snn/neurons.rs`) : Neurone LIF paramétrique à décroissance paramétrée par sigmoïde $\beta = \sigma(a)$, réinitialisation douce/dure et crochet arrière `SurrogateEvaluator`.
- **`AlifNeuron`** (`crates/synop-nn/src/snn/neurons.rs`) : Neurone LIF à seuil adaptatif (Bellec et al. 2018) maintenant une trace d'adaptation par neurone $b[t]$ pour la mémoire de travail temporelle.
- **`IzhikevichNeuron`** (`crates/synop-nn/src/snn/neurons.rs`) : Neurone cortical biologique à deux variables doté de régimes prédéfinis (`RS`, `IB`, `CH`, `FS`) et d'une intégration d'Euler à sous-pas empêchant l'explosion quadratique.
- **`AelifNeuron`**, **`AelifSpikingBlock`** (`crates/synop-nn/src/snn/neurons.rs` et `blocks.rs`) : Neurone Adaptive Exponential Integrate-and-Fire (AdEx) avec amorçage exponentiel borné et enveloppe de bloc multi-pas de temps.
- **`BitPackedSpikeLinear`** (`crates/synop-nn/src/snn/blocks.rs`) : Couche linéaire synaptique pilotée par événements consommant des tranches `BitPackedWord` via `ActiveBitIter`, exécutant une accumulation creuse de poids sans aucune multiplication strictement sur les neurones présynaptiques actifs.
- **`EpropLinear`**, **`StdpSynapse`** (`crates/synop-nn/src/snn/plasticity.rs`) : Règles d'apprentissage locales biologiquement plausibles — `EpropLinear` maintient des traces d'éligibilité présynaptiques/postsynaptiques filtrées pour un entraînement en ligne en mémoire $O(1)$ sans déroulage du ruban BPTT ; `StdpSynapse` implémente les mises à jour de traces exponentielles pré/post de plasticité dépendante du temps des impulsions (STDP).
- **`SpikformerBlock`**, **`SpikformerConfig`** (`crates/synop-nn/src/snn/blocks.rs`) : Bloc Transformer Spikformer complet implémentant l'auto-attention impulsionnelle sans softmax (SSA) avec Q/K/V sous forme d'impulsions et chemins résiduels MLP impulsionnels.

---

### 7.3 Apprentissage automatique scientifique (Neural ODEs, DEQ, FNO, PINN, TTT-Linear)

**Citations d'articles**
- **R. T. Q. Chen, Y. Rubanova, J. Bettencourt & D. Duvenaud (NeurIPS 2018)**, *"Neural Ordinary Differential Equations"*, `arXiv:1806.07366`.
- **S. Bai, J. Z. Kolter & V. Koltun (NeurIPS 2019)**, *"Deep Equilibrium Models"*, `arXiv:1909.01377`.
- **Z. Li, N. Kovachki, K. Azizzadenesheli, B. Liu, K. Bhattacharya, A. Stuart & A. Anandkumar (ICLR 2021)**, *"Fourier Neural Operator for Parametric Partial Differential Equations"*, `arXiv:2010.08895`.
- **M. Raissi, P. Perdikaris & G. E. Karniadakis (J. Comput. Phys. 2019)**, *"Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations"*, *J. Comput. Phys.* 378:686–707.
- **Y. Sun, X. Li, K. Dalal et al. (2024 / ICML 2025)**, *"Learning to (Learn at Test Time): RNNs with Expressive Hidden States"* (TTT-Linear), `arXiv:2407.04620`.
- *Positionnement dans la littérature comparative (sans structure autonome distincte)* : **Z. Liu, Y. Wang, S. Vaidya, F. Ruehle, J. Halverson, M. Soljačić, T. Y. Hou & M. Tegmark (ICLR 2025)**, *"KAN: Kolmogorov-Arnold Networks"*, `arXiv:2404.19756`.

**Formulations mathématiques fondamentales**
- **Méthode adjointe Neural ODE** : Fait évoluer l'état $\frac{dz}{dt} = f_\theta(z, t)$ par RK4, puis intègre l'état adjoint augmenté à rebours de $t_1$ vers $t_0$ en mémoire $O(1)$ :
$$
\frac{da}{dt} = -a(t)^T \frac{\partial f}{\partial z}, \quad \frac{d\mathcal{L}}{d\theta} = -\int_{t_1}^{t_0} a(t)^T \frac{\partial f}{\partial \theta}\,dt.
$$
- **Théorème des fonctions implicites (DEQ)** : Au point fixe $z^* = f_\theta(z^*, x)$, résout le système linéaire adjoint $(I - J_{f, z^*})^T u = \frac{\partial \mathcal{L}}{\partial z^*}$ via GMRES sans matrice (`KrylovIterativeSolver::solve_gmres`) et retourne $\frac{\partial \mathcal{L}}{\partial \theta} = u^T \frac{\partial f_\theta(z^*, x)}{\partial \theta}$ sans rétropropager à travers les itérations de point fixe.
- **Opérateur neuronal de Fourier (FNO 2D)** : Applique une convolution spectrale dans l'espace des fréquences tronquée aux $(k_{\max, 1}, k_{\max, 2})$ plus bas modes de Fourier, $\mathcal{K}(v) = \mathcal{F}^{-1}(R_\phi \cdot \mathcal{F}(v))$, additionnée d'un contournement spatial local $1 \times 1$ $W v$ pour un apprentissage d'opérateurs EDP invariant par résolution.
- **Dérivées EDP d'ordre supérieur PINN** : Calcule les dérivées spatiales/temporelles exactes $\partial_t u, \nabla_x u, \Delta_x u$ par jets de Taylor tronqués en mode avant (`DualTensor`) pour former les résidus EDP $\mathcal{N}[u]\,(x, t) = 0$.
- **TTT-Linear** : Traite l'état caché du RNN comme une matrice de poids rapides $W_t$ mise à jour en ligne par descente de gradient de reconstruction auto-supervisée $W_t = W_{t-1} - \eta \nabla_W \|W_{t-1} \theta_K x_t - \theta_V x_t\|_2^2$ avec stabilisation LayerNorm.

**Détail objet par objet**
- **`NeuralOdeAdjoint`** (`crates/synop-math/src/implicit.rs`) : Intégrateur avant RK4 couplé à un solveur adjoint augmenté en temps inverse fournissant des gradients exacts en mémoire $O(1)$ par rapport à l'état initial et aux paramètres du champ vectoriel.
- **`ImplicitIftSolver`** (`crates/synop-math/src/implicit.rs`) : Solveur de point fixe associé à la différentiation par théorème des fonctions implicites résolue via `KrylovIterativeSolver::solve_gmres` pour les couches DEQ et les blocs d'optimisation implicite.
- **`pinn_pde_derivatives`** (`crates/synop-math/src/implicit.rs`) : Utilitaire d'opérateurs différentiels d'ordre supérieur exploitant les jets avant `DualTensor` pour calculer proprement les dérivées partielles premières et secondes (gradient, laplacien) pour les réseaux neuronaux informés par la physique (PINN).
- **`SpectralConv2d`**, **`Fno2dBlock`** (`crates/synop-nn/src/scientific.rs`) : Couche d'opérateur neuronal de Fourier 2D invariante par résolution exécutant la FFT 2D, les poids linéaires complexes tronqués par modes (`Complex64` sur les coins de fréquences conjuguées positives et négatives), la FFT 2D inverse et le mélange résiduel local de canaux $1 \times 1$.
- **`TttLinearBlock`** (`crates/synop-nn/src/scientific.rs`) : Couche de séquence Test-Time Training de complexité linéaire effectuant des mises à jour internes de poids rapides auto-supervisées sur des blocs de mini-lots avec projection de sortie LayerNorm.
- **Positionnement architectural sur KAN** : SynOP ne livre pas de structure autonome d'activation B-spline `KanLayer` ; l'approximation de fonctions/opérateurs continus est couverte nativement par les opérateurs globaux spectraux (`Fno2dBlock`), les dynamiques à profondeur continue (`NeuralOdeAdjoint`), les solveurs de point fixe implicites (`ImplicitIftSolver`) et les résidus EDP par jets avant (`pinn_pde_derivatives`).

---

### 7.4 Initialisation des poids préservant la variance et orthogonale selon Haar

**Citations d'articles**
- **X. Glorot & Y. Bengio (AISTATS 2010)**, *"Understanding the Difficulty of Training Deep Feedforward Neural Networks"*, *PMLR* 9:249–256.
- **K. He, X. Zhang, S. Ren & J. Sun (ICCV 2015)**, *"Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification"*, `arXiv:1502.01852`.
- **A. M. Saxe, J. L. McClelland & S. Ganguli (ICLR 2014)**, *"Exact solutions to the nonlinear dynamics of learning in deep linear neural networks"*, `arXiv:1312.6120`.
- **F. Mezzadri (Notices of the AMS 2007)**, *"How to Generate Random Matrices from the Classical Compact Groups"*, `arXiv:math-ph/0609050`.

**Formulation mathématique fondamentale**
- **Xavier / Glorot** : Préserve la variance avant et arrière pour les couches linéaires/tanh : $\operatorname{Var}(W) = \frac{2}{\text{fan}_{\text{in}} + \text{fan}_{\text{out}}}$.
- **Kaiming / He** : Tient compte du redressement demi-onde (pente ReLU/LeakyReLU $a$) : $\operatorname{Var}(W) = \frac{2}{(1 + a^2)\text{fan}_{\text{mode}}}$.
- **Initialisation orthogonale uniforme selon Haar (Saxe et al. 2014 ; Mezzadri 2007)** : Une décomposition QR naïve d'une matrice gaussienne i.i.d. $G = Q R$ ne produit *pas* de matrices orthogonales uniformes selon Haar car les signes diagonaux de $R$ ne sont pas contraints. La correction de signe de Mezzadri $Q_{\text{Haar}} = Q \cdot \operatorname{diag}(\operatorname{sign}(\operatorname{diag}(R)))$ garantit la mesure de Haar exacte sur $O(n)$, plaçant toutes les valeurs singulières initiales identiquement à $\sigma_i = 1$ (isométrie dynamique).

**Détail objet par objet**
- **`xavier_uniform`**, **`xavier_normal`**, **`kaiming_uniform`**, **`kaiming_normal`**, **`trunc_normal`**, **`orthogonal`**, **`constant`**, **`zeros`**, **`ones`** (`crates/synop-nn/src/init.rs`) : Initialisateurs déterministes en Rust pur initialisés par `PhiloxRng`. `orthogonal` exécute une factorisation QR de Householder FP64 suivie de la correction de signe diagonale de Mezzadri (`diag(R) -> +1`), et `trunc_normal` utilise l'échantillonnage par fonction de répartition inverse / rejet dans $[a, b]$ sans pics d'écrêtage aux queues.

---

## Partie VIII : Diagnostics spectraux, de gradients, de normes et de quantification

Crate principal : `crates/synop-inspect/src/` (`#![forbid(unsafe_code)]`, zéro dépendance externe, séparation stricte de la télémétrie en lecture seule).

### 8.1 Isométrie dynamique jacobienne, spectre du hessien, CKA de représentation, SmoothQuant et ESD à queue lourde

**Citations d'articles**
- **Z. Yao, A. Gholami, K. Keutzer & M. W. Mahoney (IEEE BigData 2020)**, *"PyHessian: Neural Networks Through the Lens of the Hessian"*, `arXiv:1912.07145`.
- **S. Kornblith, M. Norouzi, H. Lee & G. Hinton (ICML 2019)**, *"Similarity of Neural Network Representations Revisited"* (Linear CKA), `arXiv:1905.00414`.
- **C. H. Martin & M. W. Mahoney (JMLR 2021)**, *"Implicit Self-Regularization in Deep Neural Networks: Evidence from Random Matrix Theory and Implications for Learning"*, `arXiv:1810.01075`.
- **G. Xiao, J. Lin, M. Seznec, H. Wu, J. Demouth & S. Han (ICML 2023)**, *"SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models"*, `arXiv:2211.10438`.

**Formulations mathématiques fondamentales**
- **Isométrie dynamique et SVD de sous-espace sans matrice** : Évalue $\chi_1 = \frac{1}{m}\|J\|_F^2$ via des sondes déterministes de Hutchinson de Rademacher $\mathbb{E}[\|J v\|_2^2] = \|J\|_F^2$, ainsi que les $k$ plus grandes valeurs singulières $\sigma_1, \dots, \sigma_k$ par itération de sous-espace MGS en deux passes orthonormalisée sur $J^T J$ suivie d'une décomposition spectrale symétrique de Jacobi de Rayleigh-Ritz.
- **Différences finies de Richardson d'ordre 4** : Élimine l'erreur de troncature en $O(h^2)$ pour une vérification de gradients de haute précision :
$$
D_{\text{Rich}}^{(4)} f(x) = \frac{4 D_c(h/2) - D_c(h)}{3} = f'(x) + O(h^4).
$$
- **Alignement centré linéaire de noyaux (Kornblith et al. 2019)** : Similarité de représentations invariante par transformation orthogonale et mise à l'échelle isotrope :
$$
\operatorname{CKA}_{\text{lin}}(X, Y) = \frac{\|\tilde{Y}^T \tilde{X}\|_F^2}{\|\tilde{X}^T \tilde{X}\|_F \|\tilde{Y}^T \tilde{Y}\|_F}
$$
où $\tilde{X}, \tilde{Y}$ sont les matrices d'activations centrées par colonne.
- **Échelles de migration SmoothQuant (Xiao et al. 2023)** : Migre la difficulté de quantification des activations vers les poids via le facteur par canal $s_j = \max(|X_j|)^\alpha / \max(|W_j|)^{1-\alpha}$ ($\alpha \in [0, 1]$), en préservant l'équivalence mathématique $Y = (X \operatorname{diag}(s)^{-1})(\operatorname{diag}(s) W)$.
- **Auto-régularisation à queue lourde (Martin & Mahoney 2021)** : Ajuste l'exposant de queue de loi de puissance de Hill $\hat{\alpha}$ sur la densité spectrale empirique (ESD) de $W^T W$ relativement au bord du spectre de Marchenko-Pastur $\lambda_+ = \sigma^2(1 + \sqrt{Q})^2$, signalant les couches sous-entraînées ($\alpha > 4$) par opposition aux couches sur-corrélées ($\alpha < 2$).

**Détail objet par objet**
- **`JacobianLens`**, **`JacobianLensConfig`**, **`JacobianSpectrumReport`**, **`LayerIsometryRecord`**, **`DynamicalIsometryProfile`**, **`SensitivityMap`** (`crates/synop-inspect/src/jacobian_lens/`) : Répartit automatiquement la matérialisation exacte du jacobien (`exact_jacobian_from_jvp`, `exact_jacobian_from_vjp`, `exact_jacobian_from_fd` + SVD de Jacobi cyclique sur la plus petite matrice de Gram) lorsque $\min(m, n) \le 32$, et bascule vers `analyze_matrix_free` (Hutchinson de Rademacher Philox $\|J\|_F^2$ + itération de sous-espace MGS2 + Rayleigh-Ritz) pour les plus grandes dimensions, agrégeant le gain logarithmique cumulé et les diagnostics de disparition/explosion/effondrement de rang à travers les couches.
- **`GradientChecker`**, **`GradCheckConfig`**, **`FiniteDiffMethod`**, **`GradCheckReport`**, **`AdjointCheckReport`**, **`HessianSymmetryReport`**, **`DeterminismCheckReport`** (`crates/synop-inspect/src/grad_checker/`) : Vérifie les dérivées analytiques VJP/JVP par rapport aux différences finies `Forward1st`, `Central2nd` et `Richardson4th`, teste la cohérence adjointe $\langle J v, u \rangle = \langle v, J^T u \rangle$, vérifie la symétrie du hessien $\langle u, H v \rangle = \langle v, H u \rangle$ et contrôle le déterminisme bit-exact sur des exécutions répétées.
- **`NormChecker`**, **`NormCheckerConfig`**, **`TensorNormMetrics`**, **`LayerNormInput`**, **`LayerNormHealth`**, **`LayerFlowRatio`**, **`NormCheckReport`** (`crates/synop-inspect/src/norm_checker/`) : Surveille par couche les normes L1/L2/Linf/RMS, les rapports de flux d'activations/gradients entre couches adjacentes et les indicateurs de neurones morts/saturation.
- **`DiagnosticsSuite`**, **`DiagnosticsSnapshot`**, **`NormLayerSummary`**, **`JacobianLayerSummary`**, **`GradCheckSummary`** (`crates/synop-inspect/src/diagnostics/`) : Agrégateur unifié d'instantanés combinant la santé des normes, le spectre jacobien et les résumés de vérification de gradients en un rapport structuré unique.
- **`HessianSpectrumProbe`**, **`HessianSpectrumReport`** (`crates/synop-inspect/src/ext/probes.rs`) : Estimateur sans matrice de style PyHessian des $k$ plus grandes valeurs propres du hessien (itération de Lanczos/puissances) et de la trace de Hutchinson consommant `HvpLinearOperator`.
- **`ActivationDistributionProbe`**, **`ActivationStatsRecord`**, **`ChannelEqualizationPlan`** (`crates/synop-inspect/src/ext/probes.rs`) : Suit par canal les statistiques de kurtosis/max-abs des valeurs aberrantes et calcule les échelles SmoothQuant en lecture seule `ChannelEqualizationPlan` (`s_j`) avec gardes de canal nul.
- **`RepresentationSimilarityProbe`** (`crates/synop-inspect/src/ext/probes.rs`) : Calcule la CKA linéaire (Kornblith et al. 2019) et la distance d'alignement orthogonale de Procrustes entre points de contrôle, couches ou paires de modèles.
- **`QuantSensitivityForensics`**, **`LayerQuantMetrics`**, **`CustomQuantMetrics`**, **`QuantPathRecommendation`**, **`QuantRecommendationReport`** (`crates/synop-inspect/src/ext/quant_forensics.rs`) : Évaluateur SQNR N-Shadow en mémoire $O(1)$ exécutant de véritables codecs `QuantBlockRegistry` (les 26 `QuantScheme` intégrés) et des codecs hors arborescence ouverts `CustomQuantRegistry` dans des tampons fantômes, accumulant l'énergie signal/bruit en FP64, libérant immédiatement les tampons fantômes et émettant des recommandations descendantes de précision mixte (`QuantRecommendationReport`) satisfaisant `min_safe_sqnr_db`.
- **`ParamGeometryConfig`**, **`ParamMatrixSpectralAnalyzer`**, **`ParamDistributionAnalyzer`**, **`ParamSnapshotDeltaAnalyzer`** (`crates/synop-inspect/src/param_grad.rs`) : Analyseurs de paramètres configurés en `#[repr(C)]` de 64 octets calculant les spectres ESD, les vérifications du bord de Marchenko-Pastur, l'exposant de loi de puissance de Hill $\hat{\alpha}$ (Martin & Mahoney 2021), les histogrammes de paramètres et la dérive cosinus/L2 entre points de contrôle.
- **`GradTap`**, **`GradConflictAnalyzer`**, **`GradScaleAndSnrAnalyzer`**, **`scan_non_finite`** (`crates/synop-inspect/src/param_grad.rs`) : Détecteur de conflit cosinus de gradients multi-tâches, suivi du rapport de mise à jour gradient-sur-poids et du RSB, et scanner sans branchement de valeurs non finies.
- **`ActiveSessionRegistry`**, **`ProbeSession`**, **`StepBoundaryMarker`**, **`OnlineWelfordState`**, **`WeightAuditor`**, **`WeightEditor`** (`crates/synop-inspect/src/`) : Gestion sûre pour les fils du cycle de vie des sessions, état numériquement stable de moyenne/variance en ligne de Chan-Welford (`OnlineWelfordState`) et séparation stricte entre `WeightAuditor` en lecture seule et `WeightEditor` à activation explicite.

---

## Partie IX : E/S de modèles zéro-Pickle et transpilation centrale en étoile (*Hub-and-Spoke*)

Crates principaux : `crates/synop-io/src/` et `crates/synop-translate/src/` (`#![forbid(unsafe_code)]`, zéro dépendance externe).

### 9.1 Safetensors v1 zéro-copie, GGUF v3 et chargement parallèle de données

**Formulation systèmes fondamentale**
L'élimination de la désérialisation Python `pickle` supprime les surfaces d'exécution arbitraire de code (ACE) tout en permettant à la mémoire virtuelle du système d'exploitation (`mmap` sous Unix / `MapViewOfFile` sous Windows) de projeter des fichiers de modèles de plusieurs gigaoctets directement dans l'espace d'adressage sans aucune copie sur le tas. Les analyseurs d'en-tête imposent des vérifications strictes de bornes contre le débordement d'entiers, le chevauchement des plages d'octets de tenseurs et les décalages non alignés avant de retourner des vues tensorielles immuables.

**Détail objet par objet**
- **`MmapFile`** (`crates/synop-io/src/mmap.rs`) : Descripteur multi-OS de fichier projeté en mémoire en lecture seule déléguant strictement les appels système OS à `synop_hal::OsMmapFile` (`mmap`/`munmap` sous POSIX, `CreateFileMappingW`/`MapViewOfFile` sous Windows) afin qu'aucune FFI OS brute ne fuie hors de `synop-hal`.
- **`serialize_safetensors`**, **`serialize_safetensors_with_metadata`**, **`save_safetensors`**, **`deserialize_safetensors`**, **`load_safetensors`**, **`IoError`**, **`IoResult`** (`crates/synop-io/src/safetensors.rs`) : Codec Safetensors v1 sans dépendance validant la taille d'en-tête JSON petit-boutiste de 8 octets, les tranches de données `[start, end)` sans chevauchement, la cohérence exacte entre le nombre d'éléments et la longueur en octets ainsi que la préservation de `__metadata__`.
- **`GgufFile`**, **`GgufWriter`**, **`GgufMetaValue`**, **`GgufTensorInfo`**, **`ggml_type_to_storage_format`**, **`ggml_tensor_byte_len`** (`crates/synop-io/src/gguf.rs`) : Lecteur/rédacteur binaire GGUF v3 complet prenant en charge les charges utiles tensorielles alignées, les métadonnées KV typées (`GgufMetaValue`) et la correspondance directe de `GGML_TYPE_{F32,F16,BF16,Q4_0,Q8_0,Q4_K,Q5_K,Q6_K,IQ2_XXS}` vers `synop_dtype::StorageFormat` pour un décodage direct via `QuantBlockRegistry`.
- **`DataLoaderConfig`**, **`Dataset`**, **`MapDataset`**, **`VecDataset`**, **`ParallelDataLoader`**, **`SamplerKind`** (`crates/synop-io/src/`) : Pipeline parallèle de chargement de données mélangé de façon déterministe par Philox prenant en charge les politiques `SamplerKind` séquentielles, aléatoires et partitionnées distribuées avec files de préchargement bornées.

---

### 9.2 IR de modèle centrale en étoile et algèbre de poids

**Formulation systèmes fondamentale**
Traduire des modèles directement entre $D$ frameworks de ML nécessite $O(D^2)$ convertisseurs AST fragiles. SynOP implémente une **IR canonique en étoile (*Hub-and-Spoke*)** (`SynopCanonicalModel`) réduisant la complexité à $O(D)$ frontaux/émetteurs de dialectes associés à des transformations d'**algèbre de poids** prouvées inversibles pour la disposition des tenseurs et les plongements rotatifs.

**Détail objet par objet**
- **`SynopTranslationHub`**, **`HubTranslationReceipt`**, **`SynopCanonicalModel`**, **`FrameworkDialect`** (`crates/synop-translate/src/lib.rs` et `ir/types.rs`) : Hub central prenant en charge 7 dialectes (`SynopRust`, `SynopPython`, `PyTorch`, `HuggingFace`, `JaxFlaxLinen`, `JaxFlaxNnx`, `JaxPure`) avec `transpile`, `transpile_hf_config` et `weave_all` émettant des lots certifiés `HubTranslationReceipt`.
- **`CanonicalDType`**, **`TensorLayout`**, **`ParamRole`**, **`ParamSpec`**, **`LayerKind`** (`crates/synop-translate/src/ir/types.rs`) : IR neutre vis-à-vis des frameworks capturant les dispositions exactes des tenseurs (`RowMajor`, `OutIn`, `InOut`, `Oihw`, `Hwio`, `Nchw`, `Nhwc`), les rôles sémantiques des paramètres et la topologie des couches.
- **`DialectVerifier`**, **`VerificationReport`**, **`CodeEmitter`**, **`EmittedArtifact`**, **`HfIngest`**, **`ingest_hf_config_json`**, **`HubOracle`**, **`EquivalenceVerifier`**, **`certify_model_hub`**, **`RewriteRegistry`** (`crates/synop-translate/src/`) : Ingestion de bout en bout des fichiers `config.json` HuggingFace (`HfIngest`), réécritures canoniques de graphes (`RewriteRegistry`), émission de code de dialecte (`CodeEmitter`) et certification d'équivalence numérique/structurelle aller-retour (`HubOracle`, `EquivalenceVerifier`, `certify_model_hub`).
- **`WeightTranslator`**, **`WeightRemapPlan`**, **`WeightRemapEntry`**, **`WeightTransform`**, **`build_remap_plan`**, **`apply_remap_plan`**, **`transpose_2d_f32`**, **`transpose_oihw_to_hwio_f32`**, **`transpose_hwio_to_oihw_f32`**, **`split_fused_qkv_f32`**, **`fuse_qkv_f32`**, **`rope_interleaved_to_half_f32`**, **`rope_half_to_interleaved_f32`** (`crates/synop-translate/src/weights/algebra.rs`) : Algèbre exacte bidirectionnelle de transformation de poids convertissant entre PyTorch (`OutIn` / `Oihw`), Flax/JAX (`InOut` / `Hwio`), projections QKV fusionnées ou séparées et permutations de poids RoPE entrelacées ou *rotate-half* sans perte de précision.

---

## Partie X : Algèbre native CUTLASS 3.x CuTe/EVT et exécution Strassen–Winograd SubCubic-LLM

Crates principaux : `crates/synop-compute/src/{cute.rs, evt.rs, subcubic.rs, kernels/subcubic_cuda.rs, kernels/shaders/subcubic_sw.cu}`, `crates/synop-dist/src/subcubic_comm.rs` et `crates/synop-serve/src/exec/subcubic_kv.rs`. Guide conceptuel compagnon : [Moteur natif CUTLASS 3.x (CuTe + PVT/EVT) & SubCubic-LLM](cutlass-cute-evt-and-subcubic-llm.md).

### 10.1 Algèbre de disposition CuTe, swizzle SMEM involutif et arbres de visiteurs PVT/EVT composables

**Citations d'articles et spécifications**
- **Z. Chen, A. Kerr, R. Cai, J. Kosaian, H. Wu, Y. Ding & Y. Xie (NVIDIA / UCSB, 2024)**, *"EVT: Accelerating Deep Learning Training with Epilogue Visitor Tree"*, *ASPLOS '24*, Vol. 3, DOI `10.1145/3620666.3651369` (Distinguished Artifact Award).
- **NVIDIA CUTLASS 3.x Architecture Documentation**, *"CUTLASS 3.x: Orthogonal, Reusable, and Composable Abstractions for GEMM Kernel Design (CuTe Layout Algebra & Collective Mainloop)"*.

**Formulation mathématique fondamentale**
Une disposition hiérarchique CuTe $L = (S, D)$ associe une coordonnée multi-indice $c = (c_0, \dots, c_{r-1})$ à un décalage linéaire par produit scalaire $\phi_L(c) = \sum_i c_i d_i$, fermée par coalescence de modes, complémentation orthogonale, composition de dispositions $(A \circ B)(c) = A(B(c))$ et pavage logique $A \oslash B = A \circ (B, B^*)$. La mise en transit en mémoire partagée sans conflit de banques applique l'atome de swizzle bit-XOR :
$$
\mathrm{Swizzle}(B, M, S)(x) = x \oplus \left(\left(\frac{x}{2^{M+S}} \bmod 2^B\right) \cdot 2^M\right), \quad S \ge B \implies \mathrm{Swizzle}^2 = \mathrm{Id}.
$$
La fusion du prétraitement en prologue (PVT) et des post-opérations en épilogue (EVT) évalue $Y = \mathcal{E}(\mathrm{GEMM}(\mathcal{P}_A(A), B), \{\mathrm{Aux}_k\})$ dans les registres avant l'écriture en HBM, éliminant les allers-retours mémoire intermédiaires.

**Détail objet par objet (`cute.rs` et `evt.rs`)**
- **`QuadrantId`** (`crates/synop-compute/src/cute.rs`) : Étiquette de quadrant `#[repr(u8)]` (`Q00 = 0`, `Q01 = 1`, `Q10 = 2`, `Q11 = 3`) indexant les décompositions par blocs $2\times 2$.
- **`CuteQuadrantSlice`** (`crates/synop-compute/src/cute.rs`) : Vue logique zéro-copie sur un unique quadrant d'une matrice parente `[parent_rows, parent_cols]` avec `row_offset`, `col_offset`, `padded_rows`, `padded_cols`, `CuteLayout`, `base_offset()`, `parent_offset(local_r, local_c)` et la garde de dimensions impaires `needs_padding()`.
- **`CuteLayout`** (`crates/synop-compute/src/cute.rs`) : Algèbre hiérarchique de coordonnées `(shape, stride)` prenant en charge `row_major`, `col_major`, `rank`, `size`, `cosize`, `is_contiguous`, `coord_to_offset`, `linear_to_coord`, `linear_to_offset`, `coalesce`, `complement`, `composition`, `logical_divide` et `quadrant_views_2x2`.
- **`quadrant_views_2x2`** (`crates/synop-compute/src/cute.rs`) : Construit la partition $2\times 2$ `[CuteQuadrantSlice; 4]` pour toute forme 2D non vide.
- **`SwizzleAtom`** (`crates/synop-compute/src/cute.rs`) : Swizzle XOR paramétré `(b_bits, m_base, s_shift)` imposant l'involution exacte (`s_shift >= b_bits`), avec des préréglages intégrés sans conflit de banques `identity()`, `smem_bank_conflict_free_f16()` (`<3,3,3>`), `smem_bank_conflict_free_fp8()` (`<3,4,3>`), `smem_bank_conflict_free_f32()` (`<3,2,3>`) et `apply(offset)`.
- **`TiledMmaAtom`** (`crates/synop-compute/src/cute.rs`) : Descripteur de tuile MMA ciblé par architecture couvrant `Sm80Mma16x8x16F16`, `Sm89Fp8Mma16x8x32`, `Sm90Wgmma64x128x16`, `Sm100Tcgen05Mma128x256`, `Sm120BlockScaledFp4Mma` et `CpuAvx2Fma8x8` (`tile_mnk()`, `for_gpu_profile(GpuArchProfile)`).
- **`MainloopSchedule`** (`crates/synop-compute/src/cute.rs`) : Sélecteur de pipeline de boucle principale collective (`MultiStageCpAsync`, `WarpSpecializedTmaWgmma`, `Tcgen05Tmem`, `BlockScaledMma`, `CpuTiled`) avec *warps* dédiés à la communication en option (`for_gpu_profile`, `default_swizzle`).
- **`MAX_EVT_DEPTH`** (`crates/synop-compute/src/evt.rs`) : Borne de profondeur à la compilation (`32`) empêchant toute récursion pathologique d'arbre de visiteurs.
- **`PrologueVisitor`** (`crates/synop-compute/src/evt.rs`) : Transformation d'entrée PVT composable (`Identity`, `RowColPermute`, `ScaleAndBias`, `DequantFp8E4m3ToBf16`, `SubCubicInputSumPrep { linear_weights: [i8; 4] }`) avec `is_identity()` et `validate_and_output_shape(m, k)`.
- **`EpilogueNode`** (`crates/synop-compute/src/evt.rs`) : AST algébrique EVT (`AccumLoad`, `AuxLoad`, `RowBiasBroadcast`, `ScalarConst`, `Add`, `Sub`, `Mul`, `LinearComb`, `Relu`, `Gelu`, `Silu`, `SwiGluInterleaved`, `QuantizeFp8E4m3`, `RoundBf16`) doté de constructeurs d'arbres ergonomiques.
- **`EvtPlan`** (`crates/synop-compute/src/evt.rs`) : Plan d'exécution PVT+EVT validé exposant `depth`, `has_swiglu_interleaved`, `required_aux_slots`, `eliminated_hbm_roundtrips` et l'émetteur de code CUDA `emit_cuda_epilogue_expr`.
- **`evt_matmul`** (`crates/synop-compute/src/evt.rs`) : GEMM fusionné unifié CPU + CUDA NVRTC (`synop_evt_tiled_gemm_f32`) exécutant des arbres de visiteurs `PrologueVisitor` et `EpilogueNode` validés arbitraires.

---

### 10.2 Algèbre de Strassen–Winograd, permutation bas-bit équilibrée contre les valeurs aberrantes et fusion SwiGLU

**Citations d'articles**
- **V. Strassen (1969)**, *"Gaussian Elimination is not Optimal"*, *Numerische Mathematik*, 13(4):354–356.
- **S. Winograd (1971)**, *"On Multiplication of 2×2 Matrices"*, *Linear Algebra and its Applications*, 4(4):381–388.
- **A. Jangda (Microsoft Research, 2026)**, **SubCuber** : *"Compiling Strassen-like Matrix Multiplication Algorithms to Fast CUDA Kernels"*, *PACMPL / PLDI 2026*.
- **A. Jangda (2026)**, **SubCubic-LLM** : *"Faster Inference and Training of Large Language Models using Strassen-like Matrix Multiplication Algorithms"*, `arXiv:2612.40290`.

**Formulation mathématique fondamentale**
La variante de Winograd à 15 additions réduit la multiplication par blocs $2\times 2$ de 8 à 7 sous-GEMM ($O(n^{\log_2 7}) \approx O(n^{2.807})$ asymptotiquement ; $7/8 = 0.875\times$ FLOPs au Niveau 1 et $49/64 = 0.765625\times$ au Niveau 2) :
$$
S_0 = A_{10} + A_{11},\; S_1 = S_0 - A_{00},\; S_2 = A_{00} - A_{10},\; S_3 = A_{01} - S_1, \quad T_0 = B_{01} - B_{00},\; T_1 = B_{11} - T_0,\; T_2 = B_{11} - B_{01},\; T_3 = B_{10} - T_1
$$
$$
M_0 = A_{00}B_{00},\; M_1 = A_{01}B_{10},\; M_2 = S_0 T_0,\; M_3 = S_1 T_1,\; M_4 = S_2 T_2,\; M_5 = S_3 B_{11},\; M_6 = A_{11} T_3
$$
$$
U_1 = M_0 + M_3,\; U_2 = U_1 + M_4,\; U_3 = U_1 + M_2,\quad C_{00} = M_0 + M_1,\; C_{01} = U_3 + M_5,\; C_{10} = U_2 + M_6,\; C_{11} = U_2 + M_2.
$$
Pour neutraliser l'amplification des canaux de valeurs aberrantes des LLM en BF16/FP8/FP4, des matrices de permutation orthogonales satisfont $C = P_r^\top (P_r A P_k^\top)(P_k B P_c^\top) P_c$ tout en appariant symétriquement les canaux à haute énergie à travers les quadrants. La fusion des sommes d'entrée ($\mathcal{K}_1$) et des sommes de sortie EVT ($6\times\mathcal{K}_4$), complétée par un SwiGLU entrelacé par colonnes $W_{\text{interleaved}} = [\dots, w_{\text{up}, j}, w_{\text{gate}, j}, \dots]$, élimine le trafic HBM intermédiaire.

**Détail objet par objet (`subcubic.rs` et `kernels/shaders/subcubic_sw.cu`)**
- **`SubCubicRecursion`** (`crates/synop-compute/src/subcubic.rs`) : Sélecteur exact de profondeur de récursion (`Cubic` = 1 sous-GEMM / $1.0\times$, `SwLevel1` = 7 sous-GEMM / $0.875\times$ / `1×K1 + 6×K4`, `SwLevel2` = 49 sous-GEMM / $0.765625\times$ / `8×K1 + 48×K4`).
- **`SubCubicPrecisionMode`** (`crates/synop-compute/src/subcubic.rs`) : Politique de précision et de contrôle d'erreur (`Fp32`, `Bf16`, `Fp8E4m3Bf16Out`, `Fp4E2m1Bf16Out`) avec `preserves_bf16_output()` garantissant l'accumulation des sommes de sortie en BF16 sous des sous-GEMM FP8/FP4.
- **`SubCubicConfig`** (`crates/synop-compute/src/subcubic.rs`) : Configuration d'exécution (`recursion`, `precision`, `enable_permutation`, `cubic_cutoff_min_dim`, `sw2_min_dim`, `seed`) dotée des préréglages `sw1_f32`, `sw2_f32`, `sw1_bf16`, `sw1_fp8_bf16_out` et `sw1_fp4_bf16_out`.
- **`SubCubicPlan`** (`crates/synop-compute/src/subcubic.rs`) : Plan d'exécution déterministe (`select`, `select_for_profile`) exposant `theoretical_flop_ratio`, `sub_gemm_count`, `k1_count`, `k4_count`, `mainloop_schedule`, `precision` et `enable_permutation`.
- **`SubCubicPermutationPlan`** (`crates/synop-compute/src/subcubic.rs`) : Permutations directes/inverses de lignes, de $K$ et de colonnes (`identity`, `build_balanced` et équilibrage SwiGLU préservant les paires) égalisant la plage dynamique entre quadrants pour la stabilité en basse précision.
- **`PrecomputedWeightInputSums`** (`crates/synop-compute/src/subcubic.rs`) : Opérandes de poids Winograd mis en cache `(b00, b10, b11, t0, t1, t2, t3)` + `k_perm`/`col_perm`/`inv_col_perm` stockés (`precompute`, `memory_bytes`) éliminant les additions côté poids à l'exécution.
- **`subcubic_matmul`**, **`subcubic_matmul_with_cached_weights`**, **`pack_swiglu_interleaved_weights`**, **`subcubic_matmul_swiglu_fused`** (`crates/synop-compute/src/subcubic.rs`) : Noyaux GEMM Strassen–Winograd et SwiGLU fusionné entrelacé par colonnes de bout en bout sur CPU + CUDA NVRTC (`synop_subcubic_k1_input_sums_f32`, `synop_subcubic_w_input_sums_f32`, `synop_subcubic_k4_output_combine_evt_f32`).

---

### 10.3 Recouvrement de communication TP SubCubic-LLM et contrôleur mémoire dyadique KV↔$I^W$ à 4 états

**Citation de l'article**
- **A. Jangda (2026)**, **SubCubic-LLM**, `arXiv:2612.40290` (Sections 5–6 : entrelacement des dépendances de quadrants et cogestion dynamique mémoire KV/$I^W$).

**Détail objet par objet (`synop-dist::subcubic_comm` et `synop-serve::exec::subcubic_kv`)**
- **`SwSubProductId`**, **`SwOutputQuadrant`**, **`SwOutputDependencyGraph`** (`crates/synop-dist/src/subcubic_comm.rs`) : DAG de dépendances par masque de bits (`M0..M6` -> `C00:{M0,M1}`, `C01:{M0,M2,M3,M5}`, `C11:{M0,M2,M3,M4}`, `C10:{M0,M2,M3,M4,M6}`) avec `newly_ready_quadrants`, `validate_topological_order` et `validate_schedule`.
- **`TileOpStep`**, **`TileInterleaveStats`**, **`SubCubicTileInterleaver`** (`crates/synop-dist/src/subcubic_comm.rs`) : Opposent `build_naive_schedule` (écart maximal d'inactivité de `2` vagues) à `build_interleaved_schedule` (entrelacement de deux tuiles adjacentes réduisant l'écart maximal de vagues inactives à `<= 1` avec au plus 2 tuiles actives simultanément).
- **`CommWarpDescriptor`**, **`CommOverlapTelemetry`**, **`DispatchedQuadrantCollective`**, **`SubCubicCommQueue`**, **`AllRanksQuadrantTiles`**, **`subcubic_tp_allreduce_overlapped_all_ranks`**, **`subcubic_tp_allreduce_overlapped`** (`crates/synop-dist/src/subcubic_comm.rs`) : File de communication asynchrone bornée répartissant les quadrants de sortie achevés vers `NcclCollectiveBackend` en recouvrement avec les vagues de sous-GEMM restantes.
- **`DEFAULT_SW1_FLOP_FACTOR`**, **`DEFAULT_SW2_FLOP_FACTOR`**, **`SubCubicKvIwState`** (`crates/synop-serve/src/exec/subcubic_kv.rs`) : Automate fini mémoire dynamique exact à 4 états `#[repr(u8)]` (`LowKtFullIw = 0`, `HighKtFullIw = 1`, `LargeKtPartialIw = 2`, `FreeKtPartialIw = 3`) sous `#![forbid(unsafe_code)]` et `INV-5` (zéro import de la Couche 6).
- **`dyadic_eviction_order`** (`crates/synop-serve/src/exec/subcubic_kv.rs`) : Permutation des milieux par partition binaire BFS (p. ex., `8 -> [4, 2, 6, 1, 3, 5, 7, 0]`) maximisant l'espacement entre les groupes $I^W$ évincés vers le CPU résidant parmi les couches GPU.
- **`SubCubicRooflineParams`**, **`CubicFallbackReason`**, **`IwStreamDescriptor`**, **`SubCubicExecutionChoice`** (`crates/synop-serve/src/exec/subcubic_kv.rs`) : Estimateur déterministe de modèle *roofline* (`rtx_a6000_ada`, `h100_pcie_gen5`, `blackwell_b200`) imposant `SubCubicGpuCached`, `SubCubicCpuStreamed` (Pré-remplissage) ou `CubicFallback` (`BelowDimensionThreshold` / `StreamExceedsComputeDecodeCutoff` / `HostBufferUnavailable`).
- **`SubCubicKvControllerConfig`**, **`LayerGroupResidence`**, **`EvictionReceipt`**, **`SubCubicControllerTelemetry`**, **`SubCubicWeightKvController`** (`crates/synop-serve/src/exec/subcubic_kv.rs`) : Contrôleur à états conservant le bilan d'octets HBM qui couple la pression de `PagedKvPool` (`on_kv_pool_pressure`, `on_kv_pool_freed`), l'éviction dyadique (`evict_next_group`), la restauration dyadique inverse (`restore_next_group`), la planification d'exécution par couche (`plan_layer_execution`) et un historique borné de 64 transitions.

---

## Bibliographie complète vérifiée

| # | Auteurs et année | Titre de l'article | Conférence / Identifiant | Crate SynOP et objets principaux |
|---:|---|---|---|---|
| 1 | Rouhani et al. (2023) | *Microscaling Data Formats for Deep Learning* | `arXiv:2310.10537` (OCP MX v1.0) | `synop-dtype`: `Mxfp4Codec`, `Mxfp6E2M3Codec`, `Mxfp6E3M2Codec`, `Mxfp8E4M3Codec`, `Mxfp8E5M2Codec`, `F8E8M0FNU` |
| 2 | Micikevicius et al. (2022) | *FP8 Formats for Deep Learning* | `arXiv:2209.05433` | `synop-dtype`: `Fp8Codec`, `F8E4M3FN`, `F8E5M2`, `swar_has_nan_u64` |
| 3 | Dettmers et al. (2023) | *QLoRA: Efficient Finetuning of Quantized LLMs* | NeurIPS 2023, `arXiv:2305.14314` | `synop-dtype`: `Nf4DoubleQuantCodec`, `BnbFp4Codec` |
| 4 | Xiao et al. (2023) | *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models* | ICML 2023, `arXiv:2211.10438` | `synop-inspect`: `ActivationDistributionProbe`, `ChannelEqualizationPlan` |
| 5 | Lin et al. (2024) | *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration* | MLSys 2024, `arXiv:2306.00978` | `synop-dtype`: `AwqInt4Codec` |
| 6 | Frantar et al. (2023) | *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers* | ICLR 2023, `arXiv:2210.17323` | `synop-dtype`: `GptqInt4Codec` |
| 7 | Ma et al. (2024) | *The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits* | `arXiv:2402.17764` | `synop-dtype`: `BitNet158Codec` |
| 8 | Badri & Shaji (2023) | *Half-Quadratic Quantization of Large Machine Learning Models* | Mobius Labs Technical Report | `synop-dtype`: `HqqInt4Codec`, `HqqInt2Codec` |
| 9 | Zandieh, Daliri & Han (2025) | *QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead* | AAAI 2025, `arXiv:2406.03482` | `synop-dtype`: `qjl_sketch_residual_into`, `qjl_residual_inner_product` |
| 10 | Zandieh, Daliri, Hadian & Mirrokni (2025) | *TurboQuant: Online Vector Quantization with Near-Optimal Distortion Rate* | `arXiv:2504.19874` | `synop-dtype`: `TurboQuantCodec`, `TurboQuantVector`, `rht_forward_inplace` |
| 11 | Salmon, Moraes, Dror & Shaw (2011) | *Parallel Random Numbers: As Easy as 1, 2, 3* | SC11 (Best Paper) | `synop-dtype`: `Philox4x32`, `PhiloxKey`, `PhiloxRng`, `RngDomain` |
| 12 | Lemire (2019) | *Fast Random Integer Generation in an Interval* | ACM TOMACS 2019, `arXiv:1805.10941` | `synop-dtype`: échantillonnage d'entiers bornés `PhiloxRng` |
| 13 | Smith (1962) | *Algorithm 116: Complex division* | CACM 5(8):435 | `synop-dtype`: `ComplexScalar`, `Complex64`, `Complex128`, `Complex256` |
| 14 | Duchi, Shalev-Shwartz, Singer & Chandra (2008) | *Efficient Projections onto the $\ell_1$-Ball for Learning in High Dimensions* | ICML 2008 | `synop-math`: projection `Manifold::Simplex` |
| 15 | Halko, Martinsson & Tropp (2011) | *Finding Structure with Randomness: Probabilistic Algorithms for Constructing Approximate Matrix Decompositions* | SIAM Review 53(2), `arXiv:0909.4061` | `synop-tensor`: `RandomizedSpectralEngine::randomized_svd` |
| 16 | Higham (2005) | *The Scaling and Squaring Method for the Matrix Exponential Revisited* | SIAM J. Matrix Anal. Appl. 26(4) | `synop-tensor`: `ExactDecompositionEngine::matrix_exp` |
| 17 | Saad & Schultz (1986) | *GMRES: A Generalized Minimal Residual Algorithm for Solving Nonsymmetric Linear Systems* | SIAM J. Sci. Stat. Comput. 7(3) | `synop-tensor`: `KrylovIterativeSolver::solve_gmres` |
| 18 | Hestenes & Stiefel (1952) | *Methods of Conjugate Gradients for Solving Linear Systems* | J. Res. Nat. Bur. Standards 49(6) | `synop-tensor`: `KrylovIterativeSolver::solve_cg`, `solve_pcg` |
| 19 | Lanczos (1950) | *An Iteration Method for the Solution of the Eigenvalue Problem of Linear Differential and Integral Operators* | J. Res. Nat. Bur. Standards 45(4) | `synop-tensor`: `KrylovIterativeSolver::solve_minres` |
| 20 | Hutchinson (1990) | *A stochastic estimator of the trace of the influence matrix for Laplacian smoothing splines* | Commun. Stat. Simul. Comput. 19(2) | `synop-tensor` et `synop-inspect`: `hutchinson_trace`, `JacobianLens` |
| 21 | Chen, Xu, Zhang & Guestrin (2016) | *Training Deep Nets with Sublinear Memory Cost* | `arXiv:1604.06174` | `synop-graph`: `IrNode::remat_epoch`, `TracedTensor::checkpoint`, `cse_pass` |
| 22 | Loshchilov & Hutter (2019) | *Decoupled Weight Decay Regularization* | ICLR 2019, `arXiv:1711.05101` | `synop-math`: `AdamW` |
| 23 | Jordan et al. (2024); Liu et al. (2025) | *Muon is Scalable for LLM Training* | `arXiv:2502.16982` | `synop-math`: `Muon`, `muon_newton_schulz_5` |
| 24 | Chen et al. (2023) | *Symbolic Discovery of Optimization Algorithms* (Lion) | NeurIPS 2023, `arXiv:2302.06675` | `synop-math`: `Lion` |
| 25 | Shazeer & Stern (2018) | *Adafactor: Adaptive Learning Rates with Sublinear Memory Cost* | ICML 2018, `arXiv:1804.04235` | `synop-math`: `Adafactor` |
| 26 | Liu & Nocedal (1989) | *On the limited memory BFGS method for large scale optimization* | Mathematical Programming 45 | `synop-math`: `Lbfgs` |
| 27 | Foret, Kleiner, Mobahi & Neyshabur (2021) | *Sharpness-Aware Minimization for Efficiently Improving Generalization* | ICLR 2021, `arXiv:2010.01412` | `synop-math`: `Sam` |
| 28 | Kwon, Kim, Park & Choi (2021) | *ASAM: Adaptive Sharpness-Aware Minimization for Scale-Invariant Learning of Deep Neural Networks* | ICML 2021, `arXiv:2102.11600` | `synop-math`: `Sam` (mode de mise à l'échelle adaptatif) |
| 29 | Ren et al. (2021) | *ZeRO-Offload: Democratizing Billion-Scale Model Training* | USENIX ATC 2021, `arXiv:2101.06840` | `synop-math` et `synop-dist`: `AsyncGradOffloader`, `CpuOffloadPolicy` |
| 30 | Gupta, Koren & Singer (2018) | *Shampoo: Preconditioned Stochastic Tensor Optimization* | ICML 2018, `arXiv:1802.09568` | Référence de positionnement (`Muon` / `Lbfgs`) |
| 31 | Vyas et al. (2025) | *SOAP: Improving and Stabilizing Shampoo using Adam* | ICLR 2025, `arXiv:2409.11321` | Référence de positionnement (`Muon` / `AdamW`) |
| 32 | Defazio et al. (2024) | *The Road Less Scheduled* (Schedule-Free) | NeurIPS 2024, `arXiv:2405.15682` | Référence de positionnement (`LrScheduler` / `ReduceLROnPlateau`) |
| 33 | Rajbhandari, Rasley, Ruwase & He (2020) | *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models* | SC20, `arXiv:1910.02054` | `synop-dist`: `FsdpShardedParam`, `ReshardAfterForwardPolicy` |
| 34 | Zhao et al. (2023) | *PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel* | PVLDB 16(12), `arXiv:2304.11277` | `synop-dist`: `fully_shard`, `FullyShardedModel`, `DeviceMesh`, `DTensor` |
| 35 | Shoeybi et al. (2019) | *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism* | `arXiv:1909.08053` | `synop-dist`: `ColwiseParallelLinear`, `RowwiseParallelLinear`, `TensorParallelMlp` |
| 36 | Narayanan et al. (2021) | *Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM* | SC21, `arXiv:2104.04473` | `synop-dist`: `PipelineSchedule1F1B`, `Interleaved1F1BSchedule` |
| 37 | Liu, Zaharia & Abbeel (2024) | *Ring Attention with Blockwise Transformers for Near-Infinite Context* | ICLR 2024, `arXiv:2310.01889` | `synop-dist`: `RingAttentionCp`, `ZigZagRingAttentionCp` |
| 38 | Jacobs et al. (2023) | *DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models* | `arXiv:2309.14509` | `synop-dist`: `UlyssesAllToAllCp` |
| 39 | Fang & Zhao (2024) | *USP: A Unified Sequence Parallelism Approach for Long Context Generative AI* | `arXiv:2405.07719` | `synop-dist`: `HybridUlyssesRingCp` |
| 40 | Qi, Wan, Huang & Lin (2024) | *Zero Bubble Pipeline Parallelism* | ICLR 2024, `arXiv:2401.10241` | `synop-dist`: `ZeroBubblePpSchedule`, `ZeroBubbleVariant` |
| 41 | DeepSeek-AI (2024) | *DeepSeek-V3 Technical Report* (DualPipe) | `arXiv:2412.19437` | `synop-dist`: `DualPipeSchedule`, `DpAttnEpFfnRouter` |
| 42 | Kipf & Welling (2017) | *Semi-Supervised Classification with Graph Convolutional Networks* | ICLR 2017, `arXiv:1609.02907` | `synop-nn`: `GcnConv` |
| 43 | Veličković et al. (2018) | *Graph Attention Networks* | ICLR 2018, `arXiv:1710.10903` | `synop-nn`: `GatV2Conv` (sur-ensemble à attention dynamique) |
| 44 | Brody, Alon & Yahav (2022) | *How Attentive are Graph Attention Networks?* (GATv2) | ICLR 2022, `arXiv:2105.14491` | `synop-nn`: `GatV2Conv` |
| 45 | Hamilton, Ying & Leskovec (2017) | *Inductive Representation Learning on Large Graphs* (GraphSAGE) | NeurIPS 2017, `arXiv:1706.02216` | `synop-nn`: `GraphSageConv` |
| 46 | Xu, Hu, Leskovec & Jegelka (2019) | *How Powerful are Graph Neural Networks?* (GIN) | ICLR 2019, `arXiv:1810.00826` | `synop-nn`: `GinConv` |
| 47 | Gilmer et al. (2017) | *Neural Message Passing for Quantum Chemistry* (MPNN) | ICML 2017, `arXiv:1704.01212` | `synop-nn`: `MpnnEdgeConv` |
| 48 | Schlichtkrull et al. (2018) | *Modeling Relational Data with Graph Convolutional Networks* (R-GCN) | ESWC 2018, `arXiv:1703.06103` | `synop-nn`: `RGcnConv` |
| 49 | Rampášek et al. (2022) | *Recipe for a General, Powerful, Scalable Graph Transformer* (GraphGPS) | NeurIPS 2022, `arXiv:2205.12454` | `synop-nn`: `GraphTransformerGpsBlock` |
| 50 | Neftci, Mostafa & Zenke (2019) | *Surrogate Gradient Learning in Spiking Neural Networks* | IEEE SPM 2019, `arXiv:1901.09948` | `synop-dtype` et `synop-nn`: `SurrogateKind`, `SurrogateEvaluator` |
| 51 | Fang et al. (2021) | *Incorporating Learnable Membrane Time Constant to Enhance Learning of Spiking Neural Networks* (PLIF) | ICCV 2021, `arXiv:2007.05785` | `synop-nn`: `PlifNeuron` |
| 52 | Bellec et al. (2018) | *Long short-term memory and learning-to-learn in networks of spiking neurons* (LSNN) | NeurIPS 2018, `arXiv:1803.09574` | `synop-nn`: `AlifNeuron` |
| 53 | Bellec et al. (2020) | *A solution to the learning dilemma for recurrent networks of spiking neurons* (e-prop) | Nature Communications 11:3625 | `synop-nn`: `EpropLinear` |
| 54 | Izhikevich (2003) | *Simple Model of Spiking Neurons* | IEEE Trans. Neural Networks 14(6) | `synop-nn`: `IzhikevichNeuron` |
| 55 | Brette & Gerstner (2005) | *Adaptive Exponential Integrate-and-Fire Model as an Effective Description of Neuronal Activity* | J. Neurophysiology 94(5) | `synop-nn`: `AelifNeuron`, `AelifSpikingBlock` |
| 56 | Zhou et al. (2023) | *Spikformer: When Spiking Neural Network Meets Transformer* | ICLR 2023, `arXiv:2209.15425` | `synop-nn`: `SpikformerBlock`, `SpikformerConfig` |
| 57 | Chen, Rubanova, Bettencourt & Duvenaud (2018) | *Neural Ordinary Differential Equations* | NeurIPS 2018, `arXiv:1806.07366` | `synop-math`: `NeuralOdeAdjoint` |
| 58 | Bai, Kolter & Koltun (2019) | *Deep Equilibrium Models* | NeurIPS 2019, `arXiv:1909.01377` | `synop-math`: `ImplicitIftSolver` |
| 59 | Li et al. (2021) | *Fourier Neural Operator for Parametric Partial Differential Equations* | ICLR 2021, `arXiv:2010.08895` | `synop-nn`: `SpectralConv2d`, `Fno2dBlock` |
| 60 | Raissi, Perdikaris & Karniadakis (2019) | *Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear PDEs* | J. Comput. Phys. 378 | `synop-math`: `pinn_pde_derivatives` |
| 61 | Sun et al. (2024) | *Learning to (Learn at Test Time): RNNs with Expressive Hidden States* (TTT) | ICML 2025, `arXiv:2407.04620` | `synop-nn`: `TttLinearBlock` |
| 62 | Liu et al. (2025) | *KAN: Kolmogorov-Arnold Networks* | ICLR 2025, `arXiv:2404.19756` | Référence de positionnement (`Fno2dBlock` / `NeuralOdeAdjoint` / `pinn_pde_derivatives`) |
| 63 | Glorot & Bengio (2010) | *Understanding the Difficulty of Training Deep Feedforward Neural Networks* | AISTATS 2010 (PMLR 9) | `synop-nn`: `xavier_uniform`, `xavier_normal` |
| 64 | He, Zhang, Ren & Sun (2015) | *Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification* | ICCV 2015, `arXiv:1502.01852` | `synop-nn`: `kaiming_uniform`, `kaiming_normal` |
| 65 | Saxe, McClelland & Ganguli (2014) | *Exact solutions to the nonlinear dynamics of learning in deep linear neural networks* | ICLR 2014, `arXiv:1312.6120` | `synop-nn` et `synop-inspect`: `orthogonal`, `DynamicalIsometryProfile` |
| 66 | Mezzadri (2007) | *How to Generate Random Matrices from the Classical Compact Groups* | Notices of the AMS, `arXiv:math-ph/0609050` | `synop-nn`: `orthogonal` (correction de signe de Haar) |
| 67 | Yao, Gholami, Keutzer & Mahoney (2020) | *PyHessian: Neural Networks Through the Lens of the Hessian* | IEEE BigData 2020, `arXiv:1912.07145` | `synop-inspect`: `HessianSpectrumProbe`, `HessianSpectrumReport` |
| 68 | Kornblith, Norouzi, Lee & Hinton (2019) | *Similarity of Neural Network Representations Revisited* | ICML 2019, `arXiv:1905.00414` | `synop-inspect`: `RepresentationSimilarityProbe` (CKA linéaire) |
| 69 | Martin & Mahoney (2021) | *Implicit Self-Regularization in Deep Neural Networks: Evidence from Random Matrix Theory and Implications for Learning* | JMLR 22(165), `arXiv:1810.01075` | `synop-inspect`: `ParamMatrixSpectralAnalyzer` (ESD / Hill $\hat{\alpha}$) |
| 70 | Strassen (1969) | *Gaussian Elimination is not Optimal* | Numerische Mathematik 13(4):354–356 | `synop-compute`: `SubCubicRecursion`, `subcubic_matmul` |
| 71 | Winograd (1971) | *On Multiplication of 2×2 Matrices* | Linear Algebra and its Applications 4(4):381–388 | `synop-compute`: 8 entrées / 7 produits / 7 sorties `subcubic.rs` et `subcubic_sw.cu` |
| 72 | Chen, Kerr, Cai, Kosaian, Wu, Ding & Xie (2024) | *EVT: Accelerating Deep Learning Training with Epilogue Visitor Tree* (+ NVIDIA CUTLASS 3.x CuTe) | ASPLOS '24, DOI `10.1145/3620666.3651369` | `synop-compute`: `CuteLayout`, `SwizzleAtom`, `TiledMmaAtom`, `MainloopSchedule`, `PrologueVisitor`, `EpilogueNode`, `EvtPlan`, `evt_matmul` |
| 73 | Jangda (2026) | *SubCuber: Compiling Strassen-like Matrix Multiplication Algorithms to Fast CUDA Kernels* | PACMPL / PLDI 2026 | `synop-compute`: `SubCubicPlan`, `subcubic_sw.cu` (fusion $\mathcal{K}_1 + 6\times\mathcal{K}_4$) |
| 74 | Jangda (2026) | *SubCubic-LLM: Faster Inference and Training of Large Language Models using Strassen-like Matrix Multiplication Algorithms* | `arXiv:2612.40290` | `synop-compute`, `synop-dist`, `synop-serve`: `SubCubicPermutationPlan`, `PrecomputedWeightInputSums`, `subcubic_matmul_swiglu_fused`, `SwOutputDependencyGraph`, `SubCubicTileInterleaver`, `SubCubicCommQueue`, `SubCubicWeightKvController`, `dyadic_eviction_order` |
