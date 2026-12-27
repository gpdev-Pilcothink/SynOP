# Band 6: Kernnumerik, Low-Bit-Quantisierung, Autograd/JIT, Optimierer, verteilte Parallelität (FSDP2), Wissenschafts-/GNN-/SNN-Domänen & Diagnostik

:::tldr
- **Umfang der Enzyklopädie** | Fundierte Forschungspapier-zu-Implementierung-Referenz, die **74 webverifizierte Forschungspapiere** auf **488+ wortgetreue Rust-Objekte** über `synop-dtype`, `synop-compute`, `synop-math`, `synop-tensor`, `synop-graph`, `synop-dist`, `synop-nn`, `synop-serve`, `synop-inspect`, `synop-io` und `synop-translate` (sowie HAL-Grenzen in `synop-hal`) abbildet.
- **Null-Approximations-Engineering** | Reines Rust `#![no_std]`/`#![forbid(unsafe_code)]` IEEE-754-SoftFloat & 26 eingebaute Quantisierungs-Codecs (`MXFP4`/`MXFP6`/`MXFP8`, `NVFP4`, `NF4`, `AWQ`, `GPTQ`, `BitNet b1.58`, `HQQ`, `GGUF`-K/I-Quants, `TurboQuant`/`QJL`), native CUTLASS-3.x-CuTe-Layout-/Swizzle-Algebra + komponierbarer PVT/EVT-Visitor-Baum + SubCubic-LLM-Strassen–Winograd-Engine (`arXiv:2612.40290`), deterministischer `Philox4x32`-PRNG, Dual-Mode-Autograd (`Tape`, `DualTensor`, statischer SSA-`IrGraph` + allgemeine DAG-Fusion + CUDA Graph), 13 Optimierer + 9 Scheduler, FSDP2/2D-HSDP & 5D-LLM-Kollektive über zur Laufzeit per `dlopen` geladene `libnccl.so.2`, GNN-/SNN-/SciML-Module, Spektral-/Jacobi-/CKA-/SQNR-Diagnostik, Zero-Pickle-`mmap`-I/O sowie Hub-and-Spoke-Gewichtsalgebra.
- **Strikte Verankerung & Umfangstransparenz** | Jeder Identifikator, Modulpfad, jedes Byte-Layout und jede Konstante im Folgenden ist direkt gegen den Rust-Quellbaum verifiziert; Vergleichsliteratur ohne eigene alleinstehende Rust-Struktur (`Shampoo`, `SOAP`, `Schedule-Free`, `KAN`) wird explizit zu den implementierten Primitiven (`Muon`, `Lbfgs`, `Sam`, `LrScheduler`, `Fno2dBlock`, `NeuralOdeAdjoint`, `ImplicitIftSolver`, `pinn_pde_derivatives`) positioniert statt erfunden.
:::

---

## Architekturübersicht: Von Forschungspapieren zu Substratobjekten

SynOP erzwingt eine strikte azyklische Schichtenhierarchie — ausgehend von abhängigkeitsfreier Numerik auf Bitebene (`synop-dtype`) und Betriebssystem-/Hardware-Abstraktion (`synop-hal`) über reine Mathematik (`synop-math`), lineare Tensoralgebra (`synop-tensor`), statische Kompilierung (`synop-graph`), verteilte Parallelität (`synop-dist`), domänenspezifische neuronale Module (`synop-nn`), reine Lese-Diagnostik (`synop-inspect`), Zero-Copy-I/O (`synop-io`) bis hin zur frameworkübergreifenden Transpilierung (`synop-translate`).

```mermaid
flowchart LR
    subgraph M["Mathematische Grundlagen (synop-math / synop-dtype)"]
        M1["SoftFloat und Bit-Numerik (FloatSpec / GenericSoftFloatEngine / Fp8Codec / Philox4x32)"]
        M2["Quantisierungs-Codecs (Mxfp4Codec / Nvfp4TwoLevelCodec / Nf4DoubleQuantCodec / AwqInt4Codec / GptqInt4Codec / BitNet158Codec / TurboQuantCodec)"]
        M3["Typestates und Sicherheit (FiniteF32 / UnitIntervalF32 / TypedTensor / DeviceNumericStatus / VerifiedGrads)"]
        M4["Geometrie und Wahrscheinlichkeit (Manifold / PoincareBall / StiefelManifold / SO3 / SE3 / AnalysisEngine / Dirichlet)"]
    end

    subgraph L["Numerik, lineare Algebra und SubCubic-Compute (synop-compute / synop-tensor / synop-hal)"]
        L1["Exakte Zerlegungen (ExactDecompositionEngine / CusolverDnVTable / CudaLinalgBackend)"]
        L2["Matrixfunktionen (matrix_exp Pade-13 / matrix_sqrt_spd / newton_schulz_orthogonalize)"]
        L3["Krylov- und randomisierte Spektralverfahren (KrylovIterativeSolver / gpu_dot_f32 / RandomizedSpectralEngine)"]
        L4["Dünnbesetzte und räumliche Primitiven (CooMatrix / CsrMatrix / knn_search / radius_search / scatter_reduce)"]
        L5["CUTLASS 3.x CuTe, EVT und SubCubic-LLM (CuteLayout / SwizzleAtom / EvtPlan / SubCubicPlan / SubCubicCommQueue / SubCubicWeightKvController)"]
    end

    subgraph G["Autograd, JIT, Optimierer und Verteiltes Rechnen (synop-graph / synop-math / synop-dist)"]
        G1["Dual-Mode-Autograd und SSA-IR (Tape / DualTensor / IrGraph / GraphTracer / checkpoint)"]
        G2["Compiler und Tiered JIT (general_fusion_pass / MemoryPlanner / GraphExecutor / TieredJitEngine / SynopModelContainer)"]
        G3["Optimierer und Scheduler (AdamW / Muon / Lion / Adafactor / Lbfgs / Sam / AsyncGradOffloader / CosineWarmupScheduler)"]
        G4["Verteilte Parallelität und FSDP2 (DTypeCompatibilityResolver / DeviceMesh / DTensor / FullyShardedModel / RingAttentionCp / ZeroBubblePpSchedule / DualPipeSchedule)"]
    end

    subgraph D["GNN, SNN, SciML und Initialisierung (synop-nn / synop-math)"]
        D1["Graph Neural Networks (GcnConv / GatV2Conv / GraphSageConv / GinConv / MpnnEdgeConv / RGcnConv / GraphTransformerGpsBlock)"]
        D2["Spiking und Neuromorphik (PlifNeuron / AlifNeuron / AelifNeuron / IzhikevichNeuron / BitPackedSpikeLinear / EpropLinear / SpikformerBlock)"]
        D3["Wissenschaftliches ML und Implizites (SpectralConv2d / Fno2dBlock / TttLinearBlock / NeuralOdeAdjoint / ImplicitIftSolver / pinn_pde_derivatives)"]
        D4["Gewichtsinitialisierung (xavier_uniform / kaiming_normal / orthogonal Haar-QR / trunc_normal)"]
    end

    subgraph I["Diagnostik, I/O und Transpilierung (synop-inspect / synop-io / synop-translate)"]
        I1["Spektral- und Gradientensonden (JacobianLens / GradientChecker / NormChecker / DiagnosticsSuite / HessianSpectrumProbe)"]
        I2["Forensik und Geometrie (ActivationDistributionProbe / RepresentationSimilarityProbe / QuantSensitivityForensics / ParamMatrixSpectralAnalyzer)"]
        I3["Zero-Pickle-I/O und Transpilierung (MmapFile / GgufFile / deserialize_safetensors / SynopTranslationHub / WeightTranslator)"]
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

## Teil I: Kernnumerik, Typestate-Sicherheit, SoftFloat, Low-Bit-Quantisierung & zählerbasierter PRNG

Primäre Crates: `crates/synop-dtype/src/` (`#![no_std]`, `#![forbid(unsafe_code)]`, null externe Abhängigkeiten, kein `libm`), `crates/synop-hal/src/core/types.rs`, `crates/synop-compute/src/` und `crates/synop-dist/src/dtype_compat.rs`.

### 1.1 Parametrisiertes IEEE-754-SoftFloat, komplexe Arithmetik & Speicherformate

**Papierzitation**
- **R. L. Smith (1962)**, *"Algorithm 116: Complex division"*, *Communications of the ACM*, 5(8):435.

**Mathematische Kernformulierung**
Um Zwischenüberlauf bzw. -unterlauf bei der Auswertung von $\frac{a + bi}{c + di}$ nahe den IEEE-754-Exponentengrenzen zu verhindern, verzweigt Smiths Algorithmus zwischen $|c| \ge |d|$ und $|d| > |c|$:
$$
r = \frac{d}{c}, \quad \text{denom} = c + d \cdot r, \quad \frac{a + bi}{c + di} = \frac{a + b r}{\text{denom}} + i \frac{b - a r}{\text{denom}} \quad (|c| \ge |d|)
$$
und symmetrisch mit $r = c / d$ für $|d| > |c|$, wodurch das Quadrieren in $c^2 + d^2$ entfällt.

Für beliebige Minifloats, die durch die Gesamtbitbreite $W$, das Vorzeichenbit $S \in \{0, 1\}$, die Exponentenbreite $E$, die Mantissenbreite $M$ und den Bias $B$ definiert sind, berechnet die IEEE-754-analoge Dekodierung $(-1)^s \cdot 2^{e - B} \cdot (1 + m \cdot 2^{-M})$ für normale Zahlen und $(-1)^s \cdot 2^{1 - B} \cdot (m \cdot 2^{-M})$ für subnormale Zahlen, mit exaktem Tie-to-Even, Round-to-Odd (für Immunität gegenüber Doppelrundung) oder Philox-gestützter stochastischer Rundung:
$$
\mathrm{SR}(x) = \begin{cases} \lceil x \rceil_q & \text{with prob. } \frac{x - \lfloor x \rfloor_q}{\lceil x \rceil_q - \lfloor x \rfloor_q} \\ \lfloor x \rfloor_q & \text{otherwise.} \end{cases}
$$

**Objekt-für-Objekt-Aufschlüsselung**
- **`StorageFormat`** (`crates/synop-dtype/src/format.rs`): 8-Byte-`Copy`-Deskriptor, der dichte Skalare (`Dense(ScalarDType)`), kompakte benutzerdefinierte Gleitkomma-Deskriptoren (`CompactFloat(CompactFloatSpec)`), eingebaute Blockquantisierungsschemata (`Quant(QuantScheme)`) und offene Out-of-Tree-Quantisierungs-Codecs (`CustomQuant(CustomQuantId)`) vereinheitlicht.
- **`ScalarDType`** (`crates/synop-dtype/src/format.rs`): 1-Byte-nischenoptimiertes Non-Zero-`enum`, das 33 Skalarformate umfasst: Gleitkommazahlen (`F64`, `F32`, `F16`, `BF16`, `TF32`, `F128`), 9 FP8-Varianten (`F8E4M3FN`, `F8E5M2`, `F8E4M3FNUZ`, `F8E5M2FNUZ`, `F8E8M0FNU`, `F8E5M3FNU`, `F8E3M4`, `F8E4M3`, `F8E4M3B11FNUZ`), Sub-Byte-Gleitkommazahlen (`F6E3M2`, `F6E2M3`, `F4E2M1`), komplexe Skalare (`Complex64`, `Complex128`, `Complex256`), vorzeichenbehaftete/vorzeichenlose Ganzzahlen (`I64`, `I32`, `I16`, `I8`, `I4`, `U64`, `U32`, `U16`, `U8`, `U4`) sowie `Bool`. Garantiert `size_of::<Option<ScalarDType>>() == 1`.
- **`CompactFloatSpec`** (`crates/synop-dtype/src/format.rs`): 4-Byte-`NonZeroU32`-bitgepackter Deskriptor, der beliebige benutzerdefinierte Gleitkommalayouts ohne Heap-Allokation kodiert.
- **`CustomQuantId`** (`crates/synop-dtype/src/format.rs`): 2-Byte-typisierter Handle zur Indizierung offener Out-of-Tree-Quantisierungs-Codecs, die in `CustomQuantRegistry` registriert sind.
- **`AccumulationPolicyTable`** (`crates/synop-dtype/src/format.rs`): Zur Kompilierzeit ausgewertete Policy-Nachschlagetabelle, die `(input_dtype, weight_dtype)`-Paare auf sichere Mindest-Akkumulatorbreiten abbildet (z. B. `F16`/`BF16`/`FP8` -> `F32`, `F64` -> `F64`) und so katastrophale Auslöschung bei Skalarprodukten niedriger Präzision verhindert.
- **`FloatSpec`**, **`GenericSoftFloatEngine`**, **`RoundingMode`**, **`OverflowPolicy`**, **`ZeroPolicy`**, **`NanEncoding`** (`crates/synop-dtype/src/softfloat.rs`): `FloatSpec` ist eine 16-Byte-Formspezifikation mit 10 deklarativen Attributen (`total_bits`, `exp_bits`, `mantissa_bits`, `bias`, `has_sign`, `has_inf`, `nan_encoding`, `zero_policy`, `overflow_policy`, `subnormals`). `GenericSoftFloatEngine` führt rein ganzzahlige `#![no_std]`-bitexakte `encode_f64` / `decode_to_f64` über alle 5 `RoundingMode`-Varianten (`TowardZero`, `NearestEven`, `TiesAway`, `RoundToOdd`, `Stochastic(PhiloxKey)`) hinweg aus und gewährleistet bitidentisches Verhalten auf CPU, CUDA, ROCm, Metal und WASM ohne `libm`.
- **`ScalarCodec`**, **`ComplexScalar`**, **`F16`**, **`BF16`**, **`TF32`**, **`Complex64`**, **`Complex128`**, **`F128`**, **`Complex256`** (`crates/synop-dtype/src/scalar.rs`): Zero-Cost-Newtype-Wrapper über rohen Bitdarstellungen, die `ScalarCodec` (bitexakte `f32`/`f64`-Konvertierungen) und `ComplexScalar` (Division nach Smiths Algorithmus 116, skaliertes Hypot `abs` ohne $a^2 + b^2$-Überlauf sowie IEEE-128-Software-Quad-Präzision `F128` / `Complex256` für steife ODEs und schlecht konditionierte Eigenwertlöser) implementieren.

---

### 1.2 FP8-Formate & verzweigungsfreie SWAR-Validierung

**Papierzitation**
- **P. Micikevicius, D. Stosic, N. Burgess, M. Cornea, P. Dubey, R. Grisenthwaite, S. Ha, A. Heinecke, P. Judd, J. Kamalu, N. Mellempudi, S. Oberman, M. Shoeybi, M. Siu & H. Wu (NVIDIA, Arm, Intel, 2022)**, *"FP8 Formats for Deep Learning"*, `arXiv:2209.05433`.

**Mathematische Kernformulierung**
Micikevicius et al. standardisieren zwei komplementäre 8-Bit-Gleitkommaformate:
- **E4M3FN** (1 Vorzeichenbit, 4 Exponentenbits, 3 Mantissenbits, Bias 7, nur endlich, max. Normalzahl $448.0$, NaN bei `0x7F`/`0xFF`): priorisiert Mantissenpräzision für Vorwärts-Aktivierungen und Gewichte.
- **E5M2** (1 Vorzeichenbit, 5 Exponentenbits, 2 Mantissenbits, Bias 15, IEEE Inf/NaN, max. Normalzahl $57{,}344.0$): entspricht dem FP16-Dynamikbereich für Rückwärts-Gradienten.

**Objekt-für-Objekt-Aufschlüsselung**
- **`Fp8Codec`** (`crates/synop-dtype/src/fp8.rs`): Einheitliches Trait mit `encode_f32`, `decode_f32`, `is_nan` und Batch-Slice-Codecs sowie zur Kompilierzeit erzeugten, 256 Einträge umfassenden L1-residenten `DECODE_LUT: [f32; 256]`-Tabellen ($1\text{ KiB}$ pro Format), wodurch Sprungfehlvorhersagen zur Laufzeit bei der Dequantisierung entfallen.
- **`F8E4M3FN`**, **`F8E5M2`**, **`F8E4M3FNUZ`**, **`F8E5M2FNUZ`**, **`F8E8M0FNU`**, **`F8E5M3FNU`**, **`F8E3M4`**, **`F8E4M3`**, **`F8E4M3B11FNUZ`** (`crates/synop-dtype/src/fp8.rs`): Vollständige 9-Varianten-FP8-Familie für NVIDIA Hopper/Ada/Blackwell (`E4M3FN`, `E5M2`), AMD MI300 CDNA3 ohne negative Null (`E4M3FNUZ`, `E5M2FNUZ`), gemeinsame Zweierpotenz-Skalenexponenten gemäß OCP MX (`E8M0FNU`) sowie Graphcore/Gaudi (`E4M3B11FNUZ`).
- **`swar_has_nan_u64`** (`crates/synop-dtype/src/fp8.rs`): Verzweigungsfreier 8-Lane-SIMD-Within-A-Register-(SWAR-)NaN-Detektor auf gepackten `u64`-Wörtern (8 FP8-Elemente pro Zyklus) mittels übertragsfreier Bitmaskenvergleiche für eine O(1)-Verzweigungsvalidierung vor dem GPU-/NPU-Dispatch.

---

### 1.3 Kompilierzeit-Typestates, endliche Domänen & Hardware-DType-Guard

**Systemische Kernformulierung**
IEEE-754-Hardware kann die Entstehung von `NaN`/`Inf` in Rechenwerken (`0 / 0`, Exponentenüberlauf) nicht verhindern, während synchrone Host-Prüfungen nach jedem Kernel GPU-Befehlswarteschlangen ausbremsen. SynOP erzwingt numerische Sicherheit über drei Zero-Overhead-Grenzen hinweg:
1. Skalare Domänen-Newtypes (`#[repr(transparent)]`, die `-0.0 -> +0.0` kanonisieren, sodass `Eq`/`Hash`/`Ord` total sind).
2. Tensor-Phantom-Typestates (`Unverified` -> `MaskSafe` / `Finite`), gekoppelt mit einem 4-Byte großen, geräteseitigen atomaren Fehler-Latch (`DeviceNumericStatus`), der einmal pro Optimiererschritt ausgelesen wird.
3. Hardware-/Toolkit-/NCCL-Fähigkeitsaushandlung vor dem Start, die Rechen-DType und kollektiven Wire-DType unabhängig voneinander für einzelne Ranks oder heterogene Multi-GPU-Cluster bestimmt.

**Objekt-für-Objekt-Aufschlüsselung**
- **`FiniteF32`**, **`FiniteF64`**, **`PositiveF32`**, **`NonNegativeF32`**, **`UnitIntervalF32`**, **`LogProbF32`** (`crates/synop-dtype/src/finite.rs`): `#[repr(transparent)]`-4-Byte-/8-Byte-Skalar-Typestates, die bereits bei der Konstruktion `is_finite()`, `> 0.0`, `>= 0.0`, `[0.0, 1.0]` bzw. `(-inf, 0.0]` garantieren. Null Speicher-Overhead und kanonische `-0.0`-Normalisierung.
- **`NonFiniteError`**, **`DomainScalarError`**, **`validate_slice_f32`**, **`validate_slice_f64`** (`crates/synop-dtype/src/finite.rs`): Grenzvalidatoren, die nicht-endliche Skalare an FFI-, Checkpoint- und Konfigurationseinstiegspunkten ohne Panic zurückweisen.
- **`Access`**, **`Mutable`**, **`Immutable`**, **`MutKey`** (`crates/synop-dtype/src/finite.rs`): Versiegelte Zero-Sized-Phantom-Fähigkeitsmarker, die schreibgeschützte Ansichten bereits zur Kompilierzeit von exklusiv veränderbaren Puffern trennen.
- **`DeviceAddr` (`NonZeroU64`) & `NonZeroUsize`-Allokationsinvariante** (`crates/synop-hal/src/core/types.rs`): Kodiert nicht-nullwertige virtuelle GPU-Adressen und strikt positive Byte-Kapazitäten direkt im HAL-Typsystem (`size_of::<Option<DeviceAddr>>() == 8`) und verhindert so Nullzeiger-Kernel-Starts.
- **`TypedTensor<S>` (`Unverified` / `MaskSafe` / `Finite`) & `DeviceNumericStatus`** (`crates/synop-compute/src/`): Zero-Byte-Phantom-Zustandsmaschine, die unverifizierte externe Eingaben, additive Maskentensoren mit zulässigem `-Inf` und strikt endliche Aktivierungen/Gewichte unterscheidet; `DeviceNumericStatus` ist ein 4-Byte-Geräte-Latch, das Fehlerbitmasken und das erste auslösende Op-Tag ganz ohne Host-Synchronisation pro Operation protokolliert.
- **`DTypeCompatibilityResolver`**, **`RuntimeSystemProfile`**, **`DTypeFallbackPolicy`**, **`DTypeConflictReason`**, **`DTypeResolutionReport`** (`crates/synop-dist/src/dtype_compat.rs`): SynOPs konkreter Hardware-DType-Guard auf Basis von `synop_hal::GpuArchProfile` und `NcclApiVTable::version_tuple()`. `resolve_rank` und `resolve_nvfp4` validieren `resolved_compute` (SM-/ROCm-/Metal-ISA + CUDA-/ROCm-Toolkit-Version, z. B. CUDA $\ge 11.8$ für FP8, CUDA $\ge 12.8$ + SM100/SM120 für NVFP4) und `resolved_collective_wire` (NCCL $\ge 2.24$ für native FP8-Reduktionen, andernfalls sichere Trennung von FP8-Compute und BF16/U8-Wire) unabhängig voneinander. `negotiate_cluster_dtype` berechnet den clusterweiten kleinsten gemeinsamen Nenner über heterogene GPUs hinweg, liefert `bottleneck_rank`, eine `GradScaler`-Empfehlung bei `BF16 -> F16`-Fallback und setzt `AutoFallback` vs. `StrictError` durch.

---

### 1.4 Microscaling (OCP MX & Blackwell NVFP4), Weight-Only-LLM-Quantisierung, GGUF-K/I-Quants & TurboQuant/QJL

**Papierzitationen**
- **B. Darvish Rouhani et al. (Microsoft, AMD, Intel, NVIDIA, Qualcomm et al., 2023)**, *"Microscaling Data Formats for Deep Learning"*, `arXiv:2310.10537` (OCP MX Specification v1.0).
- **T. Dettmers, A. Pagnoni, A. Holtzman & L. Zettlemoyer (NeurIPS 2023)**, *"QLoRA: Efficient Finetuning of Quantized LLMs"*, `arXiv:2305.14314`.
- **J. Lin, J. Tang, H. Tang, S. Yang, W.-M. Chen, W.-C. Wang, G. Xiao, X. Dang, C. Gan & S. Han (MLSys 2024)**, *"AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration"*, `arXiv:2306.00978`.
- **E. Frantar, S. Ashkboos, T. Hoefler & D. Alistarh (ICLR 2023)**, *"GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers"*, `arXiv:2210.17323`.
- **S. Ma, H. Wang, L. Ma et al. (Microsoft Research, 2024)**, *"The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits"*, `arXiv:2402.17764`.
- **H. Badri & A. Shaji (Mobius Labs, 2023)**, *"Half-Quadratic Quantization of Large Machine Learning Models"* (HQQ).
- **A. Zandieh, M. Daliri & I. Han (AAAI 2025)**, *"QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead"*, `arXiv:2406.03482`.
- **A. Zandieh, M. Daliri, M. Hadian & V. Mirrokni (Google Research, 2025)**, *"TurboQuant: Online Vector Quantization with Near-Optimal Distortion Rate"*, `arXiv:2504.19874`.
- *(Hinweis: SmoothQuant — Xiao et al., ICML 2023, `arXiv:2211.10438` — ist als schreibgeschützte Kalibrierungssonde `ActivationDistributionProbe::compute_channel_equalization` in `synop-inspect` implementiert und wird in Teil VIII detailliert beschrieben.)*

**Mathematische Kernformulierungen**
- **OCP Microscaling (MX)**: Gruppiert $k = 32$ Elemente, die einen gemeinsamen vorzeichenlosen Zweierpotenz-Exponenten $X = 2^{e_{\text{E8M0}} - 127}$ teilen, und rekonstruiert $x_i = X \cdot P_i$ mit $P_i \in \{\text{FP4 E2M1}, \text{FP6 E2M3}, \text{FP6 E3M2}, \text{FP8 E4M3}, \text{FP8 E5M2}\}$.
- **Blackwell-NVFP4-Zweistufen-Skalierung**: Verkleinert die Blockgröße auf $k = 16$ FP4-E2M1-Elemente (8 Bytes), gepaart mit einer feingranularen lokalen `F8E4M3FN`-Skala $s_{\text{block}}$ und einer groben FP32-Tensorskalierung $s_{\text{global}}$: $x_i = s_{\text{global}} \cdot s_{\text{block}} \cdot q_i$.
- **NF4-Doppelquantisierung (QLoRA)**: Quantisiert standardnormalverteilte Gewichte auf 16 gleichwahrscheinliche Quantil-Zentroide $q_k = \Phi^{-1}\!\left(\frac{k + 0.5}{16}\right)$ (asymmetrisch um die exakte Null) und quantisiert anschließend die Blockskalen selbst mit dynamischem 8-Bit-Gleitkomma (`BNB_DYNAMIC_FP8_LUT`).
- **BitNet-b1.58-Ternärarithmetik**: Gewichte $w \in \{-1, 0, +1\}$ ($\log_2 3 \approx 1.585$ Bits) ersetzen Multiply-Accumulate durch reine Addition/Subtraktion: $y = \gamma \sum_{w_i = +1} x_i - \gamma \sum_{w_i = -1} x_i$.
- **TurboQuant + QJL-Residuen-Sketching**: Wendet eine orthogonale randomisierte Hadamard-Transformation $y = \frac{1}{\sqrt{d}} H D x$ an (wandelt schwerlastige Koordinaten in nahezu i.i.d.-gaußförmige Einträge um), führt eine skalare Lloyd-Max-MSE-Quantisierung $\hat{y}$ durch und speichert einen 1-Bit-Johnson-Lindenstrauss-Residuen-Sketch $s = \mathrm{sign}(S (y - \hat{y}))$, was einen unverzerrten Skalarproduktschätzer liefert:
$$
\langle q, x \rangle \approx \langle \tilde{q}, \hat{y} \rangle + \sqrt{\frac{\pi}{2}} \frac{\|y - \hat{y}\|_2}{d} \langle S \tilde{q}, s \rangle.
$$

**Objekt-für-Objekt-Aufschlüsselung**
- **`QuantScheme`**, **`QuantBlockSpec`**, **`ScaleGranularity`**, **`ScaleStorageMode`**, **`QuantCodecPair`**, **`QuantBlockRegistry`** (`crates/synop-dtype/src/quant/spec.rs`): Registry, die **26 eingebaute `QuantScheme`-Varianten** hinter dem objektsicheren Trait `QuantCodecPair` (`encode_from_f32`, `decode_to_f32`, `block_elements`, `required_dst_bytes`, `required_scale_f32s`) vereint, sodass nachgelagerte Crates (`synop-compute`, `synop-inspect`, `synop-io`) polymorph über sämtliche Quantisierungsschemata hinweg arbeiten können.
- **`Mxfp4Codec`**, **`Mxfp6E2M3Codec`**, **`Mxfp6E3M2Codec`**, **`Mxfp8E4M3Codec`**, **`Mxfp8E5M2Codec`** (`crates/synop-dtype/src/quant/microscaling/mxfp.rs`): Exakte 32-Elemente-Block-Encoder/-Decoder nach OCP MX v1.0 mit E8M0-Auswahl des gemeinsamen Exponenten (`floor(log2(max_abs)) - max_normal_exp`), bitexaktem 6-Bit-Packing (4 Elemente / 3 Bytes) und durchgängiger Rundungsmodus-Anbindung.
- **`Nvfp4TwoLevelCodec`** (`crates/synop-dtype/src/quant/microscaling/nvfp4.rs`): Blackwell-nativer 16-Elemente-FP4-E2M1-Codec (8 Payload-Bytes + 1 lokale `F8E4M3FN`-Skala pro Block + 1 globale `f32`-Tensorskalierung), abgestimmt auf das blockskalierte SM100/SM120-`tcgen05`-MMA-Layout.
- **`Nf4DoubleQuantCodec`** (`crates/synop-dtype/src/quant/weight_only/nf4.rs`): Implementiert QLoRA-NF4 mit exakter `NF4_LUT: [f32; 16]` und `BNB_DYNAMIC_FP8_LUT: [f32; 256]` für doppelt quantisierte Absmax-Skalen.
- **`AwqInt4Codec`** (`crates/synop-dtype/src/quant/weight_only/awq.rs`): Exaktes AutoAWQ-INT4-8-in-1-`u32`-Packing/-Unpacking gemäß der verschachtelten Bit-Permutation `PACK_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]` / `UNPACK_ORDER` für warp-freundliche Dequantisierung.
- **`GptqInt4Codec`** (`crates/synop-dtype/src/quant/weight_only/gptq.rs`): Unterstützt sowohl GPTQ v1 (`zero_point + 1`-Bias-Konvention) als auch v2 (`zero_point`) mit gepackten `u32`-Gewichten sowie `decode_matrix_with_g_idx` für Gruppenindex-Permutationen in Aktivierungsreihenfolge (`desc_act`).
- **`BitNet158Codec`** (`crates/synop-dtype/src/quant/weight_only/bitnet.rs`): Kodiert ternäre Gewichte $\{-1, 0, +1\}$ in 2-Bit-gepackten Wörtern und `interleaved_i2s` (`bitnet.cpp`-kompatibles Layout), mit `dot_f32_add_only` (null Gleitkommamultiplikationen) und einem SWAR-Schutz gegen den verbotenen `0b11`-Zustand, sodass ungültige 2-Bit-Muster die Akkumulation nicht verfälschen können.
- **`BnbFp4Codec`**, **`HqqInt4Codec`**, **`HqqInt2Codec`** (`crates/synop-dtype/src/quant/extended_llm.rs`): BitsAndBytes-Weight-Only-Codec für FP4 E2M1 sowie asymmetrische gruppenweise 4-Bit-/2-Bit-Codecs nach Half-Quadratic Quantization (HQQ) mit geschlossener $\ell_p$-Norm-Nullpunktlösung.
- **GGUF-Block-Codecs (`GgufBlockCodec`, `GgufScaleUnpacker`, `GgufQ4_0Block`, `GgufQ8_0Block`, `GgufQ4KBlock`, `GgufQ5KBlock`, `GgufQ6KBlock`, `GgufIq2XxsBlock`, `GgufIq4NlBlock`, `GgufQ4_1Codec`, `GgufQ2KCodec`, `GgufQ3KCodec`, `GgufIq4XsCodec`, `GgufIq3XxsCodec`, `GgufIq1SCodec`)** (`crates/synop-dtype/src/quant/gguf/`): Binärlayout-kompatible Rein-Rust-Decoder/-Encoder für llama.cpp-GGUF-Legacy-Blöcke (32-Elemente-`Q4_0`/`Q4_1`/`Q8_0`), 256-Elemente-Superblock-K-Quants (`Q2_K`–`Q6_K` mit Entpacken 6-Bit-gepackter Skalen/Minima in `GgufScaleUnpacker`) und Importance-Matrix-I-Quants (`IQ1_S`, `IQ2_XXS` mit E8-Gitter-Lookup, `IQ3_XXS`, `IQ4_NL`, `IQ4_XS`).
- **`TurboQuantBits`**, **`TurboQuantCodec`**, **`TurboQuantVector`**, **`rht_forward_inplace`**, **`rht_inverse_inplace`**, **`quantize_mse_into`**, **`dequantize_mse_into`**, **`qjl_sketch_residual_into`**, **`qjl_residual_inner_product`** (`crates/synop-dtype/src/turboquant.rs`): Vollständiger allokationsfreier `#![no_std]`-Vektorquantisierungs-Stack für TurboQuant + QJL mit 1/2/3/4-Bit-MSE-Codebüchern, In-Place-$O(d \log d)$-Zweierpotenz-Randomized-Hadamard-Transform (geseedet durch `PhiloxRng`) und 1-Bit-QJL-Bias-Korrektur für Skalarprodukte bei der KV-Cache-Kompression.

---

### 1.5 Zählerbasierter paralleler PRNG, bitgepackte Spikes & Surrogate-Gradienten

**Papierzitationen**
- **J. K. Salmon, M. A. Moraes, R. O. Dror & D. E. Shaw (SC11 Best Paper, 2011)**, *"Parallel Random Numbers: As Easy as 1, 2, 3"*, *Proceedings of SC11*.
- **D. Lemire (ACM TOMACS 2019)**, *"Fast Random Integer Generation in an Interval"*, `arXiv:1805.10941`.
- **E. O. Neftci, H. Mostafa & F. Zenke (IEEE Signal Processing Magazine 2019)**, *"Surrogate Gradient Learning in Spiking Neural Networks"*, `arXiv:1901.09948`.

**Mathematische Kernformulierung**
Philox4x32-10 ist eine zustandslose zählerbasierte Bijektion $E_k(c): \mathbb{Z}_{2^{32}}^4 \to \mathbb{Z}_{2^{32}}^4$, die 10 Feistel-artige Multiply-High/Multiply-Low-S-Box-Runden mit Weyl-Schlüsselinkrementen $(W_0 = \texttt{0x9E3779B9}, W_1 = \texttt{0xBB67AE85})$ und Multiplikatoren $(M_0 = \texttt{0xD2511F53}, M_1 = \texttt{0xCD9E8D57})$ durchläuft. Da die Ausgaben ausschließlich von `(key, counter)` abhängen, berechnet Thread $t$ auf jedem CPU-Kern und jedem CUDA-Warp identische Pseudozufallsströme in $O(1)$ ohne Lock-Konkurrenz oder Zustandsdivergenz.

Lemires nahezu divisionsfreier Algorithmus bildet gleichverteiltes $x \in [0, 2^{32})$ ohne Modulo-Bias auf $[0, s)$ ab, indem er eine erweiternde `u64`-Multiplikation $m = x \cdot s$ und einen einzelnen Verwerfungsschwellenwert $t = (-s) \bmod s$ verwendet.

**Objekt-für-Objekt-Aufschlüsselung**
- **`Philox4x32`**, **`PhiloxKey`**, **`PhiloxRng`**, **`RngDomain`**, **`fnv1a_64`** (`crates/synop-dtype/src/rng.rs`): Reine Rust-Implementierung der Philox4x32-10-Engine mit 13 typisierten `RngDomain`-Trennungs-Tags (verhindert unbeabsichtigte Korrelation zwischen Dropout, Initialisierung, randomisierter SVD, Hutchinson-Sonden, stochastischer Rundung und RL-Rollouts), deterministischem hierarchischem `.fork(substream_id)` über 64-Bit-FNV-1a-Domänenmischung, unverzerrten beschränkten Ganzzahlen nach Lemire, Box-Muller-`f32`/`f64`-Normalverteilungen und exakten Rademacher-$\pm 1$-Ziehungen.
- **`BitPackedWord`**, **`ActiveBitIter`**, **`BitPackedSliceCodec`** (`crates/synop-dtype/src/bitpacked.rs`): 64-Bit-bitgepacktes binäres Spike-Wort (`u64`) mit $32\times$-Speicherkompression gegenüber `f32`-Aktivierungen; `ActiveBitIter` iteriert strikt über gesetzte Bits mittels `trailing_zeros()` + Brian-Kernighan-Bitlöschung (`word &= word - 1`) und überführt dünnbesetzte SNN-Matrixmultiplikationen in ereignisgesteuerte $O(\text{nnz})$-Additionen.
- **`SurrogateKind`**, **`SurrogateParams`**, **`SurrogateEvaluator`** (`crates/synop-dtype/src/bitpacked.rs`): 16-Byte-`#[repr(C)]`-FFI-sicherer Surrogate-Gradienten-Deskriptor mit 6 glatten Pseudoableitungen der Heaviside-Sprungfunktion (`FastSigmoid`, `Arctan`, `PiecewiseLinear`, `Gaussian`, `MultiGaussian`, `SuperSpike`), gemeinsam genutzt von CPU- und CUDA-NVRTC-SNN-Rückwärtsdurchläufen.

---

## Teil II: Rein mathematische Grundlagen, Mannigfaltigkeiten, Lie-Gruppen, Wahrscheinlichkeit & Differentialoperatoren

Primäres Crate: `crates/synop-math/src/` (`#![forbid(unsafe_code)]`, null externe mathematische Abhängigkeiten).

### 2.1 Simplex-Projektion, Riemannsche Mannigfaltigkeiten, Lie-Gruppen & analytische Integration

**Papierzitation**
- **J. C. Duchi, S. Shalev-Shwartz, Y. Singer & T. D. Chandra (ICML 2008)**, *"Efficient Projections onto the $\ell_1$-Ball for Learning in High Dimensions"*, *Proceedings of ICML 2008*.

**Mathematische Kernformulierungen**
- **Euklidische Projektion auf den Wahrscheinlichkeitssimplex $\Delta^{n-1}$ (Duchi et al. 2008)**: Sortiere $u_1 \ge \dots \ge u_n$, bestimme $\rho = \max\{j : u_j - \frac{1}{j}(\sum_{i=1}^j u_i - 1) > 0\}$, setze $\theta = \frac{1}{\rho}(\sum_{i=1}^\rho u_i - 1)$ und projiziere $w_i = \max(v_i - \theta, 0)$.
- **Poincaré-Kugelmodell $\mathbb{D}_c^n$**: Konforme Metrik $g_x = \lambda_x^2 I$ mit $\lambda_x = \frac{2}{1 - c\|x\|^2}$, Möbius-Addition $x \oplus_c y$, Exponentialabbildung $\exp_x^c(v)$, Logarithmusabbildung $\log_x^c(y)$ und hyperbolischer Abstand $d_c(x, y) = \frac{2}{\sqrt{c}} \operatorname{atanh}(\sqrt{c}\|-x \oplus_c y\|)$.
- **Riemannsche Krümmung**: Christoffel-Symbole zweiter Art $\Gamma^k_{ij} = \frac{1}{2} g^{kl}(\partial_i g_{jl} + \partial_j g_{il} - \partial_l g_{ij})$, Riemanntensor $R^l_{ijk} = \partial_j \Gamma^l_{ik} - \partial_k \Gamma^l_{ij} + \Gamma^m_{ik}\Gamma^l_{mj} - \Gamma^m_{ij}\Gamma^l_{mk}$, Riccitensor $R_{ik} = R^j_{ijk}$, Skalarkrümmung $R = g^{ik} R_{ik}$ und Schnittkrümmung $K(u, v)$.
- **Lie-Gruppen $\mathrm{SO}(3)$ & $\mathrm{SE}(3)$**: Rodrigues-Exponentialabbildung $\exp([\omega]_\times) = I + \frac{\sin\theta}{\theta}[\omega]_\times + \frac{1-\cos\theta}{\theta^2}[\omega]_\times^2$ mit Taylor-Reihen-Fallback für $\theta \to 0$ zur Vermeidung der $0/0$-Singularität, zuzüglich geschlossener linker Jacobi-Matrix $V(\omega)$ für Starrkörper-Twists in $\mathfrak{se}(3)$.

**Objekt-für-Objekt-Aufschlüsselung**
- **`Manifold`** (`crates/synop-math/src/geometry/manifolds.rs`): Einheitliches Projektions-/Retraktions-Enum für `Euclidean`, `Sphere` ($S^{n-1}$-Projektion & geodätisches exp/log), `Simplex` (exakte euklidische Projektion nach Duchi et al. 2008) und `Birkhoff` (doppelt stochastisches Polytop über stabilisierte iterative Sinkhorn-Knopp-Skalierung).
- **`PoincareBall`** (`crates/synop-math/src/geometry/manifolds.rs`): Krümmungsparametrisierte hyperbolische Mannigfaltigkeit ($c > 0$) mit Randbegrenzung $\|x\| \le (1 - \varepsilon)/\sqrt{c}$ gegen `atanh`-Divergenz, Möbius-Addition, Riemannscher Gradienten-Reskalierung $\nabla_R = \lambda_x^{-2} \nabla_E$ und Paralleltransport.
- **`StiefelManifold`** (`crates/synop-math/src/geometry/manifolds.rs`): Orthonormale Rahmenmannigfaltigkeit $\mathrm{St}(n, p) = \{X \in \mathbb{R}^{n \times p} : X^T X = I_p\}$ mit Tangentialraumprojektion $P_X(Z) = Z - X \operatorname{sym}(X^T Z)$ und QR-/Cayley-Retraktion.
- **`MetricTensor`**, **`christoffel_symbols`**, **`riemann_curvature_tensor`**, **`ricci_and_scalar_curvature`**, **`sectional_curvature`** (`crates/synop-math/src/geometry/manifolds.rs`): Finite-Differenzen- bzw. analytische Tensorrechnung-Primitiven zur Berechnung lokaler differentialgeometrischer Invarianten in FP64 mit Symmetrieverifikation.
- **`SO3`**, **`SE3`** (`crates/synop-math/src/algebra/lie_groups.rs`): 3D-Rotations- und Starrkörpertransformations-Lie-Gruppen mit `exp`, `log`, `hat`, `vee`, `adjoint`, `compose` und `inverse` samt Kleinwinkel-Taylor-Reihen-Schutz ($\theta < 10^{-6}$) für Robotik, SE(3)-äquivariante Netze und Posenoptimierung.
- **`ModRing`**, **`PrimeField`** (`crates/synop-math/src/algebra/`): Exakte modulare Ring- und Primkörperarithmetik ($p$-Prime-Inversion mittels erweitertem euklidischem Algorithmus) für algebraische Kodierung, diskrete Fourier-Transformationen und kryptographische/kombinatorische Kernel.
- **`QuadratureRule`**, **`AnalysisEngine`**, **`CalculusMeta`**, **`CalculusOpKind`**, **`DifferentialTransform`**, **`Differential`** (`crates/synop-math/src/calculus.rs`): Reine Rust-Engine für numerische Analysis mit `QuadratureRule::{Trapezoid, Simpson, GaussLegendre4}`, `AnalysisEngine::{integrate_1d, integrate_tensor, ode_solve_rk4}` sowie komponierbaren Differentialoperator-Metadaten (`DifferentialTransform`, `Differential`), die symbolische Analysis sauber mit dem Tensor-Dispatch verbinden.
- **`MathSpace`**, **`MathEngine`**, **`MathBridge`**, **`MathTensor`**, **`AnalyticScope`**, **`MathDomainController`** (`crates/synop-math/src/`): Domänen-Kontrollebene, die mathematische Operatorkomposition und analytische Geltungsbereiche von rohen Compute-Puffern trennt und dort, wo Geräte-Backends greifen, Roundtrips ohne Host-Kopie garantiert.

---

### 2.2 Spezielle Funktionen, Wahrscheinlichkeitsverteilungen & Informationstheorie

**Mathematische Kernformulierungen**
- **Log-Gamma**: 9-gliedrige Lanczos-Approximation ($g = 7$), die nahezu FP64-Maschinengenauigkeit ($\approx 10^{-15}$) über $\mathbb{R}_{>0}$ erreicht, ergänzt durch die Reflexionsformel zur analytischen Fortsetzung.
- **Fehlerfunktion $\operatorname{erf}(x)$**: Maclaurin-Potenzreihe für $|x| < 1.5$, glatt angeschlossen an Lentz' modifizierten Kettenbruch für $\operatorname{erfc}(x)$ bei $|x| \ge 1.5$, wodurch katastrophale Auslöschung alternierender Reihen in den Rändern verhindert wird.
- **1D-Wasserstein-Distanz**: Exakter Optimal-Transport über Ordnungsstatistiken $W_1(p, q) = \int_{-\infty}^{\infty} |F_p(x) - F_q(x)|\,dx$, berechnet in $O(n \log n)$ über sortierte empirische Verteilungsfunktionen.

**Objekt-für-Objekt-Aufschlüsselung**
- **`ln_gamma`**, **`digamma`**, **`erf_f64`** (`crates/synop-math/src/probability/distributions.rs`): Reine Rust-FP64-Spezialfunktionen ohne `libm`-Abhängigkeit, basierend auf 9-gliedrigen Lanczos-Koeffizienten (`ln_gamma`), Rekurrenzverschiebung + asymptotischer Bernoulli-Entwicklung (`digamma`) sowie hybrider Reihen-/Lentz-Kettenbruch-Auswertung (`erf_f64`).
- **`Categorical`**, **`Normal`**, **`Dirichlet`** (`crates/synop-math/src/probability/distributions.rs`): Differenzierbare Wahrscheinlichkeitsverteilungen mit Log-Wahrscheinlichkeit, Entropie, KL-Divergenz und Philox-geseedetem reparametrisiertem Sampling (`Normal::rsample`, `Dirichlet` über Marsaglia-Tsang-Gamma-Ziehungen).
- **`shannon_entropy`**, **`cross_entropy`**, **`kl_divergence`**, **`js_divergence`**, **`wasserstein_1d`**, **`mutual_information_2d`** (`crates/synop-math/src/probability/information.rs`): Numerisch stabilisierte informationstheoretische Funktionale mit Begrenzung von Nullwahrscheinlichkeitstermen ($0 \log 0 = 0$) und beschränkter Jensen-Shannon-Divergenz in $[0, \ln 2]$.

---

## Teil III: Exakte, Krylov-, randomisierte spektrale lineare Algebra & dünnbesetzte/räumliche Primitiven

Primäres Crate: `crates/synop-tensor/src/linalg/` und `crates/synop-tensor/src/sparse_spatial/`.

### 3.1 Exakte Zerlegungen, Matrixfunktionen & cuSOLVER-Laufzeitbindung

**Papierzitation**
- **N. J. Higham (SIAM J. Matrix Anal. Appl. 2005 / SIAM Review 2009)**, *"The Scaling and Squaring Method for the Matrix Exponential Revisited"*, *SIAM J. Matrix Anal. Appl.* 26(4):1179–1193 (2005).

**Mathematische Kernformulierung**
Higham (2005) berechnet $\exp(A)$ durch Skalierung $B = 2^{-s} A$ mit $s = \max(0, \lceil \log_2(\|A\|_1 / \theta_{13}) \rceil)$ und $\theta_{13} = 5.371920351148152$, wertet den diagonalen Padé-$[13/13]$-Approximanten $r_{13}(B) = (V - U)^{-1}(V + U)$ mit lediglich 6 Matrixmultiplikationen ($B_2 = B^2, B_4 = B_2^2, B_6 = B_2 B_4$) aus und führt anschließend $s$ wiederholte Quadrierungen $R \leftarrow R^2$ durch. Dies garantiert einen durch $u = 2^{-53}$ beschränkten Rückwärtsfehler in FP64 ohne Überskalierung.

**Objekt-für-Objekt-Aufschlüsselung**
- **`ExactDecompositionEngine`** (`crates/synop-tensor/src/linalg/exact/decompositions.rs` & `matrix_functions.rs`): Umfassende Suite für dichte lineare Algebra mit `cholesky` (SPD-Prüfung), `lu` (Spaltenpivotisierung), `qr` (Householder-Spiegelungen), `eigh` (zyklisches Jacobi / tridiagonales symmetrisches Eigenproblem), `svd` (zweiseitiges Jacobi / Golub-Kahan), `triangular_solve`, `solve`, `inv`, `pinv` (SVD-Moore-Penrose mit relativem Cutoff), `slogdet`, `det`, `matrix_norm`, `nuclear_norm`, `cond`, gebatchten Varianten (`batched_cholesky`, `batched_solve`, `batched_svd`, `batched_eigh`), **`matrix_exp`** (Higham 2005 Padé `[13/13]` mit exaktem `THETA_13 = 5.371920351148152`), **`matrix_sqrt_spd`** (spektrales $Q \Lambda^{1/2} Q^T$ mit Eigenwertbegrenzung) sowie **`newton_schulz_orthogonalize`** (Polarfaktor $X_{k+1} = \frac{1}{2} X_k (3I - X_k^T X_k)$).
- **`SvdResult`**, **`QrResult`**, **`EighResult`**, **`LuResult`** (`crates/synop-tensor/src/linalg/exact/decompositions.rs`): Typisierte Faktor-Container, die Dimensionsinvarianten und die Erhaltung von Pivot-Vorzeichen garantieren.
- **`LinalgBackend`**, **`LinalgBackendRegistry`**, **`CpuLinalgBackend`**, **`CudaLinalgBackend`**, **`CusolverDnVTable`**, **`CudaSolverHandle`** (`crates/synop-tensor/src/linalg/`): Erweiterbare Backend-Registry, die das reine Rust-FP64-`CpuLinalgBackend` mit dem `CudaLinalgBackend` koppelt, welches `libcusolver.so.11` erst zur Laufzeit über `synop_hal::pal::DynamicLib` (`dlopen`/`LoadLibrary`, null Kompilierzeit-Linkabhängigkeit auf `-lcusolver`) lädt und `cusolverDnHandle_t` für sicheres Freigeben in das RAII-Handle `CudaSolverHandle` kapselt.

---

### 3.2 Matrixfreie Krylov-Löser & geräteresidente NVRTC-Primitiven

**Papierzitationen**
- **M. R. Hestenes & E. Stiefel (1952)**, *"Methods of Conjugate Gradients for Solving Linear Systems"*, *Journal of Research of the National Bureau of Standards*, 49(6):409–436.
- **Y. Saad & M. H. Schultz (1986)**, *"GMRES: A Generalized Minimal Residual Algorithm for Solving Nonsymmetric Linear Systems"*, *SIAM J. Sci. Stat. Comput.*, 7(3):856–869.
- **C. Lanczos (1950)**, *"An Iteration Method for the Solution of the Eigenvalue Problem of Linear Differential and Integral Operators"*, *Journal of Research of the National Bureau of Standards*, 45(4):255–282.

**Mathematische Kernformulierung**
Für einen impliziten linearen Operator $A: \mathbb{R}^n \to \mathbb{R}^n$, der ausschließlich über Matrix-Vektor-Produkte $v \mapsto Av$ zugänglich ist, minimieren Krylov-Verfahren die Residuen über $\mathcal{K}_m(A, r_0) = \operatorname{span}\{r_0, A r_0, \dots, A^{m-1} r_0\}$:
- **CG / PCG**: Nutzt $A$-Konjugiertheit für SPD-Systeme ($A = A^T \succ 0$) mit $O(1)$-Vektorspeicher.
- **GMRES($m$)**: Konstruiert eine orthonormale Arnoldi-Basis $A V_m = V_{m+1} \bar{H}_m$ mittels **zweifachem modifiziertem Gram-Schmidt (MGS2)** für Immunität gegen Orthogonalitätsverlust und löst $\min_y \|\beta e_1 - \bar{H}_m y\|_2$ schrittweise über ebene Givens-Rotationen.
- **MINRES**: Reduziert symmetrische indefinite Systeme auf eine tridiagonale Lanczos-Rekurrenz, die durch inkrementelle Givens-QR-Faktorisierung gelöst wird.

**Objekt-für-Objekt-Aufschlüsselung**
- **`LinearOperator`**, **`DenseLinearOperator`** (`crates/synop-tensor/src/linalg/exact/krylov.rs`): Matrixfreie Operator-Abstraktion (`matvec`, `dim`), einheitlich implementiert durch `DenseLinearOperator`, dünnbesetztes `CsrMatrix` und den Autograd-Operator zweiter Ordnung `HvpLinearOperator`.
- **`KrylovIterativeSolver`** (`crates/synop-tensor/src/linalg/exact/krylov.rs`): Implementiert **`solve_cg`** (SPD), **`solve_pcg`** (vorkonditioniertes CG), **`solve_gmres`** (neu gestartetes GMRES mit doppelter MGS-Reorthogonalisierung + Givens-Rotationen), **`solve_bicgstab`** (nicht-symmetrisches stabilisiertes Bi-Conjugate-Gradient-Verfahren) und **`solve_minres`** (symmetrisch indefinites Lanczos + Givens) mit expliziten Residuumstoleranzen und Abbruchschutz.
- **`gpu_axpy_f32`**, **`gpu_axpby_f32`**, **`gpu_sub_f32`**, **`gpu_scale_copy_f32`**, **`gpu_lincomb3_f32`**, **`gpu_dot_f32`** (`crates/synop-tensor/src/linalg/gpu_krylov.rs`): NVRTC-kompilierte CUDA-Vektorkernel, die Krylov-Aktualisierungen vollständig im Geräte-VRAM ohne PCIe-Roundtrips ausführen; `gpu_dot_f32` realisiert eine Warp-Shuffle- und Shared-Memory-Baumreduktion in FP32-/FP64-Akkumulatoren.

---

### 3.3 Randomisierte spektrale lineare Algebra & stochastische Spurschätzung

**Papierzitationen**
- **N. Halko, P.-G. Martinsson & J. A. Tropp (SIAM Review 2011)**, *"Finding Structure with Randomness: Probabilistic Algorithms for Constructing Approximate Matrix Decompositions"*, `arXiv:0909.4061`, DOI `10.1137/090771806`.
- **M. F. Hutchinson (1990)**, *"A stochastic estimator of the trace of the influence matrix for Laplacian smoothing splines"*, *Communications in Statistics — Simulation and Computation*, 19(2):433–450.

**Mathematische Kernformulierungen**
- **Randomisierter Range Finder + Power-Subspace-Iteration (Halko et al., Algorithmus 4.4 / 5.1)**: Ziehe einen Gauß-Sketch $\Omega \in \mathbb{R}^{n \times (k + p)}$ ($p$ Oversampling-Vektoren), bilde $Y = (A A^T)^q A \Omega$ mit QR-Reorthonormalisierung in jedem Potenzschritt $q$ (zur Vermeidung von Singulärwert-Unterlauf), projiziere $B = Q^T A \in \mathbb{R}^{(k+p) \times n}$ und berechne die exakte SVD der kleinen Matrix $B = \tilde{U} \Sigma V^T \implies A \approx (Q \tilde{U}) \Sigma V^T$.
- **Hutchinson-Spurschätzer**: Für Rademacher-Vektoren $z_i \in \{-1, +1\}^n$ ($\mathbb{E}[z z^T] = I$ mit minimaler Varianz unter mittelwertfreien Sonden mit Einheitsvarianz) gilt $\operatorname{tr}(A) = \mathbb{E}[z^T A z] \approx \frac{1}{m} \sum_{i=1}^m z_i^T A z_i$.

**Objekt-für-Objekt-Aufschlüsselung**
- **`RandomizedSpectralEngine`** (`crates/synop-tensor/src/linalg/randomized.rs`): Deterministische, durch `PhiloxRng` geseedete randomisierte Spektral-Engine mit:
  - `randomized_svd`: Range Finder nach Halko-Martinsson-Tropp mit Potenziterationen + zwischenzeitlicher QR-Stabilisierung + abgeschnittener SVD.
  - `randomized_eigh`: Randomisierte symmetrische Eigenwertzerlegung mittels Rayleigh-Ritz-Projektion $H = Q^T A Q$.
  - `hutchinson_trace`: Matrixfreier stochastischer Rademacher-Spurschätzer, der direkt auf jedem `LinearOperator` arbeitet.

---

### 3.4 Dünnbesetzte Matrizen & räumliche / Scatter-Primitiven

**Objekt-für-Objekt-Aufschlüsselung**
- **`CooMatrix`**, **`CsrMatrix`**, **`CsrDeviceBuffers`** (`crates/synop-tensor/src/sparse_spatial/sparse.rs`): Container für dünnbesetzte lineare Algebra im Coordinate-(COO-) und Compressed-Sparse-Row-(CSR-)Format mit Koaleszierung/Deduplizierung, `spmm` (dünnbesetzt-dichte Matrixmultiplikation), `impl LinearOperator for CsrMatrix` (direkte Integration in `KrylovIterativeSolver`) sowie `CsrDeviceBuffers` für Zero-Copy-Uploads geräteresidenter dünnbesetzter Topologien auf die GPU.
- **`KnnResult`**, **`knn_search`**, **`radius_search`**, **`ScatterReduceOp`**, **`scatter_reduce`**, **`scatter_softmax`** (`crates/synop-tensor/src/sparse_spatial/spatial.rs`): Punktwolken- und geometrische Graphkonstruktion (`knn_search`, `radius_search`), gepaart mit numerisch stabilisierten segmentierten Scatter-Reduktionen (`Sum`, `Mean`, `Max`, `Min` sowie Log-Sum-Exp-stabilisiertem `scatter_softmax`), die das rechnerische Rückgrat aller GNN-Schichten in `synop-nn` bilden.

---

## Teil IV: Dual-Mode-Autograd, statischer SSA-Compiler, allgemeine DAG-Fusion, Gradient Checkpointing & Tiered JIT

Primäre Crates: `crates/synop-math/src/{tape,forward_dual}.rs` und `crates/synop-graph/src/` (`#![forbid(unsafe_code)]`).

### 4.1 Eager-Reverse-Mode-Tape, Forward-Mode-Taylor-Jets & implizite Differentiation

**Mathematische Kernformulierungen**
- **Reverse-Mode-VJP**: Zeichnet für $y = f(x)$ minimale Primal-Snapshots in einer linearen Arena-Tape-Struktur auf und propagiert Adjungierte $\bar{x} = J_f(x)^T \bar{y}$ in umgekehrter topologischer Reihenfolge in $O(1)$ Durchläufen pro skalarem Loss.
- **Forward-Mode-Dual-/Taylor-Jets beliebiger Ordnung**: Propagiert abgebrochene Polynome $x(\varepsilon) = \sum_{k=0}^K \frac{x^{(k)}}{k!} \varepsilon^k \pmod{\varepsilon^{K+1}}$ durch arithmetische Regeln und ermöglicht exakte Richtungsableitungen $D_v^k f(x)$, Jacobi-Vektor-Produkte (JVPs) sowie matrixfreie **Forward-over-Reverse-Hesse-Vektor-Produkte** $H(x) v = \nabla_x (\nabla_x f(x) \cdot v)$, ohne jemals $H \in \mathbb{R}^{n \times n}$ zu materialisieren.

**Objekt-für-Objekt-Aufschlüsselung**
- **`Tape`**, **`TrackedTensor`**, **`GradStore`**, **`NodeId`**, **`BoundaryVjpFn`** (`crates/synop-math/src/tape/mod.rs`): Eager-Reverse-Mode-Autograd-Arena, die kompakte `NodeId`-Kanten und benutzerdefinierte `BoundaryVjpFn`-Closures speichert (sodass implizite Schichten, SNN-Surrogate und verschmolzene CUDA-Kernel exakte analytische Rückwärtsregeln registrieren können, ohne das Op-Enum aufzublähen).
- **`DiffLevelId`**, **`ForwardDualGuard`**, **`DualTensor`**, **`jvp`**, **`kth_directional_derivative`**, **`HvpLinearOperator`** (`crates/synop-math/src/forward_dual.rs`):
  - `DiffLevelId`: 4-Byte-`NonZeroU32`-Störungs-Tag, das Perturbation Confusion über geschachtelte Differentiation höherer Ordnung hinweg verhindert.
  - `ForwardDualGuard`: 12-Byte-`#[repr(C)]`-, `!Send + !Sync`-RAII-Scope-Guard, der `MAX_NESTING_DEPTH = 32` für geschachtelte Forward-Mode-Ebenen im aufrufenden Thread erzwingt.
  - `DualTensor`: Abgebrochener Taylor-Jet beliebiger Ordnung mit Unterstützung für `jvp` und `kth_directional_derivative`.
  - `HvpLinearOperator`: Implementiert `synop_tensor::linalg::LinearOperator` und speist Hesse-Vektor-Produkte direkt in `KrylovIterativeSolver` (Newton-CG) sowie `RandomizedSpectralEngine` / `HessianSpectrumProbe` ein.

---

### 4.2 Statische SSA-IR, Gradient Checkpointing, allgemeine DAG-Fusion & Tiered JIT

**Papierzitation**
- **T. Chen, B. Xu, C. Zhang & C. Guestrin (2016)**, *"Training Deep Nets with Sublinear Memory Cost"*, `arXiv:1604.06174`.

**Mathematische & Compiler-Kernformulierung**
Standardmäßige Reverse-Mode-AD speichert alle Aktivierungen der $L$ Schichten ($O(L)$ Speicher). Die Partitionierung eines Berechnungsgraphen in $\sqrt{L}$ Checkpoint-Segmente verwirft interne Aktivierungen im Vorwärtsdurchlauf und rematerialisiert jedes Segment bei Bedarf im Rückwärtsdurchlauf, wodurch der Spitzenaktivierungsspeicher auf $O(\sqrt{L})$ zum Preis einer zusätzlichen Vorwärtsauswertung pro Segment sinkt. Entscheidend ist, dass jeder Pass für Common Subexpression Elimination (CSE) Rematerialisierungsgrenzen respektieren MUSS; das Zusammenführen eines neu berechneten Knotens mit dem ursprünglichen Vorwärtswert macht die Speichereinsparung stillschweigend zunichte.

**Objekt-für-Objekt-Aufschlüsselung**
- **`IrGraph`**, **`IrNode`**, **`IrOp`**, **`ValueId`**, **`NodeId`**, **`ValueMeta`**, **`GraphBuilder`**, **`GraphTracer`**, **`TracedTensor`** (`crates/synop-graph/src/ir.rs` & `tracer.rs`): Static-Single-Assignment-(SSA-)Graph-IR, bei der jeder `IrNode` `checkpoint_group: Option<u32>` und `remat_epoch: u32` trägt. `GraphTracer` und `TracedTensor` erfassen imperative Rust-/Python-Modell-Traces einschließlich `checkpoint`-Scopes direkt als kanonische SSA-Graphen.
- **`GradGraphResult`**, **`build_mse_backward_graph`**, **`build_ce_backward_graph`** (`crates/synop-graph/src/autodiff.rs`): Rückwärts-Differentiation auf Graphebene, die einen Vorwärts-`IrGraph` in einen gemeinsamen Vorwärts-+Rückwärts-SSA-Graphen mit automatischer Segment-Rematerialisierung transformiert (und neu berechneten Checkpoint-Segmenten frische `remat_epoch`-Werte zuweist).
- **`dce_pass`**, **`cse_pass`**, **`fusion_pass`**, **`general_fusion_pass`**, **`FusedRegionIr`**, **`FusedRegionKind`**, **`FusedMicroOp`**, **`FusionPolicy`**, **`GeneralFusionReport`**, **`optimize_graph`**, **`optimize_graph_general`**, **`PassReport`** (`crates/synop-graph/src/passes.rs` & `fusion/mod.rs`):
  - `cse_pass`: **Epochenbezogene** CSE (`(op, inputs, remat_epoch)`-Schlüssel), die garantiert, dass per Checkpoint rematerialisierte Knoten niemals unzulässig wieder mit Vorwärtsaktivierungen zusammengelegt werden.
  - `fusion_pass`: Musterfusion für kanonische Transformer-Motive (`FusedAddRmsNorm`, `FusedBiasAct`).
  - `general_fusion_pass`: Beliebige DAG-Multi-Op-Regionsfusion, die azyklische elementweise bzw. Reduktions-Teilgraphen in `FusedRegionIr` (`Elementwise1D`, `Elementwise2D`, `RowRmsNormFused`) absenkt, dargestellt als flache `FusedMicroOp`-Programme unter den Register- und Shared-Memory-Budgets der `FusionPolicy`.
- **`MemoryPlanner`**, **`MemoryPlan`**, **`SlotSpec`**, **`StorageLoc`** (`crates/synop-graph/src/passes.rs`): Statischer Puffer-Wiederverwendungsplaner auf Basis von Liveness-Intervallen, der disjunkte SSA-Lebensdauern gemeinsamen Geräte-/Host-Speicherslots (`StorageLoc`) zuweist und so die Spitzen-VRAM-Allokation bereits vor der Ausführung minimiert.
- **`GraphExecutor`**, **`PointsToAliasDb`**, **`GuardKey7Layer`**, **`SymbolicGuardCache`**, **`SynopModelContainer`** (`crates/synop-graph/src/`):
  - `GraphExecutor`: Zeichnet gesamte statische Teilgraphen als einzelne CUDA Graphs (`CUgraphExec`) auf und spielt sie wieder ab, wodurch Host-Launch-Overhead entfällt.
  - `PointsToAliasDb`: Statische Alias-Analyse zur Verhinderung unsicherer In-Place-Pufferwiederverwendung.
  - `GuardKey7Layer` & `SymbolicGuardCache`: 7-dimensionaler Spezialisierungs-Guard (Shape-Signatur, Strides, DType, Device, Layout, Aliasing, symbolische Nebenbedingungen), der kompilierte Artefakte ohne Fehltreffer zwischenspeichert.
  - `SynopModelContainer`: Binärer AOT-Paketcontainer (`SYNPAOT3`-Magic-Header), der serialisierte IR, Speicherpläne und kompilierte Gerätebinärdateien für ein Deployment ohne Compiler-Overhead bündelt.
- **`SymEngine`**, **`SymVarId`**, **`SymExpr`**, **`SymConstraint`**, **`SymbolicJitExecutor`** (`crates/synop-graph/src/`): Symbolische Ganzzahlalgebra-Engine (`SymVarId` / `SymExpr` / `SymConstraint`), die dynamische Batch-/Sequenzdimensionen ohne Neukompilierung je Shape ermöglicht.
- **`TieredJitEngine`**, **`JitTier`**, **`LoopedGraphRunner`**, **`CpuJitKernelCache`**, **`emit_x86_64_avx2_kernel`**, **`CodegenRegistry`**, **`CodegenTarget`**, **`verify_spirv_binary`** (`crates/synop-graph/src/tiered_jit.rs`): Mehrstufige Kompilierungspipeline, die heiße Graphen von der Eager-Interpretation über symbolische fusionierte Ausführung bis hin zu nativer Codegenerierung (`emit_x86_64_avx2_kernel` auf x86-64-CPUs, CUDA-NVRTC-PTX sowie über `verify_spirv_binary` validierte SPIR-V-Binärdateien) eskaliert, ergänzt um `LoopedGraphRunner` für Graph-Replay bei rekurrenten Looped-Modellen fester Tiefe.

---

## Teil V: Geräteresidente & ausgelagerte Optimierer, Sicherheits-Gates & Lernraten-Scheduler

Primäres Crate: `crates/synop-math/src/optim/` und `crates/synop-math/src/scheduler.rs`.

### 5.1 Zentrale Optimierer erster Ordnung, adaptive, orthogonalisierte & Optimierer zweiter Ordnung

**Papierzitationen**
- **I. Loshchilov & F. Hutter (ICLR 2019)**, *"Decoupled Weight Decay Regularization"*, `arXiv:1711.05101`.
- **K. Jordan et al. (2024) & J. Liu, J. Su, X. Yao et al. (Moonshot AI, 2025)**, *"Muon is Scalable for LLM Training"*, `arXiv:2502.16982`.
- **X. Chen, C. Liang, D. Huang, E. Real, K. Wang, Y. Liu, H. Pham, X. Dong, T. Luong, C.-J. Hsieh, Y. Lu & Q. V. Le (NeurIPS 2023)**, *"Symbolic Discovery of Optimization Algorithms"* (Lion), `arXiv:2302.06675`.
- **N. Shazeer & M. Stern (ICML 2018)**, *"Adafactor: Adaptive Learning Rates with Sublinear Memory Cost"*, `arXiv:1804.04235`.
- **D. C. Liu & J. Nocedal (1989)**, *"On the limited memory BFGS method for large scale optimization"*, *Mathematical Programming*, 45:503–528.
- **P. Foret, A. Kleiner, H. Mobahi & B. Neyshabur (ICLR 2021)**, *"Sharpness-Aware Minimization for Efficiently Improving Generalization"* (SAM), `arXiv:2010.01412`.
- **J. Kwon, J. Kim, H. Park & I. K. Choi (ICML 2021)**, *"ASAM: Adaptive Sharpness-Aware Minimization for Scale-Invariant Learning of Deep Neural Networks"*, `arXiv:2102.11600`.
- **J. Ren, S. Rajbhandari, R. Yazdani Aminabadi, O. Ruwase, S. Yang, M. Zhang, D. Li & Y. He (USENIX ATC 2021)**, *"ZeRO-Offload: Democratizing Billion-Scale Model Training"*, `arXiv:2101.06840`.
- *Positionierung zur Vergleichsliteratur (keine eigene alleinstehende Struktur)*: **V. Gupta, T. Koren & Y. Singer (ICML 2018)**, *"Shampoo: Preconditioned Stochastic Tensor Optimization"*, `arXiv:1802.09568`; **N. Vyas et al. (ICLR 2025)**, *"SOAP: Improving and Stabilizing Shampoo using Adam"*, `arXiv:2409.11321`; **A. Defazio et al. (NeurIPS 2024)**, *"The Road Less Scheduled"* (Schedule-Free), `arXiv:2405.15682`.

**Mathematische Kernformulierungen**
- **AdamW (Loshchilov & Hutter 2019)**: Entkoppelt Weight Decay von der adaptiven Vorkonditionierung:
$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \quad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2, \quad \theta_t = (1 - \eta \lambda)\theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}.
$$
- **Muon + quintisches Newton-Schulz & Moonshot-RMS-Skalierung (Jordan 2024; Liu et al. 2025)**: Orthogonalisiert das Momentum von 2D-Hidden-Matrizen $B_t = \mu B_{t-1} + g_t$ in Richtung seines Polarfaktors $U V^T$ mittels 5 quintischer Iterationen:
$$
X_0 = \frac{B_t}{\|B_t\|_F + \varepsilon}, \quad X_{k+1} = a X_k + b (X_k X_k^T) X_k + c (X_k X_k^T)^2 X_k
$$
mit optimalen Steigungskoeffizienten $(a, b, c) = (3.4445, -4.7750, 2.0315)$, gefolgt von entkoppeltem Weight Decay und Moonshot-/Kimi-Seitenverhältnis-RMS-Abgleich $\eta_{\text{eff}} = \eta \cdot 0.2 \sqrt{\max(m, n)}$, sodass Hyperparameter-Transfer über Breiten- und Tiefenskalierung hinweg erhalten bleibt (1D- und Embedding-Parameter werden an AdamW weitergeleitet).
- **Lion (Chen et al. 2023)**: Vorzeichen-Update mit einfachem Momentum, das den Speicherbedarf des Optimiererzustands halbiert: $u_t = \operatorname{sign}(\beta_1 m_{t-1} + (1 - \beta_1) g_t)$, $m_t = \beta_2 m_{t-1} + (1 - \beta_2) g_t$, $\theta_t = (1 - \eta \lambda)\theta_{t-1} - \eta u_t$.
- **Adafactor (Shazeer & Stern 2018)**: Ersetzt die $O(mn)$-Matrix der zweiten Momente $V$ durch Rang-1-Zeilen-/Spaltenfaktorvektoren $R \in \mathbb{R}^m, C \in \mathbb{R}^n$: $\hat{V}_{ij} = R_i C_j / (\mathbf{1}^T R)$, reduziert den Zustandsspeicher auf $O(m + n)$ und ergänzt Update-RMS-Clipping.
- **SAM / ASAM (Foret et al. 2021; Kwon et al. 2021)**: Löst das Minimax-Schärfeziel $\min_\theta \max_{\|\epsilon\|_2 \le \rho} \mathcal{L}(\theta + \epsilon)$ über eine zweistufige Störung $\epsilon = \rho \frac{T_\theta^2 \nabla \mathcal{L}(\theta)}{\|T_\theta \nabla \mathcal{L}(\theta)\|_2}$ ($T_\theta = I$ für SAM, $T_\theta = \operatorname{diag}(|\theta|)$ für skaleninvariantes ASAM).
- **L-BFGS (Liu & Nocedal 1989)**: Zweischleifen-Rekursion zur Rekonstruktion von $H_k \nabla f_k$ aus den letzten $m$ Krümmungspaaren $(s_i, y_i)$ mit Armijo-Backtracking-Liniensuche und Krümmungsschutz $s_i^T y_i > 0$.

**Objekt-für-Objekt-Aufschlüsselung**
- **`Optimizer`**, **`ParamGroup`**, **`OptimizerStateDict`** (`crates/synop-math/src/optim/mod.rs`): Einheitliches Trait mit `step`, **`step_verified(&mut self, verified: VerifiedGrads<'_>)`**, gruppenindividuellen Hyperparameter-Überschreibungen (`ParamGroup`) und checkpointfähigem `OptimizerStateDict`.
- **`Sgd`**, **`Adam`**, **`AdamW`**, **`Rmsprop`**, **`Adagrad`**, **`Adadelta`**, **`NAdam`**, **`RAdam`** (`crates/synop-math/src/optim/sgd_adam.rs`): Vollständige Familie klassischer und rektifizierter adaptiver Optimierer erster Ordnung (inklusive Nesterov-Momentum für `Sgd`, AMSGrad-Max-Second-Moment-Guard für `Adam`/`AdamW` sowie Varianzrektifizierungsterm $\rho_t$ in `RAdam`).
- **`Lion`**, **`Adafactor`**, **`Muon`**, **`muon_newton_schulz_5`**, **`Lbfgs`** (`crates/synop-math/src/optim/second_order_muon.rs`):
  - `Lion`: Vorzeichenbasierter Einzel-Momentum-Optimierer.
  - `Adafactor`: Sublinear faktorisierter Schätzer für zweite Momente mit RMS-Clipping und relativer Schrittweitenbestimmung.
  - `Muon` & `muon_newton_schulz_5`: 5-stufiger quintischer Newton-Schulz-Orthogonalisierer (`a = 3.4445`, `b = -4.7750`, `c = 2.0315`) mit Transpositionsbehandlung für hochformatige Matrizen ($m > n$), Epsilon-Schutz bei der Frobenius-Normierung und Moonshot-/Kimi-Seitenverhältnis-RMS-Skalierung.
  - `Lbfgs`: Historienbegrenzter Quasi-Newton-Löser mit Zweischleifen-Rekursion und Armijo-Liniensuche.
- **`Sam`** (`crates/synop-math/src/optim/sam.rs`): Umschließt jeden beliebigen Basisoptimierer zur Ausführung von `first_step` (Aufstiegsstörung) und `second_step` (Abstiegs-Update aus dem gestörten Gradienten) und unterstützt sowohl euklidisches `SAM` als auch parameterskaliertes `ASAM`.
- **`AsyncGradOffloader`**, **`OffloadOptimizerKind`** (`crates/synop-math/src/optim/offload.rs`): Von ZeRO-Offload inspirierte heterogene CPU-Optimierer-Engine für 7 ausgelagerte Optimierervarianten (`Sgd`, `Adam`, `AdamW`, `Rmsprop`, `Lion`, `Adafactor`, `Muon`) über 2-Slot-Ping-Pong-Page-Locked-Hostspeicher (`cuMemHostAlloc` über den `synop-hal`-PAL), die PCIe-D2H-Gradientenkopien mit GPU-Rückwärtsdurchläufen überlappt.
- **Architektonische Positionierung zu Shampoo / SOAP / Schedule-Free**: SynOP liefert keine separaten alleinstehenden Strukturen `Shampoo`, `Soap` oder `ScheduleFree` aus. Stattdessen wird matrixvorkonditionierte Optimierung mit deutlich geringerem Speicher- und Rechenaufwand über `Muon` (Newton-Schulz-Polarorthogonalisierung ohne Kronecker-Wurzelinversion) und `Lbfgs` bereitgestellt, schärfereduzierte Generalisierung durch `Sam` (SAM/ASAM) abgedeckt und adaptive bzw. metrikgetriebene Lernratensteuerung über `ReduceLROnPlateau` zusammen mit den 8 geschlossenen `LrScheduler`-Implementierungen unten realisiert.

---

### 5.2 Gradienten-Sicherheits-Gates, dynamisches Loss Scaling & Lernraten-Scheduler

**Objekt-für-Objekt-Aufschlüsselung**
- **`VerifiedGrads<'a>`** (`crates/synop-math/src/optim/grad_utils.rs`): Affines Kompilierzeit-Beweistoken, das erst erzeugt wird, nachdem eine verschmolzene Ein-Pass-Endlichkeits- und L2-Norm-Prüfung auf allen Parametergradienten bestanden wurde (und `DeviceNumericStatus == 0` gilt). `Optimizer::step_verified` konsumiert `VerifiedGrads<'a>`, wodurch es zu einem Kompilierzeitfehler wird, Momentpuffer des Optimierers (`m`, `v`) mit unverifizierten oder `NaN`/`Inf`-Gradienten zu korrumpieren.
- **`GradScaler`**, **`clip_grad_norm_`**, **`GradAccumulator`** (`crates/synop-math/src/optim/grad_utils.rs`): Dynamisches Loss Scaling für FP16-Mixed-Precision-Training (automatisches Zurückfahren der Skala bei Überlauf + Wachstumsintervall), verschmolzenes globales L2-Gradienten-Clipping und Micro-Batch-Gradientenakkumulation.
- **`LrScheduler`**, **`CosineWarmupScheduler`**, **`StepLR`**, **`MultiStepLR`**, **`ExponentialLR`**, **`LinearLR`**, **`PolynomialLR`**, **`OneCycleLR`**, **`CosineAnnealingWarmRestarts`**, **`ReduceLROnPlateau`** (`crates/synop-math/src/scheduler.rs`): Vollständige deterministische Scheduler-Suite mit zustandslosen Schritt-zu-LR-Funktionen (`CosineWarmupScheduler`, `OneCycleLR`, SGDR `CosineAnnealingWarmRestarts`, polynomialer/linearer/stufenweiser Abfall) sowie metrikreaktivem `ReduceLROnPlateau`.

---

## Teil VI: Verteilte Parallelität, DeviceMesh, DTensor, FSDP2/HSDP & N-D-LLM-Kollektive

Primäres Crate: `crates/synop-dist/src/`.

### 6.1 Zur Laufzeit geladene NCCL-2.x-ABI, DeviceMesh & DTensor

**Papierzitationen**
- **S. Rajbhandari, J. Rasley, O. Ruwase & Y. He (SC20)**, *"ZeRO: Memory Optimizations Toward Training Trillion Parameter Models"*, `arXiv:1910.02054`.
- **Y. Zhao, A. Gu, R. Varma, L. Luo, C.-C. Huang, M. Xu, L. Wright, H. Shojanazeri, M. Ott, S. Shleifer, A. Desmaison, C. Balioglu, P. Damania, B. Nguyen, G. Chauhan, Y. Hao, A. Mathews & S. Li (PVLDB 2023)**, *"PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel"*, `arXiv:2304.11277`.

**Systemische Kernformulierung**
ZeRO partitioniert die drei dominierenden Trainingsspeicherkomponenten über $N_d$ datenparallele Ranks — Optimiererzustände ($P_{\text{os}}$, ZeRO-1), Gradienten ($P_g$, ZeRO-2) und Parameter ($P_p$, ZeRO-3) — und senkt den persistenten Speicher pro Rank von $(2 + 2 + 12)\Psi = 16\Psi$ Bytes (Mixed-Precision-AdamW) auf $16\Psi / N_d$. FSDP2 verfeinert ZeRO-3, indem jeder Parameter nativ als parameterweiser `DTensor` entlang dim-0 über ein 1D- (`[shard]`) oder 2D-HSDP- (`[replicate, shard]`) `DeviceMesh` geshardet gespeichert wird und dedizierte asynchrone Kollektiv-Streams sowie Event-Waits (`cuStreamWaitEvent`) eingesetzt werden, sodass vorausschauendes `AllGather`-Prefetching und nachlaufendes `ReduceScatter` die Berechnung ganz ohne Host-CPU-Stalls überlappen.

**Objekt-für-Objekt-Aufschlüsselung**
- **`NcclApiVTable`**, **`NcclUniqueId`**, **`NcclDataType`**, **`NcclRedOp`** (`crates/synop-dist/src/nccl_sys.rs`): Reine Rust-Laufzeitbindung an `libnccl.so.2` über `synop_hal::pal::DynamicLib` (null Kompilierzeit-Linkabhängigkeit auf `-lnccl`, sicheres Freigeben nach RFC 1857). Löst NCCL-2.x-Symbole einschließlich `ncclCommSplit` (Sub-Kommunikatoren pro Mesh-Achse) sowie NCCL-2.24+-FP8-Datentypen (`Float8e4m3`, `Float8e5m2`) auf, während `NcclDataType::for_raw_transfer` nicht-reduzierende FP8-Kollektive (`AllGather`, `Broadcast`, `AllToAll`) transparent auf 1-Byte-`Uint8` abbildet, sodass FP8-Gewichtsübertragungen sowohl auf SM80/SM89 Ada als auch auf SM90/SM100/SM120 nahtlos funktionieren.
- **`CollectiveBackend`**, **`NcclCollectiveBackend`**, **`InProcessCollectiveBackend`**, **`NcclSpmdCommunicator`**, **`CommStreamPool`**, **`CommWorkHandle`**, **`ReduceOp`** (`crates/synop-dist/src/backend/`): Einheitliches Kollektiv-Trait für `all_reduce`, `all_gather`, `all_gather_coalesced`, `reduce_scatter`, `all_to_all` sowie Punkt-zu-Punkt-`send`/`recv` über echtes Multi-GPU-NCCL (`NcclCollectiveBackend`) und deterministische Single-Host-/Multi-Thread-Tests (`InProcessCollectiveBackend`). `CommStreamPool` isoliert `AllGather` und `ReduceScatter` auf separate nicht-blockierende CUDA-Streams; `CommWorkHandle` verfolgt Geräte-Events und hält Staging-Puffer bis zum GPU-Abschluss lebendig, ohne die Host-CPU zu blockieren.
- **`DeviceMesh`**, **`init_device_mesh`**, **`MeshAxisGroup`** (`crates/synop-dist/src/mesh.rs`): N-dimensionale Prozessgruppentopologie (z. B. `[dp_replicate, dp_shard, cp, tp]` oder `[pp, dp, ep]`), die orthogonale Achsen-Subkommunikatoren via `ncclCommSplit` erzeugt und `.submesh(...)`-Slicing unterstützt.
- **`DTensor`**, **`DTensorSpec`**, **`Placement`**, **`distribute_tensor`** (`crates/synop-dist/src/dtensor.rs`): Verteilter Tensor, der einen lokalen Geräte-Shard mit `DTensorSpec`-Platzierungen (`Placement::Shard(dim)`, `Placement::Replicate`, `Placement::Partial(ReduceOp)`) sowie automatischer Umverteilung (`AllGather`, `ReduceScatter`, `AllReduce`, `AllToAll`) über Mesh-Achsen hinweg koppelt.

---

### 6.2 FSDP1, FSDP2 & 2D Hybrid Sharded Data Parallel (HSDP)

**Objekt-für-Objekt-Aufschlüsselung**
- **`FsdpShardedParam`** (`crates/synop-dist/src/fsdp.rs`): 1D-ZeRO-3-Parameter-Shard-Primitiv mit Lebenszyklusverwaltung für Unshard/Reshard.
- **`fully_shard`**, **`FullyShardedModel`**, **`FullyShardConfig`**, **`Fsdp2UnitState`**, **`MixedPrecisionPolicy`**, **`ReshardAfterForwardPolicy`**, **`CpuOffloadPolicy`**, **`ShardableUnit`**, **`MlpBlockUnit`**, **`Fsdp2StepTelemetry`** (`crates/synop-dist/src/fsdp2/`):
  - `FullyShardedModel`: Root-Orchestrator für FSDP2 / 2D-HSDP, der ein 1D- (`[shard]`) oder 2D- (`[replicate, shard]`) `DeviceMesh` akzeptiert. Führt `forward_backward_step` mit vorausschauendem `prefetch_depth`-asynchronem `AllGather`, koalesziertem Parameter-Bucketing (`coalesce_all_gather`), geräteseitiger Stream-Event-Synchronisation (`wait_on_compute`) und D2D-Tail-Trimming (`trim_and_shape_on_stream`) aus.
  - `ReshardAfterForwardPolicy`: Schaltet sauber zwischen ZeRO-3 (`Always`, unmittelbare Freigabe ungeshardeter Gewichte direkt nach dem Vorwärtsdurchlauf) und ZeRO-2 (`Never`, Beibehaltung ungeshardeter Gewichte zum Überspringen von Rückwärts-`AllGather`s) um.
  - `MixedPrecisionPolicy`: Konfiguriert `param_dtype`, `reduce_dtype` und `output_dtype` unabhängig voneinander.
  - `CpuOffloadPolicy`: Schaltet zwischen persistenter Geräte-VRAM-Speicherung und gepinnter Host-Auslagerung um (`permanent_device_bytes_per_rank` vs. `permanent_host_offload_bytes_per_rank`).
  - `Fsdp2StepTelemetry`: Meldet exakte permanente Bytes pro Rank, transiente Spitzen-Bytes im ungeshardeten Zustand, Anzahl koaleszierter Buckets, unter ZeRO-2 übersprungene AllGathers sowie das Verifikationsflag für null Host-Kopien.

---

### 6.3 5D- & Next-Gen-LLM-Parallelität (TP, PP, Zero-Bubble, DualPipe, CP, Ring/Ulysses, MoE EP)

**Papierzitationen**
- **M. Shoeybi, M. Patwary, R. Puri, P. LeGresley, J. Casper & B. Catanzaro (NVIDIA, 2019)**, *"Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism"*, `arXiv:1909.08053`.
- **D. Narayanan, M. Shoeybi, J. Casper, P. LeGresley et al. (SC21)**, *"Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM"*, `arXiv:2104.04473`.
- **H. Liu, M. Zaharia & P. Abbeel (ICLR 2024)**, *"Ring Attention with Blockwise Transformers for Near-Infinite Context"*, `arXiv:2310.01889`.
- **S. A. Jacobs, M. Tanaka, C. Zhang, M. Zhang, S. L. Song, S. Rajbhandari & Y. He (Microsoft, 2023)**, *"DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models"*, `arXiv:2309.14509`.
- **J. Fang & S. Zhao (Tencent, 2024)**, *"USP: A Unified Sequence Parallelism Approach for Long Context Generative AI"*, `arXiv:2405.07719`.
- **P. Qi, X. Wan, G. Huang & M. Lin (ICLR 2024)**, *"Zero Bubble Pipeline Parallelism"*, `arXiv:2401.10241`.
- **DeepSeek-AI (2024)**, *"DeepSeek-V3 Technical Report"* (DualPipe), `arXiv:2412.19437`.

**Systemische Kernformulierungen**
- **Megatron-LM-Tensor-Parallelism**: Paart eine spaltenparallele Linearschicht ($Y = [X A_1, X A_2]$, null Vorwärtskommunikation, Rückwärts-`AllReduce`) mit einer zeilenparallelen Linearschicht ($Z = \sum_r Y_r B_r$, ein einziges Vorwärts-`AllReduce`, null Rückwärtskommunikation), sodass pro MLP-/Attention-Block nur 2 `AllReduce`-Operationen anfallen.
- **Ring Attention vs. DeepSpeed-Ulysses vs. USP**: Ring Attention shardet Sequenztokens über $P_{\text{ring}}$ Ranks und lässt K/V-Blöcke per Peer-to-Peer-Ring-`send`/`recv` überlappt mit Online-Softmax-FlashAttention zirkulieren (bei kausalen Masken lastbalanciert durch Zig-Zag-Token-Permutation). Ulysses führt ein Head-zu-Sequenz-`AllToAll` aus (erfordert $P_{\text{ulysses}} \le H_{\text{kv}}$). USP (`HybridUlyssesRingCp`) kombiniert einen inneren Intra-Node-NVLink-Ulysses-Ring mit einer äußeren Inter-Node-Ring-Attention-Achse.
- **Zero-Bubble- & DualPipe-Pipeline-Parallelität**: Spaltet den Rückwärtsdurchlauf $B$ in den Aktivierungsgradienten $B_x$ (auf dem kritischen Pfad) und den Gewichtsgradienten $W$ (einplanbar in freie Pipeline-Slots), wodurch der Bubble-Anteil von $\frac{p-1}{m + p - 1}$ (1F1B) gegen null gedrückt wird (`ZB-H1`/`ZB-H2`/`ZB-V`), während DualPipe bidirektionale Micro-Batch-Ströme von beiden Enden ausführt und Vorwärts-/Rückwärtsberechnung mit knotenübergreifendem MoE-`AllToAll`-Dispatch überlappt.

**Objekt-für-Objekt-Aufschlüsselung**
- **`DdpGroup`** (`crates/synop-dist/src/parallel/mod.rs`): Klassischer gebucketeter Distributed-Data-Parallel-Wrapper für Gradienten-`AllReduce`.
- **`ColwiseParallelLinear`**, **`RowwiseParallelLinear`**, **`TensorParallelMlp`**, **`AsyncTensorParallelLinear`** (`crates/synop-dist/src/parallel/tp.rs` & `llm_parallel/mod.rs`): Spalten-/zeilengeshardete Linearschichten nach Megatron-LM, gekoppeltes `TensorParallelMlp` sowie kachelüberlapptes `AsyncTensorParallelLinear`, das GEMM-Slices mit `AllGather`/`ReduceScatter` überlappt.
- **`RingAttentionCp`**, **`ZigZagRingAttentionCp`**, **`UlyssesAllToAllCp`**, **`HybridUlyssesRingCp`**, **`MagiSparseCpEngine`** (`crates/synop-dist/src/parallel/cp.rs` & `llm_parallel/mod.rs`): Vollständige Context-Parallelism-Suite bestehend aus Standard-Ring-Attention, kausal lastbalancierter Zig-Zag-Ring-Attention, DeepSpeed-Ulysses-`AllToAll`, USP-2D-Hybrid-Ulysses-Ring sowie dünnbesetztem Ultra-Long-Context-Dispatch (`MagiSparseCpEngine`).
- **`PipelineSchedule1F1B`**, **`PipelineAction`**, **`Interleaved1F1BSchedule`**, **`ZeroBubblePpSchedule`**, **`ZeroBubbleVariant`**, **`DualPipeSchedule`** (`crates/synop-dist/src/parallel/pp.rs` & `llm_parallel/mod.rs`): Deterministische Schedule-Zustandsmaschinen, die geordnete `PipelineAction`-Sequenzen für Standard-1F1B, Megatron-Interleaved-1F1B (virtuelle Stufen), Zero Bubble (`B`/`W`-Split-Varianten) und DeepSeek-V3s bidirektionales `DualPipeSchedule` erzeugen.
- **`MoEAllToAllDispatcher`**, **`LatentMoEAllToAllDispatcher`**, **`DpAttnEpFfnRouter`** (`crates/synop-dist/src/parallel/ep.rs` & `llm_parallel/mod.rs`): Kapazitätsbewusste Token-zu-Experte-`AllToAll`-Dispatch-/Combine-Engines, komprimiert-latentes MoE-Routing (`LatentMoEAllToAllDispatcher`) sowie entkoppeltes Routing aus datenparalleler Attention und expertenparallelem FFN (`DpAttnEpFfnRouter`).
- **`PdDisaggregationCoordinator`**, **`AutoShardingPropagator`**, **`DistriFusionPatchCache`**, **`SpatialHaloExchange`** (`crates/synop-dist/src/llm_parallel/mod.rs`): Serving-Koordinator für Prefill-Decode-KV-Transfers, automatische DTensor-Platzierungspropagation (`AutoShardingPropagator`), versetztes Patch-Parallel-Diffusions-Caching (`DistriFusionPatchCache`) sowie räumlicher Multi-GPU-Rand-Halo-Austausch (`SpatialHaloExchange`) für 2D-/3D-PDEs und hochauflösende Vision-Aufgaben.

---

## Teil VII: Graph-, Spiking-/neuromorphe, wissenschaftliche ML-Module & Gewichtsinitialisierung

Primäre Crates: `crates/synop-nn/src/{domains,gnn,snn,scientific,init}.rs` und `crates/synop-math/src/implicit.rs`.

### 7.1 Graph Neural Networks (GNNs) & Graph Transformers

**Papierzitationen**
- **T. N. Kipf & M. Welling (ICLR 2017)**, *"Semi-Supervised Classification with Graph Convolutional Networks"*, `arXiv:1609.02907`.
- **P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò & Y. Bengio (ICLR 2018)**, *"Graph Attention Networks"*, `arXiv:1710.10903`.
- **S. Brody, U. Alon & E. Yahav (ICLR 2022)**, *"How Attentive are Graph Attention Networks?"* (GATv2), `arXiv:2105.14491`.
- **W. L. Hamilton, R. Ying & J. Leskovec (NeurIPS 2017)**, *"Inductive Representation Learning on Large Graphs"* (GraphSAGE), `arXiv:1706.02216`.
- **K. Xu, W. Hu, J. Leskovec & S. Jegelka (ICLR 2019)**, *"How Powerful are Graph Neural Networks?"* (GIN), `arXiv:1810.00826`.
- **J. Gilmer, S. S. Schoenholz, P. F. Riley, O. Vinyals & G. E. Dahl (ICML 2017)**, *"Neural Message Passing for Quantum Chemistry"* (MPNN), `arXiv:1704.01212`.
- **M. Schlichtkrull, T. N. Kipf, P. Bloem, R. van den Berg, I. Titov & M. Welling (ESWC 2018)**, *"Modeling Relational Data with Graph Convolutional Networks"* (R-GCN), `arXiv:1703.06103`.
- **L. Rampášek, M. Galkin, V. P. Dwivedi, A. T. Luu, G. Wolf & D. Beaini (NeurIPS 2022)**, *"Recipe for a General, Powerful, Scalable Graph Transformer"* (GraphGPS), `arXiv:2205.12454`.

**Mathematische Kernformulierungen**
- **GCN (Kipf & Welling 2017)**: Renormierte symmetrische Laplace-Propagation $H^{(l+1)} = \sigma(\tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2} H^{(l)} W^{(l)})$ mit $\tilde{A} = A + I_N$.
- **GAT -> GATv2 (Veličković et al. 2018; Brody et al. 2022)**: Behebt den statischen Attention-Kollaps von GAT, indem die LeakyReLU-Nichtlinearität *vor* das Skalarprodukt mit dem Attention-Vektor verschoben wird: $e(h_i, h_j) = a^T \operatorname{LeakyReLU}(W_l h_i + W_r h_j)$, gefolgt von Nachbarschafts-`scatter_softmax`.
- **GraphSAGE (Hamilton et al. 2017)**: Induktive Nachbarschaftsaggregation $h_v^{(k)} = \sigma(W \cdot [h_v^{(k-1)} \,\|\, \operatorname{AGG}(\{h_u^{(k-1)} : u \in \mathcal{N}(v)\})])$ mit L2-Normierung.
- **GIN (Xu et al. 2019)**: Beweisbar 1-WL-maximal diskriminatives injektives Multimengen-Update $h_v^{(k)} = \operatorname{MLP}^{(k)}\!\left((1 + \varepsilon^{(k)}) h_v^{(k-1)} + \sum_{u \in \mathcal{N}(v)} h_u^{(k-1)}\right)$.
- **MPNN (Gilmer et al. 2017)**: Kantenkonditioniertes Message Passing $m_v = \sum_{u \in \mathcal{N}(v)} M(h_v, h_u, e_{uv})$, $h_v' = U(h_v, m_v)$.
- **R-GCN (Schlichtkrull et al. 2018)**: Relationstypisierte Aggregation mit Basiszerlegung $W_r = \sum_{b=1}^B a_{rb} V_b$ zur Begrenzung des Parameterwachstums auf multirelationalen Wissensgraphen.
- **GraphGPS (Rampášek et al. 2022)**: Paralleles lokales MPNN + globale Multi-Head-Self-Attention mit Residualfusion und Positionskodierungen.

**Objekt-für-Objekt-Aufschlüsselung**
- **`GcnConv`** (`crates/synop-nn/src/domains.rs`): Symmetrisch gradnormierte GCN-Schicht mit Selbstschleifen-Einfügung und Nullgrad-Schutz ($\tilde{d}_i^{-1/2} = 0$ für $\tilde{d}_i = 0$).
- **`GraphBatch`** (`crates/synop-nn/src/gnn.rs`): Gebatchter dünnbesetzter Graph-Container für Knotenmerkmale, COO-Kantenindex `(src, dst)`, optionale Kantenattribute/Relations-IDs sowie Segmentindizes der Graphzugehörigkeit.
- **`GatV2Conv`** (`crates/synop-nn/src/gnn.rs`): Dynamische Multi-Head-Graph-Attention gemäß Brody et al. (ICLR 2022) auf Basis stabilisierten `scatter_softmax`.
- **`GraphSageConv`** (`crates/synop-nn/src/gnn.rs`): Induktiver Mean-/Max-Nachbarschaftsaggregator mit konkatenierten Selbst- und Nachbarprojektionen.
- **`GinConv`** (`crates/synop-nn/src/gnn.rs`): Graph-Isomorphism-Network-Schicht mit lernbarem $\varepsilon$, Summenaggregation und nachgeschaltetem 2-Schicht-MLP.
- **`MpnnEdgeConv`** (`crates/synop-nn/src/gnn.rs`): Allgemeiner kantenmerkmalsbasierter Message-Passing-Block, der `edge_mlp([h_src, h_dst, e_uv])` über `scatter_reduce` aggregiert.
- **`RGcnConv`** (`crates/synop-nn/src/gnn.rs`): Multirelationale Graphfaltung mit relationsindividueller Gradnormierung und optionalem Basis-Weight-Sharing.
- **`GlobalGraphPool`** (`crates/synop-nn/src/gnn.rs`): Readout auf Graphebene (`Sum`, `Mean`, `Max`), das Knoten-Embeddings je Graphsegment zusammenfasst.
- **`GraphTransformerGpsBlock`** (`crates/synop-nn/src/gnn.rs`): Hybrider GraphGPS-Block, der parallel einen lokalen GNN-Zweig und einen globalen Transformer-Attention-Zweig mit Pre-Norm-Residualverbindungen und FFN ausführt.

---

### 7.2 Spiking & neuromorphe neuronale Netze (SNNs)

**Papierzitationen**
- **E. O. Neftci, H. Mostafa & F. Zenke (IEEE SPM 2019)**, *"Surrogate Gradient Learning in Spiking Neural Networks"*, `arXiv:1901.09948`.
- **W. Fang, Z. Yu, Y. Chen, T. Masquelier, T. Huang & Y. Tian (ICCV 2021)**, *"Incorporating Learnable Membrane Time Constant to Enhance Learning of Spiking Neural Networks"* (PLIF), `arXiv:2007.05785`.
- **G. Bellec, D. Salaj, A. Subramoney, R. Legenstein & W. Maass (NeurIPS 2018)**, *"Long short-term memory and learning-to-learn in networks of spiking neurons"* (LSNN / ALIF), `arXiv:1803.09574`.
- **G. Bellec, F. Scherr, A. Subramoney, E. Hajek, D. Salaj, R. Legenstein & W. Maass (Nature Communications 2020)**, *"A solution to the learning dilemma for recurrent networks of spiking neurons"* (e-prop), *Nat. Commun.* 11:3625.
- **E. M. Izhikevich (IEEE TNN 2003)**, *"Simple Model of Spiking Neurons"*, *IEEE Trans. Neural Networks*, 14(6):1569–1572.
- **R. Brette & W. Gerstner (J. Neurophysiology 2005)**, *"Adaptive Exponential Integrate-and-Fire Model as an Effective Description of Neuronal Activity"* (AdEx), *J. Neurophysiol.* 94(5):3637–3642.
- **Z. Zhou, Y. Zhu, C. He, Y. Wang, S. Yan, Y. Tian & L. Yuan (ICLR 2023)**, *"Spikformer: When Spiking Neural Network Meets Transformer"*, `arXiv:2209.15425`.

**Mathematische Kernformulierungen**
- **PLIF-Membrandynamik**: $U[t] = U[t-1] + \frac{1}{\tau}(I[t] - (U[t-1] - U_{\text{reset}}))$ mit lernbarer Zeitkonstante $\tau = 1 / \sigma(a) \in (1, \infty)$, die ohne hartes Clipping garantiert stabil bleibt; Spike $S[t] = \Theta(U[t] - V_{\text{th}})$ mit Surrogate-Gradient $\frac{\partial S}{\partial U} \approx \psi'(U - V_{\text{th}})$.
- **ALIF (LSNN)**: Koppelt das Membranpotenzial mit einer adaptiven Feuerschwelle $A[t] = V_{\text{th}} + \beta b[t]$, $b[t+1] = \rho b[t] + S[t]$ und verleiht dadurch ein langes zeitliches Gedächtnis auf LSTM-Niveau.
- **AdEx (AELIF)**: $C \dot{V} = -g_L(V - E_L) + g_L \Delta_T \exp\!\left(\frac{V - V_T}{\Delta_T}\right) - w + I$, $\tau_w \dot{w} = a(V - E_L) - w$, mit überlaufgeschütztem Exponentialargument.
- **Izhikevich-2D-ODE**: $\dot{v} = 0.04 v^2 + 5 v + 140 - u + I$, $\dot{u} = a(b v - u)$, welche die kortikalen Regime Regular Spiking (RS), Intrinsically Bursting (IB), Chattering (CH) und Fast Spiking (FS) reproduziert.
- **e-prop-Online-Lernen**: Faktorisiert BPTT in lokale Eligibility-Traces $e_{ji}^t$, die vorwärts in $O(1)$ Zeit-Speicher aktualisiert werden, sowie Top-down-Lernsignale $L_j^t$: $\Delta W_{ji} = -\eta \sum_t L_j^t e_{ji}^t$.
- **Spikformer SSA**: Ersetzt Softmax-Skalarprodukt-Attention durch multiplikationsfreie binäre Spike-Attention $\operatorname{SSA}(Q_s, K_s, V_s) = \operatorname{SN}(Q_s K_s^T V_s \cdot s)$.

**Objekt-für-Objekt-Aufschlüsselung**
- **`PlifNeuron`** (`crates/synop-nn/src/snn/neurons.rs`): Parametrisches LIF-Neuron mit sigmoidparametrisiertem Zerfall $\beta = \sigma(a)$, Soft-/Hard-Reset und `SurrogateEvaluator`-Rückwärts-Hook.
- **`AlifNeuron`** (`crates/synop-nn/src/snn/neurons.rs`): LIF-Neuron mit adaptiver Schwelle (Bellec et al. 2018), das pro Neuron eine Adaptionsspur $b[t]$ für zeitliches Arbeitsgedächtnis führt.
- **`IzhikevichNeuron`** (`crates/synop-nn/src/snn/neurons.rs`): Biologisches kortikales Zweivariablen-Neuron mit voreingestellten Regimen (`RS`, `IB`, `CH`, `FS`) und feinschrittiger Euler-Integration zur Vermeidung quadratischer Divergenz.
- **`AelifNeuron`**, **`AelifSpikingBlock`** (`crates/synop-nn/src/snn/neurons.rs` & `blocks.rs`): Adaptive-Exponential-Integrate-and-Fire-(AdEx-)Neuron mit begrenzter exponentieller Auslösung und Multi-Zeitschritt-Block-Wrapper.
- **`BitPackedSpikeLinear`** (`crates/synop-nn/src/snn/blocks.rs`): Ereignisgesteuerte synaptische Linearschicht, die `BitPackedWord`-Slices über `ActiveBitIter` konsumiert und eine multiplikationsfreie dünnbesetzte Gewichtsakkumulation strikt über feuernde präsynaptische Neuronen ausführt.
- **`EpropLinear`**, **`StdpSynapse`** (`crates/synop-nn/src/snn/plasticity.rs`): Biologisch plausible lokale Lernregeln — `EpropLinear` pflegt gefilterte prä-/postsynaptische Eligibility-Traces für Online-Training in $O(1)$-Speicher ohne Entrollen eines BPTT-Tapes; `StdpSynapse` implementiert exponentielle Prä-/Post-Trace-Aktualisierungen nach Spike-Timing-Dependent Plasticity.
- **`SpikformerBlock`**, **`SpikformerConfig`** (`crates/synop-nn/src/snn/blocks.rs`): Vollständiger Spikformer-Transformer-Block mit softmaxfreier Spiking Self-Attention (SSA) für spikeförmige Q/K/V sowie Spiking-MLP-Residualpfaden.

---

### 7.3 Wissenschaftliches Machine Learning (Neural ODEs, DEQ, FNO, PINN, TTT-Linear)

**Papierzitationen**
- **R. T. Q. Chen, Y. Rubanova, J. Bettencourt & D. Duvenaud (NeurIPS 2018)**, *"Neural Ordinary Differential Equations"*, `arXiv:1806.07366`.
- **S. Bai, J. Z. Kolter & V. Koltun (NeurIPS 2019)**, *"Deep Equilibrium Models"*, `arXiv:1909.01377`.
- **Z. Li, N. Kovachki, K. Azizzadenesheli, B. Liu, K. Bhattacharya, A. Stuart & A. Anandkumar (ICLR 2021)**, *"Fourier Neural Operator for Parametric Partial Differential Equations"*, `arXiv:2010.08895`.
- **M. Raissi, P. Perdikaris & G. E. Karniadakis (J. Comput. Phys. 2019)**, *"Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations"*, *J. Comput. Phys.* 378:686–707.
- **Y. Sun, X. Li, K. Dalal et al. (2024 / ICML 2025)**, *"Learning to (Learn at Test Time): RNNs with Expressive Hidden States"* (TTT-Linear), `arXiv:2407.04620`.
- *Positionierung zur Vergleichsliteratur (keine eigene alleinstehende Struktur)*: **Z. Liu, Y. Wang, S. Vaidya, F. Ruehle, J. Halverson, M. Soljačić, T. Y. Hou & M. Tegmark (ICLR 2025)**, *"KAN: Kolmogorov-Arnold Networks"*, `arXiv:2404.19756`.

**Mathematische Kernformulierungen**
- **Adjungierte Methode für Neural ODEs**: Integriert den Zustand $\frac{dz}{dt} = f_\theta(z, t)$ mittels RK4 und integriert anschließend den erweiterten adjungierten Zustand rückwärts von $t_1$ nach $t_0$ in $O(1)$-Speicher:
$$
\frac{da}{dt} = -a(t)^T \frac{\partial f}{\partial z}, \quad \frac{d\mathcal{L}}{d\theta} = -\int_{t_1}^{t_0} a(t)^T \frac{\partial f}{\partial \theta}\,dt.
$$
- **Satz über implizite Funktionen (DEQ)**: Löst am Fixpunkt $z^* = f_\theta(z^*, x)$ das lineare adjungierte Gleichungssystem $(I - J_{f, z^*})^T u = \frac{\partial \mathcal{L}}{\partial z^*}$ mittels matrixfreiem GMRES (`KrylovIterativeSolver::solve_gmres`) und gibt $\frac{\partial \mathcal{L}}{\partial \theta} = u^T \frac{\partial f_\theta(z^*, x)}{\partial \theta}$ zurück, ohne durch die Fixpunktiterationen zu backpropagieren.
- **Fourier Neural Operator (FNO 2D)**: Wendet eine spektrale Faltung im Frequenzraum an, abgeschnitten auf die $(k_{\max, 1}, k_{\max, 2})$ niedrigsten Fourier-Moden, $\mathcal{K}(v) = \mathcal{F}^{-1}(R_\phi \cdot \mathcal{F}(v))$, addiert mit einem lokalen räumlichen $1 \times 1$-Bypass $W v$ für auflösungsinvariantes Lernen von PDE-Operatoren.
- **PINN-PDE-Ableitungen höherer Ordnung**: Berechnet exakte räumliche und zeitliche Ableitungen $\partial_t u, \nabla_x u, \Delta_x u$ über abgebrochene Forward-Mode-Taylor-Jets (`DualTensor`) zur Bildung von PDE-Residuen $\mathcal{N}[u]\,(x, t) = 0$.
- **TTT-Linear**: Behandelt den versteckten RNN-Zustand als schnelle Gewichtsmatrix $W_t$, die online durch selbstüberwachten Rekonstruktions-Gradientenabstieg $W_t = W_{t-1} - \eta \nabla_W \|W_{t-1} \theta_K x_t - \theta_V x_t\|_2^2$ mit LayerNorm-Stabilisierung aktualisiert wird.

**Objekt-für-Objekt-Aufschlüsselung**
- **`NeuralOdeAdjoint`** (`crates/synop-math/src/implicit.rs`): RK4-Vorwärtsintegrator gekoppelt mit einem rückwärtslaufenden erweiterten Adjungierten-Löser für exakte Gradienten bezüglich Anfangszustand und Vektorfeldparametern bei $O(1)$-Speicherbedarf.
- **`ImplicitIftSolver`** (`crates/synop-math/src/implicit.rs`): Fixpunkt-Nullstellenlöser gepaart mit Differentiation nach dem Satz über implizite Funktionen mittels `KrylovIterativeSolver::solve_gmres` für DEQ-Schichten und implizite Optimierungsblöcke.
- **`pinn_pde_derivatives`** (`crates/synop-math/src/implicit.rs`): Hilfsfunktion für Differentialoperatoren höherer Ordnung, die `DualTensor`-Forward-Jets nutzt, um erste und zweite partielle Ableitungen (Gradient, Laplace-Operator) sauber für Physics-Informed Neural Networks zu berechnen.
- **`SpectralConv2d`**, **`Fno2dBlock`** (`crates/synop-nn/src/scientific.rs`): Auflösungsinvariante 2D-Fourier-Neural-Operator-Schicht mit 2D-FFT, komplexen modenbegrenzten linearen Gewichten (`Complex64` über positive und negative konjugierte Frequenzecken), inverser 2D-FFT sowie lokaler $1 \times 1$-Residual-Kanalmischung.
- **`TttLinearBlock`** (`crates/synop-nn/src/scientific.rs`): Sequenzschicht mit linearer Komplexität für Test-Time Training, die selbstüberwachte innere Fast-Weight-Updates über Mini-Batch-Chunks hinweg mit LayerNorm-Ausgabeprojektion ausführt.
- **Architektonische Positionierung zu KAN**: SynOP enthält keine eigenständige B-Spline-Aktivierungsstruktur `KanLayer`; kontinuierliche Funktions- und Operatorapproximation wird nativ durch globale Spektraloperatoren (`Fno2dBlock`), zeitkontinuierliche Dynamiken (`NeuralOdeAdjoint`), implizite Fixpunktlöser (`ImplicitIftSolver`) und Forward-Jet-PDE-Residuen (`pinn_pde_derivatives`) abgedeckt.

---

### 7.4 Varianzbewahrende & Haar-orthogonale Gewichtsinitialisierung

**Papierzitationen**
- **X. Glorot & Y. Bengio (AISTATS 2010)**, *"Understanding the Difficulty of Training Deep Feedforward Neural Networks"*, *PMLR* 9:249–256.
- **K. He, X. Zhang, S. Ren & J. Sun (ICCV 2015)**, *"Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification"*, `arXiv:1502.01852`.
- **A. M. Saxe, J. L. McClelland & S. Ganguli (ICLR 2014)**, *"Exact solutions to the nonlinear dynamics of learning in deep linear neural networks"*, `arXiv:1312.6120`.
- **F. Mezzadri (Notices of the AMS 2007)**, *"How to Generate Random Matrices from the Classical Compact Groups"*, `arXiv:math-ph/0609050`.

**Mathematische Kernformulierung**
- **Xavier / Glorot**: Bewahrt Vorwärts- und Rückwärtsvarianz für lineare bzw. tanh-Schichten: $\operatorname{Var}(W) = \frac{2}{\text{fan}_{\text{in}} + \text{fan}_{\text{out}}}$.
- **Kaiming / He**: Berücksichtigt Halbwellengleichrichtung (ReLU-/LeakyReLU-Steigung $a$): $\operatorname{Var}(W) = \frac{2}{(1 + a^2)\text{fan}_{\text{mode}}}$.
- **Haar-gleichverteilte orthogonale Initialisierung (Saxe et al. 2014; Mezzadri 2007)**: Eine naive QR-Zerlegung einer i.i.d.-Gauß-Matrix $G = Q R$ liefert *keine* Haar-gleichverteilten orthogonalen Matrizen, da die Diagonalvorzeichen von $R$ nicht eingeschränkt sind. Mezzadris Vorzeichenkorrektur $Q_{\text{Haar}} = Q \cdot \operatorname{diag}(\operatorname{sign}(\operatorname{diag}(R)))$ garantiert das exakte Haar-Maß auf $O(n)$ und setzt alle initialen Singulärwerte identisch auf $\sigma_i = 1$ (dynamische Isometrie).

**Objekt-für-Objekt-Aufschlüsselung**
- **`xavier_uniform`**, **`xavier_normal`**, **`kaiming_uniform`**, **`kaiming_normal`**, **`trunc_normal`**, **`orthogonal`**, **`constant`**, **`zeros`**, **`ones`** (`crates/synop-nn/src/init.rs`): Reine Rust-Initialisierer, deterministisch geseedet durch `PhiloxRng`. `orthogonal` führt eine FP64-Householder-QR-Faktorisierung gefolgt von Mezzadris Diagonal-Vorzeichenkorrektur (`diag(R) -> +1`) aus, und `trunc_normal` nutzt Inverse-CDF- bzw. Verwerfungssampling auf $[a, b]$ ohne Randclipping-Spitzen.

---

## Teil VIII: Spektral-, Gradienten-, Norm- & Quantisierungsdiagnostik

Primäres Crate: `crates/synop-inspect/src/` (`#![forbid(unsafe_code)]`, null externe Abhängigkeiten, strikte Nur-Lese-Telemetrietrennung).

### 8.1 Dynamische Jacobi-Isometrie, Hesse-Spektrum, Repräsentations-CKA, SmoothQuant & Heavy-Tailed-ESD

**Papierzitationen**
- **Z. Yao, A. Gholami, K. Keutzer & M. W. Mahoney (IEEE BigData 2020)**, *"PyHessian: Neural Networks Through the Lens of the Hessian"*, `arXiv:1912.07145`.
- **S. Kornblith, M. Norouzi, H. Lee & G. Hinton (ICML 2019)**, *"Similarity of Neural Network Representations Revisited"* (Linear CKA), `arXiv:1905.00414`.
- **C. H. Martin & M. W. Mahoney (JMLR 2021)**, *"Implicit Self-Regularization in Deep Neural Networks: Evidence from Random Matrix Theory and Implications for Learning"*, `arXiv:1810.01075`.
- **G. Xiao, J. Lin, M. Seznec, H. Wu, J. Demouth & S. Han (ICML 2023)**, *"SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models"*, `arXiv:2211.10438`.

**Mathematische Kernformulierungen**
- **Dynamische Isometrie & matrixfreie Unterraum-SVD**: Wertet $\chi_1 = \frac{1}{m}\|J\|_F^2$ über deterministische Rademacher-Hutchinson-Sonden $\mathbb{E}[\|J v\|_2^2] = \|J\|_F^2$ sowie die Top-$k$-Singulärwerte $\sigma_1, \dots, \sigma_k$ mittels orthonormalisierter zweifacher MGS-Unterraumiteration auf $J^T J$ gefolgt von symmetrischer Rayleigh-Ritz-Jacobi-Eigenwertzerlegung aus.
- **Finite Differenzen 4. Ordnung nach Richardson**: Eliminiert den Abbruchfehler der Ordnung $O(h^2)$ für hochgenaue Gradientenprüfung:
$$
D_{\text{Rich}}^{(4)} f(x) = \frac{4 D_c(h/2) - D_c(h)}{3} = f'(x) + O(h^4).
$$
- **Lineares Centered Kernel Alignment (Kornblith et al. 2019)**: Gegenüber orthogonalen Transformationen und isotroper Skalierung invariante Repräsentationsähnlichkeit:
$$
\operatorname{CKA}_{\text{lin}}(X, Y) = \frac{\|\tilde{Y}^T \tilde{X}\|_F^2}{\|\tilde{X}^T \tilde{X}\|_F \|\tilde{Y}^T \tilde{Y}\|_F}
$$
wobei $\tilde{X}, \tilde{Y}$ spaltenzentrierte Aktivierungsmatrizen sind.
- **SmoothQuant-Migrationsskalen (Xiao et al. 2023)**: Verlagert die Quantisierungsschwierigkeit von Aktivierungen in die Gewichte über den kanalspezifischen Faktor $s_j = \max(|X_j|)^\alpha / \max(|W_j|)^{1-\alpha}$ ($\alpha \in [0, 1]$) bei exakter mathematischer Äquivalenz $Y = (X \operatorname{diag}(s)^{-1})(\operatorname{diag}(s) W)$.
- **Heavy-Tailed-Selbstregularisierung (Martin & Mahoney 2021)**: Passt den Hill-Potenzgesetz-Tail-Exponenten $\hat{\alpha}$ an die empirische Spektraldichte (ESD) von $W^T W$ relativ zur Marchenko-Pastur-Bulk-Kante $\lambda_+ = \sigma^2(1 + \sqrt{Q})^2$ an und markiert untertrainierte ($\alpha > 4$) gegenüber überkorrelierten ($\alpha < 2$) Schichten.

**Objekt-für-Objekt-Aufschlüsselung**
- **`JacobianLens`**, **`JacobianLensConfig`**, **`JacobianSpectrumReport`**, **`LayerIsometryRecord`**, **`DynamicalIsometryProfile`**, **`SensitivityMap`** (`crates/synop-inspect/src/jacobian_lens/`): Wählt automatisch exakte Jacobi-Materialisierung (`exact_jacobian_from_jvp`, `exact_jacobian_from_vjp`, `exact_jacobian_from_fd` + zyklische Jacobi-SVD auf der kleineren Gram-Matrix), sofern $\min(m, n) \le 32$, und wechselt für größere Dimensionen zu `analyze_matrix_free` (Philox-Rademacher-Hutchinson $\|J\|_F^2$ + MGS2-Unterraumiteration + Rayleigh-Ritz), wobei kumulativer Log-Gain sowie Diagnostik für verschwindende/explodierende Gradienten und Rangkollaps schichtübergreifend aggregiert werden.
- **`GradientChecker`**, **`GradCheckConfig`**, **`FiniteDiffMethod`**, **`GradCheckReport`**, **`AdjointCheckReport`**, **`HessianSymmetryReport`**, **`DeterminismCheckReport`** (`crates/synop-inspect/src/grad_checker/`): Verifiziert analytische VJP-/JVP-Ableitungen gegen finite Differenzen der Modi `Forward1st`, `Central2nd` und `Richardson4th`, prüft Adjungierten-Konsistenz $\langle J v, u \rangle = \langle v, J^T u \rangle$, testet die Symmetrie der Hesse-Matrix $\langle u, H v \rangle = \langle v, H u \rangle$ und verifiziert bitexakten Determinismus über wiederholte Läufe hinweg.
- **`NormChecker`**, **`NormCheckerConfig`**, **`TensorNormMetrics`**, **`LayerNormInput`**, **`LayerNormHealth`**, **`LayerFlowRatio`**, **`NormCheckReport`** (`crates/synop-inspect/src/norm_checker/`): Überwacht schichtweise L1-/L2-/Linf-/RMS-Normen, Aktivierungs-/Gradientenflussverhältnisse zwischen benachbarten Schichten sowie Kennzeichen für tote oder gesättigte Neuronen.
- **`DiagnosticsSuite`**, **`DiagnosticsSnapshot`**, **`NormLayerSummary`**, **`JacobianLayerSummary`**, **`GradCheckSummary`** (`crates/synop-inspect/src/diagnostics/`): Einheitlicher Snapshot-Aggregator, der Normgesundheit, Jacobi-Spektrum und Gradientenprüfungs-Zusammenfassungen zu einem strukturierten Gesamtbericht zusammenführt.
- **`HessianSpectrumProbe`**, **`HessianSpectrumReport`** (`crates/synop-inspect/src/ext/probes.rs`): Matrixfreier Top-$k$-Hesse-Eigenwert- (Lanczos/Potenziteration) und Hutchinson-Spurschätzer nach PyHessian auf Basis von `HvpLinearOperator`.
- **`ActivationDistributionProbe`**, **`ActivationStatsRecord`**, **`ChannelEqualizationPlan`** (`crates/synop-inspect/src/ext/probes.rs`): Erfasst kanalspezifische Ausreißer-Kurtosis- und Max-Abs-Statistiken und berechnet einen schreibgeschützten SmoothQuant-`ChannelEqualizationPlan` (`s_j`) mit Nullkanal-Schutz.
- **`RepresentationSimilarityProbe`** (`crates/synop-inspect/src/ext/probes.rs`): Berechnet lineares CKA (Kornblith et al. 2019) sowie den orthogonalen Procrustes-Ausrichtungsabstand über Checkpoints, Schichten oder Modellpaare hinweg.
- **`QuantSensitivityForensics`**, **`LayerQuantMetrics`**, **`CustomQuantMetrics`**, **`QuantPathRecommendation`**, **`QuantRecommendationReport`** (`crates/synop-inspect/src/ext/quant_forensics.rs`): N-Shadow-SQNR-Auswerter mit $O(1)$-Speicher, der reale `QuantBlockRegistry`-Codecs (alle 26 eingebauten `QuantScheme`s) und offene OOT-Codecs der `CustomQuantRegistry` in Schattenpuffern ausführt, Signal- und Rauschenergie in FP64 akkumuliert, Schattenpuffer sofort verwirft und Mixed-Precision-Abstufungsempfehlungen (`QuantRecommendationReport`) unter Einhaltung von `min_safe_sqnr_db` ausgibt.
- **`ParamGeometryConfig`**, **`ParamMatrixSpectralAnalyzer`**, **`ParamDistributionAnalyzer`**, **`ParamSnapshotDeltaAnalyzer`** (`crates/synop-inspect/src/param_grad.rs`): Mit 64-Byte-`#[repr(C)]` konfigurierte Parameteranalysatoren zur Berechnung von ESD-Spektren, Marchenko-Pastur-Kantenprüfungen, Hill-Potenzgesetz-Exponent $\hat{\alpha}$ (Martin & Mahoney 2021), Parameterhistogrammen und Checkpoint-zu-Checkpoint-Kosinus-/L2-Drift.
- **`GradTap`**, **`GradConflictAnalyzer`**, **`GradScaleAndSnrAnalyzer`**, **`scan_non_finite`** (`crates/synop-inspect/src/param_grad.rs`): Detektor für Kosinuskonflikte bei Multi-Task-Gradienten, Tracker für das Verhältnis aus Gradienten-Update und Gewicht sowie SNR und verzweigungsfreier Scanner für nicht-endliche Werte.
- **`ActiveSessionRegistry`**, **`ProbeSession`**, **`StepBoundaryMarker`**, **`OnlineWelfordState`**, **`WeightAuditor`**, **`WeightEditor`** (`crates/synop-inspect/src/`): Thread-sichere Sitzungs-Lebenszyklusverwaltung, numerisch stabiler Online-Mittelwert-/Varianzzustand nach Chan-Welford (`OnlineWelfordState`) sowie strikte Trennung zwischen dem schreibgeschützten `WeightAuditor` und dem explizit freigeschalteten `WeightEditor`.

---

## Teil IX: Zero-Pickle-Modell-I/O & zentrale Hub-and-Spoke-Transpilierung

Primäre Crates: `crates/synop-io/src/` und `crates/synop-translate/src/` (`#![forbid(unsafe_code)]`, null externe Abhängigkeiten).

### 9.1 Zero-Copy-Safetensors v1, GGUF v3 & paralleles DataLoading

**Systemische Kernformulierung**
Der Verzicht auf Python-`pickle`-Deserialisierung beseitigt Angriffsflächen für Arbitrary Code Execution (ACE) und erlaubt zugleich dem virtuellen Betriebssystemspeicher (`mmap` unter Unix / `MapViewOfFile` unter Windows), Multi-Gigabyte-Modelldateien ohne Heap-Kopien direkt in den Adressraum einzublenden. Header-Parser erzwingen strikte Bereichsprüfungen gegen Ganzzahlüberlauf, überlappende Tensor-Bytebereiche und unausgerichtete Offsets, bevor unveränderliche Tensoransichten zurückgegeben werden.

**Objekt-für-Objekt-Aufschlüsselung**
- **`MmapFile`** (`crates/synop-io/src/mmap.rs`): Betriebssystemübergreifendes schreibgeschütztes Memory-Mapped-Datei-Handle, das Betriebssystem-Syscalls strikt an `synop_hal::OsMmapFile` (`mmap`/`munmap` unter POSIX, `CreateFileMappingW`/`MapViewOfFile` unter Windows) delegiert, sodass keinerlei rohes OS-FFI außerhalb von `synop-hal` austritt.
- **`serialize_safetensors`**, **`serialize_safetensors_with_metadata`**, **`save_safetensors`**, **`deserialize_safetensors`**, **`load_safetensors`**, **`IoError`**, **`IoResult`** (`crates/synop-io/src/safetensors.rs`): Abhängigkeitsfreier Safetensors-v1-Codec, der die 8-Byte-Little-Endian-JSON-Headergröße, nicht überlappende `[start, end)`-Daten-Slices, exakte Konsistenz zwischen Elementanzahl und Bytelänge sowie den Erhalt von `__metadata__` validiert.
- **`GgufFile`**, **`GgufWriter`**, **`GgufMetaValue`**, **`GgufTensorInfo`**, **`ggml_type_to_storage_format`**, **`ggml_tensor_byte_len`** (`crates/synop-io/src/gguf.rs`): Vollständiger binärer GGUF-v3-Reader/-Writer mit ausgerichteten Tensor-Payloads, typisierten KV-Metadaten (`GgufMetaValue`) und nahtloser Abbildung von `GGML_TYPE_{F32,F16,BF16,Q4_0,Q8_0,Q4_K,Q5_K,Q6_K,IQ2_XXS}` auf `synop_dtype::StorageFormat` zur direkten Dekodierung über `QuantBlockRegistry`.
- **`DataLoaderConfig`**, **`Dataset`**, **`MapDataset`**, **`VecDataset`**, **`ParallelDataLoader`**, **`SamplerKind`** (`crates/synop-io/src/`): Deterministische, per Philox gemischte parallele Data-Loading-Pipeline mit sequenziellen, zufälligen und verteilt geshardeten `SamplerKind`-Richtlinien sowie begrenzten Prefetch-Warteschlangen.

---

### 9.2 Zentrale Hub-and-Spoke-Modell-IR & Gewichtsalgebra

**Systemische Kernformulierung**
Die direkte Übersetzung von Modellen zwischen $D$ ML-Frameworks erfordert $O(D^2)$ fehleranfällige AST-Konverter. SynOP implementiert eine kanonische **Hub-and-Spoke-IR** (`SynopCanonicalModel`), die diese Komplexität auf $O(D)$ Dialekt-Frontends/-Emitter reduziert — gepaart mit beweisbar invertierbaren **Gewichtsalgebra**-Transformationen für Tensorlayouts und Rotary Embeddings.

**Objekt-für-Objekt-Aufschlüsselung**
- **`SynopTranslationHub`**, **`HubTranslationReceipt`**, **`SynopCanonicalModel`**, **`FrameworkDialect`** (`crates/synop-translate/src/lib.rs` & `ir/types.rs`): Zentraler Hub mit Unterstützung für 7 Dialekte (`SynopRust`, `SynopPython`, `PyTorch`, `HuggingFace`, `JaxFlaxLinen`, `JaxFlaxNnx`, `JaxPure`), bei dem `transpile`, `transpile_hf_config` und `weave_all` zertifizierte `HubTranslationReceipt`-Pakete ausstellen.
- **`CanonicalDType`**, **`TensorLayout`**, **`ParamRole`**, **`ParamSpec`**, **`LayerKind`** (`crates/synop-translate/src/ir/types.rs`): Frameworkneutrale IR zur exakten Abbildung von Tensorlayouts (`RowMajor`, `OutIn`, `InOut`, `Oihw`, `Hwio`, `Nchw`, `Nhwc`), semantischen Parameterrollen und Schichttopologien.
- **`DialectVerifier`**, **`VerificationReport`**, **`CodeEmitter`**, **`EmittedArtifact`**, **`HfIngest`**, **`ingest_hf_config_json`**, **`HubOracle`**, **`EquivalenceVerifier`**, **`certify_model_hub`**, **`RewriteRegistry`** (`crates/synop-translate/src/`): Durchgängiges Einlesen von HuggingFace-`config.json` (`HfIngest`), kanonische Graph-Rewrites (`RewriteRegistry`), Dialekt-Codegenerierung (`CodeEmitter`) sowie numerische und strukturelle Round-Trip-Äquivalenzzertifizierung (`HubOracle`, `EquivalenceVerifier`, `certify_model_hub`).
- **`WeightTranslator`**, **`WeightRemapPlan`**, **`WeightRemapEntry`**, **`WeightTransform`**, **`build_remap_plan`**, **`apply_remap_plan`**, **`transpose_2d_f32`**, **`transpose_oihw_to_hwio_f32`**, **`transpose_hwio_to_oihw_f32`**, **`split_fused_qkv_f32`**, **`fuse_qkv_f32`**, **`rope_interleaved_to_half_f32`**, **`rope_half_to_interleaved_f32`** (`crates/synop-translate/src/weights/algebra.rs`): Exakte bidirektionale Gewichtstransformationsalgebra zur verlustfreien Konvertierung zwischen PyTorch (`OutIn` / `Oihw`), Flax/JAX (`InOut` / `Hwio`), fusionierten vs. getrennten QKV-Projektionen sowie verschachtelten vs. Rotate-Half-RoPE-Gewichtspermutationen.

---

## Teil X: Native CUTLASS-3.x-CuTe-/EVT-Algebra & SubCubic-LLM-Strassen–Winograd-Ausführung

Primäre Crates: `crates/synop-compute/src/{cute.rs, evt.rs, subcubic.rs, kernels/subcubic_cuda.rs, kernels/shaders/subcubic_sw.cu}`, `crates/synop-dist/src/subcubic_comm.rs` und `crates/synop-serve/src/exec/subcubic_kv.rs`. Begleitender Konzeptleitfaden: [Native CUTLASS-3.x-Engine (CuTe + PVT/EVT) & SubCubic-LLM](cutlass-cute-evt-and-subcubic-llm.md).

### 10.1 CuTe-Layout-Algebra, involutives SMEM-Swizzling & komponierbare PVT-/EVT-Visitor-Bäume

**Papier- & Spezifikationszitationen**
- **Z. Chen, A. Kerr, R. Cai, J. Kosaian, H. Wu, Y. Ding & Y. Xie (NVIDIA / UCSB, 2024)**, *"EVT: Accelerating Deep Learning Training with Epilogue Visitor Tree"*, *ASPLOS '24*, Vol. 3, DOI `10.1145/3620666.3651369` (Distinguished Artifact Award).
- **NVIDIA CUTLASS 3.x Architecture Documentation**, *"CUTLASS 3.x: Orthogonal, Reusable, and Composable Abstractions for GEMM Kernel Design (CuTe Layout Algebra & Collective Mainloop)"*.

**Mathematische Kernformulierung**
Ein hierarchisches CuTe-Layout $L = (S, D)$ bildet eine Multi-Index-Koordinate $c = (c_0, \dots, c_{r-1})$ über das Skalarprodukt $\phi_L(c) = \sum_i c_i d_i$ auf einen linearen Offset ab und ist abgeschlossen unter Modenkoaleszierung, orthogonaler Komplementbildung, Layoutkomposition $(A \circ B)(c) = A(B(c))$ und logischem Tiling $A \oslash B = A \circ (B, B^*)$. Bankkonfliktfreies Shared-Memory-Staging wendet das Bit-XOR-Swizzle-Atom an:
$$
\mathrm{Swizzle}(B, M, S)(x) = x \oplus \left(\left(\frac{x}{2^{M+S}} \bmod 2^B\right) \cdot 2^M\right), \quad S \ge B \implies \mathrm{Swizzle}^2 = \mathrm{Id}.
$$
Die Verschmelzung von Prolog-Vorverarbeitung (PVT) und Epilog-Nachoperationen (EVT) wertet $Y = \mathcal{E}(\mathrm{GEMM}(\mathcal{P}_A(A), B), \{\mathrm{Aux}_k\})$ noch innerhalb der Register vor dem Schreiben in den HBM aus und eliminiert zwischenzeitliche Speicher-Roundtrips.

**Objekt-für-Objekt-Aufschlüsselung (`cute.rs` & `evt.rs`)**
- **`QuadrantId`** (`crates/synop-compute/src/cute.rs`): `#[repr(u8)]`-Quadranten-Tag (`Q00 = 0`, `Q01 = 1`, `Q10 = 2`, `Q11 = 3`) zur Indizierung von $2\times 2$-Blockzerlegungen.
- **`CuteQuadrantSlice`** (`crates/synop-compute/src/cute.rs`): Logische Zero-Copy-Ansicht über einen einzelnen Quadranten einer Elternmatrix `[parent_rows, parent_cols]` mit `row_offset`, `col_offset`, `padded_rows`, `padded_cols`, `CuteLayout`, `base_offset()`, `parent_offset(local_r, local_c)` und dem Schutz für ungerade Dimensionen `needs_padding()`.
- **`CuteLayout`** (`crates/synop-compute/src/cute.rs`): Hierarchische `(shape, stride)`-Koordinatenalgebra mit `row_major`, `col_major`, `rank`, `size`, `cosize`, `is_contiguous`, `coord_to_offset`, `linear_to_coord`, `linear_to_offset`, `coalesce`, `complement`, `composition`, `logical_divide` und `quadrant_views_2x2`.
- **`quadrant_views_2x2`** (`crates/synop-compute/src/cute.rs`): Konstruiert die `[CuteQuadrantSlice; 4]`-$2\times 2$-Partitionierung für jede nichtleere 2D-Form.
- **`SwizzleAtom`** (`crates/synop-compute/src/cute.rs`): Parametrisiertes `(b_bits, m_base, s_shift)`-XOR-Swizzling mit erzwungener exakter Involution (`s_shift >= b_bits`), eingebauten bankkonfliktfreien Voreinstellungen `identity()`, `smem_bank_conflict_free_f16()` (`<3,3,3>`), `smem_bank_conflict_free_fp8()` (`<3,4,3>`), `smem_bank_conflict_free_f32()` (`<3,2,3>`) sowie `apply(offset)`.
- **`TiledMmaAtom`** (`crates/synop-compute/src/cute.rs`): Architekturbezogener MMA-Kachel-Deskriptor für `Sm80Mma16x8x16F16`, `Sm89Fp8Mma16x8x32`, `Sm90Wgmma64x128x16`, `Sm100Tcgen05Mma128x256`, `Sm120BlockScaledFp4Mma` und `CpuAvx2Fma8x8` (`tile_mnk()`, `for_gpu_profile(GpuArchProfile)`).
- **`MainloopSchedule`** (`crates/synop-compute/src/cute.rs`): Selektor für Collective-Mainloop-Pipelines (`MultiStageCpAsync`, `WarpSpecializedTmaWgmma`, `Tcgen05Tmem`, `BlockScaledMma`, `CpuTiled`) mit optionalen dedizierten Kommunikations-Warps (`for_gpu_profile`, `default_swizzle`).
- **`MAX_EVT_DEPTH`** (`crates/synop-compute/src/evt.rs`): Kompilierzeit-Tiefenbegrenzung (`32`) zur Verhinderung pathologischer Visitor-Baum-Rekursion.
- **`PrologueVisitor`** (`crates/synop-compute/src/evt.rs`): Komponierbare PVT-Eingangstransformation (`Identity`, `RowColPermute`, `ScaleAndBias`, `DequantFp8E4m3ToBf16`, `SubCubicInputSumPrep { linear_weights: [i8; 4] }`) mit `is_identity()` und `validate_and_output_shape(m, k)`.
- **`EpilogueNode`** (`crates/synop-compute/src/evt.rs`): Algebraischer EVT-AST (`AccumLoad`, `AuxLoad`, `RowBiasBroadcast`, `ScalarConst`, `Add`, `Sub`, `Mul`, `LinearComb`, `Relu`, `Gelu`, `Silu`, `SwiGluInterleaved`, `QuantizeFp8E4m3`, `RoundBf16`) mit ergonomischen Baumkonstruktoren.
- **`EvtPlan`** (`crates/synop-compute/src/evt.rs`): Validierter PVT+EVT-Ausführungsplan mit `depth`, `has_swiglu_interleaved`, `required_aux_slots`, `eliminated_hbm_roundtrips` sowie dem CUDA-Code-Emitter `emit_cuda_epilogue_expr`.
- **`evt_matmul`** (`crates/synop-compute/src/evt.rs`): Vereinheitlichtes CPU- + CUDA-NVRTC-(`synop_evt_tiled_gemm_f32`) fusioniertes GEMM zur Ausführung beliebiger validierter `PrologueVisitor`- und `EpilogueNode`-Visitor-Bäume.

---

### 10.2 Strassen–Winograd-Algebra, ausreißerbalancierte Low-Precision-Permutation & SwiGLU-Fusion

**Papierzitationen**
- **V. Strassen (1969)**, *"Gaussian Elimination is not Optimal"*, *Numerische Mathematik*, 13(4):354–356.
- **S. Winograd (1971)**, *"On Multiplication of 2×2 Matrices"*, *Linear Algebra and its Applications*, 4(4):381–388.
- **A. Jangda (Microsoft Research, 2026)**, **SubCuber**: *"Compiling Strassen-like Matrix Multiplication Algorithms to Fast CUDA Kernels"*, *PACMPL / PLDI 2026*.
- **A. Jangda (2026)**, **SubCubic-LLM**: *"Faster Inference and Training of Large Language Models using Strassen-like Matrix Multiplication Algorithms"*, `arXiv:2612.40290`.

**Mathematische Kernformulierung**
Winograds 15-Additionen-Variante reduziert die $2\times 2$-Blockmultiplikation von 8 auf 7 Teil-GEMMs ($O(n^{\log_2 7}) \approx O(n^{2.807})$ asymptotisch; $7/8 = 0.875\times$ FLOPs auf Stufe 1 und $49/64 = 0.765625\times$ auf Stufe 2):
$$
S_0 = A_{10} + A_{11},\; S_1 = S_0 - A_{00},\; S_2 = A_{00} - A_{10},\; S_3 = A_{01} - S_1, \quad T_0 = B_{01} - B_{00},\; T_1 = B_{11} - T_0,\; T_2 = B_{11} - B_{01},\; T_3 = B_{10} - T_1
$$
$$
M_0 = A_{00}B_{00},\; M_1 = A_{01}B_{10},\; M_2 = S_0 T_0,\; M_3 = S_1 T_1,\; M_4 = S_2 T_2,\; M_5 = S_3 B_{11},\; M_6 = A_{11} T_3
$$
$$
U_1 = M_0 + M_3,\; U_2 = U_1 + M_4,\; U_3 = U_1 + M_2,\quad C_{00} = M_0 + M_1,\; C_{01} = U_3 + M_5,\; C_{10} = U_2 + M_6,\; C_{11} = U_2 + M_2.
$$
Um die Verstärkung von LLM-Ausreißerkanälen in BF16/FP8/FP4 zu neutralisieren, erfüllen orthogonale Permutationsmatrizen $C = P_r^\top (P_r A P_k^\top)(P_k B P_c^\top) P_c$, während sie energiereiche Kanäle symmetrisch über die Quadranten paaren. Die Fusion von Eingangssummen ($\mathcal{K}_1$) und EVT-Ausgangssummen ($6\times\mathcal{K}_4$) zuzüglich spaltenverschachteltem SwiGLU $W_{\text{interleaved}} = [\dots, w_{\text{up}, j}, w_{\text{gate}, j}, \dots]$ eliminiert zwischenzeitlichen HBM-Verkehr.

**Objekt-für-Objekt-Aufschlüsselung (`subcubic.rs` & `kernels/shaders/subcubic_sw.cu`)**
- **`SubCubicRecursion`** (`crates/synop-compute/src/subcubic.rs`): Exakter Rekursionstiefen-Selektor (`Cubic` = 1 Teil-GEMM / $1.0\times$, `SwLevel1` = 7 Teil-GEMMs / $0.875\times$ / `1×K1 + 6×K4`, `SwLevel2` = 49 Teil-GEMMs / $0.765625\times$ / `8×K1 + 48×K4`).
- **`SubCubicPrecisionMode`** (`crates/synop-compute/src/subcubic.rs`): Präzisions- und Fehlerkontrollrichtlinie (`Fp32`, `Bf16`, `Fp8E4m3Bf16Out`, `Fp4E2m1Bf16Out`) mit `preserves_bf16_output()`, das die BF16-Akkumulation der Ausgangssummen bei FP8-/FP4-Teil-GEMMs garantiert.
- **`SubCubicConfig`** (`crates/synop-compute/src/subcubic.rs`): Ausführungskonfiguration (`recursion`, `precision`, `enable_permutation`, `cubic_cutoff_min_dim`, `sw2_min_dim`, `seed`) mit Voreinstellungen `sw1_f32`, `sw2_f32`, `sw1_bf16`, `sw1_fp8_bf16_out` und `sw1_fp4_bf16_out`.
- **`SubCubicPlan`** (`crates/synop-compute/src/subcubic.rs`): Deterministischer Ausführungsplan (`select`, `select_for_profile`), der `theoretical_flop_ratio`, `sub_gemm_count`, `k1_count`, `k4_count`, `mainloop_schedule`, `precision` und `enable_permutation` bereitstellt.
- **`SubCubicPermutationPlan`** (`crates/synop-compute/src/subcubic.rs`): Vorwärts-/Rückwärts-Zeilen-, $K$- und Spaltenpermutationen (`identity`, `build_balanced` sowie paarerhaltendes SwiGLU-Balancing) zum Ausgleich des Dynamikbereichs der Quadranten für Stabilität bei niedriger Präzision.
- **`PrecomputedWeightInputSums`** (`crates/synop-compute/src/subcubic.rs`): Zwischengespeicherte Winograd-Gewichtsoperanden `(b00, b10, b11, t0, t1, t2, t3)` + gespeicherte `k_perm`/`col_perm`/`inv_col_perm` (`precompute`, `memory_bytes`), wodurch gewichtsseitige Additionen zur Laufzeit entfallen.
- **`subcubic_matmul`**, **`subcubic_matmul_with_cached_weights`**, **`pack_swiglu_interleaved_weights`**, **`subcubic_matmul_swiglu_fused`** (`crates/synop-compute/src/subcubic.rs`): End-to-End-CPU- und NVRTC-CUDA-Kernel (`synop_subcubic_k1_input_sums_f32`, `synop_subcubic_w_input_sums_f32`, `synop_subcubic_k4_output_combine_evt_f32`) für Strassen–Winograd-GEMM und spaltenverschachteltes fusioniertes SwiGLU.

---

### 10.3 SubCubic-LLM-TP-Kommunikationsüberlappung & dyadischer 4-Zustands-Speichercontroller KV↔$I^W$

**Papierzitation**
- **A. Jangda (2026)**, **SubCubic-LLM**, `arXiv:2612.40290` (Abschnitte 5–6: Quadrant Dependency Interleaving & Dynamic KV/$I^W$ Memory Co-Management).

**Objekt-für-Objekt-Aufschlüsselung (`synop-dist::subcubic_comm` & `synop-serve::exec::subcubic_kv`)**
- **`SwSubProductId`**, **`SwOutputQuadrant`**, **`SwOutputDependencyGraph`** (`crates/synop-dist/src/subcubic_comm.rs`): Bitmasken-Abhängigkeits-DAG (`M0..M6` -> `C00:{M0,M1}`, `C01:{M0,M2,M3,M5}`, `C11:{M0,M2,M3,M4}`, `C10:{M0,M2,M3,M4,M6}`) mit `newly_ready_quadrants`, `validate_topological_order` und `validate_schedule`.
- **`TileOpStep`**, **`TileInterleaveStats`**, **`SubCubicTileInterleaver`** (`crates/synop-dist/src/subcubic_comm.rs`): Stellt `build_naive_schedule` (max. Leerlaufabstand `2` Wellen) gegen `build_interleaved_schedule` (Verschachtelung zweier benachbarter Kacheln, die den maximalen Leerlaufwellenabstand auf `<= 1` bei höchstens 2 gleichzeitig aktiven Kacheln reduziert).
- **`CommWarpDescriptor`**, **`CommOverlapTelemetry`**, **`DispatchedQuadrantCollective`**, **`SubCubicCommQueue`**, **`AllRanksQuadrantTiles`**, **`subcubic_tp_allreduce_overlapped_all_ranks`**, **`subcubic_tp_allreduce_overlapped`** (`crates/synop-dist/src/subcubic_comm.rs`): Begrenzte asynchrone Kommunikationswarteschlange, die fertiggestellte Ausgabequadranten überlappt mit den verbleibenden Teil-GEMM-Wellen an `NcclCollectiveBackend` übergibt.
- **`DEFAULT_SW1_FLOP_FACTOR`**, **`DEFAULT_SW2_FLOP_FACTOR`**, **`SubCubicKvIwState`** (`crates/synop-serve/src/exec/subcubic_kv.rs`): Exakte `#[repr(u8)]`-4-Zustands-FSM für dynamisches Speichermanagement (`LowKtFullIw = 0`, `HighKtFullIw = 1`, `LargeKtPartialIw = 2`, `FreeKtPartialIw = 3`) unter `#![forbid(unsafe_code)]` und `INV-5` (null Schicht-6-Importe).
- **`dyadic_eviction_order`** (`crates/synop-serve/src/exec/subcubic_kv.rs`): BFS-Mittelpunkt-Permutation binärer Partitionierung (z. B. `8 -> [4, 2, 6, 1, 3, 5, 7, 0]`), die den Abstand GPU-residenter Schichten zwischen auf die CPU verdrängten $I^W$-Gruppen maximiert.
- **`SubCubicRooflineParams`**, **`CubicFallbackReason`**, **`IwStreamDescriptor`**, **`SubCubicExecutionChoice`** (`crates/synop-serve/src/exec/subcubic_kv.rs`): Deterministischer Roofline-Schätzer (`rtx_a6000_ada`, `h100_pcie_gen5`, `blackwell_b200`), der `SubCubicGpuCached`, `SubCubicCpuStreamed` (Prefill) oder `CubicFallback` (`BelowDimensionThreshold` / `StreamExceedsComputeDecodeCutoff` / `HostBufferUnavailable`) erzwingt.
- **`SubCubicKvControllerConfig`**, **`LayerGroupResidence`**, **`EvictionReceipt`**, **`SubCubicControllerTelemetry`**, **`SubCubicWeightKvController`** (`crates/synop-serve/src/exec/subcubic_kv.rs`): Zustandsbehafteter HBM-byteerhaltender Controller, der `PagedKvPool`-Speicherdruck (`on_kv_pool_pressure`, `on_kv_pool_freed`), dyadische Verdrängung (`evict_next_group`), invers-dyadische Wiederherstellung (`restore_next_group`), schichtweise Ausführungsplanung (`plan_layer_execution`) und eine auf 64 Einträge begrenzte Übergangshistorie verbindet.

---

## Vollständige verifizierte Bibliographie

| # | Autoren & Jahr | Titel des Papers | Publikationsort / Identifikator | Primäres SynOP-Crate & Objekte |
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
| 12 | Lemire (2019) | *Fast Random Integer Generation in an Interval* | ACM TOMACS 2019, `arXiv:1805.10941` | `synop-dtype`: `PhiloxRng` beschränktes Ganzzahl-Sampling |
| 13 | Smith (1962) | *Algorithm 116: Complex division* | CACM 5(8):435 | `synop-dtype`: `ComplexScalar`, `Complex64`, `Complex128`, `Complex256` |
| 14 | Duchi, Shalev-Shwartz, Singer & Chandra (2008) | *Efficient Projections onto the $\ell_1$-Ball for Learning in High Dimensions* | ICML 2008 | `synop-math`: `Manifold::Simplex`-Projektion |
| 15 | Halko, Martinsson & Tropp (2011) | *Finding Structure with Randomness: Probabilistic Algorithms for Constructing Approximate Matrix Decompositions* | SIAM Review 53(2), `arXiv:0909.4061` | `synop-tensor`: `RandomizedSpectralEngine::randomized_svd` |
| 16 | Higham (2005) | *The Scaling and Squaring Method for the Matrix Exponential Revisited* | SIAM J. Matrix Anal. Appl. 26(4) | `synop-tensor`: `ExactDecompositionEngine::matrix_exp` |
| 17 | Saad & Schultz (1986) | *GMRES: A Generalized Minimal Residual Algorithm for Solving Nonsymmetric Linear Systems* | SIAM J. Sci. Stat. Comput. 7(3) | `synop-tensor`: `KrylovIterativeSolver::solve_gmres` |
| 18 | Hestenes & Stiefel (1952) | *Methods of Conjugate Gradients for Solving Linear Systems* | J. Res. Nat. Bur. Standards 49(6) | `synop-tensor`: `KrylovIterativeSolver::solve_cg`, `solve_pcg` |
| 19 | Lanczos (1950) | *An Iteration Method for the Solution of the Eigenvalue Problem of Linear Differential and Integral Operators* | J. Res. Nat. Bur. Standards 45(4) | `synop-tensor`: `KrylovIterativeSolver::solve_minres` |
| 20 | Hutchinson (1990) | *A stochastic estimator of the trace of the influence matrix for Laplacian smoothing splines* | Commun. Stat. Simul. Comput. 19(2) | `synop-tensor` & `synop-inspect`: `hutchinson_trace`, `JacobianLens` |
| 21 | Chen, Xu, Zhang & Guestrin (2016) | *Training Deep Nets with Sublinear Memory Cost* | `arXiv:1604.06174` | `synop-graph`: `IrNode::remat_epoch`, `TracedTensor::checkpoint`, `cse_pass` |
| 22 | Loshchilov & Hutter (2019) | *Decoupled Weight Decay Regularization* | ICLR 2019, `arXiv:1711.05101` | `synop-math`: `AdamW` |
| 23 | Jordan et al. (2024); Liu et al. (2025) | *Muon is Scalable for LLM Training* | `arXiv:2502.16982` | `synop-math`: `Muon`, `muon_newton_schulz_5` |
| 24 | Chen et al. (2023) | *Symbolic Discovery of Optimization Algorithms* (Lion) | NeurIPS 2023, `arXiv:2302.06675` | `synop-math`: `Lion` |
| 25 | Shazeer & Stern (2018) | *Adafactor: Adaptive Learning Rates with Sublinear Memory Cost* | ICML 2018, `arXiv:1804.04235` | `synop-math`: `Adafactor` |
| 26 | Liu & Nocedal (1989) | *On the limited memory BFGS method for large scale optimization* | Mathematical Programming 45 | `synop-math`: `Lbfgs` |
| 27 | Foret, Kleiner, Mobahi & Neyshabur (2021) | *Sharpness-Aware Minimization for Efficiently Improving Generalization* | ICLR 2021, `arXiv:2010.01412` | `synop-math`: `Sam` |
| 28 | Kwon, Kim, Park & Choi (2021) | *ASAM: Adaptive Sharpness-Aware Minimization for Scale-Invariant Learning of Deep Neural Networks* | ICML 2021, `arXiv:2102.11600` | `synop-math`: `Sam` (adaptiver Skalierungsmodus) |
| 29 | Ren et al. (2021) | *ZeRO-Offload: Democratizing Billion-Scale Model Training* | USENIX ATC 2021, `arXiv:2101.06840` | `synop-math` & `synop-dist`: `AsyncGradOffloader`, `CpuOffloadPolicy` |
| 30 | Gupta, Koren & Singer (2018) | *Shampoo: Preconditioned Stochastic Tensor Optimization* | ICML 2018, `arXiv:1802.09568` | Positionierungsreferenz (`Muon` / `Lbfgs`) |
| 31 | Vyas et al. (2025) | *SOAP: Improving and Stabilizing Shampoo using Adam* | ICLR 2025, `arXiv:2409.11321` | Positionierungsreferenz (`Muon` / `AdamW`) |
| 32 | Defazio et al. (2024) | *The Road Less Scheduled* (Schedule-Free) | NeurIPS 2024, `arXiv:2405.15682` | Positionierungsreferenz (`LrScheduler` / `ReduceLROnPlateau`) |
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
| 43 | Veličković et al. (2018) | *Graph Attention Networks* | ICLR 2018, `arXiv:1710.10903` | `synop-nn`: `GatV2Conv` (Obermenge dynamischer Attention) |
| 44 | Brody, Alon & Yahav (2022) | *How Attentive are Graph Attention Networks?* (GATv2) | ICLR 2022, `arXiv:2105.14491` | `synop-nn`: `GatV2Conv` |
| 45 | Hamilton, Ying & Leskovec (2017) | *Inductive Representation Learning on Large Graphs* (GraphSAGE) | NeurIPS 2017, `arXiv:1706.02216` | `synop-nn`: `GraphSageConv` |
| 46 | Xu, Hu, Leskovec & Jegelka (2019) | *How Powerful are Graph Neural Networks?* (GIN) | ICLR 2019, `arXiv:1810.00826` | `synop-nn`: `GinConv` |
| 47 | Gilmer et al. (2017) | *Neural Message Passing for Quantum Chemistry* (MPNN) | ICML 2017, `arXiv:1704.01212` | `synop-nn`: `MpnnEdgeConv` |
| 48 | Schlichtkrull et al. (2018) | *Modeling Relational Data with Graph Convolutional Networks* (R-GCN) | ESWC 2018, `arXiv:1703.06103` | `synop-nn`: `RGcnConv` |
| 49 | Rampášek et al. (2022) | *Recipe for a General, Powerful, Scalable Graph Transformer* (GraphGPS) | NeurIPS 2022, `arXiv:2205.12454` | `synop-nn`: `GraphTransformerGpsBlock` |
| 50 | Neftci, Mostafa & Zenke (2019) | *Surrogate Gradient Learning in Spiking Neural Networks* | IEEE SPM 2019, `arXiv:1901.09948` | `synop-dtype` & `synop-nn`: `SurrogateKind`, `SurrogateEvaluator` |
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
| 62 | Liu et al. (2025) | *KAN: Kolmogorov-Arnold Networks* | ICLR 2025, `arXiv:2404.19756` | Positionierungsreferenz (`Fno2dBlock` / `NeuralOdeAdjoint` / `pinn_pde_derivatives`) |
| 63 | Glorot & Bengio (2010) | *Understanding the Difficulty of Training Deep Feedforward Neural Networks* | AISTATS 2010 (PMLR 9) | `synop-nn`: `xavier_uniform`, `xavier_normal` |
| 64 | He, Zhang, Ren & Sun (2015) | *Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification* | ICCV 2015, `arXiv:1502.01852` | `synop-nn`: `kaiming_uniform`, `kaiming_normal` |
| 65 | Saxe, McClelland & Ganguli (2014) | *Exact solutions to the nonlinear dynamics of learning in deep linear neural networks* | ICLR 2014, `arXiv:1312.6120` | `synop-nn` & `synop-inspect`: `orthogonal`, `DynamicalIsometryProfile` |
| 66 | Mezzadri (2007) | *How to Generate Random Matrices from the Classical Compact Groups* | Notices of the AMS, `arXiv:math-ph/0609050` | `synop-nn`: `orthogonal` (Haar-Vorzeichenkorrektur) |
| 67 | Yao, Gholami, Keutzer & Mahoney (2020) | *PyHessian: Neural Networks Through the Lens of the Hessian* | IEEE BigData 2020, `arXiv:1912.07145` | `synop-inspect`: `HessianSpectrumProbe`, `HessianSpectrumReport` |
| 68 | Kornblith, Norouzi, Lee & Hinton (2019) | *Similarity of Neural Network Representations Revisited* | ICML 2019, `arXiv:1905.00414` | `synop-inspect`: `RepresentationSimilarityProbe` (Linear CKA) |
| 69 | Martin & Mahoney (2021) | *Implicit Self-Regularization in Deep Neural Networks: Evidence from Random Matrix Theory and Implications for Learning* | JMLR 22(165), `arXiv:1810.01075` | `synop-inspect`: `ParamMatrixSpectralAnalyzer` (ESD / Hill $\hat{\alpha}$) |
| 70 | Strassen (1969) | *Gaussian Elimination is not Optimal* | Numerische Mathematik 13(4):354–356 | `synop-compute`: `SubCubicRecursion`, `subcubic_matmul` |
| 71 | Winograd (1971) | *On Multiplication of 2×2 Matrices* | Linear Algebra and its Applications 4(4):381–388 | `synop-compute`: 8-Eingangs- / 7-Produkt- / 7-Ausgangs-`subcubic.rs` & `subcubic_sw.cu` |
| 72 | Chen, Kerr, Cai, Kosaian, Wu, Ding & Xie (2024) | *EVT: Accelerating Deep Learning Training with Epilogue Visitor Tree* (+ NVIDIA CUTLASS 3.x CuTe) | ASPLOS '24, DOI `10.1145/3620666.3651369` | `synop-compute`: `CuteLayout`, `SwizzleAtom`, `TiledMmaAtom`, `MainloopSchedule`, `PrologueVisitor`, `EpilogueNode`, `EvtPlan`, `evt_matmul` |
| 73 | Jangda (2026) | *SubCuber: Compiling Strassen-like Matrix Multiplication Algorithms to Fast CUDA Kernels* | PACMPL / PLDI 2026 | `synop-compute`: `SubCubicPlan`, `subcubic_sw.cu` ($\mathcal{K}_1 + 6\times\mathcal{K}_4$-Fusion) |
| 74 | Jangda (2026) | *SubCubic-LLM: Faster Inference and Training of Large Language Models using Strassen-like Matrix Multiplication Algorithms* | `arXiv:2612.40290` | `synop-compute`, `synop-dist`, `synop-serve`: `SubCubicPermutationPlan`, `PrecomputedWeightInputSums`, `subcubic_matmul_swiglu_fused`, `SwOutputDependencyGraph`, `SubCubicTileInterleaver`, `SubCubicCommQueue`, `SubCubicWeightKvController`, `dyadic_eviction_order` |
