# Volumen 6: Numérica central, cuantización de bajos bits, Autograd/JIT, optimizadores, paralelismo distribuido (FSDP2), dominios científicos/GNN/SNN y diagnóstico

:::tldr
- **Alcance de la enciclopedia** | Referencia fundamentada de artículos de investigación a implementación que mapea **74 artículos verificados en la web** sobre **488+ objetos Rust literales** a través de `synop-dtype`, `synop-compute`, `synop-math`, `synop-tensor`, `synop-graph`, `synop-dist`, `synop-nn`, `synop-serve`, `synop-inspect`, `synop-io` y `synop-translate` (además de fronteras HAL en `synop-hal`).
- **Ingeniería sin aproximaciones** | SoftFloat IEEE-754 en Rust puro `#![no_std]`/`#![forbid(unsafe_code)]` y 26 códecs de cuantización integrados (`MXFP4`/`MXFP6`/`MXFP8`, `NVFP4`, `NF4`, `AWQ`, `GPTQ`, `BitNet b1.58`, `HQQ`, cuantizaciones K/I de `GGUF`, `TurboQuant`/`QJL`), disposición/*swizzle* nativo CUTLASS 3.x CuTe + árbol de visitantes componible PVT/EVT + motor Strassen–Winograd de SubCubic-LLM (`arXiv:2612.40290`), PRNG determinista `Philox4x32`, diferenciación automática de doble modo (`Tape`, `DualTensor`, `IrGraph` SSA estático + fusión general de DAG + CUDA Graph), 13 optimizadores + 9 planificadores, colectivas FSDP2/HSDP 2D y LLM 5D sobre `libnccl.so.2` cargada dinámicamente con `dlopen` en tiempo de ejecución, módulos GNN/SNN/SciML, diagnósticos espectrales/Jacobiano/CKA/SQNR, E/S `mmap` sin Pickle y álgebra de pesos Hub-and-Spoke.
- **Fundamentación estricta y transparencia de alcance** | Cada identificador, ruta de módulo, disposición de bytes y constante que figura a continuación se ha verificado directamente contra el árbol de código fuente en Rust; la literatura comparada sin un `struct` Rust independiente dedicado (`Shampoo`, `SOAP`, `Schedule-Free`, `KAN`) se posiciona explícitamente frente a las primitivas implementadas (`Muon`, `Lbfgs`, `Sam`, `LrScheduler`, `Fno2dBlock`, `NeuralOdeAdjoint`, `ImplicitIftSolver`, `pinn_pde_derivatives`) en lugar de fabricarse.
:::

---

## Resumen de arquitectura: de los artículos a los objetos del sustrato

SynOP impone una jerarquía estricta de capas acíclicas desde la numérica a nivel de bits sin dependencias (`synop-dtype`) y la abstracción de SO/hardware (`synop-hal`), pasando por las matemáticas puras (`synop-math`), el álgebra lineal de tensores (`synop-tensor`), la compilación estática (`synop-graph`), el paralelismo distribuido (`synop-dist`), los módulos neuronales de dominio (`synop-nn`), el diagnóstico de solo lectura (`synop-inspect`), la E/S sin copias (`synop-io`) y la traducción entre frameworks (`synop-translate`).

```mermaid
flowchart LR
    subgraph M["Fundamentos matemáticos (synop-math / synop-dtype)"]
        M1["SoftFloat y numérica de bits (FloatSpec / GenericSoftFloatEngine / Fp8Codec / Philox4x32)"]
        M2["Códecs de cuantización (Mxfp4Codec / Nvfp4TwoLevelCodec / Nf4DoubleQuantCodec / AwqInt4Codec / GptqInt4Codec / BitNet158Codec / TurboQuantCodec)"]
        M3["Typestates y seguridad (FiniteF32 / UnitIntervalF32 / TypedTensor / DeviceNumericStatus / VerifiedGrads)"]
        M4["Geometría y probabilidad (Manifold / PoincareBall / StiefelManifold / SO3 / SE3 / AnalysisEngine / Dirichlet)"]
    end

    subgraph L["Numérica, álgebra lineal y cómputo SubCubic (synop-compute / synop-tensor / synop-hal)"]
        L1["Descomposiciones exactas (ExactDecompositionEngine / CusolverDnVTable / CudaLinalgBackend)"]
        L2["Funciones matriciales (matrix_exp Pade-13 / matrix_sqrt_spd / newton_schulz_orthogonalize)"]
        L3["Krylov y espectral aleatorizada (KrylovIterativeSolver / gpu_dot_f32 / RandomizedSpectralEngine)"]
        L4["Primitivas dispersas y espaciales (CooMatrix / CsrMatrix / knn_search / radius_search / scatter_reduce)"]
        L5["CUTLASS 3.x CuTe, EVT y SubCubic-LLM (CuteLayout / SwizzleAtom / EvtPlan / SubCubicPlan / SubCubicCommQueue / SubCubicWeightKvController)"]
    end

    subgraph G["Autograd, JIT, optimizadores y distribuido (synop-graph / synop-math / synop-dist)"]
        G1["Autograd de doble modo e IR SSA (Tape / DualTensor / IrGraph / GraphTracer / checkpoint)"]
        G2["Compilador y JIT por niveles (general_fusion_pass / MemoryPlanner / GraphExecutor / TieredJitEngine / SynopModelContainer)"]
        G3["Optimizadores y planificadores (AdamW / Muon / Lion / Adafactor / Lbfgs / Sam / AsyncGradOffloader / CosineWarmupScheduler)"]
        G4["Distribuido y FSDP2 (DTypeCompatibilityResolver / DeviceMesh / DTensor / FullyShardedModel / RingAttentionCp / ZeroBubblePpSchedule / DualPipeSchedule)"]
    end

    subgraph D["GNN, SNN, SciML e inicialización (synop-nn / synop-math)"]
        D1["Redes neuronales de grafos (GcnConv / GatV2Conv / GraphSageConv / GinConv / MpnnEdgeConv / RGcnConv / GraphTransformerGpsBlock)"]
        D2["Spiking y neuromórficas (PlifNeuron / AlifNeuron / AelifNeuron / IzhikevichNeuron / BitPackedSpikeLinear / EpropLinear / SpikformerBlock)"]
        D3["ML científico e implícito (SpectralConv2d / Fno2dBlock / TttLinearBlock / NeuralOdeAdjoint / ImplicitIftSolver / pinn_pde_derivatives)"]
        D4["Inicialización de pesos (xavier_uniform / kaiming_normal / orthogonal Haar-QR / trunc_normal)"]
    end

    subgraph I["Diagnóstico, E/S y traducción (synop-inspect / synop-io / synop-translate)"]
        I1["Sondas espectrales y de gradientes (JacobianLens / GradientChecker / NormChecker / DiagnosticsSuite / HessianSpectrumProbe)"]
        I2["Forense y geometría (ActivationDistributionProbe / RepresentationSimilarityProbe / QuantSensitivityForensics / ParamMatrixSpectralAnalyzer)"]
        I3["E/S sin Pickle y traducción (MmapFile / GgufFile / deserialize_safetensors / SynopTranslationHub / WeightTranslator)"]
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

## Parte I: Numérica central, seguridad mediante typestates, SoftFloat, cuantización de bajos bits y PRNG basado en contadores

Crates principales: `crates/synop-dtype/src/` (`#![no_std]`, `#![forbid(unsafe_code)]`, cero dependencias externas, cero `libm`), `crates/synop-hal/src/core/types.rs`, `crates/synop-compute/src/` y `crates/synop-dist/src/dtype_compat.rs`.

### 1.1 SoftFloat IEEE-754 parametrizado, aritmética compleja y formatos de almacenamiento

**Cita del artículo**
- **R. L. Smith (1962)**, *"Algorithm 116: Complex division"*, *Communications of the ACM*, 5(8):435.

**Formulación matemática central**
Para evitar desbordamientos (*overflow*) o subdesbordamientos (*underflow*) intermedios al evaluar $\frac{a + bi}{c + di}$ cerca de los límites de exponente IEEE-754, el algoritmo de Smith ramifica según $|c| \ge |d|$ frente a $|d| > |c|$:
$$
r = \frac{d}{c}, \quad \text{denom} = c + d \cdot r, \quad \frac{a + bi}{c + di} = \frac{a + b r}{\text{denom}} + i \frac{b - a r}{\text{denom}} \quad (|c| \ge |d|)
$$
y simétricamente con $r = c / d$ cuando $|d| > |c|$, eliminando el cálculo cuadrático de $c^2 + d^2$.

Para miniflotantes arbitrarios definidos por un ancho total en bits $W$, bit de signo $S \in \{0, 1\}$, ancho de exponente $E$, ancho de mantisa $M$ y sesgo $B$, la decodificación de tipo IEEE-754 calcula $(-1)^s \cdot 2^{e - B} \cdot (1 + m \cdot 2^{-M})$ para valores normales y $(-1)^s \cdot 2^{1 - B} \cdot (m \cdot 2^{-M})$ para subnormales, con redondeo exacto de empate a par (*tie-to-even*), redondeo a impar (*round-to-odd*, para inmunidad frente al doble redondeo) o redondeo estocástico respaldado por Philox:
$$
\mathrm{SR}(x) = \begin{cases} \lceil x \rceil_q & \text{with prob. } \frac{x - \lfloor x \rfloor_q}{\lceil x \rceil_q - \lfloor x \rfloor_q} \\ \lfloor x \rfloor_q & \text{otherwise.} \end{cases}
$$

**Desglose objeto por objeto**
- **`StorageFormat`** (`crates/synop-dtype/src/format.rs`): Descriptor `Copy` de 8 bytes que unifica escalares densos (`Dense(ScalarDType)`), descriptores flotantes personalizados compactos (`CompactFloat(CompactFloatSpec)`), esquemas integrados de cuantización por bloques (`Quant(QuantScheme)`) y códecs abiertos de cuantización fuera del árbol (`CustomQuant(CustomQuantId)`).
- **`ScalarDType`** (`crates/synop-dtype/src/format.rs`): `enum` de 1 byte optimizado con nicho no nulo que enumera 33 formatos escalares repartidos entre flotantes (`F64`, `F32`, `F16`, `BF16`, `TF32`, `F128`), 9 variantes de FP8 (`F8E4M3FN`, `F8E5M2`, `F8E4M3FNUZ`, `F8E5M2FNUZ`, `F8E8M0FNU`, `F8E5M3FNU`, `F8E3M4`, `F8E4M3`, `F8E4M3B11FNUZ`), flotantes sub-byte (`F6E3M2`, `F6E2M3`, `F4E2M1`), escalares complejos (`Complex64`, `Complex128`, `Complex256`), enteros con/sin signo (`I64`, `I32`, `I16`, `I8`, `I4`, `U64`, `U32`, `U16`, `U8`, `U4`) y `Bool`. Garantiza `size_of::<Option<ScalarDType>>() == 1`.
- **`CompactFloatSpec`** (`crates/synop-dtype/src/format.rs`): Descriptor `NonZeroU32` de 4 bytes empaquetado a nivel de bits que codifica disposiciones arbitrarias de punto flotante personalizadas sin reserva en el *heap*.
- **`CustomQuantId`** (`crates/synop-dtype/src/format.rs`): Manejador tipado de 2 bytes que indexa códecs de cuantización abiertos fuera del árbol registrados en `CustomQuantRegistry`.
- **`AccumulationPolicyTable`** (`crates/synop-dtype/src/format.rs`): Tabla de consulta de políticas en tiempo de compilación que mapea pares `(input_dtype, weight_dtype)` a anchos mínimos seguros de acumulador (p. ej., `F16`/`BF16`/`FP8` -> `F32`, `F64` -> `F64`), evitando la cancelación catastrófica en productos internos de baja precisión.
- **`FloatSpec`**, **`GenericSoftFloatEngine`**, **`RoundingMode`**, **`OverflowPolicy`**, **`ZeroPolicy`**, **`NanEncoding`** (`crates/synop-dtype/src/softfloat.rs`): `FloatSpec` es una especificación declarativa de formato de 16 bytes y 10 atributos (`total_bits`, `exp_bits`, `mantissa_bits`, `bias`, `has_sign`, `has_inf`, `nan_encoding`, `zero_policy`, `overflow_policy`, `subnormals`). `GenericSoftFloatEngine` ejecuta `encode_f64` / `decode_to_f64` exactos a nivel de bits en aritmética entera pura `#![no_std]` en las 5 variantes de `RoundingMode` (`TowardZero`, `NearestEven`, `TiesAway`, `RoundToOdd`, `Stochastic(PhiloxKey)`), preservando un comportamiento idéntico bit a bit en CPU, CUDA, ROCm, Metal y WASM sin `libm`.
- **`ScalarCodec`**, **`ComplexScalar`**, **`F16`**, **`BF16`**, **`TF32`**, **`Complex64`**, **`Complex128`**, **`F128`**, **`Complex256`** (`crates/synop-dtype/src/scalar.rs`): Envoltorios *newtype* de coste cero sobre representaciones crudas de bits que implementan `ScalarCodec` (conversiones `f32`/`f64` exactas a nivel de bits) y `ComplexScalar` (división mediante el Algoritmo 116 de Smith, `abs` con hipotenusa escalada que evita el desbordamiento de $a^2 + b^2$ y cuádruple precisión por software IEEE-128 `F128` / `Complex256` para EDO rígidas y solucionadores de valores propios mal condicionados).

---

### 1.2 Formatos FP8 y validación SWAR sin ramificaciones

**Cita del artículo**
- **P. Micikevicius, D. Stosic, N. Burgess, M. Cornea, P. Dubey, R. Grisenthwaite, S. Ha, A. Heinecke, P. Judd, J. Kamalu, N. Mellempudi, S. Oberman, M. Shoeybi, M. Siu & H. Wu (NVIDIA, Arm, Intel, 2022)**, *"FP8 Formats for Deep Learning"*, `arXiv:2209.05433`.

**Formulación matemática central**
Micikevicius et al. estandarizan dos formatos complementarios de punto flotante de 8 bits:
- **E4M3FN** (1 signo, 4 exponente, 3 mantisa, sesgo 7, solo finitos, normal máximo $448.0$, NaN en `0x7F`/`0xFF`): prioriza la precisión de mantisa para activaciones y pesos en la pasada *forward*.
- **E5M2** (1 signo, 5 exponente, 2 mantisa, sesgo 15, Inf/NaN IEEE, normal máximo $57{,}344.0$): iguala el rango dinámico de FP16 para los gradientes en la pasada *backward*.

**Desglose objeto por objeto**
- **`Fp8Codec`** (`crates/synop-dtype/src/fp8.rs`): Trait unificado que provee `encode_f32`, `decode_f32`, `is_nan` y códecs por lotes sobre *slices* con tablas `DECODE_LUT: [f32; 256]` de 256 entradas residentes en caché L1 en tiempo de compilación ($1\text{ KiB}$ por formato), eliminando errores de predicción de salto en tiempo de ejecución durante la descuantización.
- **`F8E4M3FN`**, **`F8E5M2`**, **`F8E4M3FNUZ`**, **`F8E5M2FNUZ`**, **`F8E8M0FNU`**, **`F8E5M3FNU`**, **`F8E3M4`**, **`F8E4M3`**, **`F8E4M3B11FNUZ`** (`crates/synop-dtype/src/fp8.rs`): Familia completa de 9 variantes FP8 que cubre NVIDIA Hopper/Ada/Blackwell (`E4M3FN`, `E5M2`), formatos sin cero negativo de AMD MI300 CDNA3 (`E4M3FNUZ`, `E5M2FNUZ`), exponentes de escala compartidos potencia de dos de OCP MX (`E8M0FNU`) y Graphcore/Gaudi (`E4M3B11FNUZ`).
- **`swar_has_nan_u64`** (`crates/synop-dtype/src/fp8.rs`): Detector de NaN sin ramificaciones SIMD-Within-A-Register (SWAR) de 8 carriles que opera sobre palabras `u64` empaquetadas (8 elementos FP8 por ciclo) usando comparaciones sin acarreo por máscara de bits, permitiendo validación con ramificación $O(1)$ antes del despacho a GPU/NPU.

---

### 1.3 Typestates en tiempo de compilación, dominios finitos y guarda de DType de hardware

**Formulación de sistemas central**
El hardware IEEE-754 no puede evitar la generación de `NaN`/`Inf` dentro de las unidades aritméticas (`0 / 0`, desbordamiento de exponente), mientras que las comprobaciones síncronas en el anfitrión tras cada kernel detienen las colas de comandos de la GPU. SynOP aplica seguridad numérica a través de tres fronteras de sobrecarga cero:
1. *Newtypes* de dominio escalar (`#[repr(transparent)]`, canonizando `-0.0 -> +0.0` de modo que `Eq`/`Hash`/`Ord` sean totales).
2. Typestates fantasma de tensores (`Unverified` -> `MaskSafe` / `Finite`) acoplados a un cerrojo atómico de fallos de 4 bytes en el dispositivo (`DeviceNumericStatus`) leído una vez por paso del optimizador.
3. Negociación previa al lanzamiento de capacidades de hardware/toolkit/NCCL que calcula de forma independiente el DType de cómputo y el DType de transporte de colectivas en rangos individuales o clústeres multi-GPU heterogéneos.

**Desglose objeto por objeto**
- **`FiniteF32`**, **`FiniteF64`**, **`PositiveF32`**, **`NonNegativeF32`**, **`UnitIntervalF32`**, **`LogProbF32`** (`crates/synop-dtype/src/finite.rs`): Typestates escalares `#[repr(transparent)]` de 4/8 bytes que garantizan `is_finite()`, `> 0.0`, `>= 0.0`, `[0.0, 1.0]` y `(-inf, 0.0]` respectivamente en el momento de su construcción. Cero sobrecarga de memoria y normalización canónica de `-0.0`.
- **`NonFiniteError`**, **`DomainScalarError`**, **`validate_slice_f32`**, **`validate_slice_f64`** (`crates/synop-dtype/src/finite.rs`): Validadores de frontera que rechazan escalares no finitos en puntos de entrada FFI, checkpoints y configuración sin provocar *panic*.
- **`Access`**, **`Mutable`**, **`Immutable`**, **`MutKey`** (`crates/synop-dtype/src/finite.rs`): Marcadores fantasma sellados de tamaño cero que separan en tiempo de compilación las vistas de solo lectura de los búferes mutables de forma exclusiva.
- **`DeviceAddr` (`NonZeroU64`) e invariante de reserva `NonZeroUsize`** (`crates/synop-hal/src/core/types.rs`): Codifica direcciones virtuales de GPU no nulas y capacidades en bytes estrictamente positivas en el sistema de tipos del HAL (`size_of::<Option<DeviceAddr>>() == 8`), impidiendo lanzamientos en dispositivo con punteros nulos.
- **`TypedTensor<S>` (`Unverified` / `MaskSafe` / `Finite`) y `DeviceNumericStatus`** (`crates/synop-compute/src/`): Máquina de estados fantasma de cero bytes que distingue entre entradas externas sin verificar, tensores de máscara aditiva que legítimamente portan `-Inf` y activaciones/pesos estrictamente finitos; `DeviceNumericStatus` es un cerrojo de 4 bytes en el dispositivo que registra máscaras de bits de fallo y la primera etiqueta de operación infractora sin ninguna sincronización con el anfitrión por operación.
- **`DTypeCompatibilityResolver`**, **`RuntimeSystemProfile`**, **`DTypeFallbackPolicy`**, **`DTypeConflictReason`**, **`DTypeResolutionReport`** (`crates/synop-dist/src/dtype_compat.rs`): Guarda concreto de DType de hardware de SynOP superpuesto a `synop_hal::GpuArchProfile` y `NcclApiVTable::version_tuple()`. `resolve_rank` y `resolve_nvfp4` validan de forma independiente `resolved_compute` (ISA de SM/ROCm/Metal + versión de toolkit CUDA/ROCm, p. ej., CUDA $\ge 11.8$ para FP8, CUDA $\ge 12.8$ + SM100/SM120 para NVFP4) y `resolved_collective_wire` (NCCL $\ge 2.24$ para reducciones FP8 nativas; de lo contrario, separando de forma segura el cómputo en FP8 del transporte por red en BF16/U8). `negotiate_cluster_dtype` calcula el mínimo común denominador de todo el clúster en GPUs heterogéneas, devolviendo `bottleneck_rank`, recomendación de `GradScaler` en retroceso `BF16 -> F16` y aplicando `AutoFallback` frente a `StrictError`.

---

### 1.4 Microescalado (OCP MX y Blackwell NVFP4), cuantización de solo pesos para LLM, cuantizaciones K/I de GGUF y TurboQuant/QJL

**Citas de artículos**
- **B. Darvish Rouhani et al. (Microsoft, AMD, Intel, NVIDIA, Qualcomm et al., 2023)**, *"Microscaling Data Formats for Deep Learning"*, `arXiv:2310.10537` (OCP MX Specification v1.0).
- **T. Dettmers, A. Pagnoni, A. Holtzman & L. Zettlemoyer (NeurIPS 2023)**, *"QLoRA: Efficient Finetuning of Quantized LLMs"*, `arXiv:2305.14314`.
- **J. Lin, J. Tang, H. Tang, S. Yang, W.-M. Chen, W.-C. Wang, G. Xiao, X. Dang, C. Gan & S. Han (MLSys 2024)**, *"AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration"*, `arXiv:2306.00978`.
- **E. Frantar, S. Ashkboos, T. Hoefler & D. Alistarh (ICLR 2023)**, *"GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers"*, `arXiv:2210.17323`.
- **S. Ma, H. Wang, L. Ma et al. (Microsoft Research, 2024)**, *"The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits"*, `arXiv:2402.17764`.
- **H. Badri & A. Shaji (Mobius Labs, 2023)**, *"Half-Quadratic Quantization of Large Machine Learning Models"* (HQQ).
- **A. Zandieh, M. Daliri & I. Han (AAAI 2025)**, *"QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead"*, `arXiv:2406.03482`.
- **A. Zandieh, M. Daliri, M. Hadian & V. Mirrokni (Google Research, 2025)**, *"TurboQuant: Online Vector Quantization with Near-Optimal Distortion Rate"*, `arXiv:2504.19874`.
- *(Nota: SmoothQuant — Xiao et al., ICML 2023, `arXiv:2211.10438` — está implementado como una sonda de calibración de solo lectura `ActivationDistributionProbe::compute_channel_equalization` en `synop-inspect`, detallada en la Parte VIII.)*

**Formulaciones matemáticas centrales**
- **Microescalado OCP (MX)**: Agrupa $k = 32$ elementos compartiendo un exponente sin signo potencia de dos $X = 2^{e_{\text{E8M0}} - 127}$, reconstruyendo $x_i = X \cdot P_i$ con $P_i \in \{\text{FP4 E2M1}, \text{FP6 E2M3}, \text{FP6 E3M2}, \text{FP8 E4M3}, \text{FP8 E5M2}\}$.
- **Escalado en dos niveles Blackwell NVFP4**: Reduce el tamaño de bloque a $k = 16$ elementos FP4 E2M1 (8 bytes) emparejados con una escala local fina `F8E4M3FN` $s_{\text{block}}$ y una escala gruesa de tensor FP32 $s_{\text{global}}$: $x_i = s_{\text{global}} \cdot s_{\text{block}} \cdot q_i$.
- **Cuantización doble NF4 (QLoRA)**: Cuantiza pesos normales estándar en 16 centroides cuantílicos equiprobables $q_k = \Phi^{-1}\!\left(\frac{k + 0.5}{16}\right)$ (asimétricos en torno al cero exacto) y, a continuación, cuantiza las propias escalas de bloque con punto flotante dinámico de 8 bits (`BNB_DYNAMIC_FP8_LUT`).
- **Aritmética ternaria BitNet b1.58**: Los pesos $w \in \{-1, 0, +1\}$ ($\log_2 3 \approx 1.585$ bits) sustituyen la multiplicación-acumulación por sumas y restas puras: $y = \gamma \sum_{w_i = +1} x_i - \gamma \sum_{w_i = -1} x_i$.
- **TurboQuant + bosquejo residual QJL**: Aplica una Transformada de Hadamard Aleatorizada ortogonal $y = \frac{1}{\sqrt{d}} H D x$ (convirtiendo coordenadas de cola pesada en entradas casi gaussianas i.i.d.), realiza cuantización escalar MSE de Lloyd-Max $\hat{y}$ y almacena un bosquejo residual de Johnson-Lindenstrauss de 1 bit $s = \mathrm{sign}(S (y - \hat{y}))$, obteniendo un estimador insesgado del producto interno:
$$
\langle q, x \rangle \approx \langle \tilde{q}, \hat{y} \rangle + \sqrt{\frac{\pi}{2}} \frac{\|y - \hat{y}\|_2}{d} \langle S \tilde{q}, s \rangle.
$$

**Desglose objeto por objeto**
- **`QuantScheme`**, **`QuantBlockSpec`**, **`ScaleGranularity`**, **`ScaleStorageMode`**, **`QuantCodecPair`**, **`QuantBlockRegistry`** (`crates/synop-dtype/src/quant/spec.rs`): Registro que unifica **26 variantes integradas de `QuantScheme`** tras el trait seguro para objetos `QuantCodecPair` (`encode_from_f32`, `decode_to_f32`, `block_elements`, `required_dst_bytes`, `required_scale_f32s`), permitiendo a los crates aguas abajo (`synop-compute`, `synop-inspect`, `synop-io`) operar polimórficamente sobre todos los esquemas de cuantización.
- **`Mxfp4Codec`**, **`Mxfp6E2M3Codec`**, **`Mxfp6E3M2Codec`**, **`Mxfp8E4M3Codec`**, **`Mxfp8E5M2Codec`** (`crates/synop-dtype/src/quant/microscaling/mxfp.rs`): Codificadores/decodificadores exactos OCP MX v1.0 por bloques de 32 elementos con selección de exponente compartido E8M0 (`floor(log2(max_abs)) - max_normal_exp`), empaquetado exacto de 6 bits (4 elementos / 3 bytes) y canalización del modo de redondeo.
- **`Nvfp4TwoLevelCodec`** (`crates/synop-dtype/src/quant/microscaling/nvfp4.rs`): Códec FP4 E2M1 de 16 elementos nativo de Blackwell (8 bytes de carga útil + 1 escala local `F8E4M3FN` por bloque + 1 escala global `f32` de tensor) diseñado para coincidir con la disposición MMA con escalado por bloques `tcgen05` de SM100/SM120.
- **`Nf4DoubleQuantCodec`** (`crates/synop-dtype/src/quant/weight_only/nf4.rs`): Implementa NF4 de QLoRA usando las tablas exactas `NF4_LUT: [f32; 16]` y `BNB_DYNAMIC_FP8_LUT: [f32; 256]` para escalas absmax con cuantización doble.
- **`AwqInt4Codec`** (`crates/synop-dtype/src/quant/weight_only/awq.rs`): Empaquetado/desempaquetado exacto AutoAWQ INT4 8 en 1 en `u32` siguiendo la permutación de bits intercalada `PACK_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]` / `UNPACK_ORDER` para una descuantización afín a los *warps*.
- **`GptqInt4Codec`** (`crates/synop-dtype/src/quant/weight_only/gptq.rs`): Soporta tanto GPTQ v1 (convención de sesgo `zero_point + 1`) como v2 (`zero_point`) en pesos empaquetados en `u32`, además de `decode_matrix_with_g_idx` para permutaciones de índices de grupo ordenados por activación (`desc_act`).
- **`BitNet158Codec`** (`crates/synop-dtype/src/quant/weight_only/bitnet.rs`): Codifica pesos ternarios $\{-1, 0, +1\}$ en palabras empaquetadas de 2 bits y `interleaved_i2s` (disposición compatible con `bitnet.cpp`), incorporando `dot_f32_add_only` (cero multiplicaciones en punto flotante) con una guarda SWAR de estado prohibido `0b11` que impide que patrones inválidos de 2 bits corrompan la acumulación.
- **`BnbFp4Codec`**, **`HqqInt4Codec`**, **`HqqInt2Codec`** (`crates/synop-dtype/src/quant/extended_llm.rs`): Códec de solo pesos BitsAndBytes FP4 E2M1 y códecs asimétricos por grupos de 4 bits y 2 bits de Half-Quadratic Quantization (HQQ) con resolución en forma cerrada del punto cero bajo norma $\ell_p$.
- **Códecs de bloque GGUF (`GgufBlockCodec`, `GgufScaleUnpacker`, `GgufQ4_0Block`, `GgufQ8_0Block`, `GgufQ4KBlock`, `GgufQ5KBlock`, `GgufQ6KBlock`, `GgufIq2XxsBlock`, `GgufIq4NlBlock`, `GgufQ4_1Codec`, `GgufQ2KCodec`, `GgufQ3KCodec`, `GgufIq4XsCodec`, `GgufIq3XxsCodec`, `GgufIq1SCodec`)** (`crates/synop-dtype/src/quant/gguf/`): Decodificadores/codificadores en Rust puro compatibles a nivel de disposición binaria con bloques heredados GGUF de llama.cpp (32 elementos `Q4_0`/`Q4_1`/`Q8_0`), superbloques K-quants de 256 elementos (`Q2_K`–`Q6_K` con desempaquetado de escalas/mínimos de 6 bits en `GgufScaleUnpacker`) e I-quants con matriz de importancia (`IQ1_S`, `IQ2_XXS` con búsqueda en retícula E8, `IQ3_XXS`, `IQ4_NL`, `IQ4_XS`).
- **`TurboQuantBits`**, **`TurboQuantCodec`**, **`TurboQuantVector`**, **`rht_forward_inplace`**, **`rht_inverse_inplace`**, **`quantize_mse_into`**, **`dequantize_mse_into`**, **`qjl_sketch_residual_into`**, **`qjl_residual_inner_product`** (`crates/synop-dtype/src/turboquant.rs`): Pila completa de cuantización vectorial TurboQuant + QJL en `#![no_std]` sin reservas de memoria que soporta diccionarios MSE de 1/2/3/4 bits, Transformada de Hadamard Aleatorizada en sitio $O(d \log d)$ para potencias de dos (con semilla de `PhiloxRng`) y corrección de sesgo del producto interno QJL de 1 bit para compresión de caché KV.

---

### 1.5 PRNG paralelo basado en contadores, picos empaquetados en bits y gradientes sustitutos

**Citas de artículos**
- **J. K. Salmon, M. A. Moraes, R. O. Dror & D. E. Shaw (SC11 Best Paper, 2011)**, *"Parallel Random Numbers: As Easy as 1, 2, 3"*, *Proceedings of SC11*.
- **D. Lemire (ACM TOMACS 2019)**, *"Fast Random Integer Generation in an Interval"*, `arXiv:1805.10941`.
- **E. O. Neftci, H. Mostafa & F. Zenke (IEEE Signal Processing Magazine 2019)**, *"Surrogate Gradient Learning in Spiking Neural Networks"*, `arXiv:1901.09948`.

**Formulación matemática central**
Philox4x32-10 es una biyección sin estado basada en contadores $E_k(c): \mathbb{Z}_{2^{32}}^4 \to \mathbb{Z}_{2^{32}}^4$ que itera 10 rondas de caja S de multiplicación alta/baja de tipo Feistel con incrementos de clave de Weyl $(W_0 = \texttt{0x9E3779B9}, W_1 = \texttt{0xBB67AE85})$ y multiplicadores $(M_0 = \texttt{0xD2511F53}, M_1 = \texttt{0xCD9E8D57})$. Dado que las salidas dependen exclusivamente de `(key, counter)`, cualquier hilo $t$ en cualquier núcleo de CPU o *warp* de CUDA calcula flujos pseudoaleatorios idénticos en $O(1)$ sin contención de bloqueos ni divergencia de estado.

El algoritmo casi sin divisiones de Lemire mapea un valor uniforme $x \in [0, 2^{32})$ sobre $[0, s)$ sin sesgo de módulo utilizando una multiplicación de ensanchamiento en `u64` $m = x \cdot s$ y un único umbral de rechazo $t = (-s) \bmod s$.

**Desglose objeto por objeto**
- **`Philox4x32`**, **`PhiloxKey`**, **`PhiloxRng`**, **`RngDomain`**, **`fnv1a_64`** (`crates/synop-dtype/src/rng.rs`): Motor Philox4x32-10 en Rust puro con 13 etiquetas tipadas de separación `RngDomain` (evitando correlaciones accidentales entre dropout, inicialización, SVD aleatorizada, sondas de Hutchinson, redondeo estocástico y rollouts de RL), bifurcación jerárquica determinista `.fork(substream_id)` mediante mezcla de dominios FNV-1a de 64 bits, enteros acotados sin sesgo de Lemire, gaussianas Box-Muller en `f32`/`f64` y extracciones exactas de Rademacher $\pm 1$.
- **`BitPackedWord`**, **`ActiveBitIter`**, **`BitPackedSliceCodec`** (`crates/synop-dtype/src/bitpacked.rs`): Palabra de picos binarios empaquetados de 64 bits (`u64`) que logra una compresión de memoria de $32\times$ respecto a activaciones `f32`; `ActiveBitIter` itera estrictamente sobre los bits activos mediante `trailing_zeros()` + borrado de bits de Brian Kernighan (`word &= word - 1`), convirtiendo multiplicaciones matriciales dispersas de SNN en sumas $O(\text{nnz})$ guiadas por eventos.
- **`SurrogateKind`**, **`SurrogateParams`**, **`SurrogateEvaluator`** (`crates/synop-dtype/src/bitpacked.rs`): Descriptor de gradiente sustituto `#[repr(C)]` de 16 bytes seguro para FFI que soporta 6 pseudoderivadas suaves de la función escalón de Heaviside (`FastSigmoid`, `Arctan`, `PiecewiseLinear`, `Gaussian`, `MultiGaussian`, `SuperSpike`) compartidas entre las pasadas *backward* de SNN en CPU y CUDA NVRTC.

---

## Parte II: Fundamentos matemáticos puros, variedades, grupos de Lie, probabilidad y operadores diferenciales

Crate principal: `crates/synop-math/src/` (`#![forbid(unsafe_code)]`, cero dependencias matemáticas externas).

### 2.1 Proyección sobre el símplex, variedades riemannianas, grupos de Lie e integración analítica

**Cita del artículo**
- **J. C. Duchi, S. Shalev-Shwartz, Y. Singer & T. D. Chandra (ICML 2008)**, *"Efficient Projections onto the $\ell_1$-Ball for Learning in High Dimensions"*, *Proceedings of ICML 2008*.

**Formulaciones matemáticas centrales**
- **Proyección euclidiana sobre el símplex de probabilidad $\Delta^{n-1}$ (Duchi et al. 2008)**: Ordena $u_1 \ge \dots \ge u_n$, localiza $\rho = \max\{j : u_j - \frac{1}{j}(\sum_{i=1}^j u_i - 1) > 0\}$, fija $\theta = \frac{1}{\rho}(\sum_{i=1}^\rho u_i - 1)$ y proyecta $w_i = \max(v_i - \theta, 0)$.
- **Modelo de la bola de Poincaré $\mathbb{D}_c^n$**: Métrica conforme $g_x = \lambda_x^2 I$ con $\lambda_x = \frac{2}{1 - c\|x\|^2}$, suma de Möbius $x \oplus_c y$, mapa exponencial $\exp_x^c(v)$, mapa logarítmico $\log_x^c(y)$ y distancia hiperbólica $d_c(x, y) = \frac{2}{\sqrt{c}} \operatorname{atanh}(\sqrt{c}\|-x \oplus_c y\|)$.
- **Curvatura riemanniana**: Símbolos de Christoffel de segunda especie $\Gamma^k_{ij} = \frac{1}{2} g^{kl}(\partial_i g_{jl} + \partial_j g_{il} - \partial_l g_{ij})$, tensor de Riemann $R^l_{ijk} = \partial_j \Gamma^l_{ik} - \partial_k \Gamma^l_{ij} + \Gamma^m_{ik}\Gamma^l_{mj} - \Gamma^m_{ij}\Gamma^l_{mk}$, tensor de Ricci $R_{ik} = R^j_{ijk}$, curvatura escalar $R = g^{ik} R_{ik}$ y curvatura seccional $K(u, v)$.
- **Grupos de Lie $\mathrm{SO}(3)$ y $\mathrm{SE}(3)$**: Mapa exponencial de Rodrigues $\exp([\omega]_\times) = I + \frac{\sin\theta}{\theta}[\omega]_\times + \frac{1-\cos\theta}{\theta^2}[\omega]_\times^2$ con respaldo de serie de Taylor cuando $\theta \to 0$ eliminando la singularidad $0/0$, más el jacobiano izquierdo en forma cerrada $V(\omega)$ para giros de cuerpo rígido en $\mathfrak{se}(3)$.

**Desglose objeto por objeto**
- **`Manifold`** (`crates/synop-math/src/geometry/manifolds.rs`): Enumeración unificada de proyección/retracción que cubre `Euclidean`, `Sphere` (proyección en $S^{n-1}$ y exp/log geodésicos), `Simplex` (proyección euclidiana exacta de Duchi et al. 2008) y `Birkhoff` (politopo doblemente estocástico mediante escalado iterativo estabilizado de Sinkhorn-Knopp).
- **`PoincareBall`** (`crates/synop-math/src/geometry/manifolds.rs`): Variedad hiperbólica parametrizada por curvatura ($c > 0$) con recorte de frontera $\|x\| \le (1 - \varepsilon)/\sqrt{c}$ que evita la divergencia de `atanh`, suma de Möbius, reescalado de gradiente riemanniano $\nabla_R = \lambda_x^{-2} \nabla_E$ y transporte paralelo.
- **`StiefelManifold`** (`crates/synop-math/src/geometry/manifolds.rs`): Variedad de marcos ortonormales $\mathrm{St}(n, p) = \{X \in \mathbb{R}^{n \times p} : X^T X = I_p\}$ que soporta proyección al espacio tangente $P_X(Z) = Z - X \operatorname{sym}(X^T Z)$ y retracción QR/Cayley.
- **`MetricTensor`**, **`christoffel_symbols`**, **`riemann_curvature_tensor`**, **`ricci_and_scalar_curvature`**, **`sectional_curvature`** (`crates/synop-math/src/geometry/manifolds.rs`): Primitivas de cálculo tensorial por diferencias finitas / analíticas que calculan invariantes locales de geometría diferencial en FP64 con verificación de simetría.
- **`SO3`**, **`SE3`** (`crates/synop-math/src/algebra/lie_groups.rs`): Grupos de Lie de rotación 3D y transformaciones de cuerpo rígido que implementan `exp`, `log`, `hat`, `vee`, `adjoint`, `compose` e `inverse` con guardas de serie de Taylor para ángulos pequeños ($\theta < 10^{-6}$) destinados a robótica, redes equivariantes en SE(3) y optimización de poses.
- **`ModRing`**, **`PrimeField`** (`crates/synop-math/src/algebra/`): Aritmética exacta de anillos modulares y cuerpos primos (inversión módulo primo $p$ mediante el algoritmo de Euclides extendido) para codificación algebraica, transformadas discretas de Fourier y kernels criptográficos/combinatorios.
- **`QuadratureRule`**, **`AnalysisEngine`**, **`CalculusMeta`**, **`CalculusOpKind`**, **`DifferentialTransform`**, **`Differential`** (`crates/synop-math/src/calculus.rs`): Motor de cálculo numérico en Rust puro que ofrece `QuadratureRule::{Trapezoid, Simpson, GaussLegendre4}`, `AnalysisEngine::{integrate_1d, integrate_tensor, ode_solve_rk4}` y metadatos componibles de operadores diferenciales (`DifferentialTransform`, `Differential`) que enlazan limpiamente el cálculo simbólico con el despacho de tensores.
- **`MathSpace`**, **`MathEngine`**, **`MathBridge`**, **`MathTensor`**, **`AnalyticScope`**, **`MathDomainController`** (`crates/synop-math/src/`): Plano de control de dominio que aísla la composición de operadores matemáticos y los ámbitos analíticos respecto a los búferes de cómputo crudos, garantizando cero viajes de ida y vuelta con copia al anfitrión cuando aplican backends de dispositivo.

---

### 2.2 Funciones especiales, distribuciones de probabilidad y teoría de la información

**Formulaciones matemáticas centrales**
- **Log-Gamma**: Aproximación de Lanczos de 9 términos ($g = 7$) que alcanza casi el épsilon de máquina de FP64 ($\approx 10^{-15}$) en todo $\mathbb{R}_{>0}$ con fórmula de reflexión para la continuación analítica.
- **Función de error $\operatorname{erf}(x)$**: Serie de potencias de Maclaurin para $|x| < 1.5$ empalmada suavemente con la fracción continua modificada de Lentz para $\operatorname{erfc}(x)$ en $|x| \ge 1.5$, evitando la cancelación catastrófica de series alternantes en las colas.
- **Distancia de Wasserstein 1D**: Transporte óptimo exacto mediante estadísticos de orden $W_1(p, q) = \int_{-\infty}^{\infty} |F_p(x) - F_q(x)|\,dx$ calculado en $O(n \log n)$ a través de funciones de distribución empíricas ordenadas.

**Desglose objeto por objeto**
- **`ln_gamma`**, **`digamma`**, **`erf_f64`** (`crates/synop-math/src/probability/distributions.rs`): Funciones especiales FP64 en Rust puro sin dependencia de `libm`, empleando coeficientes de Lanczos de 9 términos (`ln_gamma`), desplazamiento por recurrencia + expansión asintótica de Bernoulli (`digamma`) y método híbrido serie/fracción continua de Lentz (`erf_f64`).
- **`Categorical`**, **`Normal`**, **`Dirichlet`** (`crates/synop-math/src/probability/distributions.rs`): Distribuciones de probabilidad diferenciables que ofrecen log-probabilidad, entropía, divergencia KL y muestreo reparametrizado con semilla de Philox (`Normal::rsample`, `Dirichlet` mediante extracciones Gamma de Marsaglia-Tsang).
- **`shannon_entropy`**, **`cross_entropy`**, **`kl_divergence`**, **`js_divergence`**, **`wasserstein_1d`**, **`mutual_information_2d`** (`crates/synop-math/src/probability/information.rs`): Funcionales de teoría de la información estabilizados numéricamente que acotan términos de probabilidad nula ($0 \log 0 = 0$) y calculan la divergencia de Jensen-Shannon acotada en $[0, \ln 2]$.

---

## Parte III: Álgebra lineal exacta, Krylov, espectral aleatorizada y primitivas dispersas/espaciales

Crate principal: `crates/synop-tensor/src/linalg/` y `crates/synop-tensor/src/sparse_spatial/`.

### 3.1 Descomposiciones exactas, funciones matriciales y enlace en tiempo de ejecución con cuSOLVER

**Cita del artículo**
- **N. J. Higham (SIAM J. Matrix Anal. Appl. 2005 / SIAM Review 2009)**, *"The Scaling and Squaring Method for the Matrix Exponential Revisited"*, *SIAM J. Matrix Anal. Appl.* 26(4):1179–1193 (2005).

**Formulación matemática central**
Higham (2005) calcula $\exp(A)$ mediante escalado $B = 2^{-s} A$ con $s = \max(0, \lceil \log_2(\|A\|_1 / \theta_{13}) \rceil)$ donde $\theta_{13} = 5.371920351148152$, evaluando el aproximante diagonal de Padé $[13/13]$ $r_{13}(B) = (V - U)^{-1}(V + U)$ usando solo 6 multiplicaciones matriciales ($B_2 = B^2, B_4 = B_2^2, B_6 = B_2 B_4$), seguidas de $s$ elevaciones al cuadrado repetidas $R \leftarrow R^2$. Esto garantiza un error hacia atrás acotado por $u = 2^{-53}$ en FP64 sin sobreescalado.

**Desglose objeto por objeto**
- **`ExactDecompositionEngine`** (`crates/synop-tensor/src/linalg/exact/decompositions.rs` y `matrix_functions.rs`): Suite completa de álgebra lineal densa que proporciona `cholesky` (comprobación SPD), `lu` (pivoteo parcial), `qr` (reflexiones de Householder), `eigh` (Jacobi cíclico / valores propios simétricos tridiagonales), `svd` (Jacobi bilateral / Golub-Kahan), `triangular_solve`, `solve`, `inv`, `pinv` (Moore-Penrose mediante SVD con corte relativo), `slogdet`, `det`, `matrix_norm`, `nuclear_norm`, `cond`, variantes por lotes (`batched_cholesky`, `batched_solve`, `batched_svd`, `batched_eigh`), **`matrix_exp`** (Padé `[13/13]` de Higham 2005 con `THETA_13 = 5.371920351148152` exacto), **`matrix_sqrt_spd`** (espectral $Q \Lambda^{1/2} Q^T$ con recorte de valores propios) y **`newton_schulz_orthogonalize`** (factor polar $X_{k+1} = \frac{1}{2} X_k (3I - X_k^T X_k)$).
- **`SvdResult`**, **`QrResult`**, **`EighResult`**, **`LuResult`** (`crates/synop-tensor/src/linalg/exact/decompositions.rs`): Contenedores tipados de factores que garantizan invariantes dimensionales y la preservación del signo de los pivotes.
- **`LinalgBackend`**, **`LinalgBackendRegistry`**, **`CpuLinalgBackend`**, **`CudaLinalgBackend`**, **`CusolverDnVTable`**, **`CudaSolverHandle`** (`crates/synop-tensor/src/linalg/`): Registro conectable de backends que empareja `CpuLinalgBackend` en FP64 en Rust puro con `CudaLinalgBackend`, el cual carga dinámicamente `libcusolver.so.11` en tiempo de ejecución mediante `synop_hal::pal::DynamicLib` (`dlopen`/`LoadLibrary`, cero dependencia de enlace `-lcusolver` en tiempo de compilación) y envuelve `cusolverDnHandle_t` en un `CudaSolverHandle` RAII para una liberación segura.

---

### 3.2 Solucionadores Krylov libres de matriz y primitivas NVRTC residentes en GPU

**Citas de artículos**
- **M. R. Hestenes & E. Stiefel (1952)**, *"Methods of Conjugate Gradients for Solving Linear Systems"*, *Journal of Research of the National Bureau of Standards*, 49(6):409–436.
- **Y. Saad & M. H. Schultz (1986)**, *"GMRES: A Generalized Minimal Residual Algorithm for Solving Nonsymmetric Linear Systems"*, *SIAM J. Sci. Stat. Comput.*, 7(3):856–869.
- **C. Lanczos (1950)**, *"An Iteration Method for the Solution of the Eigenvalue Problem of Linear Differential and Integral Operators"*, *Journal of Research of the National Bureau of Standards*, 45(4):255–282.

**Formulación matemática central**
Dado un operador lineal implícito $A: \mathbb{R}^n \to \mathbb{R}^n$ accesible únicamente mediante productos matriz-vector $v \mapsto Av$, los métodos de Krylov minimizan los residuos sobre $\mathcal{K}_m(A, r_0) = \operatorname{span}\{r_0, A r_0, \dots, A^{m-1} r_0\}$:
- **CG / PCG**: Explota la $A$-conjugación para sistemas SPD ($A = A^T \succ 0$) con almacenamiento vectorial $O(1)$.
- **GMRES($m$)**: Construye una base ortonormal de Arnoldi $A V_m = V_{m+1} \bar{H}_m$ mediante **Gram-Schmidt modificado en doble pasada (MGS2)** para inmunidad ante la pérdida de ortogonalidad, resolviendo $\min_y \|\beta e_1 - \bar{H}_m y\|_2$ progresivamente mediante rotaciones planas de Givens.
- **MINRES**: Reduce sistemas simétricos indefinidos a una recurrencia tridiagonal de Lanczos resuelta mediante factorización QR incremental de Givens.

**Desglose objeto por objeto**
- **`LinearOperator`**, **`DenseLinearOperator`** (`crates/synop-tensor/src/linalg/exact/krylov.rs`): Abstracción de operador libre de matriz (`matvec`, `dim`) implementada uniformemente por `DenseLinearOperator`, la matriz dispersa `CsrMatrix` y el operador de diferenciación automática de segundo orden `HvpLinearOperator`.
- **`KrylovIterativeSolver`** (`crates/synop-tensor/src/linalg/exact/krylov.rs`): Implementa **`solve_cg`** (SPD), **`solve_pcg`** (CG preacondicionado), **`solve_gmres`** (GMRES reiniciado con doble reortogonalización MGS + rotaciones de Givens), **`solve_bicgstab`** (gradiente biconjugado estabilizado no simétrico) y **`solve_minres`** (Lanczos simétrico indefinido + Givens) con tolerancias explícitas de residuo y guardas contra colapso numérico.
- **`gpu_axpy_f32`**, **`gpu_axpby_f32`**, **`gpu_sub_f32`**, **`gpu_scale_copy_f32`**, **`gpu_lincomb3_f32`**, **`gpu_dot_f32`** (`crates/synop-tensor/src/linalg/gpu_krylov.rs`): Kernels vectoriales CUDA compilados con NVRTC que ejecutan las actualizaciones de Krylov íntegramente en la VRAM del dispositivo sin viajes de ida y vuelta por PCIe; `gpu_dot_f32` realiza una reducción en árbol mediante *warp-shuffle* + memoria compartida hacia acumuladores FP32/FP64.

---

### 3.3 Álgebra lineal espectral aleatorizada y estimación estocástica de la traza

**Citas de artículos**
- **N. Halko, P.-G. Martinsson & J. A. Tropp (SIAM Review 2011)**, *"Finding Structure with Randomness: Probabilistic Algorithms for Constructing Approximate Matrix Decompositions"*, `arXiv:0909.4061`, DOI `10.1137/090771806`.
- **M. F. Hutchinson (1990)**, *"A stochastic estimator of the trace of the influence matrix for Laplacian smoothing splines"*, *Communications in Statistics — Simulation and Computation*, 19(2):433–450.

**Formulaciones matemáticas centrales**
- **Buscador de rango aleatorizado + iteración de subespacio por potencias (Halko et al., Algoritmo 4.4 / 5.1)**: Genera un bosquejo gaussiano $\Omega \in \mathbb{R}^{n \times (k + p)}$ ($p$ vectores de sobremuestreo), forma $Y = (A A^T)^q A \Omega$ con reortonormalización QR en cada paso de potencia $q$ (evitando el subdesbordamiento de valores singulares), proyecta $B = Q^T A \in \mathbb{R}^{(k+p) \times n}$ y calcula la SVD exacta de la matriz diminuta $B = \tilde{U} \Sigma V^T \implies A \approx (Q \tilde{U}) \Sigma V^T$.
- **Estimador de traza de Hutchinson**: Para vectores de Rademacher $z_i \in \{-1, +1\}^n$ ($\mathbb{E}[z z^T] = I$ con varianza mínima entre sondas de media cero y varianza unitaria), $\operatorname{tr}(A) = \mathbb{E}[z^T A z] \approx \frac{1}{m} \sum_{i=1}^m z_i^T A z_i$.

**Desglose objeto por objeto**
- **`RandomizedSpectralEngine`** (`crates/synop-tensor/src/linalg/randomized.rs`): Motor espectral aleatorizado determinista con semilla de `PhiloxRng` que implementa:
  - `randomized_svd`: Buscador de rango de Halko-Martinsson-Tropp con iteraciones por potencias + estabilización QR intermedia + SVD truncada.
  - `randomized_eigh`: Descomposición propia simétrica aleatorizada mediante proyección de Rayleigh-Ritz $H = Q^T A Q$.
  - `hutchinson_trace`: Estimador estocástico de traza de Rademacher libre de matriz que opera directamente sobre cualquier `LinearOperator`.

---

### 3.4 Matrices dispersas y primitivas espaciales / de dispersión (*scatter*)

**Desglose objeto por objeto**
- **`CooMatrix`**, **`CsrMatrix`**, **`CsrDeviceBuffers`** (`crates/synop-tensor/src/sparse_spatial/sparse.rs`): Contenedores de álgebra lineal dispersa por coordenadas (COO) y por filas comprimidas (CSR) que soportan coalescencia/deduplicación, `spmm` (multiplicación matriz dispersa-densa), `impl LinearOperator for CsrMatrix` (conectándose directamente con `KrylovIterativeSolver`) y `CsrDeviceBuffers` para cargas sin copias de topologías dispersas residentes en GPU.
- **`KnnResult`**, **`knn_search`**, **`radius_search`**, **`ScatterReduceOp`**, **`scatter_reduce`**, **`scatter_softmax`** (`crates/synop-tensor/src/sparse_spatial/spatial.rs`): Construcción de nubes de puntos y grafos geométricos (`knn_search`, `radius_search`) emparejada con reducciones *scatter* segmentadas estabilizadas numéricamente (`Sum`, `Mean`, `Max`, `Min` y `scatter_softmax` estabilizado mediante log-sum-exp) que conforman la columna vertebral computacional de todas las capas GNN en `synop-nn`.

---

## Parte IV: Autograd de doble modo, compilador SSA estático, fusión general de DAG, *checkpointing* de gradientes y JIT por niveles

Crates principales: `crates/synop-math/src/{tape,forward_dual}.rs` y `crates/synop-graph/src/` (`#![forbid(unsafe_code)]`).

### 4.1 Cinta en modo inverso *eager*, *jets* de Taylor en modo directo y diferenciación implícita

**Formulaciones matemáticas centrales**
- **VJP en modo inverso**: Dado $y = f(x)$, registra instantáneas primales mínimas en una cinta (*tape*) en arena lineal y propaga adjuntos $\bar{x} = J_f(x)^T \bar{y}$ en orden topológico inverso en $O(1)$ pasadas por pérdida escalar.
- **Duales / *jets* de Taylor de orden arbitrario en modo directo**: Propaga polinomios truncados $x(\varepsilon) = \sum_{k=0}^K \frac{x^{(k)}}{k!} \varepsilon^k \pmod{\varepsilon^{K+1}}$ a través de reglas aritméticas, permitiendo derivadas direccionales exactas $D_v^k f(x)$, productos jacobiano-vector (JVP) y **productos hessiano-vector directo-sobre-inverso** libres de matriz $H(x) v = \nabla_x (\nabla_x f(x) \cdot v)$ sin materializar nunca $H \in \mathbb{R}^{n \times n}$.

**Desglose objeto por objeto**
- **`Tape`**, **`TrackedTensor`**, **`GradStore`**, **`NodeId`**, **`BoundaryVjpFn`** (`crates/synop-math/src/tape/mod.rs`): Arena de diferenciación automática en modo inverso *eager* que almacena aristas compactas `NodeId` y clausuras personalizadas `BoundaryVjpFn` (permitiendo que las capas implícitas, los sustitutos de SNN y los kernels CUDA fusionados registren reglas *backward* analíticas exactas sin contaminar el `enum` de operaciones).
- **`DiffLevelId`**, **`ForwardDualGuard`**, **`DualTensor`**, **`jvp`**, **`kth_directional_derivative`**, **`HvpLinearOperator`** (`crates/synop-math/src/forward_dual.rs`):
  - `DiffLevelId`: Etiqueta de perturbación `NonZeroU32` de 4 bytes que evita la confusión de perturbaciones en diferenciación anidada de orden superior.
  - `ForwardDualGuard`: Guarda de ámbito RAII `#[repr(C)]`, `!Send + !Sync` de 12 bytes que impone `MAX_NESTING_DEPTH = 32` para niveles anidados en modo directo en el hilo invocador.
  - `DualTensor`: *Jet* de Taylor truncado de orden arbitrario compatible con `jvp` y `kth_directional_derivative`.
  - `HvpLinearOperator`: Implementa `synop_tensor::linalg::LinearOperator`, alimentando directamente productos hessiano-vector a `KrylovIterativeSolver` (Newton-CG) y a `RandomizedSpectralEngine` / `HessianSpectrumProbe`.

---

### 4.2 IR SSA estática, *checkpointing* de gradientes, fusión general de DAG y JIT por niveles

**Cita del artículo**
- **T. Chen, B. Xu, C. Zhang & C. Guestrin (2016)**, *"Training Deep Nets with Sublinear Memory Cost"*, `arXiv:1604.06174`.

**Formulación matemática y de compilador central**
La diferenciación automática estándar en modo inverso almacena todas las activaciones de las $L$ capas (memoria $O(L)$). Particionar un grafo de cómputo en $\sqrt{L}$ segmentos de punto de control (*checkpoint*) descarta las activaciones internas durante la ejecución *forward* y rematerializa cada segmento bajo demanda durante la ejecución *backward*, reduciendo la memoria pico de activaciones a $O(\sqrt{L})$ a costa de una evaluación *forward* adicional por segmento. De forma crítica, cualquier pasada de Eliminación de Subexpresiones Comunes (CSE) DEBE respetar los límites de rematerialización; fusionar un nodo recalculado de vuelta con el valor *forward* original deshace silenciosamente el ahorro de memoria.

**Desglose objeto por objeto**
- **`IrGraph`**, **`IrNode`**, **`IrOp`**, **`ValueId`**, **`NodeId`**, **`ValueMeta`**, **`GraphBuilder`**, **`GraphTracer`**, **`TracedTensor`** (`crates/synop-graph/src/ir.rs` y `tracer.rs`): IR de grafos en Asignación Única Estática (SSA) donde cada `IrNode` porta `checkpoint_group: Option<u32>` y `remat_epoch: u32`. `GraphTracer` y `TracedTensor` capturan trazas imperativas de modelos en Rust/Python, incluidos los ámbitos `checkpoint`, directamente en grafos SSA canónicos.
- **`GradGraphResult`**, **`build_mse_backward_graph`**, **`build_ce_backward_graph`** (`crates/synop-graph/src/autodiff.rs`): Diferenciación en modo inverso a nivel de grafo que transforma un `IrGraph` *forward* en un grafo SSA conjunto *forward*+*backward* con rematerialización automática de segmentos (asignando nuevos valores `remat_epoch` a los segmentos de *checkpoint* recalculados).
- **`dce_pass`**, **`cse_pass`**, **`fusion_pass`**, **`general_fusion_pass`**, **`FusedRegionIr`**, **`FusedRegionKind`**, **`FusedMicroOp`**, **`FusionPolicy`**, **`GeneralFusionReport`**, **`optimize_graph`**, **`optimize_graph_general`**, **`PassReport`** (`crates/synop-graph/src/passes.rs` y `fusion/mod.rs`):
  - `cse_pass`: CSE **acotado por época** (clave `(op, inputs, remat_epoch)`) que garantiza que los nodos rematerializados por *checkpoint* nunca se fusionen ilegalmente de vuelta con las activaciones *forward*.
  - `fusion_pass`: Fusión por patrones para motivos canónicos de Transformer (`FusedAddRmsNorm`, `FusedBiasAct`).
  - `general_fusion_pass`: Fusión de regiones multioperación sobre DAGs arbitrarios que desciende subgrafos acíclicos elemento a elemento o de reducción a `FusedRegionIr` (`Elementwise1D`, `Elementwise2D`, `RowRmsNormFused`) expresados como programas planos de `FusedMicroOp` regidos por los presupuestos de registros/memoria compartida de `FusionPolicy`.
- **`MemoryPlanner`**, **`MemoryPlan`**, **`SlotSpec`**, **`StorageLoc`** (`crates/synop-graph/src/passes.rs`): Planificador estático de reutilización de búferes por intervalos de vida útil que asigna tiempos de vida SSA disjuntos a ranuras compartidas de memoria de dispositivo/anfitrión (`StorageLoc`), minimizando la reserva pico de VRAM antes de la ejecución.
- **`GraphExecutor`**, **`PointsToAliasDb`**, **`GuardKey7Layer`**, **`SymbolicGuardCache`**, **`SynopModelContainer`** (`crates/synop-graph/src/`):
  - `GraphExecutor`: Captura y reproduce subgrafos estáticos completos como un único CUDA Graph (`CUgraphExec`), eliminando la sobrecarga de lanzamiento desde el anfitrión.
  - `PointsToAliasDb`: Análisis estático de alias que impide la reutilización insegura de búferes en sitio (*in-place*).
  - `GuardKey7Layer` y `SymbolicGuardCache`: Guarda de especialización de 7 dimensiones (firma de forma, pasos/*strides*, dtype, dispositivo, disposición, aliasing y restricciones simbólicas) que almacena en caché artefactos compilados con cero falsos aciertos.
  - `SynopModelContainer`: Contenedor binario de empaquetado AOT (cabecera mágica `SYNPAOT3`) que agrupa IR serializada, planes de memoria y binarios de dispositivo compilados para un despliegue sin sobrecarga de compilación.
- **`SymEngine`**, **`SymVarId`**, **`SymExpr`**, **`SymConstraint`**, **`SymbolicJitExecutor`** (`crates/synop-graph/src/`): Motor de álgebra entera simbólica (`SymVarId` / `SymExpr` / `SymConstraint`) que habilita dimensiones dinámicas de lote/secuencia sin recompilar para cada forma.
- **`TieredJitEngine`**, **`JitTier`**, **`LoopedGraphRunner`**, **`CpuJitKernelCache`**, **`emit_x86_64_avx2_kernel`**, **`CodegenRegistry`**, **`CodegenTarget`**, **`verify_spirv_binary`** (`crates/synop-graph/src/tiered_jit.rs`): Pipeline de compilación multinivel que escala grafos calientes desde la interpretación *eager* pasando por la ejecución fusionada simbólica hasta la generación de código nativo (`emit_x86_64_avx2_kernel` en CPUs x86-64, PTX de CUDA NVRTC y binarios SPIR-V validados mediante `verify_spirv_binary`), además de `LoopedGraphRunner` para la reproducción de grafos de modelos *looped* recurrentes o de profundidad fija.

---

## Parte V: Optimizadores residentes en dispositivo y descargados (*offloaded*), compuertas de seguridad y planificadores de tasa de aprendizaje

Crate principal: `crates/synop-math/src/optim/` y `crates/synop-math/src/scheduler.rs`.

### 5.1 Optimizadores centrales de primer orden, adaptativos, ortogonalizados y de segundo orden

**Citas de artículos**
- **I. Loshchilov & F. Hutter (ICLR 2019)**, *"Decoupled Weight Decay Regularization"*, `arXiv:1711.05101`.
- **K. Jordan et al. (2024) & J. Liu, J. Su, X. Yao et al. (Moonshot AI, 2025)**, *"Muon is Scalable for LLM Training"*, `arXiv:2502.16982`.
- **X. Chen, C. Liang, D. Huang, E. Real, K. Wang, Y. Liu, H. Pham, X. Dong, T. Luong, C.-J. Hsieh, Y. Lu & Q. V. Le (NeurIPS 2023)**, *"Symbolic Discovery of Optimization Algorithms"* (Lion), `arXiv:2302.06675`.
- **N. Shazeer & M. Stern (ICML 2018)**, *"Adafactor: Adaptive Learning Rates with Sublinear Memory Cost"*, `arXiv:1804.04235`.
- **D. C. Liu & J. Nocedal (1989)**, *"On the limited memory BFGS method for large scale optimization"*, *Mathematical Programming*, 45:503–528.
- **P. Foret, A. Kleiner, H. Mobahi & B. Neyshabur (ICLR 2021)**, *"Sharpness-Aware Minimization for Efficiently Improving Generalization"* (SAM), `arXiv:2010.01412`.
- **J. Kwon, J. Kim, H. Park & I. K. Choi (ICML 2021)**, *"ASAM: Adaptive Sharpness-Aware Minimization for Scale-Invariant Learning of Deep Neural Networks"*, `arXiv:2102.11600`.
- **J. Ren, S. Rajbhandari, R. Yazdani Aminabadi, O. Ruwase, S. Yang, M. Zhang, D. Li & Y. He (USENIX ATC 2021)**, *"ZeRO-Offload: Democratizing Billion-Scale Model Training"*, `arXiv:2101.06840`.
- *Posicionamiento en literatura comparada (sin struct independiente separado)*: **V. Gupta, T. Koren & Y. Singer (ICML 2018)**, *"Shampoo: Preconditioned Stochastic Tensor Optimization"*, `arXiv:1802.09568`; **N. Vyas et al. (ICLR 2025)**, *"SOAP: Improving and Stabilizing Shampoo using Adam"*, `arXiv:2409.11321`; **A. Defazio et al. (NeurIPS 2024)**, *"The Road Less Scheduled"* (Schedule-Free), `arXiv:2405.15682`.

**Formulaciones matemáticas centrales**
- **AdamW (Loshchilov & Hutter 2019)**: Desacopla el decaimiento de pesos (*weight decay*) del preacondicionamiento adaptativo:
$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \quad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2, \quad \theta_t = (1 - \eta \lambda)\theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}.
$$
- **Muon + Newton-Schulz quíntico y escalado RMS de Moonshot (Jordan 2024; Liu et al. 2025)**: Ortogonaliza el momento de matrices ocultas 2D $B_t = \mu B_{t-1} + g_t$ hacia su factor polar $U V^T$ mediante 5 iteraciones quínticas:
$$
X_0 = \frac{B_t}{\|B_t\|_F + \varepsilon}, \quad X_{k+1} = a X_k + b (X_k X_k^T) X_k + c (X_k X_k^T)^2 X_k
$$
con coeficientes de pendiente óptimos $(a, b, c) = (3.4445, -4.7750, 2.0315)$, seguido de decaimiento de pesos desacoplado y ajuste RMS por relación de aspecto de Moonshot/Kimi $\eta_{\text{eff}} = \eta \cdot 0.2 \sqrt{\max(m, n)}$ para mantener la transferencia de hiperparámetros al escalar anchura y profundidad (los parámetros 1D y de *embedding* se enrutan a AdamW).
- **Lion (Chen et al. 2023)**: Actualización por signo con un solo momento que reduce a la mitad la memoria de estado del optimizador: $u_t = \operatorname{sign}(\beta_1 m_{t-1} + (1 - \beta_1) g_t)$, $m_t = \beta_2 m_{t-1} + (1 - \beta_2) g_t$, $\theta_t = (1 - \eta \lambda)\theta_{t-1} - \eta u_t$.
- **Adafactor (Shazeer & Stern 2018)**: Sustituye la matriz de segundo momento $V$ de tamaño $O(mn)$ por vectores factoriales de rango 1 por filas y columnas $R \in \mathbb{R}^m, C \in \mathbb{R}^n$: $\hat{V}_{ij} = R_i C_j / (\mathbf{1}^T R)$, reduciendo la memoria de estado a $O(m + n)$ con recorte del RMS de actualización.
- **SAM / ASAM (Foret et al. 2021; Kwon et al. 2021)**: Resuelve el objetivo minimax de agudeza $\min_\theta \max_{\|\epsilon\|_2 \le \rho} \mathcal{L}(\theta + \epsilon)$ mediante perturbación en dos pasos $\epsilon = \rho \frac{T_\theta^2 \nabla \mathcal{L}(\theta)}{\|T_\theta \nabla \mathcal{L}(\theta)\|_2}$ ($T_\theta = I$ para SAM, $T_\theta = \operatorname{diag}(|\theta|)$ para ASAM invariante a escala).
- **L-BFGS (Liu & Nocedal 1989)**: Recursión de doble bucle que reconstruye $H_k \nabla f_k$ a partir de los últimos $m$ pares de curvatura $(s_i, y_i)$ con búsqueda lineal con retroceso de Armijo y guarda de curvatura $s_i^T y_i > 0$.

**Desglose objeto por objeto**
- **`Optimizer`**, **`ParamGroup`**, **`OptimizerStateDict`** (`crates/synop-math/src/optim/mod.rs`): Trait unificado que define `step`, **`step_verified(&mut self, verified: VerifiedGrads<'_>)`**, sobreescrituras de hiperparámetros por grupo (`ParamGroup`) y `OptimizerStateDict` serializable en *checkpoints*.
- **`Sgd`**, **`Adam`**, **`AdamW`**, **`Rmsprop`**, **`Adagrad`**, **`Adadelta`**, **`NAdam`**, **`RAdam`** (`crates/synop-math/src/optim/sgd_adam.rs`): Familia completa de optimizadores de primer orden clásicos y adaptativos rectificados (incluyendo momento de Nesterov para `Sgd`, guarda de segundo momento máximo AMSGrad para `Adam`/`AdamW` y término de rectificación de varianza $\rho_t$ en `RAdam`).
- **`Lion`**, **`Adafactor`**, **`Muon`**, **`muon_newton_schulz_5`**, **`Lbfgs`** (`crates/synop-math/src/optim/second_order_muon.rs`):
  - `Lion`: Optimizador de un solo momento basado en signo.
  - `Adafactor`: Estimador de segundo momento factorizado sublineal con recorte RMS y tamaño de paso relativo.
  - `Muon` y `muon_newton_schulz_5`: Ortogonalizador quíntico de Newton-Schulz en 5 pasos (`a = 3.4445`, `b = -4.7750`, `c = 2.0315`) con manejo de transposición para matrices altas ($m > n$), guarda épsilon de normalización de Frobenius y escalado RMS por relación de aspecto de Moonshot/Kimi.
  - `Lbfgs`: Solucionador cuasi-Newton con historial acotado, recursión de doble bucle y búsqueda lineal de Armijo.
- **`Sam`** (`crates/synop-math/src/optim/sam.rs`): Envuelve cualquier optimizador base para ejecutar `first_step` (perturbación de ascenso) y `second_step` (actualización de descenso a partir del gradiente perturbado), soportando tanto `SAM` euclidiano como `ASAM` escalado por parámetros.
- **`AsyncGradOffloader`**, **`OffloadOptimizerKind`** (`crates/synop-math/src/optim/offload.rs`): Motor de optimización heterogéneo en CPU inspirado en ZeRO-Offload que soporta 7 variantes de optimizadores descargados (`Sgd`, `Adam`, `AdamW`, `Rmsprop`, `Lion`, `Adafactor`, `Muon`) sobre memoria de anfitrión bloqueada en página en esquema *ping-pong* de 2 ranuras (`cuMemHostAlloc` a través de `synop-hal` PAL), solapando copias de gradientes D2H por PCIe con pasadas *backward* en GPU.
- **Posicionamiento arquitectónico respecto a Shampoo / SOAP / Schedule-Free**: SynOP no distribuye `struct`s independientes separados para `Shampoo`, `Soap` o `ScheduleFree`. En su lugar, la optimización preacondicionada matricialmente se proporciona con una sobrecarga de memoria y cómputo muy inferior mediante `Muon` (ortogonalización polar de Newton-Schulz sin inversión de raíces de Kronecker) y `Lbfgs`, la generalización mediante aplanamiento de agudeza está cubierta por `Sam` (SAM/ASAM) y el control adaptativo o dirigido por métricas de la tasa de aprendizaje se gestiona mediante `ReduceLROnPlateau` junto con las 8 implementaciones en forma cerrada de `LrScheduler` detalladas a continuación.

---

### 5.2 Compuertas de seguridad de gradientes, escalado dinámico de pérdida y planificadores de tasa de aprendizaje

**Desglose objeto por objeto**
- **`VerifiedGrads<'a>`** (`crates/synop-math/src/optim/grad_utils.rs`): Token de prueba afín en tiempo de compilación producido únicamente tras superar una comprobación fusionada en una sola pasada de finitud + norma L2 en todos los gradientes de parámetros (y `DeviceNumericStatus == 0`). `Optimizer::step_verified` consume `VerifiedGrads<'a>`, convirtiendo en un error de compilación corromper los búferes de momentos del optimizador (`m`, `v`) con gradientes sin verificar o `NaN`/`Inf`.
- **`GradScaler`**, **`clip_grad_norm_`**, **`GradAccumulator`** (`crates/synop-math/src/optim/grad_utils.rs`): Escalado dinámico de pérdida para entrenamiento en precisión mixta FP16 (retroceso automático de escala ante desbordamiento + intervalo de crecimiento), recorte global fusionado por norma L2 de gradientes y acumulación de gradientes por microlote.
- **`LrScheduler`**, **`CosineWarmupScheduler`**, **`StepLR`**, **`MultiStepLR`**, **`ExponentialLR`**, **`LinearLR`**, **`PolynomialLR`**, **`OneCycleLR`**, **`CosineAnnealingWarmRestarts`**, **`ReduceLROnPlateau`** (`crates/synop-math/src/scheduler.rs`): Suite determinista completa de planificadores que implementa funciones sin estado de paso a tasa de aprendizaje (`CosineWarmupScheduler`, `OneCycleLR`, SGDR `CosineAnnealingWarmRestarts`, decaimiento polinomial/lineal/escalonado) más `ReduceLROnPlateau` reactivo a métricas.

---

## Parte VI: Paralelismo distribuido, DeviceMesh, DTensor, FSDP2/HSDP y colectivas LLM N-D

Crate principal: `crates/synop-dist/src/`.

### 6.1 ABI NCCL 2.x cargada en tiempo de ejecución, DeviceMesh y DTensor

**Citas de artículos**
- **S. Rajbhandari, J. Rasley, O. Ruwase & Y. He (SC20)**, *"ZeRO: Memory Optimizations Toward Training Trillion Parameter Models"*, `arXiv:1910.02054`.
- **Y. Zhao, A. Gu, R. Varma, L. Luo, C.-C. Huang, M. Xu, L. Wright, H. Shojanazeri, M. Ott, S. Shleifer, A. Desmaison, C. Balioglu, P. Damania, B. Nguyen, G. Chauhan, Y. Hao, A. Mathews & S. Li (PVLDB 2023)**, *"PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel"*, `arXiv:2304.11277`.

**Formulación de sistemas central**
ZeRO particiona los tres componentes dominantes de memoria de entrenamiento entre $N_d$ rangos paralelos de datos — estados del optimizador ($P_{\text{os}}$, ZeRO-1), gradientes ($P_g$, ZeRO-2) y parámetros ($P_p$, ZeRO-3) — colapsando la memoria persistente por rango desde $(2 + 2 + 12)\Psi = 16\Psi$ bytes (AdamW en precisión mixta) hasta $16\Psi / N_d$. FSDP2 refina ZeRO-3 almacenando cada parámetro de forma nativa como un `DTensor` por parámetro particionado en dim-0 sobre un `DeviceMesh` 1D (`[shard]`) o HSDP 2D (`[replicate, shard]`), utilizando flujos de colectivas asíncronos dedicados y esperas de eventos (`cuStreamWaitEvent`) para que la precarga anticipada *look-ahead* de `AllGather` y el `ReduceScatter` posterior se solapen con el cómputo sin ninguna detención de la CPU del anfitrión.

**Desglose objeto por objeto**
- **`NcclApiVTable`**, **`NcclUniqueId`**, **`NcclDataType`**, **`NcclRedOp`** (`crates/synop-dist/src/nccl_sys.rs`): Enlace en tiempo de ejecución en Rust puro a `libnccl.so.2` mediante `synop_hal::pal::DynamicLib` (cero enlace `-lnccl` en tiempo de compilación, liberación segura según RFC 1857). Resuelve símbolos de NCCL 2.x incluidos `ncclCommSplit` (subcomunicadores por eje de malla) y los tipos de datos FP8 de NCCL 2.24+ (`Float8e4m3`, `Float8e5m2`), mientras `NcclDataType::for_raw_transfer` mapea transparentemente colectivas FP8 sin reducción (`AllGather`, `Broadcast`, `AllToAll`) sobre `Uint8` de 1 byte para que las transferencias de pesos FP8 funcionen sin fisuras en SM80/SM89 Ada así como en SM90/SM100/SM120.
- **`CollectiveBackend`**, **`NcclCollectiveBackend`**, **`InProcessCollectiveBackend`**, **`NcclSpmdCommunicator`**, **`CommStreamPool`**, **`CommWorkHandle`**, **`ReduceOp`** (`crates/synop-dist/src/backend/`): Trait unificado de colectivas que soporta `all_reduce`, `all_gather`, `all_gather_coalesced`, `reduce_scatter`, `all_to_all` y `send`/`recv` punto a punto tanto sobre NCCL multi-GPU real (`NcclCollectiveBackend`) como en pruebas deterministas multihilo en un solo anfitrión (`InProcessCollectiveBackend`). `CommStreamPool` aísla `AllGather` y `ReduceScatter` en flujos CUDA no bloqueantes separados; `CommWorkHandle` rastrea eventos de dispositivo y mantiene vivos los búferes intermedios hasta la finalización en GPU sin bloquear la CPU del anfitrión.
- **`DeviceMesh`**, **`init_device_mesh`**, **`MeshAxisGroup`** (`crates/synop-dist/src/mesh.rs`): Topología N-dimensional de grupos de procesos (p. ej., `[dp_replicate, dp_shard, cp, tp]` o `[pp, dp, ep]`) que crea subcomunicadores ortogonales por eje mediante `ncclCommSplit` y soporta segmentación mediante `.submesh(...)`.
- **`DTensor`**, **`DTensorSpec`**, **`Placement`**, **`distribute_tensor`** (`crates/synop-dist/src/dtensor.rs`): Tensor distribuido que empareja una partición local en dispositivo con ubicaciones `DTensorSpec` (`Placement::Shard(dim)`, `Placement::Replicate`, `Placement::Partial(ReduceOp)`) y redistribución automática (`AllGather`, `ReduceScatter`, `AllReduce`, `AllToAll`) a lo largo de los ejes de la malla.

---

### 6.2 FSDP1, FSDP2 y paralelismo de datos con particionado híbrido 2D (HSDP)

**Desglose objeto por objeto**
- **`FsdpShardedParam`** (`crates/synop-dist/src/fsdp.rs`): Primitiva de partición de parámetro ZeRO-3 1D con gestión del ciclo de vida de desparticionado/reparticionado (*unshard*/*reshard*).
- **`fully_shard`**, **`FullyShardedModel`**, **`FullyShardConfig`**, **`Fsdp2UnitState`**, **`MixedPrecisionPolicy`**, **`ReshardAfterForwardPolicy`**, **`CpuOffloadPolicy`**, **`ShardableUnit`**, **`MlpBlockUnit`**, **`Fsdp2StepTelemetry`** (`crates/synop-dist/src/fsdp2/`):
  - `FullyShardedModel`: Orquestador raíz de FSDP2 / HSDP 2D que acepta un `DeviceMesh` 1D (`[shard]`) o 2D (`[replicate, shard]`). Ejecuta `forward_backward_step` con `AllGather` asíncrono anticipado de profundidad `prefetch_depth`, agrupación coalescida de parámetros (`coalesce_all_gather`), sincronización de flujo-evento en dispositivo (`wait_on_compute`) y recorte de cola D2D (`trim_and_shape_on_stream`).
  - `ReshardAfterForwardPolicy`: Conmuta limpiamente entre ZeRO-3 (`Always`, liberando los pesos desparticionados inmediatamente después del *forward*) y ZeRO-2 (`Never`, reteniendo los pesos desparticionados para omitir los `AllGather` en *backward*).
  - `MixedPrecisionPolicy`: Configura de forma independiente `param_dtype`, `reduce_dtype` y `output_dtype`.
  - `CpuOffloadPolicy`: Alterna entre almacenamiento persistente en VRAM del dispositivo y descarga en memoria fijada del anfitrión (`permanent_device_bytes_per_rank` frente a `permanent_host_offload_bytes_per_rank`).
  - `Fsdp2StepTelemetry`: Informa con exactitud los bytes persistentes por rango, el pico de bytes transitorios desparticionados, el recuento de cubetas coalescidas, los `AllGather` omitidos en ZeRO-2 y la bandera de verificación de cero copias en anfitrión.

---

### 6.3 Paralelismo LLM 5D y de próxima generación (TP, PP, Zero-Bubble, DualPipe, CP, Ring/Ulysses, MoE EP)

**Citas de artículos**
- **M. Shoeybi, M. Patwary, R. Puri, P. LeGresley, J. Casper & B. Catanzaro (NVIDIA, 2019)**, *"Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism"*, `arXiv:1909.08053`.
- **D. Narayanan, M. Shoeybi, J. Casper, P. LeGresley et al. (SC21)**, *"Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM"*, `arXiv:2104.04473`.
- **H. Liu, M. Zaharia & P. Abbeel (ICLR 2024)**, *"Ring Attention with Blockwise Transformers for Near-Infinite Context"*, `arXiv:2310.01889`.
- **S. A. Jacobs, M. Tanaka, C. Zhang, M. Zhang, S. L. Song, S. Rajbhandari & Y. He (Microsoft, 2023)**, *"DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models"*, `arXiv:2309.14509`.
- **J. Fang & S. Zhao (Tencent, 2024)**, *"USP: A Unified Sequence Parallelism Approach for Long Context Generative AI"*, `arXiv:2405.07719`.
- **P. Qi, X. Wan, G. Huang & M. Lin (ICLR 2024)**, *"Zero Bubble Pipeline Parallelism"*, `arXiv:2401.10241`.
- **DeepSeek-AI (2024)**, *"DeepSeek-V3 Technical Report"* (DualPipe), `arXiv:2412.19437`.

**Formulaciones de sistemas centrales**
- **Paralelismo de tensores Megatron-LM**: Empareja una capa lineal paralela por columnas ($Y = [X A_1, X A_2]$, cero comunicación *forward*, `AllReduce` en *backward*) con una capa lineal paralela por filas ($Z = \sum_r Y_r B_r$, un único `AllReduce` en *forward*, cero comunicación *backward*), produciendo tan solo 2 `AllReduce` por bloque MLP/Atención.
- **Ring Attention frente a DeepSpeed-Ulysses frente a USP**: Ring Attention particiona los tokens de la secuencia entre $P_{\text{ring}}$ rangos y hace circular bloques K/V mediante `send`/`recv` en anillo punto a punto solapados con FlashAttention de softmax en línea (equilibrado de carga para máscaras causales mediante permutación de tokens en Zig-Zag). Ulysses realiza un `AllToAll` de cabezales a secuencia (requiriendo $P_{\text{ulysses}} \le H_{\text{kv}}$). USP (`HybridUlyssesRingCp`) compone un anillo interno Ulysses intranodo por NVLink con un eje externo Ring Attention internodo.
- **Paralelismo de *pipeline* Zero-Bubble y DualPipe**: Divide la pasada *backward* $B$ en gradiente de activaciones $B_x$ (en la ruta crítica) y gradiente de pesos $W$ (planificable en ranuras inactivas del *pipeline*), reduciendo la fracción de burbuja desde $\frac{p-1}{m + p - 1}$ (1F1B) hacia cero (`ZB-H1`/`ZB-H2`/`ZB-V`), mientras que DualPipe ejecuta flujos bidireccionales de microlotes desde ambos extremos solapando cómputo *forward*/*backward* con el despacho `AllToAll` de MoE entre nodos.

**Desglose objeto por objeto**
- **`DdpGroup`** (`crates/synop-dist/src/parallel/mod.rs`): Envoltorio clásico de paralelismo de datos distribuido (DDP) con `AllReduce` de gradientes por cubetas.
- **`ColwiseParallelLinear`**, **`RowwiseParallelLinear`**, **`TensorParallelMlp`**, **`AsyncTensorParallelLinear`** (`crates/synop-dist/src/parallel/tp.rs` y `llm_parallel/mod.rs`): Capas lineales particionadas por columnas/filas de Megatron-LM, bloque emparejado `TensorParallelMlp` y `AsyncTensorParallelLinear` solapado por mosaicos que superpone rebanadas GEMM con `AllGather`/`ReduceScatter`.
- **`RingAttentionCp`**, **`ZigZagRingAttentionCp`**, **`UlyssesAllToAllCp`**, **`HybridUlyssesRingCp`**, **`MagiSparseCpEngine`** (`crates/synop-dist/src/parallel/cp.rs` y `llm_parallel/mod.rs`): Suite completa de paralelismo de contexto que cubre Ring Attention estándar, Zig-Zag Ring Attention con equilibrio de carga causal, DeepSpeed-Ulysses `AllToAll`, USP híbrido 2D Ulysses-Ring y despacho disperso de contexto ultralargo (`MagiSparseCpEngine`).
- **`PipelineSchedule1F1B`**, **`PipelineAction`**, **`Interleaved1F1BSchedule`**, **`ZeroBubblePpSchedule`**, **`ZeroBubbleVariant`**, **`DualPipeSchedule`** (`crates/synop-dist/src/parallel/pp.rs` y `llm_parallel/mod.rs`): Máquinas de estados de planificación deterministas que emiten secuencias ordenadas de `PipelineAction` en 1F1B estándar, 1F1B intercalado de Megatron (etapas virtuales), Zero Bubble (variantes de división `B`/`W`) y `DualPipeSchedule` bidireccional de DeepSeek-V3.
- **`MoEAllToAllDispatcher`**, **`LatentMoEAllToAllDispatcher`**, **`DpAttnEpFfnRouter`** (`crates/synop-dist/src/parallel/ep.rs` y `llm_parallel/mod.rs`): Motores de despacho/combinación `AllToAll` de tokens a expertos conscientes de la capacidad, enrutamiento MoE con latente comprimido (`LatentMoEAllToAllDispatcher`) y enrutamiento desacoplado de atención paralela de datos / FFN paralela de expertos (`DpAttnEpFfnRouter`).
- **`PdDisaggregationCoordinator`**, **`AutoShardingPropagator`**, **`DistriFusionPatchCache`**, **`SpatialHaloExchange`** (`crates/synop-dist/src/llm_parallel/mod.rs`): Coordinador de transferencia KV de desagregación Prefill-Decode en serving, propagación automática de ubicación de `DTensor` (`AutoShardingPropagator`), caché de difusión paralela por parches desplazados (`DistriFusionPatchCache`) e intercambio multi-GPU de halos espaciales de frontera (`SpatialHaloExchange`) para EDP 2D/3D y visión de alta resolución.

---

## Parte VII: Grafos, redes spiking/neuromórficas, ML científico e inicialización de pesos

Crates principales: `crates/synop-nn/src/{domains,gnn,snn,scientific,init}.rs` y `crates/synop-math/src/implicit.rs`.

### 7.1 Redes neuronales de grafos (GNN) y Graph Transformers

**Citas de artículos**
- **T. N. Kipf & M. Welling (ICLR 2017)**, *"Semi-Supervised Classification with Graph Convolutional Networks"*, `arXiv:1609.02907`.
- **P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò & Y. Bengio (ICLR 2018)**, *"Graph Attention Networks"*, `arXiv:1710.10903`.
- **S. Brody, U. Alon & E. Yahav (ICLR 2022)**, *"How Attentive are Graph Attention Networks?"* (GATv2), `arXiv:2105.14491`.
- **W. L. Hamilton, R. Ying & J. Leskovec (NeurIPS 2017)**, *"Inductive Representation Learning on Large Graphs"* (GraphSAGE), `arXiv:1706.02216`.
- **K. Xu, W. Hu, J. Leskovec & S. Jegelka (ICLR 2019)**, *"How Powerful are Graph Neural Networks?"* (GIN), `arXiv:1810.00826`.
- **J. Gilmer, S. S. Schoenholz, P. F. Riley, O. Vinyals & G. E. Dahl (ICML 2017)**, *"Neural Message Passing for Quantum Chemistry"* (MPNN), `arXiv:1704.01212`.
- **M. Schlichtkrull, T. N. Kipf, P. Bloem, R. van den Berg, I. Titov & M. Welling (ESWC 2018)**, *"Modeling Relational Data with Graph Convolutional Networks"* (R-GCN), `arXiv:1703.06103`.
- **L. Rampášek, M. Galkin, V. P. Dwivedi, A. T. Luu, G. Wolf & D. Beaini (NeurIPS 2022)**, *"Recipe for a General, Powerful, Scalable Graph Transformer"* (GraphGPS), `arXiv:2205.12454`.

**Formulaciones matemáticas centrales**
- **GCN (Kipf & Welling 2017)**: Propagación laplaciana simétrica renormalizada $H^{(l+1)} = \sigma(\tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2} H^{(l)} W^{(l)})$ con $\tilde{A} = A + I_N$.
- **GAT -> GATv2 (Veličković et al. 2018; Brody et al. 2022)**: Corrige el colapso de atención estática en GAT moviendo la no linealidad LeakyReLU *antes* del producto escalar del vector de atención: $e(h_i, h_j) = a^T \operatorname{LeakyReLU}(W_l h_i + W_r h_j)$, seguida de `scatter_softmax` sobre el vecindario.
- **GraphSAGE (Hamilton et al. 2017)**: Agregación inductiva de vecindario $h_v^{(k)} = \sigma(W \cdot [h_v^{(k-1)} \,\|\, \operatorname{AGG}(\{h_u^{(k-1)} : u \in \mathcal{N}(v)\})])$ con normalización L2.
- **GIN (Xu et al. 2019)**: Actualización inyectiva de multiconjuntos demostrablemente con máxima discriminación 1-WL $h_v^{(k)} = \operatorname{MLP}^{(k)}\!\left((1 + \varepsilon^{(k)}) h_v^{(k-1)} + \sum_{u \in \mathcal{N}(v)} h_u^{(k-1)}\right)$.
- **MPNN (Gilmer et al. 2017)**: Paso de mensajes condicionado por aristas $m_v = \sum_{u \in \mathcal{N}(v)} M(h_v, h_u, e_{uv})$, $h_v' = U(h_v, m_v)$.
- **R-GCN (Schlichtkrull et al. 2018)**: Agregación tipada por relación con descomposición en base $W_r = \sum_{b=1}^B a_{rb} V_b$ que controla el crecimiento de parámetros en grafos de conocimiento multirrelacionales.
- **GraphGPS (Rampášek et al. 2022)**: MPNN local en paralelo + autoatención multicabeza global con fusión residual y codificaciones posicionales.

**Desglose objeto por objeto**
- **`GcnConv`** (`crates/synop-nn/src/domains.rs`): Capa GCN simétrica normalizada por grado con inserción de autobucles y guarda de grado cero ($\tilde{d}_i^{-1/2} = 0$ cuando $\tilde{d}_i = 0$).
- **`GraphBatch`** (`crates/synop-nn/src/gnn.rs`): Contenedor de grafos dispersos por lotes que almacena características de nodos, índice de aristas COO `(src, dst)`, atributos de arista o IDs de relación opcionales e índices de segmento de pertenencia al grafo.
- **`GatV2Conv`** (`crates/synop-nn/src/gnn.rs`): Atención de grafos dinámica multicabeza que implementa Brody et al. (ICLR 2022) sobre `scatter_softmax` estabilizado.
- **`GraphSageConv`** (`crates/synop-nn/src/gnn.rs`): Agregador inductivo de vecindario por media/máximo con proyecciones concatenadas del nodo propio y de vecinos.
- **`GinConv`** (`crates/synop-nn/src/gnn.rs`): Capa de Red de Isomorfismo de Grafos con agregación por suma y $\varepsilon$ entrenable respaldada por un MLP de 2 capas.
- **`MpnnEdgeConv`** (`crates/synop-nn/src/gnn.rs`): Bloque general de paso de mensajes con características de aristas que agrega `edge_mlp([h_src, h_dst, e_uv])` mediante `scatter_reduce`.
- **`RGcnConv`** (`crates/synop-nn/src/gnn.rs`): Convolución de grafos multirrelacional con normalización de grado por relación y compartición opcional de pesos en base.
- **`GlobalGraphPool`** (`crates/synop-nn/src/gnn.rs`): Lectura global a nivel de grafo (`Sum`, `Mean`, `Max`) que colapsa los embeddings de nodos por segmento de grafo.
- **`GraphTransformerGpsBlock`** (`crates/synop-nn/src/gnn.rs`): Bloque híbrido GraphGPS que ejecuta en paralelo una rama GNN local y una rama de atención Transformer global con conexiones residuales Pre-Norm y FFN.

---

### 7.2 Redes neuronales de picos (*Spiking*) y neuromórficas (SNN)

**Citas de artículos**
- **E. O. Neftci, H. Mostafa & F. Zenke (IEEE SPM 2019)**, *"Surrogate Gradient Learning in Spiking Neural Networks"*, `arXiv:1901.09948`.
- **W. Fang, Z. Yu, Y. Chen, T. Masquelier, T. Huang & Y. Tian (ICCV 2021)**, *"Incorporating Learnable Membrane Time Constant to Enhance Learning of Spiking Neural Networks"* (PLIF), `arXiv:2007.05785`.
- **G. Bellec, D. Salaj, A. Subramoney, R. Legenstein & W. Maass (NeurIPS 2018)**, *"Long short-term memory and learning-to-learn in networks of spiking neurons"* (LSNN / ALIF), `arXiv:1803.09574`.
- **G. Bellec, F. Scherr, A. Subramoney, E. Hajek, D. Salaj, R. Legenstein & W. Maass (Nature Communications 2020)**, *"A solution to the learning dilemma for recurrent networks of spiking neurons"* (e-prop), *Nat. Commun.* 11:3625.
- **E. M. Izhikevich (IEEE TNN 2003)**, *"Simple Model of Spiking Neurons"*, *IEEE Trans. Neural Networks*, 14(6):1569–1572.
- **R. Brette & W. Gerstner (J. Neurophysiology 2005)**, *"Adaptive Exponential Integrate-and-Fire Model as an Effective Description of Neuronal Activity"* (AdEx), *J. Neurophysiol.* 94(5):3637–3642.
- **Z. Zhou, Y. Zhu, C. He, Y. Wang, S. Yan, Y. Tian & L. Yuan (ICLR 2023)**, *"Spikformer: When Spiking Neural Network Meets Transformer"*, `arXiv:2209.15425`.

**Formulaciones matemáticas centrales**
- **Dinámica de membrana PLIF**: $U[t] = U[t-1] + \frac{1}{\tau}(I[t] - (U[t-1] - U_{\text{reset}}))$ con constante de tiempo entrenable $\tau = 1 / \sigma(a) \in (1, \infty)$ garantizada estable sin recorte duro; disparo $S[t] = \Theta(U[t] - V_{\text{th}})$ con gradiente sustituto $\frac{\partial S}{\partial U} \approx \psi'(U - V_{\text{th}})$.
- **ALIF (LSNN)**: Acopla el potencial de membrana con un umbral de disparo adaptativo $A[t] = V_{\text{th}} + \beta b[t]$, $b[t+1] = \rho b[t] + S[t]$, otorgando memoria temporal prolongada de nivel LSTM.
- **AdEx (AELIF)**: $C \dot{V} = -g_L(V - E_L) + g_L \Delta_T \exp\!\left(\frac{V - V_T}{\Delta_T}\right) - w + I$, $\tau_w \dot{w} = a(V - E_L) - w$, con argumento exponencial acotado contra desbordamiento.
- **EDO 2D de Izhikevich**: $\dot{v} = 0.04 v^2 + 5 v + 140 - u + I$, $\dot{u} = a(b v - u)$, reproduciendo regímenes corticales Regular Spiking (RS), Intrinsically Bursting (IB), Chattering (CH) y Fast Spiking (FS).
- **Aprendizaje en línea e-prop**: Factoriza BPTT en trazas locales de elegibilidad $e_{ji}^t$ actualizadas hacia adelante en memoria-tiempo $O(1)$ y señales de aprendizaje descendentes $L_j^t$: $\Delta W_{ji} = -\eta \sum_t L_j^t e_{ji}^t$.
- **SSA de Spikformer**: Sustituye la atención de producto escalar con softmax por atención de picos binarios libre de multiplicaciones $\operatorname{SSA}(Q_s, K_s, V_s) = \operatorname{SN}(Q_s K_s^T V_s \cdot s)$.

**Desglose objeto por objeto**
- **`PlifNeuron`** (`crates/synop-nn/src/snn/neurons.rs`): Neurona LIF paramétrica con decaimiento parametrizado por sigmoide $\beta = \sigma(a)$, reinicio suave/duro y gancho *backward* de `SurrogateEvaluator`.
- **`AlifNeuron`** (`crates/synop-nn/src/snn/neurons.rs`): Neurona LIF de umbral adaptativo (Bellec et al. 2018) que mantiene una traza de adaptación por neurona $b[t]$ para memoria de trabajo temporal.
- **`IzhikevichNeuron`** (`crates/synop-nn/src/snn/neurons.rs`): Neurona cortical biológica de dos variables con regímenes predefinidos (`RS`, `IB`, `CH`, `FS`) e integración de Euler en subpasos evitando la explosión cuadrática.
- **`AelifNeuron`**, **`AelifSpikingBlock`** (`crates/synop-nn/src/snn/neurons.rs` y `blocks.rs`): Neurona adaptativa exponencial de integración y disparo (AdEx) con iniciación exponencial acotada y envoltorio de bloque multipaso temporal.
- **`BitPackedSpikeLinear`** (`crates/synop-nn/src/snn/blocks.rs`): Capa lineal sináptica guiada por eventos que consume *slices* de `BitPackedWord` a través de `ActiveBitIter`, ejecutando acumulación dispersa de pesos sin multiplicaciones estrictamente sobre las neuronas presinápticas activas.
- **`EpropLinear`**, **`StdpSynapse`** (`crates/synop-nn/src/snn/plasticity.rs`): Reglas locales de aprendizaje biológicamente plausibles — `EpropLinear` mantiene trazas de elegibilidad presinápticas/postsinápticas filtradas para entrenamiento en línea con memoria $O(1)$ sin desenrollado de cinta BPTT; `StdpSynapse` implementa actualizaciones exponenciales de trazas pre/post de plasticidad dependiente del tiempo de disparo (STDP).
- **`SpikformerBlock`**, **`SpikformerConfig`** (`crates/synop-nn/src/snn/blocks.rs`): Bloque Transformer Spikformer completo que implementa Autoatención de Picos (SSA) sin softmax con Q/K/V en forma de picos y rutas residuales MLP de picos.

---

### 7.3 Aprendizaje automático científico (Neural ODEs, DEQ, FNO, PINN, TTT-Linear)

**Citas de artículos**
- **R. T. Q. Chen, Y. Rubanova, J. Bettencourt & D. Duvenaud (NeurIPS 2018)**, *"Neural Ordinary Differential Equations"*, `arXiv:1806.07366`.
- **S. Bai, J. Z. Kolter & V. Koltun (NeurIPS 2019)**, *"Deep Equilibrium Models"*, `arXiv:1909.01377`.
- **Z. Li, N. Kovachki, K. Azizzadenesheli, B. Liu, K. Bhattacharya, A. Stuart & A. Anandkumar (ICLR 2021)**, *"Fourier Neural Operator for Parametric Partial Differential Equations"*, `arXiv:2010.08895`.
- **M. Raissi, P. Perdikaris & G. E. Karniadakis (J. Comput. Phys. 2019)**, *"Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations"*, *J. Comput. Phys.* 378:686–707.
- **Y. Sun, X. Li, K. Dalal et al. (2024 / ICML 2025)**, *"Learning to (Learn at Test Time): RNNs with Expressive Hidden States"* (TTT-Linear), `arXiv:2407.04620`.
- *Posicionamiento en literatura comparada (sin struct independiente separado)*: **Z. Liu, Y. Wang, S. Vaidya, F. Ruehle, J. Halverson, M. Soljačić, T. Y. Hou & M. Tegmark (ICLR 2025)**, *"KAN: Kolmogorov-Arnold Networks"*, `arXiv:2404.19756`.

**Formulaciones matemáticas centrales**
- **Método adjunto de Neural ODE**: Evoluciona el estado $\frac{dz}{dt} = f_\theta(z, t)$ mediante RK4 y luego integra el estado adjunto aumentado hacia atrás desde $t_1$ hasta $t_0$ en memoria $O(1)$:
$$
\frac{da}{dt} = -a(t)^T \frac{\partial f}{\partial z}, \quad \frac{d\mathcal{L}}{d\theta} = -\int_{t_1}^{t_0} a(t)^T \frac{\partial f}{\partial \theta}\,dt.
$$
- **Teorema de la Función Implícita (DEQ)**: En el punto fijo $z^* = f_\theta(z^*, x)$, resuelve el sistema lineal adjunto $(I - J_{f, z^*})^T u = \frac{\partial \mathcal{L}}{\partial z^*}$ mediante GMRES libre de matriz (`KrylovIterativeSolver::solve_gmres`) y devuelve $\frac{\partial \mathcal{L}}{\partial \theta} = u^T \frac{\partial f_\theta(z^*, x)}{\partial \theta}$ sin retropropagar a través de las iteraciones de punto fijo.
- **Operador Neuronal de Fourier (FNO 2D)**: Aplica convolución espectral en el espacio de frecuencias truncado a los $(k_{\max, 1}, k_{\max, 2})$ modos de Fourier más bajos, $\mathcal{K}(v) = \mathcal{F}^{-1}(R_\phi \cdot \mathcal{F}(v))$, sumado a un atajo espacial local $1 \times 1$ $W v$ para el aprendizaje de operadores de EDP invariante a la resolución.
- **Derivadas de EDP de orden superior en PINN**: Calcula derivadas espaciales/temporales exactas $\partial_t u, \nabla_x u, \Delta_x u$ mediante *jets* de Taylor truncados en modo directo (`DualTensor`) para formar residuos de EDP $\mathcal{N}[u]\,(x, t) = 0$.
- **TTT-Linear**: Trata el estado oculto de la RNN como una matriz de pesos rápidos $W_t$ actualizada en línea mediante descenso por gradiente de reconstrucción autosupervisada $W_t = W_{t-1} - \eta \nabla_W \|W_{t-1} \theta_K x_t - \theta_V x_t\|_2^2$ con estabilización LayerNorm.

**Desglose objeto por objeto**
- **`NeuralOdeAdjoint`** (`crates/synop-math/src/implicit.rs`): Integrador *forward* RK4 acoplado a un solucionador adjunto aumentado en tiempo inverso que ofrece gradientes exactos en memoria $O(1)$ respecto al estado inicial y a los parámetros del campo vectorial.
- **`ImplicitIftSolver`** (`crates/synop-math/src/implicit.rs`): Buscador de raíces de punto fijo emparejado con diferenciación por el Teorema de la Función Implícita resuelta mediante `KrylovIterativeSolver::solve_gmres` para capas DEQ y bloques de optimización implícita.
- **`pinn_pde_derivatives`** (`crates/synop-math/src/implicit.rs`): Auxiliar de operadores diferenciales de orden superior que aprovecha los *jets* directos `DualTensor` para calcular primeras y segundas derivadas parciales (gradiente, laplaciano) de forma limpia para Redes Neuronales Informadas por la Física (PINN).
- **`SpectralConv2d`**, **`Fno2dBlock`** (`crates/synop-nn/src/scientific.rs`): Capa de Operador Neuronal de Fourier 2D invariante a la resolución que ejecuta FFT 2D, pesos lineales complejos truncados por modos (`Complex64` en las esquinas de frecuencia conjugadas positivas y negativas), FFT 2D inversa y mezcla residual local de canales $1 \times 1$.
- **`TttLinearBlock`** (`crates/synop-nn/src/scientific.rs`): Capa de secuencia de entrenamiento en tiempo de prueba (Test-Time Training) de complejidad lineal que ejecuta actualizaciones internas autosupervisadas de pesos rápidos sobre fragmentos de microlotes con proyección de salida LayerNorm.
- **Posicionamiento arquitectónico respecto a KAN**: SynOP no distribuye un `struct` de activación B-spline `KanLayer` independiente; la aproximación continua de funciones y operadores está cubierta de forma nativa mediante operadores espectrales globales (`Fno2dBlock`), dinámicas de profundidad continua (`NeuralOdeAdjoint`), solucionadores implícitos de punto fijo (`ImplicitIftSolver`) y residuos de EDP mediante *jets* directos (`pinn_pde_derivatives`).

---

### 7.4 Inicialización de pesos preservadora de varianza y ortogonal de Haar

**Citas de artículos**
- **X. Glorot & Y. Bengio (AISTATS 2010)**, *"Understanding the Difficulty of Training Deep Feedforward Neural Networks"*, *PMLR* 9:249–256.
- **K. He, X. Zhang, S. Ren & J. Sun (ICCV 2015)**, *"Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification"*, `arXiv:1502.01852`.
- **A. M. Saxe, J. L. McClelland & S. Ganguli (ICLR 2014)**, *"Exact solutions to the nonlinear dynamics of learning in deep linear neural networks"*, `arXiv:1312.6120`.
- **F. Mezzadri (Notices of the AMS 2007)**, *"How to Generate Random Matrices from the Classical Compact Groups"*, `arXiv:math-ph/0609050`.

**Formulación matemática central**
- **Xavier / Glorot**: Preserva la varianza *forward* y *backward* en capas lineales/tanh: $\operatorname{Var}(W) = \frac{2}{\text{fan}_{\text{in}} + \text{fan}_{\text{out}}}$.
- **Kaiming / He**: Contempla la rectificación de media onda (pendiente $a$ de ReLU/LeakyReLU): $\operatorname{Var}(W) = \frac{2}{(1 + a^2)\text{fan}_{\text{mode}}}$.
- **Inicialización ortogonal uniforme de Haar (Saxe et al. 2014; Mezzadri 2007)**: La descomposición QR ingenua de una matriz gaussiana i.i.d. $G = Q R$ *no* produce matrices ortogonales uniformes de Haar porque los signos diagonales de $R$ carecen de restricción. La corrección de signo de Mezzadri $Q_{\text{Haar}} = Q \cdot \operatorname{diag}(\operatorname{sign}(\operatorname{diag}(R)))$ garantiza la medida de Haar exacta en $O(n)$, situando todos los valores singulares iniciales idénticamente en $\sigma_i = 1$ (isometría dinámica).

**Desglose objeto por objeto**
- **`xavier_uniform`**, **`xavier_normal`**, **`kaiming_uniform`**, **`kaiming_normal`**, **`trunc_normal`**, **`orthogonal`**, **`constant`**, **`zeros`**, **`ones`** (`crates/synop-nn/src/init.rs`): Inicializadores deterministas en Rust puro con semilla de `PhiloxRng`. `orthogonal` ejecuta factorización QR de Householder en FP64 seguida de la corrección de signo diagonal de Mezzadri (`diag(R) -> +1`), y `trunc_normal` utiliza muestreo por inversa de la CDF / rechazo dentro de $[a, b]$ sin picos de acumulación en los bordes.

---

## Parte VIII: Diagnóstico espectral, de gradientes, de normas y de cuantización

Crate principal: `crates/synop-inspect/src/` (`#![forbid(unsafe_code)]`, cero dependencias externas, estricta separación de telemetría de solo lectura).

### 8.1 Isometría dinámica del jacobiano, espectro del hessiano, CKA de representaciones, SmoothQuant y ESD de colas pesadas

**Citas de artículos**
- **Z. Yao, A. Gholami, K. Keutzer & M. W. Mahoney (IEEE BigData 2020)**, *"PyHessian: Neural Networks Through the Lens of the Hessian"*, `arXiv:1912.07145`.
- **S. Kornblith, M. Norouzi, H. Lee & G. Hinton (ICML 2019)**, *"Similarity of Neural Network Representations Revisited"* (Linear CKA), `arXiv:1905.00414`.
- **C. H. Martin & M. W. Mahoney (JMLR 2021)**, *"Implicit Self-Regularization in Deep Neural Networks: Evidence from Random Matrix Theory and Implications for Learning"*, `arXiv:1810.01075`.
- **G. Xiao, J. Lin, M. Seznec, H. Wu, J. Demouth & S. Han (ICML 2023)**, *"SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models"*, `arXiv:2211.10438`.

**Formulaciones matemáticas centrales**
- **Isometría dinámica y SVD de subespacio libre de matriz**: Evalúa $\chi_1 = \frac{1}{m}\|J\|_F^2$ mediante sondas deterministas de Hutchinson de Rademacher $\mathbb{E}[\|J v\|_2^2] = \|J\|_F^2$, más los $k$ mayores valores singulares $\sigma_1, \dots, \sigma_k$ mediante iteración de subespacio ortonormalizada MGS en doble pasada sobre $J^T J$ seguida de descomposición propia simétrica de Jacobi de Rayleigh-Ritz.
- **Diferencias finitas de Richardson de 4.º orden**: Elimina el error de truncamiento $O(h^2)$ para una verificación de gradientes de alta precisión:
$$
D_{\text{Rich}}^{(4)} f(x) = \frac{4 D_c(h/2) - D_c(h)}{3} = f'(x) + O(h^4).
$$
- **Alineación lineal de kernel centrada (Kornblith et al. 2019)**: Similitud de representaciones invariante bajo transformaciones ortogonales y escalado isotrópico:
$$
\operatorname{CKA}_{\text{lin}}(X, Y) = \frac{\|\tilde{Y}^T \tilde{X}\|_F^2}{\|\tilde{X}^T \tilde{X}\|_F \|\tilde{Y}^T \tilde{Y}\|_F}
$$
donde $\tilde{X}, \tilde{Y}$ son matrices de activación centradas por columnas.
- **Escalas de migración SmoothQuant (Xiao et al. 2023)**: Migra la dificultad de cuantización de las activaciones hacia los pesos mediante el factor por canal $s_j = \max(|X_j|)^\alpha / \max(|W_j|)^{1-\alpha}$ ($\alpha \in [0, 1]$), preservando la equivalencia matemática $Y = (X \operatorname{diag}(s)^{-1})(\operatorname{diag}(s) W)$.
- **Autorregularización de colas pesadas (Martin & Mahoney 2021)**: Ajusta el exponente de ley de potencias de Hill $\hat{\alpha}$ a la densidad espectral empírica (ESD) de $W^T W$ respecto al borde del bulto de Marchenko-Pastur $\lambda_+ = \sigma^2(1 + \sqrt{Q})^2$, señalando capas subentrenadas ($\alpha > 4$) frente a sobrecorrelacionadas ($\alpha < 2$).

**Desglose objeto por objeto**
- **`JacobianLens`**, **`JacobianLensConfig`**, **`JacobianSpectrumReport`**, **`LayerIsometryRecord`**, **`DynamicalIsometryProfile`**, **`SensitivityMap`** (`crates/synop-inspect/src/jacobian_lens/`): Despacha automáticamente la materialización exacta del jacobiano (`exact_jacobian_from_jvp`, `exact_jacobian_from_vjp`, `exact_jacobian_from_fd` + SVD de Jacobi cíclico sobre la matriz de Gram más pequeña) cuando $\min(m, n) \le 32$, y cambia a `analyze_matrix_free` (Hutchinson de Rademacher con Philox para $\|J\|_F^2$ + iteración de subespacio MGS2 + Rayleigh-Ritz) para dimensiones mayores, agregando ganancia logarítmica acumulada y diagnósticos de desvanecimiento, explosión o colapso de rango a través de las capas.
- **`GradientChecker`**, **`GradCheckConfig`**, **`FiniteDiffMethod`**, **`GradCheckReport`**, **`AdjointCheckReport`**, **`HessianSymmetryReport`**, **`DeterminismCheckReport`** (`crates/synop-inspect/src/grad_checker/`): Verifica derivadas analíticas VJP/JVP frente a diferencias finitas `Forward1st`, `Central2nd` y `Richardson4th`, comprueba la consistencia de adjuntos $\langle J v, u \rangle = \langle v, J^T u \rangle$, verifica la simetría del hessiano $\langle u, H v \rangle = \langle v, H u \rangle$ y valida el determinismo exacto bit a bit en ejecuciones repetidas.
- **`NormChecker`**, **`NormCheckerConfig`**, **`TensorNormMetrics`**, **`LayerNormInput`**, **`LayerNormHealth`**, **`LayerFlowRatio`**, **`NormCheckReport`** (`crates/synop-inspect/src/norm_checker/`): Monitoriza normas L1/L2/Linf/RMS por capa, razones de flujo de activaciones/gradientes entre capas adyacentes y banderas de neuronas muertas o saturación.
- **`DiagnosticsSuite`**, **`DiagnosticsSnapshot`**, **`NormLayerSummary`**, **`JacobianLayerSummary`**, **`GradCheckSummary`** (`crates/synop-inspect/src/diagnostics/`): Agregador unificado de instantáneas que combina la salud de normas, el espectro del jacobiano y los resúmenes de comprobación de gradientes en un único informe estructurado.
- **`HessianSpectrumProbe`**, **`HessianSpectrumReport`** (`crates/synop-inspect/src/ext/probes.rs`): Estimador libre de matriz al estilo PyHessian de los $k$ mayores valores propios del hessiano (iteración de Lanczos/potencias) y de traza de Hutchinson que consume `HvpLinearOperator`.
- **`ActivationDistributionProbe`**, **`ActivationStatsRecord`**, **`ChannelEqualizationPlan`** (`crates/synop-inspect/src/ext/probes.rs`): Rastrea estadísticas por canal de curtosis de valores atípicos (*outliers*) y máximo valor absoluto, y calcula escalas de solo lectura `ChannelEqualizationPlan` de SmoothQuant (`s_j`) con guardas para canales nulos.
- **`RepresentationSimilarityProbe`** (`crates/synop-inspect/src/ext/probes.rs`): Calcula CKA lineal (Kornblith et al. 2019) y distancia de alineación ortogonal de Procrustes entre *checkpoints*, capas o pares de modelos.
- **`QuantSensitivityForensics`**, **`LayerQuantMetrics`**, **`CustomQuantMetrics`**, **`QuantPathRecommendation`**, **`QuantRecommendationReport`** (`crates/synop-inspect/src/ext/quant_forensics.rs`): Evaluador SQNR N-Shadow con memoria $O(1)$ que ejecuta códecs reales de `QuantBlockRegistry` (los 26 `QuantScheme` integrados) y códecs abiertos OOT de `CustomQuantRegistry` en búferes sombra, acumulando energía de señal y ruido en FP64, descartando las sombras inmediatamente y emitiendo recomendaciones descendentes de precisión mixta (`QuantRecommendationReport`) que satisfacen `min_safe_sqnr_db`.
- **`ParamGeometryConfig`**, **`ParamMatrixSpectralAnalyzer`**, **`ParamDistributionAnalyzer`**, **`ParamSnapshotDeltaAnalyzer`** (`crates/synop-inspect/src/param_grad.rs`): Analizadores de parámetros configurados en `#[repr(C)]` de 64 bytes que calculan espectros ESD, comprobaciones del borde de Marchenko-Pastur, el exponente de ley de potencias de Hill $\hat{\alpha}$ (Martin & Mahoney 2021), histogramas de parámetros y deriva coseno/L2 entre *checkpoints*.
- **`GradTap`**, **`GradConflictAnalyzer`**, **`GradScaleAndSnrAnalyzer`**, **`scan_non_finite`** (`crates/synop-inspect/src/param_grad.rs`): Detector de conflicto por coseno en gradientes multitarea, rastreador de razón actualización-gradiente/peso y SNR, y escáner sin ramificaciones de valores no finitos.
- **`ActiveSessionRegistry`**, **`ProbeSession`**, **`StepBoundaryMarker`**, **`OnlineWelfordState`**, **`WeightAuditor`**, **`WeightEditor`** (`crates/synop-inspect/src/`): Gestión segura entre hilos del ciclo de vida de sesiones, estado numérico estable de media/varianza en línea de Chan-Welford (`OnlineWelfordState`) y estricta separación entre `WeightAuditor` de solo lectura y `WeightEditor` de modificación explícita opcional.

---

## Parte IX: E/S de modelos sin Pickle y transpilación central Hub-and-Spoke

Crates principales: `crates/synop-io/src/` y `crates/synop-translate/src/` (`#![forbid(unsafe_code)]`, cero dependencias externas).

### 9.1 Safetensors v1 sin copias, GGUF v3 y carga de datos paralela

**Formulación de sistemas central**
Eliminar la deserialización de `pickle` de Python suprime las superficies de ejecución arbitraria de código (ACE), al tiempo que permite que la memoria virtual del SO (`mmap` en Unix / `MapViewOfFile` en Windows) mapee archivos de modelos de varios gigabytes directamente en el espacio de direcciones con cero copias en el *heap*. Los analizadores de cabecera imponen comprobaciones estrictas de límites contra desbordamiento de enteros, rangos de bytes de tensores solapados y desplazamientos desalineados antes de devolver vistas inmutables de tensores.

**Desglose objeto por objeto**
- **`MmapFile`** (`crates/synop-io/src/mmap.rs`): Manejador multiplataforma de archivos mapeados en memoria de solo lectura que delega las llamadas al sistema del SO estrictamente a `synop_hal::OsMmapFile` (`mmap`/`munmap` en POSIX, `CreateFileMappingW`/`MapViewOfFile` en Windows) de modo que cero FFI cruda del SO se filtre fuera de `synop-hal`.
- **`serialize_safetensors`**, **`serialize_safetensors_with_metadata`**, **`save_safetensors`**, **`deserialize_safetensors`**, **`load_safetensors`**, **`IoError`**, **`IoResult`** (`crates/synop-io/src/safetensors.rs`): Códec Safetensors v1 sin dependencias que valida el tamaño de cabecera JSON en *little-endian* de 8 bytes, segmentos de datos `[start, end)` no solapados, consistencia exacta entre recuento de elementos y longitud en bytes, y preservación de `__metadata__`.
- **`GgufFile`**, **`GgufWriter`**, **`GgufMetaValue`**, **`GgufTensorInfo`**, **`ggml_type_to_storage_format`**, **`ggml_tensor_byte_len`** (`crates/synop-io/src/gguf.rs`): Lector/escritor binario GGUF v3 completo compatible con cargas útiles de tensores alineadas, metadatos clave-valor tipados (`GgufMetaValue`) y mapeo sin fisuras de `GGML_TYPE_{F32,F16,BF16,Q4_0,Q8_0,Q4_K,Q5_K,Q6_K,IQ2_XXS}` sobre `synop_dtype::StorageFormat` para decodificación directa mediante `QuantBlockRegistry`.
- **`DataLoaderConfig`**, **`Dataset`**, **`MapDataset`**, **`VecDataset`**, **`ParallelDataLoader`**, **`SamplerKind`** (`crates/synop-io/src/`): Pipeline paralelo de carga de datos con barajado determinista mediante Philox que soporta políticas `SamplerKind` secuenciales, aleatorias y particionadas distribuidas con colas de precarga acotadas.

---

### 9.2 IR central de modelos Hub-and-Spoke y álgebra de pesos

**Formulación de sistemas central**
Traducir modelos directamente entre $D$ frameworks de ML requiere $O(D^2)$ conversores AST frágiles. SynOP implementa una **IR canónica Hub-and-Spoke** (`SynopCanonicalModel`) que reduce la complejidad a $O(D)$ interfaces frontales/emisores de dialectos emparejados con transformaciones de **álgebra de pesos** demostrablemente invertibles para disposiciones tensoriales y *embeddings* rotatorios.

**Desglose objeto por objeto**
- **`SynopTranslationHub`**, **`HubTranslationReceipt`**, **`SynopCanonicalModel`**, **`FrameworkDialect`** (`crates/synop-translate/src/lib.rs` e `ir/types.rs`): Concentrador central compatible con 7 dialectos (`SynopRust`, `SynopPython`, `PyTorch`, `HuggingFace`, `JaxFlaxLinen`, `JaxFlaxNnx`, `JaxPure`) con `transpile`, `transpile_hf_config` y `weave_all`, emitiendo paquetes certificados `HubTranslationReceipt`.
- **`CanonicalDType`**, **`TensorLayout`**, **`ParamRole`**, **`ParamSpec`**, **`LayerKind`** (`crates/synop-translate/src/ir/types.rs`): IR neutral respecto al framework que captura disposiciones exactas de tensores (`RowMajor`, `OutIn`, `InOut`, `Oihw`, `Hwio`, `Nchw`, `Nhwc`), roles semánticos de parámetros y topología de capas.
- **`DialectVerifier`**, **`VerificationReport`**, **`CodeEmitter`**, **`EmittedArtifact`**, **`HfIngest`**, **`ingest_hf_config_json`**, **`HubOracle`**, **`EquivalenceVerifier`**, **`certify_model_hub`**, **`RewriteRegistry`** (`crates/synop-translate/src/`): Ingesta de extremo a extremo de `config.json` de HuggingFace (`HfIngest`), reescrituras canónicas de grafos (`RewriteRegistry`), emisión de código por dialecto (`CodeEmitter`) y certificación de equivalencia numérica/estructural de ida y vuelta (`HubOracle`, `EquivalenceVerifier`, `certify_model_hub`).
- **`WeightTranslator`**, **`WeightRemapPlan`**, **`WeightRemapEntry`**, **`WeightTransform`**, **`build_remap_plan`**, **`apply_remap_plan`**, **`transpose_2d_f32`**, **`transpose_oihw_to_hwio_f32`**, **`transpose_hwio_to_oihw_f32`**, **`split_fused_qkv_f32`**, **`fuse_qkv_f32`**, **`rope_interleaved_to_half_f32`**, **`rope_half_to_interleaved_f32`** (`crates/synop-translate/src/weights/algebra.rs`): Álgebra exacta y bidireccional de transformación de pesos que convierte entre PyTorch (`OutIn` / `Oihw`), Flax/JAX (`InOut` / `Hwio`), proyecciones QKV fusionadas frente a separadas y permutaciones de pesos RoPE intercaladas frente a *rotate-half* sin pérdida de precisión.

---

## Parte X: Álgebra nativa CUTLASS 3.x CuTe/EVT y ejecución Strassen–Winograd de SubCubic-LLM

Crates principales: `crates/synop-compute/src/{cute.rs, evt.rs, subcubic.rs, kernels/subcubic_cuda.rs, kernels/shaders/subcubic_sw.cu}`, `crates/synop-dist/src/subcubic_comm.rs` y `crates/synop-serve/src/exec/subcubic_kv.rs`. Guía conceptual complementaria: [Motor nativo CUTLASS 3.x (CuTe + PVT/EVT) y SubCubic-LLM](cutlass-cute-evt-and-subcubic-llm.md).

### 10.1 Álgebra de disposiciones CuTe, *swizzle* involutivo de SMEM y árboles de visitantes componibles PVT/EVT

**Citas de artículos y especificaciones**
- **Z. Chen, A. Kerr, R. Cai, J. Kosaian, H. Wu, Y. Ding & Y. Xie (NVIDIA / UCSB, 2024)**, *"EVT: Accelerating Deep Learning Training with Epilogue Visitor Tree"*, *ASPLOS '24*, Vol. 3, DOI `10.1145/3620666.3651369` (Distinguished Artifact Award).
- **NVIDIA CUTLASS 3.x Architecture Documentation**, *"CUTLASS 3.x: Orthogonal, Reusable, and Composable Abstractions for GEMM Kernel Design (CuTe Layout Algebra & Collective Mainloop)"*.

**Formulación matemática central**
Una disposición jerárquica CuTe $L = (S, D)$ mapea una coordenada multiíndice $c = (c_0, \dots, c_{r-1})$ a un desplazamiento lineal mediante producto interno $\phi_L(c) = \sum_i c_i d_i$, cerrada bajo coalescencia de modos, complementación ortogonal, composición de disposiciones $(A \circ B)(c) = A(B(c))$ y división lógica en mosaicos $A \oslash B = A \circ (B, B^*)$. La preparación en memoria compartida sin conflictos de banco aplica el átomo *swizzle* XOR bit a bit:
$$
\mathrm{Swizzle}(B, M, S)(x) = x \oplus \left(\left(\frac{x}{2^{M+S}} \bmod 2^B\right) \cdot 2^M\right), \quad S \ge B \implies \mathrm{Swizzle}^2 = \mathrm{Id}.
$$
Fusionar el preprocesamiento de prólogo (PVT) y las operaciones posteriores de epílogo (EVT) evalúa $Y = \mathcal{E}(\mathrm{GEMM}(\mathcal{P}_A(A), B), \{\mathrm{Aux}_k\})$ dentro de registros antes del almacenamiento en HBM, eliminando viajes de ida y vuelta intermedios a memoria.

**Desglose objeto por objeto (`cute.rs` y `evt.rs`)**
- **`QuadrantId`** (`crates/synop-compute/src/cute.rs`): Etiqueta de cuadrante `#[repr(u8)]` (`Q00 = 0`, `Q01 = 1`, `Q10 = 2`, `Q11 = 3`) que indexa descomposiciones por bloques $2\times 2$.
- **`CuteQuadrantSlice`** (`crates/synop-compute/src/cute.rs`): Vista lógica sin copias sobre un único cuadrante de una matriz padre `[parent_rows, parent_cols]` con `row_offset`, `col_offset`, `padded_rows`, `padded_cols`, `CuteLayout`, `base_offset()`, `parent_offset(local_r, local_c)` y guarda para dimensiones impares `needs_padding()`.
- **`CuteLayout`** (`crates/synop-compute/src/cute.rs`): Álgebra jerárquica de coordenadas `(shape, stride)` compatible con `row_major`, `col_major`, `rank`, `size`, `cosize`, `is_contiguous`, `coord_to_offset`, `linear_to_coord`, `linear_to_offset`, `coalesce`, `complement`, `composition`, `logical_divide` y `quadrant_views_2x2`.
- **`quadrant_views_2x2`** (`crates/synop-compute/src/cute.rs`): Construye la partición $2\times 2$ `[CuteQuadrantSlice; 4]` para cualquier forma 2D no vacía.
- **`SwizzleAtom`** (`crates/synop-compute/src/cute.rs`): *Swizzle* XOR parametrizado `(b_bits, m_base, s_shift)` que impone involución exacta (`s_shift >= b_bits`), con preajustes integrados sin conflictos de banco `identity()`, `smem_bank_conflict_free_f16()` (`<3,3,3>`), `smem_bank_conflict_free_fp8()` (`<3,4,3>`), `smem_bank_conflict_free_f32()` (`<3,2,3>`) y `apply(offset)`.
- **`TiledMmaAtom`** (`crates/synop-compute/src/cute.rs`): Descriptor de mosaico MMA dirigido por arquitectura que cubre `Sm80Mma16x8x16F16`, `Sm89Fp8Mma16x8x32`, `Sm90Wgmma64x128x16`, `Sm100Tcgen05Mma128x256`, `Sm120BlockScaledFp4Mma` y `CpuAvx2Fma8x8` (`tile_mnk()`, `for_gpu_profile(GpuArchProfile)`).
- **`MainloopSchedule`** (`crates/synop-compute/src/cute.rs`): Selector de *pipeline* de bucle principal colectivo (`MultiStageCpAsync`, `WarpSpecializedTmaWgmma`, `Tcgen05Tmem`, `BlockScaledMma`, `CpuTiled`) con *warps* de comunicación dedicados opcionales (`for_gpu_profile`, `default_swizzle`).
- **`MAX_EVT_DEPTH`** (`crates/synop-compute/src/evt.rs`): Cota de profundidad en tiempo de compilación (`32`) que impide recursión patológica en el árbol de visitantes.
- **`PrologueVisitor`** (`crates/synop-compute/src/evt.rs`): Transformación de entrada PVT componible (`Identity`, `RowColPermute`, `ScaleAndBias`, `DequantFp8E4m3ToBf16`, `SubCubicInputSumPrep { linear_weights: [i8; 4] }`) con `is_identity()` y `validate_and_output_shape(m, k)`.
- **`EpilogueNode`** (`crates/synop-compute/src/evt.rs`): AST algebraico EVT (`AccumLoad`, `AuxLoad`, `RowBiasBroadcast`, `ScalarConst`, `Add`, `Sub`, `Mul`, `LinearComb`, `Relu`, `Gelu`, `Silu`, `SwiGluInterleaved`, `QuantizeFp8E4m3`, `RoundBf16`) con constructores ergonómicos de árboles.
- **`EvtPlan`** (`crates/synop-compute/src/evt.rs`): Plan de ejecución PVT+EVT validado que expone `depth`, `has_swiglu_interleaved`, `required_aux_slots`, `eliminated_hbm_roundtrips` y el emisor de código CUDA `emit_cuda_epilogue_expr`.
- **`evt_matmul`** (`crates/synop-compute/src/evt.rs`): GEMM fusionada unificada en CPU + CUDA NVRTC (`synop_evt_tiled_gemm_f32`) que ejecuta árboles de visitantes arbitrarios validados de `PrologueVisitor` y `EpilogueNode`.

---

### 10.2 Álgebra de Strassen–Winograd, permutación en baja precisión equilibrada frente a valores atípicos y fusión SwiGLU

**Citas de artículos**
- **V. Strassen (1969)**, *"Gaussian Elimination is not Optimal"*, *Numerische Mathematik*, 13(4):354–356.
- **S. Winograd (1971)**, *"On Multiplication of 2×2 Matrices"*, *Linear Algebra and its Applications*, 4(4):381–388.
- **A. Jangda (Microsoft Research, 2026)**, **SubCuber**: *"Compiling Strassen-like Matrix Multiplication Algorithms to Fast CUDA Kernels"*, *PACMPL / PLDI 2026*.
- **A. Jangda (2026)**, **SubCubic-LLM**: *"Faster Inference and Training of Large Language Models using Strassen-like Matrix Multiplication Algorithms"*, `arXiv:2612.40290`.

**Formulación matemática central**
La variante de 15 sumas de Winograd reduce la multiplicación por bloques $2\times 2$ de 8 a 7 sub-GEMMs ($O(n^{\log_2 7}) \approx O(n^{2.807})$ asintóticamente; $7/8 = 0.875\times$ FLOPs en el Nivel 1 y $49/64 = 0.765625\times$ en el Nivel 2):
$$
S_0 = A_{10} + A_{11},\; S_1 = S_0 - A_{00},\; S_2 = A_{00} - A_{10},\; S_3 = A_{01} - S_1, \quad T_0 = B_{01} - B_{00},\; T_1 = B_{11} - T_0,\; T_2 = B_{11} - B_{01},\; T_3 = B_{10} - T_1
$$
$$
M_0 = A_{00}B_{00},\; M_1 = A_{01}B_{10},\; M_2 = S_0 T_0,\; M_3 = S_1 T_1,\; M_4 = S_2 T_2,\; M_5 = S_3 B_{11},\; M_6 = A_{11} T_3
$$
$$
U_1 = M_0 + M_3,\; U_2 = U_1 + M_4,\; U_3 = U_1 + M_2,\quad C_{00} = M_0 + M_1,\; C_{01} = U_3 + M_5,\; C_{10} = U_2 + M_6,\; C_{11} = U_2 + M_2.
$$
Para neutralizar la amplificación de canales con valores atípicos (*outliers*) en LLM en BF16/FP8/FP4, matrices de permutación ortogonales satisfacen $C = P_r^\top (P_r A P_k^\top)(P_k B P_c^\top) P_c$ al tiempo que emparejan simétricamente los canales de alta energía entre cuadrantes. Fusionar las sumas de entrada ($\mathcal{K}_1$) y las sumas de salida mediante EVT ($6\times\mathcal{K}_4$), junto con SwiGLU intercalado por columnas $W_{\text{interleaved}} = [\dots, w_{\text{up}, j}, w_{\text{gate}, j}, \dots]$, elimina el tráfico intermedio a HBM.

**Desglose objeto por objeto (`subcubic.rs` y `kernels/shaders/subcubic_sw.cu`)**
- **`SubCubicRecursion`** (`crates/synop-compute/src/subcubic.rs`): Selector exacto de profundidad de recursión (`Cubic` = 1 sub-GEMM / $1.0\times$, `SwLevel1` = 7 sub-GEMMs / $0.875\times$ / `1×K1 + 6×K4`, `SwLevel2` = 49 sub-GEMMs / $0.765625\times$ / `8×K1 + 48×K4`).
- **`SubCubicPrecisionMode`** (`crates/synop-compute/src/subcubic.rs`): Política de precisión y control de error (`Fp32`, `Bf16`, `Fp8E4m3Bf16Out`, `Fp4E2m1Bf16Out`) con `preserves_bf16_output()` garantizando acumulación de sumas de salida en BF16 bajo sub-GEMMs en FP8/FP4.
- **`SubCubicConfig`** (`crates/synop-compute/src/subcubic.rs`): Configuración de ejecución (`recursion`, `precision`, `enable_permutation`, `cubic_cutoff_min_dim`, `sw2_min_dim`, `seed`) con preajustes `sw1_f32`, `sw2_f32`, `sw1_bf16`, `sw1_fp8_bf16_out` y `sw1_fp4_bf16_out`.
- **`SubCubicPlan`** (`crates/synop-compute/src/subcubic.rs`): Plan de ejecución determinista (`select`, `select_for_profile`) que expone `theoretical_flop_ratio`, `sub_gemm_count`, `k1_count`, `k4_count`, `mainloop_schedule`, `precision` y `enable_permutation`.
- **`SubCubicPermutationPlan`** (`crates/synop-compute/src/subcubic.rs`): Permutaciones directas/inversas de filas, $K$ y columnas (`identity`, `build_balanced` y equilibrado de SwiGLU preservador de pares) que igualan el rango dinámico entre cuadrantes para lograr estabilidad en baja precisión.
- **`PrecomputedWeightInputSums`** (`crates/synop-compute/src/subcubic.rs`): Operandos de pesos de Winograd almacenados en caché `(b00, b10, b11, t0, t1, t2, t3)` + `k_perm`/`col_perm`/`inv_col_perm` almacenadas (`precompute`, `memory_bytes`), eliminando las sumas del lado de los pesos en tiempo de ejecución.
- **`subcubic_matmul`**, **`subcubic_matmul_with_cached_weights`**, **`pack_swiglu_interleaved_weights`**, **`subcubic_matmul_swiglu_fused`** (`crates/synop-compute/src/subcubic.rs`): GEMM Strassen–Winograd de extremo a extremo en CPU + CUDA NVRTC (`synop_subcubic_k1_input_sums_f32`, `synop_subcubic_w_input_sums_f32`, `synop_subcubic_k4_output_combine_evt_f32`) y kernels SwiGLU fusionados intercalados por columnas.

---

### 10.3 Solapamiento de comunicación TP en SubCubic-LLM y controlador diádico de memoria KV↔$I^W$ de 4 estados

**Cita del artículo**
- **A. Jangda (2026)**, **SubCubic-LLM**, `arXiv:2612.40290` (Secciones 5–6: intercalado de dependencias de cuadrantes y cogestión dinámica de memoria KV/$I^W$).

**Desglose objeto por objeto (`synop-dist::subcubic_comm` y `synop-serve::exec::subcubic_kv`)**
- **`SwSubProductId`**, **`SwOutputQuadrant`**, **`SwOutputDependencyGraph`** (`crates/synop-dist/src/subcubic_comm.rs`): DAG de dependencias con máscara de bits (`M0..M6` -> `C00:{M0,M1}`, `C01:{M0,M2,M3,M5}`, `C11:{M0,M2,M3,M4}`, `C10:{M0,M2,M3,M4,M6}`) con `newly_ready_quadrants`, `validate_topological_order` y `validate_schedule`.
- **`TileOpStep`**, **`TileInterleaveStats`**, **`SubCubicTileInterleaver`** (`crates/synop-dist/src/subcubic_comm.rs`): Contrasta `build_naive_schedule` (brecha máxima de inactividad de `2` ondas) frente a `build_interleaved_schedule` (intercalado de dos mosaicos adyacentes que reduce la brecha máxima de ondas inactivas a `<= 1` con a lo sumo 2 mosaicos activos simultáneamente).
- **`CommWarpDescriptor`**, **`CommOverlapTelemetry`**, **`DispatchedQuadrantCollective`**, **`SubCubicCommQueue`**, **`AllRanksQuadrantTiles`**, **`subcubic_tp_allreduce_overlapped_all_ranks`**, **`subcubic_tp_allreduce_overlapped`** (`crates/synop-dist/src/subcubic_comm.rs`): Cola de comunicación asíncrona acotada que despacha cuadrantes de salida completados a `NcclCollectiveBackend` en solapamiento con las ondas de sub-GEMMs restantes.
- **`DEFAULT_SW1_FLOP_FACTOR`**, **`DEFAULT_SW2_FLOP_FACTOR`**, **`SubCubicKvIwState`** (`crates/synop-serve/src/exec/subcubic_kv.rs`): Máquina de estados finitos (FSM) de memoria dinámica exacta de 4 estados `#[repr(u8)]` (`LowKtFullIw = 0`, `HighKtFullIw = 1`, `LargeKtPartialIw = 2`, `FreeKtPartialIw = 3`) bajo `#![forbid(unsafe_code)]` e `INV-5` (cero importaciones de la Capa 6).
- **`dyadic_eviction_order`** (`crates/synop-serve/src/exec/subcubic_kv.rs`): Permutación BFS por punto medio de partición binaria (p. ej., `8 -> [4, 2, 6, 1, 3, 5, 7, 0]`) que maximiza el espaciado de capas residentes en GPU entre grupos $I^W$ desalojados a CPU.
- **`SubCubicRooflineParams`**, **`CubicFallbackReason`**, **`IwStreamDescriptor`**, **`SubCubicExecutionChoice`** (`crates/synop-serve/src/exec/subcubic_kv.rs`): Estimador determinista de *roofline* (`rtx_a6000_ada`, `h100_pcie_gen5`, `blackwell_b200`) que impone `SubCubicGpuCached`, `SubCubicCpuStreamed` (Prefill) o `CubicFallback` (`BelowDimensionThreshold` / `StreamExceedsComputeDecodeCutoff` / `HostBufferUnavailable`).
- **`SubCubicKvControllerConfig`**, **`LayerGroupResidence`**, **`EvictionReceipt`**, **`SubCubicControllerTelemetry`**, **`SubCubicWeightKvController`** (`crates/synop-serve/src/exec/subcubic_kv.rs`): Controlador con estado conservador de bytes de HBM que acopla la presión de `PagedKvPool` (`on_kv_pool_pressure`, `on_kv_pool_freed`), el desalojo diádico (`evict_next_group`), la restauración diádica inversa (`restore_next_group`), la planificación de ejecución por capa (`plan_layer_execution`) y un historial acotado de 64 entradas de transiciones.

---

## Bibliografía verificada completa

| # | Autores y año | Título del artículo | Sede / Identificador | Crate y objetos principales de SynOP |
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
| 12 | Lemire (2019) | *Fast Random Integer Generation in an Interval* | ACM TOMACS 2019, `arXiv:1805.10941` | `synop-dtype`: muestreo de enteros acotados en `PhiloxRng` |
| 13 | Smith (1962) | *Algorithm 116: Complex division* | CACM 5(8):435 | `synop-dtype`: `ComplexScalar`, `Complex64`, `Complex128`, `Complex256` |
| 14 | Duchi, Shalev-Shwartz, Singer & Chandra (2008) | *Efficient Projections onto the $\ell_1$-Ball for Learning in High Dimensions* | ICML 2008 | `synop-math`: proyección `Manifold::Simplex` |
| 15 | Halko, Martinsson & Tropp (2011) | *Finding Structure with Randomness: Probabilistic Algorithms for Constructing Approximate Matrix Decompositions* | SIAM Review 53(2), `arXiv:0909.4061` | `synop-tensor`: `RandomizedSpectralEngine::randomized_svd` |
| 16 | Higham (2005) | *The Scaling and Squaring Method for the Matrix Exponential Revisited* | SIAM J. Matrix Anal. Appl. 26(4) | `synop-tensor`: `ExactDecompositionEngine::matrix_exp` |
| 17 | Saad & Schultz (1986) | *GMRES: A Generalized Minimal Residual Algorithm for Solving Nonsymmetric Linear Systems* | SIAM J. Sci. Stat. Comput. 7(3) | `synop-tensor`: `KrylovIterativeSolver::solve_gmres` |
| 18 | Hestenes & Stiefel (1952) | *Methods of Conjugate Gradients for Solving Linear Systems* | J. Res. Nat. Bur. Standards 49(6) | `synop-tensor`: `KrylovIterativeSolver::solve_cg`, `solve_pcg` |
| 19 | Lanczos (1950) | *An Iteration Method for the Solution of the Eigenvalue Problem of Linear Differential and Integral Operators* | J. Res. Nat. Bur. Standards 45(4) | `synop-tensor`: `KrylovIterativeSolver::solve_minres` |
| 20 | Hutchinson (1990) | *A stochastic estimator of the trace of the influence matrix for Laplacian smoothing splines* | Commun. Stat. Simul. Comput. 19(2) | `synop-tensor` y `synop-inspect`: `hutchinson_trace`, `JacobianLens` |
| 21 | Chen, Xu, Zhang & Guestrin (2016) | *Training Deep Nets with Sublinear Memory Cost* | `arXiv:1604.06174` | `synop-graph`: `IrNode::remat_epoch`, `TracedTensor::checkpoint`, `cse_pass` |
| 22 | Loshchilov & Hutter (2019) | *Decoupled Weight Decay Regularization* | ICLR 2019, `arXiv:1711.05101` | `synop-math`: `AdamW` |
| 23 | Jordan et al. (2024); Liu et al. (2025) | *Muon is Scalable for LLM Training* | `arXiv:2502.16982` | `synop-math`: `Muon`, `muon_newton_schulz_5` |
| 24 | Chen et al. (2023) | *Symbolic Discovery of Optimization Algorithms* (Lion) | NeurIPS 2023, `arXiv:2302.06675` | `synop-math`: `Lion` |
| 25 | Shazeer & Stern (2018) | *Adafactor: Adaptive Learning Rates with Sublinear Memory Cost* | ICML 2018, `arXiv:1804.04235` | `synop-math`: `Adafactor` |
| 26 | Liu & Nocedal (1989) | *On the limited memory BFGS method for large scale optimization* | Mathematical Programming 45 | `synop-math`: `Lbfgs` |
| 27 | Foret, Kleiner, Mobahi & Neyshabur (2021) | *Sharpness-Aware Minimization for Efficiently Improving Generalization* | ICLR 2021, `arXiv:2010.01412` | `synop-math`: `Sam` |
| 28 | Kwon, Kim, Park & Choi (2021) | *ASAM: Adaptive Sharpness-Aware Minimization for Scale-Invariant Learning of Deep Neural Networks* | ICML 2021, `arXiv:2102.11600` | `synop-math`: `Sam` (modo de escalado adaptativo) |
| 29 | Ren et al. (2021) | *ZeRO-Offload: Democratizing Billion-Scale Model Training* | USENIX ATC 2021, `arXiv:2101.06840` | `synop-math` y `synop-dist`: `AsyncGradOffloader`, `CpuOffloadPolicy` |
| 30 | Gupta, Koren & Singer (2018) | *Shampoo: Preconditioned Stochastic Tensor Optimization* | ICML 2018, `arXiv:1802.09568` | Referencia de posicionamiento (`Muon` / `Lbfgs`) |
| 31 | Vyas et al. (2025) | *SOAP: Improving and Stabilizing Shampoo using Adam* | ICLR 2025, `arXiv:2409.11321` | Referencia de posicionamiento (`Muon` / `AdamW`) |
| 32 | Defazio et al. (2024) | *The Road Less Scheduled* (Schedule-Free) | NeurIPS 2024, `arXiv:2405.15682` | Referencia de posicionamiento (`LrScheduler` / `ReduceLROnPlateau`) |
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
| 43 | Veličković et al. (2018) | *Graph Attention Networks* | ICLR 2018, `arXiv:1710.10903` | `synop-nn`: `GatV2Conv` (atención dinámica superconjunto) |
| 44 | Brody, Alon & Yahav (2022) | *How Attentive are Graph Attention Networks?* (GATv2) | ICLR 2022, `arXiv:2105.14491` | `synop-nn`: `GatV2Conv` |
| 45 | Hamilton, Ying & Leskovec (2017) | *Inductive Representation Learning on Large Graphs* (GraphSAGE) | NeurIPS 2017, `arXiv:1706.02216` | `synop-nn`: `GraphSageConv` |
| 46 | Xu, Hu, Leskovec & Jegelka (2019) | *How Powerful are Graph Neural Networks?* (GIN) | ICLR 2019, `arXiv:1810.00826` | `synop-nn`: `GinConv` |
| 47 | Gilmer et al. (2017) | *Neural Message Passing for Quantum Chemistry* (MPNN) | ICML 2017, `arXiv:1704.01212` | `synop-nn`: `MpnnEdgeConv` |
| 48 | Schlichtkrull et al. (2018) | *Modeling Relational Data with Graph Convolutional Networks* (R-GCN) | ESWC 2018, `arXiv:1703.06103` | `synop-nn`: `RGcnConv` |
| 49 | Rampášek et al. (2022) | *Recipe for a General, Powerful, Scalable Graph Transformer* (GraphGPS) | NeurIPS 2022, `arXiv:2205.12454` | `synop-nn`: `GraphTransformerGpsBlock` |
| 50 | Neftci, Mostafa & Zenke (2019) | *Surrogate Gradient Learning in Spiking Neural Networks* | IEEE SPM 2019, `arXiv:1901.09948` | `synop-dtype` y `synop-nn`: `SurrogateKind`, `SurrogateEvaluator` |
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
| 62 | Liu et al. (2025) | *KAN: Kolmogorov-Arnold Networks* | ICLR 2025, `arXiv:2404.19756` | Referencia de posicionamiento (`Fno2dBlock` / `NeuralOdeAdjoint` / `pinn_pde_derivatives`) |
| 63 | Glorot & Bengio (2010) | *Understanding the Difficulty of Training Deep Feedforward Neural Networks* | AISTATS 2010 (PMLR 9) | `synop-nn`: `xavier_uniform`, `xavier_normal` |
| 64 | He, Zhang, Ren & Sun (2015) | *Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification* | ICCV 2015, `arXiv:1502.01852` | `synop-nn`: `kaiming_uniform`, `kaiming_normal` |
| 65 | Saxe, McClelland & Ganguli (2014) | *Exact solutions to the nonlinear dynamics of learning in deep linear neural networks* | ICLR 2014, `arXiv:1312.6120` | `synop-nn` y `synop-inspect`: `orthogonal`, `DynamicalIsometryProfile` |
| 66 | Mezzadri (2007) | *How to Generate Random Matrices from the Classical Compact Groups* | Notices of the AMS, `arXiv:math-ph/0609050` | `synop-nn`: `orthogonal` (corrección de signo de Haar) |
| 67 | Yao, Gholami, Keutzer & Mahoney (2020) | *PyHessian: Neural Networks Through the Lens of the Hessian* | IEEE BigData 2020, `arXiv:1912.07145` | `synop-inspect`: `HessianSpectrumProbe`, `HessianSpectrumReport` |
| 68 | Kornblith, Norouzi, Lee & Hinton (2019) | *Similarity of Neural Network Representations Revisited* | ICML 2019, `arXiv:1905.00414` | `synop-inspect`: `RepresentationSimilarityProbe` (Linear CKA) |
| 69 | Martin & Mahoney (2021) | *Implicit Self-Regularization in Deep Neural Networks: Evidence from Random Matrix Theory and Implications for Learning* | JMLR 22(165), `arXiv:1810.01075` | `synop-inspect`: `ParamMatrixSpectralAnalyzer` (ESD / Hill $\hat{\alpha}$) |
| 70 | Strassen (1969) | *Gaussian Elimination is not Optimal* | Numerische Mathematik 13(4):354–356 | `synop-compute`: `SubCubicRecursion`, `subcubic_matmul` |
| 71 | Winograd (1971) | *On Multiplication of 2×2 Matrices* | Linear Algebra and its Applications 4(4):381–388 | `synop-compute`: 8 entradas / 7 productos / 7 salidas `subcubic.rs` y `subcubic_sw.cu` |
| 72 | Chen, Kerr, Cai, Kosaian, Wu, Ding & Xie (2024) | *EVT: Accelerating Deep Learning Training with Epilogue Visitor Tree* (+ NVIDIA CUTLASS 3.x CuTe) | ASPLOS '24, DOI `10.1145/3620666.3651369` | `synop-compute`: `CuteLayout`, `SwizzleAtom`, `TiledMmaAtom`, `MainloopSchedule`, `PrologueVisitor`, `EpilogueNode`, `EvtPlan`, `evt_matmul` |
| 73 | Jangda (2026) | *SubCuber: Compiling Strassen-like Matrix Multiplication Algorithms to Fast CUDA Kernels* | PACMPL / PLDI 2026 | `synop-compute`: `SubCubicPlan`, `subcubic_sw.cu` (fusión $\mathcal{K}_1 + 6\times\mathcal{K}_4$) |
| 74 | Jangda (2026) | *SubCubic-LLM: Faster Inference and Training of Large Language Models using Strassen-like Matrix Multiplication Algorithms* | `arXiv:2612.40290` | `synop-compute`, `synop-dist`, `synop-serve`: `SubCubicPermutationPlan`, `PrecomputedWeightInputSums`, `subcubic_matmul_swiglu_fused`, `SwOutputDependencyGraph`, `SubCubicTileInterleaver`, `SubCubicCommQueue`, `SubCubicWeightKvController`, `dyadic_eviction_order` |
