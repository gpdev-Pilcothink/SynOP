# Motor nativo CUTLASS 3.x (CuTe + PVT/EVT) y SubCubic-LLM (`arXiv:2612.40290`)

:::tldr
- **Objetivo** | Proporcionar un motor de álgebra lineal CUTLASS 3.x en Rust puro y sin crates externos (`CuteLayout` + `SwizzleAtom` + `TiledMmaAtom` + `MainloopSchedule` + árbol de visitantes componible PVT/EVT + PTX CUDA con NVRTC) que impulsa la multiplicación matricial Strassen–Winograd de **SubCubic-LLM** (`arXiv:2612.40290`) en el cómputo de L1, el paralelismo de tensores de L1.5 y el serving exclusivo de inferencia de L5.
- **4 pilares algorítmicos y de sistemas** | (1) Álgebra exacta de Strassen–Winograd con 8 entradas / 7 productos / 7 salidas ($7/8 = 0.875\times$ FLOPs en el Nivel 1; $49/64 = 0.765625\times$ en el Nivel 2) con permutación equilibrada frente a valores atípicos (*outliers*) en BF16/FP8/FP4 y preservación de salida en BF16; (2) fusión de kernels $\mathcal{K}_1 + 6\times\mathcal{K}_4$ mediante EVT y SwiGLU intercalado por columnas; (3) intercalado de bloques adyacentes con `SwOutputDependencyGraph` ($\le 1$ onda inactiva frente a 2) y `AllReduce` de TP solapado (`SubCubicCommQueue`); (4) `PrecomputedWeightInputSums` ($I^W$), FSM `SubCubicKvIwState` de 4 estados para KV↔$I^W$, orden de desalojo diádico, corte cúbico en Decode guiado por *roofline* y amortización de pesos en modelos con bucles (*looped*).
- **Fronteras estrictas y paridad en 7 lenguajes** | Cero crates Rust de terceros (`ZERO_EXT`), `#![forbid(unsafe_code)]` en L1.5/L5 y APIs públicas de Rust, cero importaciones de la Capa 6 en `synop-serve` (`INV-5`) y paridad nativa completa en **7 lenguajes anfitriones** mediante **6 símbolos FFI C99 puros** y **2 PODs de disposición fija** (`SynopSubCubicConfig` 40B, `SynopSubCubicPlanResult` 32B).
:::

---

## 1. Arquitectura multicapa (`L1` → `L1.5` → `L5` → `SynOP-Serve` externo)

SynOP implementa el álgebra de disposiciones/epílogos de CUTLASS 3.x y la pila de ejecución de SubCubic-LLM de forma nativa en tres crates principales acíclicos más la frontera ABI C99 pura, manteniendo los bucles de serving específicos de cada modelo estrictamente fuera de los crates principales bajo `INV-5`.

```mermaid
flowchart TD
    subgraph L1["L1 synop-compute (Motor nativo CUTLASS 3.x y álgebra SubCubic)"]
        CUTE["cute.rs: CuteLayout | SwizzleAtom | TiledMmaAtom | MainloopSchedule | quadrant_views_2x2"]:::teal
        EVT["evt.rs: PrologueVisitor (PVT) | EpilogueNode (EVT) | EvtPlan | evt_matmul"]:::teal
        SW["subcubic.rs: SubCubicPlan | SubCubicPermutationPlan | PrecomputedWeightInputSums | subcubic_matmul | subcubic_matmul_swiglu_fused"]:::copper
        CU["kernels/shaders/subcubic_sw.cu: Sumas de entrada K1 | Sumas de entrada W | Combinación de salida K4 + SwiGLU | GEMM en mosaico EVT (NVRTC PTX)"]:::slate
        CUTE --> EVT
        EVT --> SW
        SW --> CU
    end

    subgraph L15["L1.5 synop-dist (Solapamiento cómputo-comunicación en TP)"]
        DEP["SwOutputDependencyGraph: 7 subproductos M0..M6 a 4 cuadrantes C00..C11"]:::teal
        INTL["SubCubicTileInterleaver: Intercalado por ondas de bloques adyacentes (onda inactiva máx. <= 1)"]:::teal
        COMMQ["SubCubicCommQueue y subcubic_tp_allreduce_overlapped: CommWarpDescriptor -> NcclCollectiveBackend"]:::copper
        DEP --> INTL
        INTL --> COMMQ
    end

    subgraph L5["L5 synop-serve (Cogestión KV <-> Iw exclusiva de inferencia, INV-5 cero entrenamiento)"]
        FSM["SubCubicWeightKvController: FSM SubCubicKvIwState de 4 estados + integración con PagedKvPool"]:::copper
        DYAD["dyadic_eviction_order: Desalojo BFS por punto medio de grupos de capas y restauración diádica inversa"]:::teal
        ROOF["SubCubicRooflineParams: Punto de cresta Ada / H100 / B200 y corte cúbico en Decode"]:::slate
        DYAD --> FSM
        ROOF --> FSM
    end

    subgraph ABI["Interop (synop-ffi, 6 símbolos C99 puros, 2 PODs de disposición fija)"]
        FFI["synop_cute_swizzle_offset | synop_evt_matmul | synop_subcubic_select_plan | synop_subcubic_matmul | synop_subcubic_matmul_swiglu_fused | synop_subcubic_dyadic_eviction_order"]:::safe
    end

    subgraph EXT["SynOP-Serve externo (Frontera unidireccional INV-5)"]
        SERVE["Motores externos LLM / Looped / Mobius (consumen solo APIs públicas de L1/L1.5/L5)"]:::warn
    end

    SW --> DEP
    SW --> FSM
    COMMQ --> FFI
    FSM --> FFI
    FSM -.->|"Solo API pública INV-5"| SERVE
```

---

## 2. Motor nativo CUTLASS 3.x de tres pilares (`cute.rs`, `evt.rs`, `subcubic_sw.cu`)

Inspirado en **NVIDIA CUTLASS 3.x** (el álgebra de disposiciones CuTe y los *Epilogue Visitor Trees* de Chen et al., ASPLOS '24), SynOP sustituye la aritmética de pasos (*strides*) ad hoc y las postoperaciones GEMM codificadas de forma rígida por tres primitivas ortogonales y componibles dentro de `crates/synop-compute/src/`.

### 2.1 Álgebra de disposiciones CuTe, *swizzle* libre de conflictos de banco y bucle principal colectivo (`cute.rs`)

- **`CuteLayout`**: Representa mapeos jerárquicos de tensores como pares de tuplas `(shape, stride)` con álgebra exacta de coordenadas: `coord_to_offset`, `linear_to_coord`, `linear_to_offset`, `coalesce` (fusiona modos contiguos), `complement` (construye disposiciones ortogonales que cubren los pasos), `composition` ($A \circ B$) y `logical_divide` (particionado jerárquico en bloques).
- **`quadrant_views_2x2` y `CuteQuadrantSlice` (`QuadrantId::{Q00, Q01, Q10, Q11}`)**: Particionado lógico $2\times 2$ por bloques sin copias (*zero-copy*) sobre cualquier matriz densa `[rows, cols]`, registrando los requisitos de relleno (*padding*) para dimensiones impares (`needs_padding()`) sin copiar físicamente los cuadrantes por adelantado.
- **`SwizzleAtom(B, M, S)`**: Calcula el *swizzle* exacto de bancos de memoria compartida mediante XOR bit a bit:
  $$\mathrm{Swizzle}(B, M, S)(x) = x \oplus \left(\left(\frac{x}{2^{M+S}} \bmod 2^B\right) \cdot 2^M\right)$$
  Imponer $S \ge B$ garantiza una **involución** matemática exacta ($\mathrm{Swizzle}(\mathrm{Swizzle}(x)) = x$), de modo que las escrituras y lecturas en memoria compartida se cancelan limpiamente sin almacenar tablas inversas. Los ajustes predefinidos integrados cubren `smem_bank_conflict_free_f16()` (`<3,3,3>`), `smem_bank_conflict_free_fp8()` (`<3,4,3>`) y `smem_bank_conflict_free_f32()` (`<3,2,3>`).
- **`TiledMmaAtom` y `MainloopSchedule`**: Asocia limpiamente los destinos activos `GpuArchProfile` de la Capa 0 a átomos de Tensor Core específicos de cada arquitectura y a canalizaciones de bucle principal colectivo:

| Arquitectura objetivo | `TiledMmaAtom` (`tile_mnk`) | `MainloopSchedule` |
| :--- | :--- | :--- |
| **Ampere (`SM80`)** | `Sm80Mma16x8x16F16` `(16, 8, 16)` | `MultiStageCpAsync { stages }` |
| **Ada Lovelace (`SM89`)** | `Sm89Fp8Mma16x8x32` `(16, 8, 32)` | `MultiStageCpAsync { stages }` |
| **Hopper (`SM90`)** | `Sm90Wgmma64x128x16` `(64, 128, 16)` | `WarpSpecializedTmaWgmma { producer_warps, consumer_warps, comm_warps }` |
| **Blackwell DC (`SM100`)** | `Sm100Tcgen05Mma128x256` `(128, 256, 32)` | `Tcgen05Tmem { comm_warps }` |
| **Blackwell WS (`SM120`)** | `Sm120BlockScaledFp4Mma` `(16, 8, 64)` | `BlockScaledMma { comm_warps }` |
| **CPU paralela** | `CpuAvx2Fma8x8` `(8, 8, 1)` | `CpuTiled { tile_m, tile_n, tile_k }` |

### 2.2 Árbol de visitantes componible PVT / EVT (`evt.rs`)

`evt.rs` implementa un DAG de visitantes validado y de profundidad acotada (`MAX_EVT_DEPTH = 32`) que fusiona el preprocesamiento de entradas (*Prologue Visitor Tree*) y el posprocesamiento del acumulador (*Epilogue Visitor Tree*) en una única pasada GEMM, eliminando viajes de ida y vuelta intermedios a HBM (`EvtPlan::eliminated_hbm_roundtrips()`):

- **`PrologueVisitor` (PVT)**: `Identity`, `RowColPermute { row_perm, col_perm }`, `ScaleAndBias { scale, bias }`, `DequantFp8E4m3ToBf16 { scale }` y `SubCubicInputSumPrep { linear_weights: [i8; 4] }`.
- **`EpilogueNode` (EVT)**: Árbol algebraico componible sobre `AccumLoad`, `AuxLoad { slot }`, `RowBiasBroadcast { slot }`, `ScalarConst(f32)`, `Add`, `Sub`, `Mul`, `LinearComb { alpha, beta, left, right }`, `Relu`, `Gelu`, `Silu`, `SwiGluInterleaved`, `QuantizeFp8E4m3 { inv_scale, inner }` y `RoundBf16`.
- **`EvtPlan` y `evt_matmul`**: Valida la profundidad del árbol, los límites de ranuras de tensores auxiliares y las invariantes de número par de columnas para `SwiGluInterleaved`; emite expresiones CUDA en línea (`emit_cuda_epilogue_expr`) y se ejecuta de forma idéntica en CPU y en CUDA NVRTC (`synop_evt_tiled_gemm_f32`).

### 2.3 Suite de shaders PTX CUDA con NVRTC (`kernels/shaders/subcubic_sw.cu`)

Cero enlazado estático con el SDK de CUDA (`GATE-03`): cuatro kernels `extern "C" __global__` compilados en tiempo de ejecución cubren todas las rutas CUDA nativas a través de `kernels/subcubic_cuda.rs`:
1. `synop_subcubic_k1_input_sums_f32`: Lectura fusionada de cuadrantes en una sola pasada + sumas de Winograd $S_0 \dots S_3$ + permutación opcional por filas/K + cuantización BF16/FP8/FP4.
2. `synop_subcubic_w_input_sums_f32`: Precálculo en una sola pasada de cuadrantes de pesos + $T_0 \dots T_3$ para `PrecomputedWeightInputSums`.
3. `synop_subcubic_k4_output_combine_evt_f32`: Fusiona las 7 sumas de salida de Winograd $U_1 \dots U_7 \to C_{00} \dots C_{11}$ con preparación en SMEM mediante `SwizzleAtom` de CuTe, ReLU/GeLU/SiLU, redondeo a BF16 y `SwiGluInterleaved` a nivel de registros.
4. `synop_evt_tiled_gemm_f32`: GEMM en mosaico `16×16` en SMEM con `Swizzle<2,2,2>` + sesgo/residual/activación fusionados + `SwiGluInterleaved` mediante intercambio entre hilos de warp (`__shfl_xor_sync`) + cuantización de salida BF16/FP8.

---

## 3. Los cuatro pilares de SubCubic-LLM (`arXiv:2612.40290`)

### 3.1 Pilar 1: Álgebra exacta de Strassen–Winograd y control de error en baja precisión (`subcubic.rs`)

Una GEMM cúbica estándar de $A \in \mathbb{R}^{M \times K}$ y $B \in \mathbb{R}^{K \times N}$ requiere $8$ submultiplicaciones de mitad de tamaño (2 FLOPs por MAC: $2MNK$). Al particionar $A, B, C$ en cuadrantes $2\times 2$ mediante `quadrant_views_2x2`, la **variante de 15 sumas de Winograd** (Winograd 1971, basada en Strassen 1969) calcula $C = AB$ con **8 sumas/restas de entrada, 7 sub-GEMMs y 7 sumas/restas de salida**:

$$
\begin{aligned}
S_0 &= A_{10} + A_{11}, & S_1 &= S_0 - A_{00}, & S_2 &= A_{00} - A_{10}, & S_3 &= A_{01} - S_1 \\
T_0 &= B_{01} - B_{00}, & T_1 &= B_{11} - T_0, & T_2 &= B_{11} - B_{01}, & T_3 &= B_{10} - T_1
\end{aligned}
$$

$$
\begin{aligned}
M_0 &= A_{00} B_{00}, & M_1 &= A_{01} B_{10}, & M_2 &= S_0 T_0, & M_3 &= S_1 T_1, \\
M_4 &= S_2 T_2, & M_5 &= S_3 B_{11}, & M_6 &= A_{11} T_3
\end{aligned}
$$

$$
\begin{aligned}
U_1 &= M_0 + M_3, & U_2 &= U_1 + M_4, & U_3 &= U_1 + M_2, \\
C_{00} &= M_0 + M_1, & C_{01} &= U_3 + M_5, & C_{10} &= U_2 + M_6, & C_{11} &= U_2 + M_2
\end{aligned}
$$

- **Reducción asintótica de FLOPs**: Un nivel de recursión (`SubCubicRecursion::SwLevel1`) reduce los FLOPs de multiplicación-acumulación por $7/8 = 0.875$ (reducción teórica de FLOPs del 12.5%); dos niveles (`SubCubicRecursion::SwLevel2`, 49 sub-GEMMs) reducen los FLOPs a $(7/8)^2 = 49/64 = 0.765625$ (reducción teórica de FLOPs del 23.4375%).
- **Permutación equilibrada frente a valores atípicos (`SubCubicPermutationPlan`)**: El algoritmo de Strassen–Winograd ingenuo se degrada en BF16/FP8/FP4 cuando los canales de activación con valores atípicos (*outliers*) de un LLM caen en la misma diferencia de cuadrantes ($S_i$ o $T_i$), inflando el rango dinámico y provocando cancelación catastrófica. `SubCubicPermutationPlan::build_balanced` mide la energía por fila, por dimensión $K$ y por columna ($\max |x| + \mathrm{RMS}$) y empareja de forma simétrica los índices de alta energía en cuadrantes opuestos, preservando la equivalencia algebraica exacta $C = P_r^\top (P_r A P_k^\top)(P_k B P_c^\top) P_c$ mientras acota el error de redondeo en baja precisión.
- **Preservación de salida en BF16 (`SubCubicPrecisionMode`)**: En `Fp8E4m3Bf16Out` y `Fp4E2m1Bf16Out` (`preserves_bf16_output() == true`), las sumas de entrada se cuantizan para maximizar el rendimiento de las sub-GEMMs mientras que las 7 acumulaciones de sumas de salida ($U_1 \dots U_7 \to C_{ij}$) permanecen en FP32 y se redondean a **BF16**, evitando el colapso por doble cuantización en el árbol de recombinación de Winograd.

### 3.2 Pilar 2: Fusión de kernels $\mathcal{K}_1 + 6\times\mathcal{K}_4$ y SwiGLU intercalado por columnas (`subcubic.rs` + `evt.rs`)

Ejecutar 8 sumas de entrada + 7 sub-GEMMs + 7 sumas de salida como 22 kernels separados satura el ancho de banda de HBM. SubCubic-LLM colapsa la planificación en **`1 × K1 + 6 × K4`** en SW-Level 1 (y **`8 × K1 + 48 × K4`** en SW-Level 2), informado literalmente por `SubCubicPlan::{k1_count, k4_count}`:
- **$\mathcal{K}_1$ (fusión de sumas de entrada)**: Kernel de una sola pasada que calcula $S_0 \dots S_3$ junto con $A_{00}, A_{01}, A_{11}$ (mientras que $T_0 \dots T_3$ provienen de `PrecomputedWeightInputSums` durante la inferencia).
- **$6 \times \mathcal{K}_4$ (fusión EVT de sumas de salida)**: Fusiona las sumas de salida de Winograd directamente en el acumulador del epílogo GEMM mediante `EpilogueNode` (`Add`/`Sub`/`LinearComb`), eliminando escrituras intermedias de $M_i$.
- **SwiGLU intercalado por columnas (`pack_swiglu_interleaved_weights` + `subcubic_matmul_swiglu_fused`)**: Empaqueta $W_{\text{up}}, W_{\text{gate}} \in \mathbb{R}^{K \times D_{\text{ff}}}$ en una única matriz intercalada $W_{\text{interleaved}} \in \mathbb{R}^{K \times 2D_{\text{ff}}}$ donde los pares de columnas adyacentes `[2j, 2j+1]` contienen `(up_j, gate_j)`. Mediante una permutación de energía que preserva los pares (`build_balanced_swiglu_pairs`), una sola GEMM SubCubic calcula ambas proyecciones y evalúa $\mathrm{SiLU}(\text{gate}_j) \cdot \text{up}_j$ dentro del epílogo EVT `SwiGluInterleaved` (vía intercambio de warp `__shfl_xor_sync` en CUDA), sin materializar nunca el tensor intermedio `[M, 2*D_ff]` en HBM.

### 3.3 Pilar 3: Grafo de dependencias de salida, intercalado de bloques y solapamiento de `AllReduce` en TP (`synop-dist::subcubic_comm`)

En paralelismo de tensores (TP), esperar a que finalicen los 7 subproductos $M_0 \dots M_6$ antes de iniciar `AllReduce` serializa la comunicación detrás del cómputo. `crates/synop-dist/src/subcubic_comm.rs` modela el grafo exacto de disponibilidad por cuadrante:

| Cuadrante de salida | Subproductos requeridos (`SwOutputDependencyGraph`) | Finalización desencadenante |
| :--- | :--- | :--- |
| **`C00`** | `{M0, M1}` | Listo tras solo 2 subproductos |
| **`C01`** | `{M0, M2, M3, M5}` | Listo en cuanto finaliza `M5` |
| **`C11`** | `{M0, M2, M3, M4}` | Listo en cuanto finaliza `M4` |
| **`C10`** | `{M0, M2, M3, M4, M6}` | Listo en cuanto finaliza `M6` |

- **`SubCubicTileInterleaver`**: Una planificación ingenua de un solo bloque (`build_naive_schedule`) deja hasta **2 ondas consecutivas de comunicación inactivas** entre emisiones de cuadrantes. `build_interleaved_schedule` encadena en *pipeline* bloques adyacentes `(t-1, t)` mediante la cadencia de 7 ondas `(t-1, M1)->C00, (t, M0), (t-1, M5)->C01, (t, M3), (t-1, M4)->C11, (t, M2), (t-1, M6)->C10`, demostrando `max_idle_waves_between_emits <= 1` mientras mantiene como máximo 2 bloques activos en memoria (`TileInterleaveStats`).
- **`SubCubicCommQueue` y `subcubic_tp_allreduce_overlapped`**: Encola cada cuadrante recién disponible en un anillo acotado de `CommWarpDescriptor` y despacha operaciones colectivas `AllReduce` con granularidad de cuadrante de forma asíncrona hacia `NcclCollectiveBackend` (registrando la eficiencia de solapamiento mediante `CommOverlapTelemetry`).

### 3.4 Pilar 4: Caché de sumas de entrada de pesos, FSM KV↔$I^W$ de 4 estados, desalojo diádico y corte en Decode (`synop-serve::exec::subcubic_kv`)

Para pesos congelados en inferencia, `PrecomputedWeightInputSums` ($I^W = \{B_{00}, B_{10}, B_{11}, T_0, T_1, T_2, T_3\}$) elimina las sumas en tiempo de ejecución del lado de los pesos a cambio de una huella HBM adicional fija. Bajo cargas dinámicas de serving, la memoria de GPU debe compartirse de forma elástica entre las páginas de la caché KV ($K_t$ en `PagedKvPool`) y los grupos de capas $I^W$ en caché ($T_G$ capas por grupo). `SubCubicWeightKvController` implementa una **FSM exacta de memoria dinámica de 4 estados** con histéresis y conservación estricta de bytes en HBM (`#![forbid(unsafe_code)]`, cero importaciones de la Capa 6):

```mermaid
stateDiagram-v2
    direction LR
    state "LowKtFullIw (Todo Iw en HBM de GPU | Ejecutar SubCubic en caché GPU)" as LowKtFullIw
    state "HighKtFullIw (KV > marca alta | Desalojar grupo Tg en orden diádico)" as HighKtFullIw
    state "LargeKtPartialIw (Iw parcial en CPU | Streaming en Prefill vs corte cúbico en Decode)" as LargeKtPartialIw
    state "FreeKtPartialIw (KV < marca baja | Restaurar Iw en orden diádico inverso)" as FreeKtPartialIw

    [*] --> LowKtFullIw : Inicio (todo Iw residente en GPU)
    LowKtFullIw --> HighKtFullIw : Presión KV >= high_kv_watermark_ratio
    HighKtFullIw --> LargeKtPartialIw : Desalojar siguiente grupo diádico a RAM de CPU
    LargeKtPartialIw --> LargeKtPartialIw : Crecimiento continuo de KV -> desalojar siguiente grupo diádico
    LargeKtPartialIw --> FreeKtPartialIw : Solicitudes finalizan y KV <= low_kv_restore_ratio
    FreeKtPartialIw --> LargeKtPartialIw : Pico de KV antes de completar la restauración
    FreeKtPartialIw --> LowKtFullIw : Todos los grupos Iw desalojados restaurados (diádico inverso)
```

- **Orden de desalojo diádico (`dyadic_eviction_order`)**: En lugar de desalojar prefijos contiguos de capas (lo que provoca bloqueos PCIe consecutivos), el ordenamiento BFS por punto medio de partición binaria espacia al máximo en profundidad los grupos desalojados a CPU para que las capas residentes en GPU solapen las transferencias H2D por PCIe. Para `num_groups = 8`:
  $$\mathrm{dyadic\_eviction\_order}(8) = [4,\; 2,\; 6,\; 1,\; 3,\; 5,\; 7,\; 0]$$
  La restauración se ejecuta en el **orden diádico inverso** exacto cuando la presión KV cae por debajo de `low_kv_restore_ratio`.
- **Corte cúbico en Decode guiado por *roofline* (`SubCubicRooflineParams`)**: Los perfiles de hardware integrados (`rtx_a6000_ada()`, `h100_pcie_gen5()`, `blackwell_b200()`) comparan la latencia de streaming PCIe por capa $T_{\text{stream}}(I^W)$ frente a la latencia de cómputo Strassen–Winograd $T_{\text{compute}}(\text{S-W})$. Durante **Prefill** limitado por cómputo, $T_{\text{stream}} \le T_{\text{compute}}$ selecciona `SubCubicExecutionChoice::SubCubicCpuStreamed`; durante **Decode** sensible a la latencia, cuando $T_{\text{stream}}(I^W) > T_{\text{compute}}(\text{S-W})$ o `min(m, n, k) < min_subcubic_dim`, el controlador devuelve inmediatamente `SubCubicExecutionChoice::CubicFallback { reason: StreamExceedsComputeDecodeCutoff | BelowDimensionThreshold }`.
- **Sinergia con modelos *looped* e `Intern-S2-Mobius`**: En arquitecturas *looped* con pesos compartidos (`LoopedTransformerBlock`, `SharedMemoryFfnPool`, `Dory 2.0` / `Intern-S2-Mobius` externos), el mismo tensor `PrecomputedWeightInputSums` se reutiliza en las $K$ iteraciones recurrentes, amortizando la huella HBM de $I^W$ por un factor de $1/K$ y combinándose limpiamente con el fijado persistente de L2 CUDA en L0 (`StreamL2PinGuard`) y `RecurrentKvCacheMode::LastLoop` en L5.

---

## 4. Superficie API nativa en 7 lenguajes (`6` símbolos C99 puros + `2` PODs de disposición fija)

Cada lenguaje anfitrión enlaza exactamente el mismo núcleo Rust (cero matemáticas duplicadas, cero NumPy, cero paquetes externos en tiempo de ejecución) y fija el tamaño de ambos nuevos PODs de disposición fija: `SynopSubCubicConfig` (**40 bytes**, `align(8)`) y `SynopSubCubicPlanResult` (**32 bytes**, `align(8)`).

| Capacidad | ABI C99 (`libsynop_ffi`) | Rust (`synop_compute` / `synop_serve`) | Python (`synop`, 0 NumPy) | TypeScript (`@synop-rs/synop`) | C++20 (`synop::*`) | C# / .NET 8 / Unity | Java 23 Panama FFM | Go 1.22+ (`go/synop`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CuTe Swizzle** | `synop_cute_swizzle_offset` | `SwizzleAtom::apply` | `compute.cute_swizzle_offset` | `compute.cuteSwizzleOffset` | `compute::cute_swizzle_offset` | `Compute.CuteSwizzleOffset` | `Compute.cuteSwizzleOffset` | `synop.CuteSwizzleOffset` |
| **GEMM EVT componible** | `synop_evt_matmul` | `evt_matmul` | `compute.evt_matmul` | `compute.evtMatmul` | `compute::evt_matmul` | `Compute.EvtMatmul` | `Compute.evtMatmul` | `synop.EvtMatmul` |
| **Selección de plan SubCubic** | `synop_subcubic_select_plan` | `SubCubicPlan::select` | `compute.subcubic_select_plan` | `compute.subcubicSelectPlan` | `compute::subcubic_select_plan` | `Compute.SubCubicSelectPlan` | `Compute.subCubicSelectPlan` | `synop.SubCubicSelectPlan` |
| **GEMM SubCubic S–W** | `synop_subcubic_matmul` | `subcubic_matmul` | `compute.subcubic_matmul` | `compute.subcubicMatmul` | `compute::subcubic_matmul` | `Compute.SubCubicMatmul` | `Compute.subCubicMatmul` | `synop.SubCubicMatmul` |
| **SwiGLU S–W fusionado** | `synop_subcubic_matmul_swiglu_fused` | `subcubic_matmul_swiglu_fused` | `compute.subcubic_matmul_swiglu_fused` | `compute.subcubicMatmulSwigluFused` | `compute::subcubic_matmul_swiglu_fused` | `Compute.SubCubicMatmulSwiGluFused` | `Compute.subCubicMatmulSwiGluFused` | `synop.SubCubicMatmulSwigluFused` |
| **Orden de desalojo diádico** | `synop_subcubic_dyadic_eviction_order` | `dyadic_eviction_order` | `serve.subcubic_dyadic_eviction_order` | `serve.subcubicDyadicEvictionOrder` | `serve::subcubic_dyadic_eviction_order` | `Serve.SubCubicDyadicEvictionOrder` | `Serve.subCubicDyadicEvictionOrder` | `synop.SubCubicDyadicEvictionOrder` |

### Ejemplo ejecutable en Python sin NumPy

Consulte [`examples/python/cutlass_evt_subcubic_quickstart.py`](https://github.com/synop-rs/SynOP/blob/main/examples/python/cutlass_evt_subcubic_quickstart.py) para un script ejecutable de extremo a extremo que bloquea `numpy` (`sys.modules["numpy"] = None`) y verifica la involución de CuTe, la multiplicación matricial EVT fusionada con sesgo+residual+SiLU, la paridad de planificación y ejecución de SW-Level 1 y SW-Level 2, la permutación equilibrada frente a valores atípicos en BF16/FP8, el SwiGLU fusionado intercalado por columnas y `dyadic_eviction_order(8)` / `(16)`.

---

## 5. Referencias de investigación verificadas y enlaces relacionados

1. **Volker Strassen (1969)**, *"Gaussian Elimination is not Optimal"*, *Numerische Mathematik*, 13(4):354–356.
2. **Shmuel Winograd (1971)**, *"On Multiplication of 2×2 Matrices"*, *Linear Algebra and its Applications*, 4(4):381–388.
3. **Zhaodong Chen, Andrew Kerr, Richard Cai, Jack Kosaian, Haicheng Wu, Yufei Ding & Yuan Xie (2024)**, *"EVT: Accelerating Deep Learning Training with Epilogue Visitor Tree"*, *ASPLOS '24*, Vol. 3, DOI `10.1145/3620666.3651369` & **NVIDIA CUTLASS 3.x CuTe Architecture Documentation**.
4. **Abhinav Jangda (2026)**, **SubCuber**: *"Compiling Strassen-like Matrix Multiplication Algorithms to Fast CUDA Kernels"*, *PACMPL / PLDI 2026*.
5. **Abhinav Jangda (2026)**, **SubCubic-LLM**: *"Faster Inference and Training of Large Language Models using Strassen-like Matrix Multiplication Algorithms"*, `arXiv:2612.40290`.

**Documentación complementaria**:
- [Artículos Vol. 6: Numérica central, cuantización, CUTLASS 3.x CuTe/EVT y SubCubic-LLM](papers-numerics-quant-distributed-and-domains.md)
- [Enciclopedia de artículos de investigación a objetos — Catálogo maestro](papers-research-catalog.md)
- [Modelos looped y aceleración DLoop](looped-models-and-dloop-acceleration.md)
- [Diagramas formales de arquitectura UML (Componentes 26 · Objetos 73 · Secuencias 71 · Clases 219)](../architecture/README.md)
