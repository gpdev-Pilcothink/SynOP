# Arquitecturas looped, especulación NAVER DLoop y aceleración de TPS consciente del hardware

:::tldr
- **Problema que resuelve** | Los transformers en bucle (de profundidad recurrente) con pesos compartidos (*weight-tied*) aumentan la profundidad de razonamiento sin ampliar el número de parámetros, pero una decodificación ingenua de $K$ bucles multiplica por $K\times$ el ancho de banda de pesos en HBM, escala la VRAM de la caché KV de atención en $O(K)$ y detiene la decodificación especulativa a la espera de verificaciones frecuentes del modelo objetivo.
- **Pila unificada** | La Capa 0 (`synop-hal`) expone la fijación persistente en caché L2 de CUDA (`L2CacheCapabilities`, `L2AccessPolicyWindow`, `StreamL2PinGuard`); la Capa 1 (`synop-compute`) proporciona kernels híbridos de bucle en CPU + CUDA NVRTC (`gated_deltaproduct_recurrence`, `adaln_rmsnorm`, `adaptive_delta_state_update`); la Capa 3 (`synop-nn`) implementa **DLoop** de NAVER AI Lab (`arXiv:2610.07659`, ICLR 2027) para generación de borradores especulativos en bucle con compuerta de confianza y cero parámetros adicionales (`DLoopSpeculativeDrafter<D>`); la Capa 5 (`synop-serve`) ofrece `RecurrentKvCacheMode::{PerLoop, LastLoop}`, rebobinado KV por capa y el motor de planificación en bucle consciente del hardware (`LoopedL2ResidencyPlanner`, `CrossLoopBatchScheduler`, `ContinuousDepthBatcher`, `LoopFoldPlanner`, `LoopCacheCycleBatcher`, `LoopedTpsRooflineEstimator`); la Capa 6 (`synop-framework::distill`) proporciona `DepthDistillationTrainer` (24.º entrenador activo, estrictamente no RL).
- **Separación de plataforma y paridad** | El núcleo de `SynOP` se mantiene 100% agnóstico al modelo (`INV-5`). La plataforma externa `SynOP-Serve` aloja NVIDIA Nemotron Dory 2.0 (`dory2` / `Dory2ForCausalLM`) sobre estas primitivas, y los 7 lenguajes anfitriones (**Rust · Python sin NumPy · TypeScript Node-API v9 · C99/C++20 · C#/.NET 8 · Java 23 Panama FFM · Go 1.22+ cgo**) exponen paridad verificada.
:::

---

## 1. El cuello de botella de ancho de banda de los transformers en bucle

Repetir un bloque central con pesos compartidos $K$ veces por token intercambia huella de parámetros por profundidad de cómputo recurrente. En una decodificación ingenua de una sola secuencia, ejecutar $K$ bucles lee el tensor central de pesos $W$ desde HBM $K$ veces por token emitido ($K \cdot |W|$ bytes/token), asigna $K$ capas independientes de caché KV por cada bloque de atención recurrente y obliga a los generadores de borrador especulativos a sincronizarse con el modelo objetivo completo de $K$ bucles tras cada ráfaga de borrador.

SynOP aborda cada cuello de botella en su capa arquitectónica exacta manteniendo fronteras acíclicas estrictas entre crates:

```mermaid
flowchart LR
    L0["L0 synop-hal<br/>Fijación L2 CUDA<br/>StreamL2PinGuard"]:::copper
    L1["L1 synop-compute<br/>GDP · AdaLN-RMSNorm<br/>Adaptive-Delta"]:::teal
    L3["L3 synop-nn<br/>DLoopSpeculativeDrafter<br/>Pérdida Loop-Aware"]:::teal
    L5["L5 synop-serve<br/>LastLoop KV · CDB<br/>LoopFold · LoopCache"]:::copper
    L6["L6 synop-framework<br/>distill::DepthDistillation<br/>Ladder / TopTeacher"]:::slate

    L0 --> L1 --> L3 --> L5
    L3 --> L6
    L5 --> L6
```

:::compare
@col a Ejecución autorregresiva ingenua de K bucles
- Transmite los pesos centrales desde HBM $K$ veces por token ($T \cdot K$ pasadas para $T$ tokens).
- Asigna $O(K)$ capas separadas de caché KV a lo largo de las iteraciones recurrentes (solo `PerLoop`).
- Los tokens detenidos generan burbujas en warps y lotes hasta que la secuencia más lenta completa $K_{\max}$ bucles.
- La generación de borrador especulativa estándar dispara una verificación completa del modelo objetivo tras cada etapa individual de borrador.

@col b Aceleración en bucle consciente del hardware + DLoop
- **Persistencia en L2 + Plegado**: Fija núcleos pequeños o microbucles de 1–2 capas en SRAM L2 de la GPU (`StreamL2PinGuard`) y pliega ondas diagonales `(t, k)` (`LoopFoldPlanner`) pasando de $T \cdot K$ a $T + K - 1$ pasadas.
- **KV recurrente $O(1)$ (`LastLoop`)**: Reutiliza una sola ranura KV por capa recurrente mediante `ComposableKvCache::rewind_layer_sequence`.
- **Relleno por paso de bucle y compactación**: `ContinuousDepthBatcher` y `DynamicHaltingCompactor` compactan las salidas de ACT/Engram y rellenan las ranuras liberadas en `loop = 0`.
- **DLoop con compuerta de confianza**: `DLoopSpeculativeDrafter<D>` encadena etapas consecutivas no verificadas mediante estados autoocultos $\tilde{h}$ antes de una única verificación conjunta con el modelo objetivo.
:::

---

## 2. Fijación persistente real en caché L2 de CUDA en la Capa 0 (`synop-hal`)

Las capas recurrentes con pesos compartidos reutilizan el mismo búfer de parámetros en los bucles $2, \dots, K$. La Capa 0 (`crates/synop-hal/src/core/{types,device}.rs`, `crates/synop-hal/src/accel/cuda/driver/backend.rs`) expone primitivas de persistencia en caché L2 agnósticas al hardware conectadas directamente a la Driver API de CUDA 11+ mediante despacho dinámico con `libcuda`:

- **Detección de capacidades (`L2CacheCapabilities`)**: Se consulta por dispositivo CUDA a partir de `CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE` (`108`) y `CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE`. Informa `l2_cache_bytes`, `max_persisting_l2_bytes`, `max_access_policy_window_bytes` y `supports_l2_pinning`. Los backends sin soporte (CPU, Metal, GPUs anteriores a Ampere) devuelven limpiamente `L2CacheCapabilities::unsupported_with_l2(...)` con `supports_l2_pinning = false`.
- **Ventana de flujo validada (`L2AccessPolicyWindow` y `L2AccessProperty`)**: Se asigna directamente a `CUaccessPolicyWindow` y `CUaccessProperty` (`Normal = 0`, `Streaming = 1`, `Persisting = 2`). `L2AccessPolicyWindow::persisting(base_ptr, num_bytes, hit_ratio)` establece `hit_prop = Persisting` y `miss_prop = Streaming`, rechazando `base_ptr == 0` cuando `num_bytes > 0` (`HalError::NullPointer`) así como valores de `hit_ratio` no finitos o fuera del rango `[0.0, 1.0]`.
- **Operaciones de controlador por contexto y flujo (`HardwareDevice`)**:
  - `set_persisting_l2_cache_size(bytes)` acota `bytes` a `max_persisting_l2_bytes` e invoca `cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, clamped)`.
  - `reset_persisting_l2_cache()` invoca `cuCtxResetPersistingL2Cache()`.
  - `set_stream_l2_access_window(stream, window)` / `clear_stream_l2_access_window(stream)` invocan `cuStreamSetAttribute(CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW)`.
- **Guarda de ámbito RAII (`StreamL2PinGuard<'a>`)**: `StreamL2PinGuard::pin(device, stream, window)` enlaza una ventana L2 persistente a `stream` y la limpia automáticamente (`num_bytes = 0`, `Normal`) en `Drop` o mediante `release()` explícito.

---

## 3. Primitivas híbridas recurrentes y de condicionamiento de bucle en la Capa 1 (`synop-compute`)

La Capa 1 (`crates/synop-compute/src/hybrid_ops.rs`) proporciona tres primitivas de cómputo densas en `F32` agnósticas al modelo con rutas de ejecución idénticas en CPU y en CUDA NVRTC fusionado, además de paridad FFI C99 (`synop_c_compute.h`):

### 3.1 Gated DeltaProduct de Householder generalizado (`gated_deltaproduct_recurrence`)

Extiende Gated DeltaNet de rango 1 a $n_h \ge 1$ micropasos secuenciales de Householder de rango 1 por token tanto para *prefill* ($S \ge 1$) como para decodificación $O(1)$ ($S = 1$) con Grouped-Value Attention (`H_v % H_k == 0`, `hk = hv / (H_v / H_k)`), actualizando `state: [B, H_v, D_k, D_v]` en el sitio (*in-place*):

- **Entradas**: `q: [B, S, H_k, D_k]`, `k: [B, S, n_h, H_k, D_k]`, `v: [B, S, n_h, H_v, D_v]`, `a: [B, S, H_v]`, `b: [B, S, n_h, H_v]`, `a_log: [H_v]`, `dt_bias: [H_v]`, `allow_neg_eigval: bool`, `&mut state: [B, H_v, D_k, D_v]`.
- **Recurrencia por token** ($t = 0 \dots S-1$):

$$g_t = -\exp(a_{\log}) \cdot \operatorname{softplus}(a_t + b_{\Delta t}), \qquad S \leftarrow \exp(g_t)\, S$$

Para cada paso de Householder $j = 0 \dots n_h - 1$:

$$\hat{k}_{t,j} = \frac{k_{t,j}}{\sqrt{\|k_{t,j}\|_2^2 + \varepsilon}}, \qquad \beta_{t,j} = \sigma(b_{t,j}) \cdot \begin{cases} 2.0 & \text{if } \texttt{allow\_neg\_eigval} \\ 1.0 & \text{otherwise} \end{cases}$$

$$S \leftarrow S + \hat{k}_{t,j}\!\left(\beta_{t,j}\left(v_{t,j} - S^\top \hat{k}_{t,j}\right)\right)^\top, \qquad y_t = S^\top\!\left(\frac{q_t}{\sqrt{\|q_t\|_2^2 + \varepsilon}\,\sqrt{D_k}}\right)$$

Con `allow_neg_eigval = true`, $\beta_{t,j} \in (0, 2)$ permite autovalores negativos en el operador de transición $I - \beta_{t,j}\hat{k}_{t,j}\hat{k}_{t,j}^\top$ (reflexiones de Householder cuando $\beta_{t,j} \to 2$), generando actualizaciones ortogonales de estado de rango $n_h$ por token.

### 3.2 Adaptive LayerNorm RMSNorm (`adaln_rmsnorm`)

Modula las salidas de RMSNorm usando vectores de condicionamiento por bucle o por token (`x: [..., D]`, `weight: [D]`, `scale` y `shift` difundibles (*broadcastable*), `eps >= 0` finito):

$$y = \left(\frac{x}{\sqrt{\operatorname{mean}(x^2) + \varepsilon}} \odot w\right) \odot (1 + \text{scale}) + \text{shift}$$

### 3.3 Actualización de estado en costura de bucle Adaptive-Delta (`adaptive_delta_state_update`)

Interpola el estado recurrente a través de las fronteras entre bucles (`state`, `proposal: [..., D]`, `gate_logits: [..., 1 | D]`, `base_alpha_raw: [1 | D]`):

$$\text{out} = \text{state} + \sigma(\text{gate\_logits}) \cdot \operatorname{softplus}(\text{base\_alpha\_raw}) \cdot (\text{proposal} - \text{state})$$

utilizando una función $\operatorname{softplus}(u)$ estabilizada numéricamente ($u$ para $u > 20$, $e^u$ para $u < -20$ y $\ln(1 + e^u)$ en el resto de los casos).

---

## 4. Generación de borrador especulativa en la Capa 3: NAVER AI Lab DLoop (`arXiv:2610.07659`, ICLR 2027)

`crates/synop-nn/src/speculative_draft.rs` implementa **DLoop: Looped Speculative Decoding** como un envoltorio de orden superior sin parámetros adicionales `DLoopSpeculativeDrafter<D: SpeculativeDrafter>` que se compone directamente sobre `MtpModuleChain`, `DFlashBlockDiffusionDrafter`, `DSparkConfidenceDrafter` o cualquier `SpeculativeDrafter` personalizado.

### 4.1 Arrastre de estado autooculto no verificado y compuerta de confianza

Cada `DraftProposal` transporta `final_hidden: Option<DenseTensor>` ($\tilde{h} \in \mathbb{R}^{B \times D}$): el estado oculto final propio y no verificado del generador de borrador correspondiente al último token propuesto en la etapa $s$. Dentro de `DLoopSpeculativeDrafter::propose_looped_draft`:

1. Ejecuta la etapa $s$ del generador de borrador interno y limita su salida a `remaining = max_total_draft_tokens - total_tokens`.
2. Puntúa cada elemento del lote mediante `dloop_stage_confidence(&probs[..take_k], config.metric)` y sincroniza el lote de forma segura usando el mínimo del lote $c_s = \min_b c_{s,b}$.
3. Añade los tokens propuestos, probabilidades, confianzas y logits opcionales; registra un `DLoopStageRecord { stage_index, tokens_proposed, confidence_score, continued_loop }`.
4. Si `stage_idx + 1 < max_draft_loops`, `total_tokens < max_total_draft_tokens`, `final_hidden` está presente y $c_s \ge \tau$ (`config.confidence_threshold`, por defecto `-0.5`), establece `cur_ctx.last_hidden = self_hidden` y `cur_ctx.anchor_tokens = last_drafted_tokens` preservando al mismo tiempo `DraftContext.target_layer_contexts` verificados — avanzando hacia la etapa $s + 1$ con **cero llamadas al modelo objetivo**.
5. Devuelve `DLoopLoopedProposal`, informando `stages_executed`, `saved_target_verifies = stages_executed.saturating_sub(1)` y `stopped_by_confidence_gate`.

| Variante de `DLoopConfidenceMetric` | Fórmula ($\varepsilon = 10^{-7}$, suma en `f64`) | Interpretación del umbral por defecto | Etiqueta C99 (`synop_c_nn.h`) |
| :--- | :--- | :--- | :---: |
| **`SumLogProb`** *(por defecto)* | $c_s = \sum_{i=1}^{K_s} \ln(\max(q_i, \varepsilon)) \le 0$ | $\tau = -0.5 \iff \prod_i q_i \ge e^{-0.5} \approx 0.6065$ | `SYNOP_NN_DLOOP_SUM_LOG_PROB` (`0`) |
| **`MeanLogProb`** | $c_s = \frac{1}{K_s}\sum_{i=1}^{K_s} \ln(\max(q_i, \varepsilon)) \le 0$ | Cota inferior de log-probabilidad por token invariante a la longitud | `SYNOP_NN_DLOOP_MEAN_LOG_PROB` (`1`) |
| **`ProductProb`** | $c_s = \prod_{i=1}^{K_s} \operatorname{clamp}(q_i, 0, 1) \in [0, 1]$ | Cota inferior de probabilidad conjunta de aceptación de etapa | `SYNOP_NN_DLOOP_PRODUCT_PROB` (`2`) |

### 4.2 Entrenamiento consciente del bucle sin parámetros extra (`compute_dloop_loop_aware_loss`)

Los generadores de borrador estándar entrenados exclusivamente con estados ocultos verificados del modelo objetivo sufren un desplazamiento de distribución al condicionarse sobre estados ocultos autogenerados $\tilde{h}$ en las etapas $s \ge 1$. `DLoopSpeculativeDrafter::run_loop_aware_training_rollout` ejecuta `num_stages` etapas encadenadas no verificadas (omitiendo la compuerta de confianza de inferencia) y delega en `compute_dloop_loop_aware_loss(ctx, stage_logits, stage_targets, stage_weights)`:

$$\mathcal{L}_{\text{DLoop}} = \frac{\sum_{s=0}^{S-1} w_s \, \mathcal{L}_{\text{CE}}^{(s)}}{\sum_{s=0}^{S-1} w_s}$$

devolviendo `DLoopLoopAwareLossReport` (`per_stage_ce_loss`, `weighted_total_loss`, `per_stage_mean_confidence`, `stages_trained`) sin ningún parámetro entrenable adicional.

---

## 5. Asignación de KV en bucle y aceleración de TPS consciente del hardware en la Capa 5 (`synop-serve`)

### 5.1 Modos duales de KV recurrente (`RecurrentKvCacheMode`) y rebobinado por capa

`crates/synop-serve/src/exec/composable_kv/{spec,cache}.rs` desacopla la política de asignación de KV recurrente de las disposiciones de atención (`Flash`, `Paged`, `AttentionSink`, `PagedAttentionSink`, `CascadePrefixPaged`) y de los códecs de compresión (`F32`, `INT8`, `FP8`, `TurboQuant 2/3/4-bit`):

- **`RecurrentKvCacheMode::PerLoop`** (`effective_loop_slots(K) = max(K, 1)`): Asigna una ranura de capa KV independiente por cada iteración del bucle recurrente ($O(K)$ en VRAM de KV de atención).
- **`RecurrentKvCacheMode::LastLoop`** (`effective_loop_slots(K) = 1`): Comparte una sola ranura de capa KV por cada capa de atención recurrente a lo largo de todas las $K$ pasadas ($O(1)$ en VRAM de KV de atención, independiente de `max_loops`). En iteraciones intermedias, el llamador invoca `ComposableKvCache::rewind_layer_sequence(&ctx, seq_id, layer_idx, new_len)` para rebobinar y sobrescribir únicamente las entradas de tokens activas de `layer_idx` manteniendo intactas las capas no recurrentes y `seen_len`.

### 5.2 Estrategias especulativas en bucle (`SpecDraftStrategy`)

`crates/synop-serve/src/exec/spec_and_lora.rs` amplía `SpecDraftStrategy` (10 estrategias integradas) con dos variantes en bucle:

- **`SpecDraftStrategy::SelfLoopDraft { draft_loops, target_loops, max_draft_tokens }`**: Decodificación autoespeculativa con un único checkpoint (`loop_draft`) que genera borradores a bajo coste en `draft_loops` y verifica en paralelo en `target_loops` (`1 <= draft_loops < target_loops`).
- **`SpecDraftStrategy::DLoopConfidenceGated { max_draft_loops, max_total_draft_tokens, log_prob_threshold_milli }`**: Generación de borrador DLoop multietapa con compuerta de confianza usando milinats con signo (`-500` milinats $= -0.5$ nats `SumLogProb`).

#### Protocolo de verificación especulativa con compuerta de confianza `loop_draft` × NAVER `DLoop`

```mermaid
sequenceDiagram
    autonumber
    participant SCH as Planificador Serve
    participant DRF as Borrador DLoop (k=1)
    participant KV as Estado KV y GDP
    participant TGT as Verificación objetivo (k=4)

    SCH->>KV: Instantánea de long. KV y GDP pre-borrador
    SCH->>DRF: Borrador etapa 1 (h verificado, k=1)
    DRF-->>SCH: Tokens t_1..t_a + probs + h_tilde
    Note over SCH,DRF: Compuerta de etapa: sum ln(q_i) >= tau (-0.5 nats) -> continuar
    SCH->>DRF: Etapa 2..M (arrastrar h_tilde, k=1)
    DRF-->>SCH: Tokens encadenados + h_tilde_M
    Note over SCH,DRF: Detener si sum ln(q_i) < tau o se alcanza M (M-1 verificaciones ahorradas)
    SCH->>KV: Rebobinar KV de borrador y restaurar GDP
    SCH->>TGT: Verificación única por lote (t_1..t_N, k=4)
    TGT-->>SCH: Logits verificados y prefijo aceptado L
    SCH->>KV: Confirmar L aceptados + token extra
    Note over SCH,TGT: Salida exacta bit a bit sin pérdidas frente a decodificación completa k=4
```

### 5.3 Motor de aceleración en bucle consciente del hardware (`synop-serve::exec::cross_loop`)

`crates/synop-serve/src/exec/cross_loop.rs` (`#![forbid(unsafe_code)]`) combina planificación de residencia en L2, compactación por parada dinámica, relleno por paso de bucle, plegado de frente de onda diagonal, agrupación KV alineada por ciclo y estimación *roofline* en forma cerrada a través de siete ejes de aceleración cooperativos:

```mermaid
flowchart TD
    subgraph MEM["Ejes 1-2: Residencia y fijación en caché L2"]
        L2CAP["1. Fijación L2 CUDA L0<br/>L2AccessPolicyWindow<br/>StreamL2PinGuard"]:::copper
        L2PLN["2. LoopedL2ResidencyPlanner<br/>WholeBlock · MicroLoop<br/>o respaldo limitado por HBM"]:::teal
    end

    subgraph BATCH["Ejes 3-5: Plegado de frente de onda, CDB y compactación"]
        CDB["3. ContinuousDepthBatcher<br/>Relleno por paso de bucle en k=0<br/>Cero burbujas de pipeline"]:::teal
        FOLD["4. LoopFoldPlanner<br/>Diagonal causal t+k=d<br/>T*K -> T+K-1 pasadas"]:::teal
        HALT["5. DynamicHaltingCompactor<br/>Parada ACT + salto Engram<br/>GEMM CrossLoopWave"]:::teal
    end

    subgraph SPEC["Ejes 6-7: KV alineado por ciclo y especulación en bucle"]
        LCYC["6. LoopCacheCycleBatcher<br/>loop_idx % cycle_period<br/>LastLoop=1 · PerLoop=K"]:::teal
        DLOOP["7. loop_draft x NAVER DLoop<br/>Cadena self-hidden k=1<br/>Verificación por confianza"]:::copper
    end

    ROOF["LoopedTpsRooflineEstimator<br/>Aceleración tráfico HBM · TPS decode<br/>Aceleración Time-to-Solution"]:::safe

    L2CAP --> L2PLN
    L2PLN -->|"Plan fijado / HBM"| CDB
    L2PLN -->|"MicroLoop / Plegado"| FOLD
    CDB --> HALT
    FOLD --> HALT
    HALT -->|"Lote alineado por ciclo"| LCYC
    HALT -->|"Ancho de borrador (4/6/8)"| DLOOP
    LCYC --> ROOF
    DLOOP --> ROOF
```

#### Perfiles de residencia en L2 de GPU y `LoopedL2ResidencyPlanner`

| Perfil predefinido de `GpuL2HardwareProfile` | L2 total | L2 persistente máx. | Presupuesto seguro ($\min(\text{persisting}, 0.9 \cdot \text{L2})$) | Ancho de banda HBM | Ancho de banda L2 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`h100_sxm()`** (NVIDIA H100 SXM) | `50 MiB` | `38 MiB` | `38 MiB` | `3,350 GB/s` | `12,000 GB/s` |
| **`rtx_4090()`** (NVIDIA RTX 4090) | `72 MiB` | `54 MiB` | `54 MiB` | `1,008 GB/s` | `4,800 GB/s` |
| **`rtx_5090()`** (NVIDIA RTX 5090) | `96 MiB` | `72 MiB` | `72 MiB` | `1,792 GB/s` | `6,500 GB/s` |
| **`rtx_a6000_ada()`** (RTX 6000 Ada) | `96 MiB` | `72 MiB` | `72 MiB` | `960 GB/s` | `5,000 GB/s` |
| **`blackwell_b200()`** (Blackwell B200) | `126 MiB` | `96 MiB` | `96 MiB` | `8,000 GB/s` | `24,000 GB/s` |

Las GPUs personalizadas o detectadas en vivo utilizan `GpuL2HardwareProfile::from_hal_capabilities(&caps, hbm_gbps, l2_gbps)`. Dados `(hw, LoopedWorkingSetSpec)`, `LoopedL2ResidencyPlanner::plan` selecciona:

1. `LoopedExecutionStrategy::L2PinnedWholeBlock`: el núcleo cuantizado completo + los expertos activos caben en `safe_persisting_l2_budget()`; los bucles $2 \dots K$ aciertan en la SRAM L2.
2. `LoopedExecutionStrategy::L2PinnedMicroLoop`: bloques de microbucle de 1–2 capas se fijan en L2 cuando `supports_micro_loop == true`.
3. `LoopedExecutionStrategy::HbmBoundCrossLoopAndSelfSpec`: el conjunto de trabajo desborda la L2; recomienda `draft_loops = 1` y `recommended_verify_tokens` (`4`, `6` u `8` según `l2_overflow_ratio`).

Invocar `LoopedL2Plan::try_pin_buffer(&ctx, buffer)` convierte un plan fijado directamente en un `Option<StreamL2PinGuard>` activo de la Capa 0.

#### Componentes de planificación, compactación, plegado y *roofline*

- **`DynamicHaltingCompactor` y `CrossLoopBatchScheduler`**: Fusionan tokens activos situados en índices de bucle heterogéneos en una sola onda GEMM unificada de pesos compartidos (`CrossLoopWave`), evaluando `HaltDecision::{Continue, HaltedByAct, HaltedByBudget, SkippedByEngram}`. Las búsquedas de n-gramas Engram con alta confianza (`engram_confidence >= engram_skip_threshold`) fijan de inmediato el tope `target_loops = min_loops` antes de entrar al bucle.
- **`ContinuousDepthBatcher` (CDB)**: Rellena las ranuras de ejecución liberadas con **granularidad de paso de bucle** (`step_cdb_wave` → `CdbStepReport`, `CdbStats`) directamente desde `waiting_queue` en `loop = 0`, eliminando las burbujas de pipeline a nivel de iteración mientras los tokens supervivientes avanzan a `loop + 1` dentro de la misma onda GEMM.
- **`LoopFoldPlanner`**: Planifica frentes de onda diagonales causales `(token_idx = t, loop_idx = k)` que satisfacen $t + k = d$ (con `max_fold_width` opcional), preservando tanto el orden causal de tokens $(t - 1, k) < (t, k)$ como el orden de bucles $(t, k - 1) < (t, k)$ mientras reduce las pasadas secuenciales de pesos desde HBM de $T \cdot K$ a $T + K - 1$ incluso con tamaño de lote 1.
- **`LoopCacheCycleBatcher`**: Alinea los tokens pendientes `LoopCacheTokenRole::{Draft, Verify}` mediante `nearest_matching_cycle(loop_idx, cycle_period) = loop_idx % cycle_period` (o `from_recurrent_kv_mode(mode, max_loops)`, que devuelve `cycle_period = 1` para `LastLoop` y `K` para `PerLoop`) en pasadas co-ejecutadas `LoopCacheAlignedBatch` que comparten una única lectura de pesos en HBM.
- **`LoopedTpsRooflineEstimator`**: Estimador *roofline* de hardware en forma cerrada (`estimate(&LoopedRooflineInput)` → `LoopedRooflineReport`) que calcula `naive_hbm_bytes_per_tok`, `optimized_hbm_bytes_per_tok`, `hbm_traffic_speedup`, `estimated_decode_tps` y `time_to_solution_speedup` combinando fijación en L2, agrupación *cross-loop*, autoespeculación y reducción de tokens CoT latentes.

---

## 6. Destilación de profundidad elástica en la Capa 6 (`synop-framework::distill::depth_distillation`)

La destilación de profundidad elástica (*Elastic Depth Distillation*) reside estrictamente dentro del módulo **no RL** `distill::` de la Capa 6 (`crates/synop-framework/src/distill/depth_distillation.rs`), actuando como el **24.º entrenador activo** en `synop-framework` sin mezclar destilación no RL en `rl::trainers`.

### 6.1 Esquemas (`DepthDistillationMode`) y configuración (`DepthDistillationConfig`)

`depth_ladder_schedule(max_loops, mode)` genera los pares canónicos `(student_depth, teacher_depth)` para $K_{\max} \ge 2$:

- **`DepthDistillationMode::Ladder`** *(por defecto)*: empareja `(k, k + 1)` para $k \in \{1, \dots, K_{\max} - 1\}$ de modo que cada profundidad menor destila a partir de su vecino inmediatamente más profundo, mientras la profundidad $K_{\max}$ se regulariza frente a un ancla de referencia congelada opcional (`anchor_kl_weight`, por defecto `0.05`).
- **`DepthDistillationMode::TopTeacher`**: empareja `(k, K_max)` para toda profundidad menor $k \in \{1, \dots, K_{\max} - 1\}$.

Valores por defecto de `DepthDistillationConfig`: `max_loops = 4`, `temperature = 1.0`, `mode = Ladder`, `divergence = OpdDivergenceKind::ForwardKl` (compatible también con `ReverseKl`, `GeneralizedJsd { beta }` y `SkewKl { alpha }`), `kl_weight = 1.0`, `ce_weight = 0.0`, `anchor_kl_weight = 0.05`.

### 6.2 Objetivo exacto en `f64`, gradientes y métrica de aceptación de `loop_draft`

Para los logits del estudiante $z_S$, los logits congelados del profesor $z_T$, los logits congelados de ancla opcionales $z_A$, el token real opcional $y$ y la temperatura $T > 0$, `depth_distillation_step` calcula las pérdidas exactas en `f64` y los gradientes analíticos $\partial \mathcal{L}_{\text{total}} / \partial z_S$:

$$\mathcal{L}_{\text{total}} = w_{\text{kl}} \cdot T^2 \, D\!\left(p_T^{(T)},\, p_S^{(T)}\right) + w_{\text{ce}} \left(-\ln p_S^{(1)}(y)\right) + w_{\text{anc}} \, \mathrm{KL}\!\left(p_A^{(1)} \,\|\, p_S^{(1)}\right)$$

Junto con la pérdida y `d_student_logits`, cada `DepthDistillationStepOutput` informa la probabilidad teórica exacta de aceptación autoespeculativa de 1 token para `loop_draft`:

$$p_{\text{accept}} = \sum_{v} \min\!\left(p_T^{(1)}(v),\, p_S^{(1)}(v)\right) = 1 - \frac{1}{2}\sum_{v}\left|p_T^{(1)}(v) - p_S^{(1)}(v)\right| \in [0, 1]$$

`DepthDistillationTrainer::step_multi_depth` evalúa los $K_{\max} - 1$ pares con *stop-gradient* sobre las profundidades del profesor más regularización de ancla/CE en la profundidad $K_{\max}$, devolviendo `DepthDistillationBatchReport` (`per_depth_grads`, `mean_self_spec_accept_prob`, `top1_match_rate`, métricas `depth_distill/*`) y actualizando los acumuladores continuos `per_depth_mean_kl()` y `per_depth_mean_accept_prob()`.

---

## 7. Plataforma externa `SynOP-Serve`: NVIDIA Nemotron Dory 2.0 (`dory2`)

En coherencia con la frontera arquitectónica `INV-5` de SynOP, los motores de serving específicos de modelo residen fuera de `SynOP/crates/` en el repositorio independiente **`SynOP-Serve`** (`synop-llm-serve`), consumiendo las primitivas agnósticas al modelo descritas anteriormente:

```mermaid
flowchart LR
    IN["14 capas de entrada<br/>Embed + prefijo híbrido<br/>H=3072 · I=12288"]:::slate
    COND["Dory2LoopConditioner<br/>Bucle k=1..K (cond=256)<br/>Dory2LoopSeam + AdaLN"]:::copper

    subgraph CORE["24 capas centrales recurrentes compartidas (x K bucles)"]
        GDP["Gated DeltaProduct<br/>Conv1d -> GDP (n_h=3)<br/>allow_neg_eigval=true"]:::teal
        GQA["FullAttention (NoPE GQA)<br/>Hq=24 · Hkv=8 · D=128<br/>ComposableKvCache"]:::teal
        MLP["MLP Squared-ReLU<br/>down(relu(up(x))^2)<br/>Modulado con AdaLN"]:::teal
    end

    UPD["Adaptive-Delta StateUpdate<br/>Costura Dory2StateUpdate<br/>Repetir K=4 (o parada ACT)"]:::copper
    KV["RecurrentKvCacheMode<br/>PerLoop O(K) vs<br/>Rebobinado LastLoop O(1)"]:::safe
    OUT["14 capas de salida<br/>Norm final + cabeza LM<br/>Vocab = 131,072"]:::slate

    IN --> COND
    COND -->|"AdaLN-RMSNorm"| GDP
    COND -->|"AdaLN-RMSNorm"| GQA
    COND -->|"AdaLN-RMSNorm"| MLP
    GDP --> UPD
    GQA --> UPD
    MLP --> UPD
    GQA <-->|"rewind_layer_seq"| KV
    UPD -->|"loop == K"| OUT
```

- **Arquitectura (`dory2` / `Dory2ForCausalLM`, disposición oficial de 4B)**: Tres secciones secuenciales que comparten un índice plano de capas: **14 capas de entrada**, **24 capas recurrentes compartidas** (`n_recurrent_loops = 4`, condicionadas mediante `Dory2LoopConditioner`, `Dory2AdaLn`, `Dory2LoopSeam` y `Dory2StateUpdate` sobre `adaln_rmsnorm` + `adaptive_delta_state_update`) y **14 capas de salida** (`vocab = 131,072`, `H = 3072`, `I = 12,288`, `cond_dim = 256`).
- **Mezcla híbrida de capas (`Dory2LayerKind`)**:
  - `LinearAttention`: RNN lineal Gated DeltaProduct (GDP) (`causal_conv1d_silu` kernel 4 → `gated_deltaproduct_recurrence` con $n_h = 3$, `allow_neg_eigval = true`, `H_k = 8`, `H_v = 96`, `D_k = 64`, `D_v = 32` → `rmsnorm_gated`).
  - `FullAttention`: Grouped-Query Attention (NoPE por defecto, RoPE opcional, `H_q = 24`, `H_kv = 8`, `D = 128`) ejecutándose sobre los modos y códecs de `ComposableKvCache`.
  - `Mlp`: MLP independiente Squared-ReLU (`down_proj(relu(up_proj(x))^2)`).
- **Aceleración de serving**: Admite tanto `RecurrentKvCacheMode::PerLoop` como `RecurrentKvCacheMode::LastLoop` (rebobinando la caché KV recurrente intermedia mediante `ComposableKvCache::rewind_layer_sequence` y restaurando las instantáneas GDP previas al paso para que solo el último bucle confirme el estado), decodificación autoespeculativa sin pérdidas bit a bit `loop_draft` × NAVER `DLoop` con un único checkpoint, y planificación con CDB / LoopFold / fijación en L2.

---

## 8. Flujo de ejecución de extremo a extremo y paridad políglota en 7 lenguajes

```mermaid
sequenceDiagram
    autonumber
    participant HAL as L0 synop-hal
    participant CMP as L1 synop-compute
    participant NN as L3 Borrador DLoop
    participant SRV as L5 synop-serve
    participant DST as L6 DepthDistill

    HAL->>CMP: StreamL2PinGuard fija pesos del núcleo recurrente
    SRV->>CMP: Onda CDB / LoopFold -> GDP + AdaLN + Adaptive-Delta
    CMP-->>NN: Estados ocultos y DraftProposal.final_hidden
    NN->>NN: dloop_stage_confidence >= tau -> encadenar etapa s+1
    NN-->>SRV: DLoopLoopedProposal -> verificar y rebobinar LastLoop
    SRV-->>DST: Logits multiprofundidad (profundidades 1..K_max)
    DST-->>HAL: d_student_logits y self_spec_accept_prob
```

| Lenguaje | Cómputo de bucle híbrido L1 (`GDP` / `AdaLN` / `Adaptive-Delta`) | Política `DLoop` y KV recurrente L3/L5 | Destilación de profundidad elástica L6 |
| :--- | :--- | :--- | :--- |
| **Rust** | `synop_compute::{gated_deltaproduct_recurrence, adaln_rmsnorm, adaptive_delta_state_update}` | `synop_nn::{DLoopSpeculativeDrafter, dloop_stage_confidence, compute_dloop_loop_aware_loss}`, `synop_serve::{RecurrentKvCacheMode, LoopedL2ResidencyPlanner, ContinuousDepthBatcher, LoopFoldPlanner, LoopCacheCycleBatcher, LoopedTpsRooflineEstimator}` | `synop_framework::distill::{DepthDistillationTrainer, DepthDistillationConfig, DepthDistillationMode, depth_distillation_step, depth_ladder_schedule}` |
| **Python** *(sin NumPy)* | `synop.compute.{gated_deltaproduct_recurrence, adaln_rmsnorm, adaptive_delta_state_update}` | `synop.nn.dloop_stage_confidence`, `synop.serve.recurrent_kv_effective_slots` | `synop.distill.depth_distillation_step` |
| **TypeScript** *(Node-API v9)* | `compute.{gatedDeltaProductRecurrence, adalnRmsnorm, adaptiveDeltaStateUpdate}` | `nn.dloopStageConfidence`, `serve.recurrentKvEffectiveSlots` | `framework.depthDistillationStep` |
| **C99** (`synop_c_*.h`) | `synop_compute_gated_deltaproduct_recurrence`, `synop_compute_adaln_rmsnorm`, `synop_compute_adaptive_delta_state_update` | `synop_nn_dloop_stage_confidence`, `synop_serve_recurrent_kv_effective_slots` | `synop_distill_depth_step` (`SynopDepthDistillationResult`) |
| **C++20** (`synop/*.hpp`) | `synop::compute::{gated_deltaproduct_recurrence, adaln_rmsnorm, adaptive_delta_state_update}` | `synop::nn::dloop_stage_confidence`, `synop::serve::recurrent_kv_effective_slots` | `synop::rl::depth_distillation_step` |
| **C# / .NET 8** | `Compute.{GatedDeltaProductRecurrence, AdaLnRmsNorm, AdaptiveDeltaStateUpdate}` | `Nn.DLoopStageConfidence`, `Serve.RecurrentKvEffectiveSlots` | `Rl.DistillDepthStep` |
| **Java 23** *(Panama FFM)* | `Compute.{gatedDeltaProductRecurrence, adalnRmsnorm, adaptiveDeltaStateUpdate}` | `Nn.dloopStageConfidence`, `Serve.recurrentKvEffectiveSlots` | `Rl.distillDepthStep` |
| **Go 1.22+** *(cgo, 101 símbolos C99)* | `synop.{GatedDeltaProductRecurrence, AdalnRmsnorm, AdaptiveDeltaStateUpdate}` | `synop.DLoopStageConfidence`, `synop.RecurrentKvEffectiveSlots` | `synop.DepthDistillationStep` |

:::details POD de disposición fija de la ABI C99, funciones y constantes de etiqueta de enumeración
| Símbolo / Constante | Tamaño / Valor exacto | Cabecera | Semántica |
| :--- | :---: | :--- | :--- |
| `SynopDepthDistillationResult` | `56 B` (`align 8`) | `synop_c_rl.h` | `kl_loss`, `ce_loss`, `anchor_kl_loss`, `total_loss`, `self_spec_accept_prob`, `student_depth`, `teacher_depth`, `teacher_student_top1_match`, `_pad[7]` |
| `SYNOP_NN_DLOOP_*` | `0..2` (`SUM_LOG_PROB`, `MEAN_LOG_PROB`, `PRODUCT_PROB`) | `synop_c_nn.h` | Etiqueta de métrica `uint32_t` para `synop_nn_dloop_stage_confidence` |
| `SYNOP_SERVE_RECURRENT_KV_*` | `0..1` (`PER_LOOP`, `LAST_LOOP`) | `synop_c_serve.h` | Etiqueta de modo `uint32_t` para `synop_serve_recurrent_kv_effective_slots` |
| `SYNOP_DISTILL_MODE_*` | `0..1` (`LADDER`, `TOP_TEACHER`) | `synop_c_rl.h` | Modo de emparejamiento de profundidad `uint32_t` para `synop_distill_depth_step` |
| `SYNOP_DISTILL_DIV_*` | `0..3` (`FORWARD_KL`, `REVERSE_KL`, `JENSEN_SHANNON`, `SKEW_KL`) | `synop_c_rl.h` | Etiqueta de divergencia `uint32_t` para `synop_distill_depth_step` |
| `synop_compute_gated_deltaproduct_recurrence` | Función C99 | `synop_c_compute.h` | Recurrencia GDP de Householder (bandera `allow_neg_eigval` + `state_inout` en el sitio) |
| `synop_compute_adaln_rmsnorm` | Función C99 | `synop_c_compute.h` | RMSNorm modulado con AdaLN con `scale` / `shift` difundibles |
| `synop_compute_adaptive_delta_state_update` | Función C99 | `synop_c_compute.h` | Interpolación de estado en costura de bucle adaptive-delta con compuerta |
| `synop_nn_dloop_stage_confidence` | Función C99 | `synop_c_nn.h` | Puntuación exacta de confianza por etapa de DLoop acumulada en `f64` |
| `synop_serve_recurrent_kv_effective_slots` | Función C99 | `synop_c_serve.h` | Resuelve las ranuras KV en modo `PerLoop` (`max_loops`) frente a `LastLoop` (`1`) |
| `synop_distill_depth_step` | Función C99 | `synop_c_rl.h` | Pérdida de destilación de un par `(student_depth, teacher_depth)`, `d_student_logits` y `self_spec_accept_prob` |
:::

---

**Guías relacionadas**: [03 — Stack central: HAL, Cómputo, NN y Dominios](../guides/03-core-stack-compute-nn-domains.md) · [04 — Modelos y serving de alto rendimiento](../guides/04-models-and-serving.md) · [05 — RL universal y post-entrenamiento](../guides/05-universal-rl-and-post-training.md) · [08 — Interoperabilidad políglota y motores](../guides/08-polyglot-interop-and-engines.md) · [Decisiones calibradas del Sistema 1 y RLCD](../concepts/calibrated-decisions-and-rlcd.md)
