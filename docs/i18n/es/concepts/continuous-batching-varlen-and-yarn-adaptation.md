# Continuous Batching, empaquetado Varlen sin *padding* y adaptación de contexto largo YaRN

:::tldr
- **Objetivo** | Eliminar el desperdicio de *padding* en serving y la memoria cuadrática $[T, T]$ de máscaras/atención en el entrenamiento de contexto largo (`32K–128K`) a través del cómputo de L1, autograd de L3, serving exclusivo de inferencia de L5, entrenamiento de extensión de contexto de L6 y `SynOP-Serve` externo.
- **4 pilares fundamentales** | (1) **Empaquetado de secuencias Varlen sin *padding*** (`varlen_pack`, `VarlenBatchPacker`, ruta rápida de un solo kernel `ComposableKvCache::attend_varlen_packed_layer` con `max_abs_err < 1e-5`); (2) **Continuous Batching en línea a nivel de iteración** en `SynOP-Serve` externo (`LlmModel::forward_varlen_packed`, `UniversalLlmEngine::step_continuous_varlen` + bindings PyO3, 100% de paridad greedy por token); (3) **Escalado RoPE de contexto largo / YaRN con 7 variantes** (`RopeScalingConfig`, `rope_scaled_varlen_{fwd,bwd}`, carga automática mediante `UniversalHfConfig::parse_rope_scaling()`); (4) **Entrenamiento con empaquetado de documentos en memoria $O(T)$** (`flash_attn_varlen_bwd` en CPU + CUDA NVRTC en 3 etapas libre de condiciones de carrera, `Tape::{rope_scaled_varlen, flash_attn_varlen}`, `ContextExtensionTrainer`).
- **Alcance de verificación** | Todas las rutas de CPU, gradientes por diferencias finitas, paridad greedy de serving e invariantes de empaquetado $O(T)$ de `32,768` tokens están verificados bajo `CUDA_VISIBLE_DEVICES=`. Los kernels CUDA NVRTC (`rope_scaled_varlen_*`, `synop_flash_attn_varlen_bwd_*`) están compilados y comprobados estáticamente, pendientes de ejecución en GPU en vivo.
:::

---

## 1. Arquitectura multicapa (`L1` → `L3` → `L5` → `L6` → `SynOP-Serve` externo)

SynOP mantiene los crates principales estrictamente agnósticos al modelo (`INV-5`, cero bucles de entrenamiento en `synop-serve`, cero crates Rust de terceros) a la vez que unifica el empaquetado irregular (*ragged*) de secuencias, el escalado RoPE de contexto largo y la atención varlen en memoria $O(T)$ entre inferencia y entrenamiento.

```mermaid
flowchart TD
    subgraph L1["L1 synop-compute (Empaquetado irregular, RoPE de 7 variantes y FlashAttn Varlen O(T))"]
        VP["varlen_pack.rs: VarlenCuSeqlensMeta | pack_varlen_f32 | unpack_varlen_f32 | pack_varlen_slices | gather_varlen_{indices,last_tokens}"]:::teal
        RS["rope_scaling.rs: RopeScalingConfig (7 variantes) | RopeFreqTable::build | yarn_get_mscale | rope_scaled_varlen_{fwd,bwd}"]:::teal
        FA["flash_attn_varlen_bwd: CPU en streaming O(T) + CUDA NVRTC en 3 etapas sin carreras (delta -> dq -> dkv, 0 atomicAdd)"]:::copper
        VP --> RS
        RS --> FA
    end

    subgraph L3["L3 synop-math (Autograd en modo inverso)"]
        TAPE["Tape::rope_scaled_varlen (OpRecord::RopeScaledVarlen) | Tape::flash_attn_varlen (OpRecord::FlashAttnVarlen)"]:::teal
    end

    subgraph L5["L5 synop-serve (Empaquetado Varlen exclusivo de inferencia y ruta rápida KV, INV-5)"]
        PACK["VarlenBatchPacker: pack_step_plan | pack_mixed_inputs -> VarlenPackedBatch (VarlenSeqSlot / VarlenSlotKind)"]:::copper
        CKV["ComposableKvCache::attend_varlen_packed_layer: Ruta rápida de un solo kernel + respaldo seguro"]:::teal
        PACK --> CKV
    end

    subgraph L6["L6 synop-framework (Adaptación de longitud 32K-128K con documentos empaquetados)"]
        DOC["pack_documents_for_length_adaptation: DocumentPackedBatch (reinicio pos=0, máscara de frontera -100, O(T))"]:::slate
        TRN["ContextExtensionCurriculum (4K->128K ABF+YaRN) -> ContextExtensionTrainer"]:::copper
        DOC --> TRN
    end

    subgraph EXT["SynOP-Serve externo (Frontera unidireccional INV-5)"]
        LLM["LlmModel::forward_varlen_packed | GEMM irregular nativo StandardDecoderLlm | UniversalHfConfig::parse_rope_scaling()"]:::warn
        ENG["UniversalLlmEngine: ContinuousBatchConfig | step_continuous_varlen | generate_continuous_varlen_batch (+ PyO3)"]:::warn
        LLM --> ENG
    end

    VP --> PACK
    RS --> TAPE
    FA --> TAPE
    TAPE --> TRN
    CKV -.->|"Solo API pública INV-5"| LLM
    RS -.->|"Solo API pública INV-5"| LLM
```

:::cards
@card [VARLEN PACK] Empaquetado irregular sin *padding*
`synop_compute::varlen_pack` + `synop_serve::VarlenBatchPacker` eliminan los tokens de relleno (*padding*) en `[total_tokens, H]` con desplazamientos acumulados `cu_seqlens`, alimentando la ruta rápida de un solo kernel de `ComposableKvCache::attend_varlen_packed_layer` (`max_abs_err < 1e-5` frente a la ejecución secuencial).

@card [CONT BATCH] Continuous Batching en línea (`INV-5`)
`SynOP-Serve` externo co-ejecuta *chunked prefill* + *decode* en un único GEMM irregular mediante `LlmModel::forward_varlen_packed` y `UniversalLlmEngine::step_continuous_varlen` (+ bindings PyO3) con 100% de paridad greedy y aciertos de `AutoPrefixCache`.

@card [YARN ROPE] RoPE de contexto largo con 7 variantes
`RopeScalingConfig` (`Standard`, `Linear`, `NtkAware`, `DynamicNtk`, `YaRN`, `Llama3`, `LongRoPE`) ofrece fwd/bwd exacto (`5.65e-5 < 1e-4` en 36 combinaciones) y carga automáticamente `rope_scaling` de HuggingFace en LLMs Standard, MoE y DeepSeek MLA.

@card [O(T) TRAIN] Entrenamiento 32K–128K con documentos empaquetados
`flash_attn_varlen_bwd` (CPU + CUDA NVRTC en 3 etapas libre de condiciones de carrera, cero `atomicAdd`), `Tape::{rope_scaled_varlen, flash_attn_varlen}` y `ContextExtensionTrainer` eliminan la asignación `[T, T]` con `0.000e0` de fuga entre documentos.
:::

:::compare
@col a Agrupación densa con *padding* y enmascaramiento $O(T^2)$
- Rellena cada secuencia de un lote hasta `max_seqlen`, desperdiciando FLOPs lineales/FFN y ancho de banda HBM en tokens de relleno.
- Separa las fases de *prefill* y *decode* o detiene decodificaciones activas detrás de prompts entrantes largos.
- Asigna de forma ansiosa máscaras causales/de documento `[T, T]` (en $T = 32{,}768$, una sola máscara `F32` consume `4 GiB` por microlote).
- La extrapolación ingenua de contexto colapsa la perplejidad más allá de `orig_max_pos` sin escalado por bandas de frecuencia.

@col b Empaquetado Varlen, Continuous Batching y YaRN en SynOP
- **Cero *padding***: Empaqueta fragmentos activos de *prefill* y tokens de *decode* en `[total_tokens, H]` con metadatos `cu_seqlens` (`padding_tokens_saved > 0`).
- **Pasos de iteración mixtos**: Co-ejecuta *chunked prefill* + *decode* en un solo GEMM irregular y una única llamada a `flash_attn_varlen`.
- **Memoria estrictamente $O(T)$**: Nunca materializa máscaras ni matrices de puntuación `[T, T]`; `cu_seqlens` garantiza `0.000e0` de fuga entre documentos.
- **RoPE de 7 variantes + currículo**: Carga automáticamente `rope_scaling` de HF para serving y adapta modelos de `4K` a `128K` mediante ABF + YaRN por etapas.
:::

---

## 2. Pilar 1: Empaquetado de secuencias Varlen sin *padding* (`L1` y `L5`)

### 2.1 Primitivas de empaquetado irregular de la Capa 1 (`synop_compute::varlen_pack`)

`synop_compute::varlen_pack` proporciona empaquetado, desempaquetado y extracción selectiva de tokens en secuencias irregulares con `#![forbid(unsafe_code)]`, compartidos entre entrenamiento y serving:

- **`VarlenCuSeqlensMeta`**: Valida las longitudes por secuencia, construye desplazamientos acumulados `cu_seqlens: Vec<i32>` (`length = num_seqs + 1`), registra `max_seqlen`, `total_tokens` y `padding_tokens_saved = num_seqs * max_seqlen - total_tokens`, materializa tensores `I32` en dispositivo (`to_i32_tensor`) y extrae `last_token_indices()`.
- **`pack_varlen_f32` / `unpack_varlen_f32`**: Elimina el *padding* de tensores F32 `[B, max_S, D]` o `[B, max_S, H, D]` para obtener disposiciones irregulares `[total_tokens, D]` / `[total_tokens, H, D]`, y restaura disposiciones densas con relleno usando un `pad_value` suministrado por el llamador.
- **`pack_varlen_slices`**: Concatena porciones heterogéneas `[S_i, ...]` a lo largo del eje `0` en `[total_tokens, ...]` preservando el tipo de dato (*dtype*) y la ubicación en dispositivo.
- **`gather_varlen_indices` y `gather_varlen_last_tokens`**: Extraen selectivamente solo las filas de tokens que requieren logits de la cabeza LM (por ejemplo, tokens de *decode* y tokens finales de fragmentos de *prefill*) antes de proyectar a `[active_outputs, vocab_size]`.

### 2.2 Empaquetado de lotes de la Capa 5 y ruta rápida de un solo kernel de `ComposableKvCache` (`synop_serve`)

En la Capa 5 (`synop_serve`), `VarlenBatchPacker` conecta directamente el `StepSchedulePlan` de `ContinuousBatchScheduler` con la ejecución irregular:

- **Descriptores**: `VarlenSlotKind` distingue fragmentos de *prefill* de pasos de *decode*; cada secuencia ocupa un `VarlenSeqSlot` dentro de un `VarlenPackedBatch` construido a partir de `VarlenSequenceInput` mediante `VarlenBatchPacker::pack_step_plan` o `VarlenBatchPacker::pack_mixed_inputs`.
- **`ComposableKvCache::attend_varlen_packed_layer`**:
  1. **Ruta rápida de un solo kernel**: Cuando la capa utiliza atención densa contigua/paginada estándar sin políticas heterogéneas de desalojo, añade los nuevos tokens K/V y despacha **una única** llamada a `flash_attn_varlen` sobre todas las consultas empaquetadas y claves/valores en caché utilizando **alineación causal inferior derecha**:
     $$\text{local\_k} \le \text{local\_q} + (k_{\text{len}} - q_{\text{len}})$$
     Esta única regla de alineación gestiona simultáneamente *prefills* iniciales ($k_{\text{len}} = q_{\text{len}}$), fragmentos de continuación de *chunked prefill* ($k_{\text{len}} > q_{\text{len}} > 1$) y tokens de *decode* ($q_{\text{len}} = 1$) en un solo lanzamiento de kernel.
  2. **Respaldo seguro por política**: Cuando un lote mixto activa políticas KV especializadas (`DuoAttention`, `AttentionSink`, `SnapKV`, `FastKV` o códecs cuantizados), `attend_varlen_packed_layer` redirige automáticamente a una ruta de respaldo por ranura sin corromper silenciosamente las cachés desalojadas o cuantizadas.
  3. **Paridad verificada**: Los lotes mixtos de *chunked prefill* + *decode* coinciden con la atención secuencial por solicitud dentro de **`max_abs_err < 1e-5`**.

---

## 3. Pilar 2: Continuous Batching en línea a nivel de iteración en `SynOP-Serve` externo (`INV-5`)

Respetando `INV-5` (manteniendo los bucles de serving específicos de cada modelo fuera del núcleo `SynOP/crates/`), **`SynOP-Serve`** externo conecta el empaquetado varlen de las Capas 1 y 5 directamente al serving de LLMs en línea multisolicitud:

- **`LlmModel::forward_varlen_packed`**: Punto de entrada universal de trait con un respaldo secuencial seguro para todas las arquitecturas, más una implementación nativa **GEMM único irregular `[total_tokens, H]`** en **`StandardDecoderLlm`** que ejecuta QKV, RoPE, `ComposableKvCache::attend_varlen_packed_layer`, proyección de salida y MLP SwiGLU sobre el flujo de tokens empaquetado sin *padding*, reuniendo solo las filas productoras de logits en la cabeza LM.
- **Bucle en línea de `UniversalLlmEngine`**:
  - **Configuración y telemetría**: `ContinuousBatchConfig` controla los presupuestos de tokens y la concurrencia de lotes; `ContinuousBatchTelemetry` registra contadores acumulados de `padding_tokens_saved`, `mixed_prefill_decode_steps` y rendimiento (*throughput*); cada iteración emite un `ContinuousStepOutcome`.
  - **API de ciclo de vida (+ bindings Python PyO3)**: `submit_continuous_request` encola prompts (incluidas llegadas en vuelo mientras solicitudes previas están en *decode*), `step_continuous_varlen` ejecuta un paso mixto a nivel de iteración de *chunked prefill* + *decode*, `take_continuous_output` extrae las secuencias completadas y `generate_continuous_varlen_batch` conduce un lote completo hasta su finalización.
- **Paridad en línea verificada**: En prompts de longitudes heterogéneas `(3, 11, 5, 17)`, llegadas dinámicas en vuelo y aciertos de `AutoPrefixCache`, el serving continuo varlen alcanza **100% de paridad exacta de tokens greedy** frente a `generate()` de secuencia única, confirmando al mismo tiempo **`padding_tokens_saved > 0`** y **`mixed_prefill_decode_steps > 0`**.

:::tabs group=varlen-api
@tab [py] Python (lote continuo Varlen PyO3 de `SynOP-Serve`)
```python
# Submit heterogeneous prompts (3, 11, 5, 17 tokens) with zero-padding continuous batching
cfg = ContinuousBatchConfig(max_batch_tokens=256, max_active_seqs=16)
req_ids = [engine.submit_continuous_request(p, max_new_tokens=32) for p in prompts]

# Drive iteration-level mixed prefill + decode steps (new requests can arrive mid-flight)
while True:
    outcome = engine.step_continuous_varlen()
    if outcome.active_seqs == 0:
        break

outputs = [engine.take_continuous_output(rid) for rid in req_ids]
assert telemetry.padding_tokens_saved > 0 and telemetry.mixed_prefill_decode_steps > 0
```

@tab [rs] Rust (YaRN de `synop_compute` + `ContextExtensionTrainer` de `synop_framework`)
```rust
use synop_compute::{RopeFreqTable, RopeScalingConfig};
use synop_framework::supervised::context_extension::{
    pack_documents_for_length_adaptation, ContextExtensionCurriculum, ContextExtensionTrainer,
};

// 1. Pack variable-length docs into O(T) batch (position_ids reset to 0, -100 doc-end mask)
let batch = pack_documents_for_length_adaptation(&docs, 32_768)?;
assert_eq!(batch.position_ids[batch.cu_seqlens[1] as usize], 0);

// 2. Build YaRN frequency table (4K -> 128K, factor = 32.0) and staged 4K->128K curriculum
let yarn = RopeScalingConfig::yarn(32.0, 4_096);
let freq_table = RopeFreqTable::build(500_000.0, 128, &yarn, 131_072)?;
let curriculum = ContextExtensionCurriculum::standard_yarn_4k_to_128k(128, 1_000)?;
let _ = (freq_table.mscale, curriculum.total_steps(), core::any::type_name::<ContextExtensionTrainer>());
```
:::

---

## 4. Pilar 3: Escalado RoPE de contexto largo y YaRN (7 variantes + bwd exacto + carga automática HF)

`synop_compute::rope_scaling` implementa las siete familias de producción de escalado de frecuencias RoPE para contexto largo tras un único enum unificado `RopeScalingConfig` y `RopeFreqTable::build`:

| Variante (`RopeScalingConfig`) | Parámetros | Mecanismo de frecuencia y temperatura |
| :--- | :--- | :--- |
| **`Standard`** | *(ninguno)* | Línea base $\omega_i = \theta^{-2i/d}$, `mscale = 1.0`. |
| **`Linear`** | `factor` | Interpolación posicional (Chen et al., 2023): $\omega_i' = \omega_i / s$. |
| **`NtkAware`** | `factor` | Escalado estático de la base $\theta' = \theta \cdot s^{d/(d-2)}$. |
| **`DynamicNtk`** | `factor`, `orig_max_pos` | Activa dinámicamente el escalado de base NTK cuando `active_seq_len > orig_max_pos`. |
| **`YaRN`** | `factor`, `orig_max_pos`, `beta_fast`, `beta_slow`, `mscale`, `mscale_all_dim` | Rampa lineal NTK por partes entre bandas de longitud de onda baja y alta (`beta_fast = 32`, `beta_slow = 1`) más temperatura de atención `yarn_get_mscale` (compatible con YaRN estándar y `mscale_all_dim` de DeepSeek-V3). |
| **`Llama3`** | `factor`, `low_freq_factor`, `high_freq_factor`, `orig_max_pos` | Interpolación suave de tres regiones por umbral de longitud de onda utilizada por Llama-3.1/3.2/3.3. |
| **`LongRoPE`** | `short_factor`, `long_factor`, `orig_max_pos`, `factor` | Factores evolutivos por dimensión (`short_factor` frente a `long_factor`) + `mscale` (Microsoft LongRoPE / Phi-3). |

### Temperatura YaRN y rotación inversa exacta

`yarn_get_mscale(scale, mscale)` calcula el multiplicador de temperatura de atención aplicado simétricamente a las magnitudes rotadas de consulta y clave:

$$\mathrm{mscale}(s, m) = \begin{cases} 1.0 & \text{if } s \le 1.0 \text{ or } m = 0.0 \\ 0.1 \cdot m \cdot \ln(s) + 1.0 & \text{otherwise} \end{cases}$$

Para cualquier par rotatorio $(x_a, x_b)$ rotado por un ángulo $\phi = p \cdot \omega_i'$ y escalado por $m_{\text{attn}}$, el operador directo `rope_scaled_varlen_fwd` aplica $m_{\text{attn}} R(\phi)$, por lo que su adjunto exacto en `rope_scaled_varlen_bwd` aplica la rotación transpuesta $m_{\text{attn}} R(-\phi)$, preservando un escalado passthrough de `1.0` en las dimensiones intactas `rotary_dim..D` bajo Partial RoPE:

$$\begin{bmatrix} g_a \\ g_b \end{bmatrix} = m_{\text{attn}} \begin{bmatrix} \cos\phi & \sin\phi \\ -\sin\phi & \cos\phi \end{bmatrix} \begin{bmatrix} dy_a \\ dy_b \end{bmatrix}$$

- **Cobertura de disposiciones y formas**: Soporta tanto **3D irregular `[T, H, D]`** (`position_ids` arbitrarios por token para reinicios en fronteras de documentos y continuous batching) como **4D en lote `[B, H, S, D]`**, Partial RoPE (`rotary_dim <= D`) y las disposiciones **NeoX por mitades (*half-split*)** e **intercalada par/impar**.
- **Precisión de gradientes**: Verificada en **36 combinaciones de disposición/variante/forma** frente a diferencias finitas centrales con error absoluto máximo de **`5.65e-5 < 1e-4`**.
- **Carga automática de HF en `SynOP-Serve` externo**: `UniversalHfConfig::parse_rope_scaling()` analiza automáticamente los diccionarios `rope_scaling` del archivo `config.json` de HuggingFace e inyecta el `RopeScalingConfig` activo en **`StandardDecoderLlm`**, **`MoeDecoderLlm`** y **`DeepSeekMlaLlm`**.

---

## 5. Pilar 4: Entrenamiento de contexto largo con documentos empaquetados en memoria $O(T)$ (`32K–128K`)

### 5.1 `flash_attn_varlen_bwd` en $O(T)$ (CPU + CUDA NVRTC en 3 etapas libre de condiciones de carrera)

La pasada inversa estándar de atención materializa matrices de puntuación/probabilidad `[T, T]` y desborda HBM en `32K–128K`. `synop_compute::flash_attn_varlen_bwd` recalcula los bloques de atención sobre la marcha a partir del log-sum-exp guardado (`lse`) en **memoria estrictamente $O(T)$**:

- **Kernel de CPU en streaming**: Procesa cada secuencia empaquetada `[cu_q[s]..cu_q[s+1])` de forma independiente sin lecturas entre documentos y sin asignaciones `[T, T]`.
- **Canalización CUDA NVRTC en 3 etapas libre de condiciones de carrera** (**cero `atomicAdd`**, **cero asignaciones `[T, T]`**):
  1. `synop_flash_attn_varlen_bwd_delta`: Calcula $D_i = \sum_d dO_{i,d} \cdot O_{i,d}$ por token de consulta y cabeza.
  2. `synop_flash_attn_varlen_bwd_dq`: Paraleliza sobre filas de consulta `i`, acumulando $dQ_i$ estrictamente en registros locales del hilo.
  3. `synop_flash_attn_varlen_bwd_dkv`: Paraleliza sobre filas KV `j` (reduciendo a través de los grupos de cabezas de consulta GQA sin contención), escribiendo $dK_j, dV_j$ directamente con cero operaciones atómicas.
- **Precisión numérica verificada**: En **10 combinaciones** (MHA/GQA, causal/no causal, `cu_seqlens` heterogéneos, alineación inferior derecha), el error frente a diferencias finitas centrales se sitúa entre **`5.75e-6` y `4.12e-5`**, con **aislamiento de gradientes entre documentos = `0.000e0`**.

### 5.2 Autograd en modo inverso (`synop_math`)

`synop_math::Tape` expone ambos operadores varlen como primitivas diferenciables de primera clase (`OpRecord::RopeScaledVarlen`, `OpRecord::FlashAttnVarlen`) mediante **`Tape::rope_scaled_varlen`** y **`Tape::flash_attn_varlen`**:

- Las comprobaciones de extremo a extremo de diferencias finitas sobre autograd confirman **`dq = 2.87e-5`**, **`dk = 5.65e-5`** y **`dv = 1.25e-5`**.
- El barrido inverso completo **`Tape::backward`** coincide bit a bit con **`Tape::grad`** selectivo en grafos compuestos `rope_scaled_varlen` → `flash_attn_varlen`.

### 5.3 Adaptación de longitud en la Capa 6 (`synop_framework::supervised::context_extension`)

La Capa 6 ensambla estas primitivas en un entrenador de preentrenamiento continuado de extremo a extremo para `32K–128K`:

- **`pack_documents_for_length_adaptation`**: Construye `DocumentPackedBatch` en **memoria de host estrictamente $O(T)$** (verificado en **`max_seq_len = 32_768`** sin asignar ninguna máscara `[T, T]`), reiniciando `position_ids` a `0` en cada frontera de documento y colocando **`-100` (`IGNORE_INDEX`)** en cada objetivo de fin de documento para que la pérdida del siguiente token nunca se filtre entre documentos empaquetados.
- **`ContextExtensionCurriculum`**: Gestiona la extensión de longitud por etapas (`4K → 128K`) combinando incrementos de `rope_theta` ABF con YaRN (o cualquiera de las 7 variantes de `RopeScalingConfig`), `lr_scale` por etapa y presupuestos de pasos.
- **`ContextExtensionTrainer`**: Ejecuta un paso real de `synop_math::Tape` (`Tape::rope_scaled_varlen` → `Tape::flash_attn_varlen` → entropía cruzada enmascarada en fronteras → `VerifiedGrads` → `AdamW`/`Sgd`). Las pruebas de entrenamiento en vivo convergen limpiamente de **`loss 3.6987 → 0.3051`** a la vez que demuestran **`0.00e0` de perturbación de logits entre documentos** al mutar los documentos empaquetados posteriores.

---

## 6. Matriz de verificación y frontera de alcance de hardware

| Componente / Subsistema | Métrica / Invariante medida | Estado de verificación |
| :--- | :--- | :--- |
| **`varlen_pack` + `ComposableKvCache::attend_varlen_packed_layer`** | *Prefill* + *decode* mixto frente a secuencial `max_abs_err < 1e-5`; respaldo seguro por política | **Verificado (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **Continuous Batching de `UniversalLlmEngine` en `SynOP-Serve` externo** | 100% de paridad greedy por token en prompts `(3, 11, 5, 17)`, llegadas en vuelo, `AutoPrefixCache`; `padding_tokens_saved > 0`, `mixed_prefill_decode_steps > 0` | **Verificado (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **`rope_scaled_varlen_{fwd,bwd}` (7 variantes) y `parse_rope_scaling` de HF** | Error máximo de diferencias finitas centrales en 36 combinaciones `5.65e-5 < 1e-4`; carga automática en LLMs Standard/MoE/MLA | **Verificado (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **`flash_attn_varlen_bwd` (CPU) y `Tape::{rope_scaled_varlen, flash_attn_varlen}`** | Diferencias finitas en 10 combinaciones `5.75e-6 ~ 4.12e-5`; gradiente entre documentos `0.000e0`; Autograd `dq=2.87e-5`, `dk=5.65e-5`, `dv=1.25e-5`, `backward == grad` | **Verificado (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **`ContextExtensionTrainer` + `pack_documents_for_length_adaptation`** | Estrictamente $O(T)$ verificado en `max_seq_len = 32_768`; pérdida `3.6987 -> 0.3051`; diferencia de logits entre documentos `0.00e0` | **Verificado (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **Kernels CUDA NVRTC (`rope_scaled_varlen_*`, `synop_flash_attn_varlen_bwd_*`)** | Fuentes de shaders de 3 etapas `delta`/`dq`/`dkv` sin condiciones de carrera y bindings de lanzamiento en Rust compilan limpiamente con cero `atomicAdd` | **Compilado y comprobado estáticamente; ejecución en GPU en vivo pendiente** |

**Documentación complementaria**:
- [03 — Stack central: HAL, Cómputo, Autograd, NN y Dominios](../guides/03-core-stack-compute-nn-domains.md)
- [04 — Modelos y serving de alto rendimiento](../guides/04-models-and-serving.md)
- [Motor nativo CUTLASS 3.x (CuTe + PVT/EVT) y SubCubic-LLM](cutlass-cute-evt-and-subcubic-llm.md)
- [Modelos looped y aceleración DLoop](looped-models-and-dloop-acceleration.md)
