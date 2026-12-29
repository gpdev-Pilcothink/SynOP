# MegaMoE: MoE Fusionado Persistente, FP8/NVFP4 Escalado por Bloques y Solapamiento Cómputo-Comunicación en EP

:::tldr
- **Objetivo** | Eliminar los viajes de ida y vuelta intermedios a HBM en capas FFN de Mezcla de Expertos (Mixture-of-Experts) y ocultar la latencia All-to-All del Paralelismo de Expertos (EP) a lo largo de L1 compute, L1.5 EP distribuido, L2/L3 autograd y el servicio externo `SynOP-Serve`.
- **4 Pilares Fundamentales** | (1) **MoE Fusionado Persistente en L1 y Cuantización Escalada por Bloques** (`synop-compute::megamoe`: `megamoe_fused_{fwd,bwd}`, `MegaMoePersistentPlan` ahorrando `9,984 B` de HBM en la prueba de referencia con `max_abs_err = 7.451e-9`, `MXFP8 W8A8` `3.556x` y `NVFP4 W4A4` `5.333x`, además del megakernel CUDA NVRTC `megamoe.cu`); (2) **Solapamiento EP de 3 Etapas en L1.5** (`synop-dist::megamoe_ep`: `EpSymmetricBuffer`, `MegaMoeEpOverlapScheduler` con aceleración de oleadas `2.250x` / tasa de solapamiento `0.750`, `megamoe_ep_overlapped_all_ranks` `EP=2/4` frente a `EP=1` `max_abs_err = 1.863e-9`); (3) **Autograd en Modo Inverso** (`synop-math` `Tape::megamoe_fused` / `OpRecord::MegaMoeFused`, `Tape::backward == Tape::grad`); (4) **Integración Externa de `MoeDecoderLlm` en `SynOP-Serve` (`INV-5`)** (`set_megamoe_fused`, `F32` `max_err = 1.79e-7`, `MXFP8` `cos_sim = 0.999993`).
- **Alcance de la Verificación** | Todas las rutas de CPU, comprobaciones de diferencias finitas centradas, paridad `EP=2/4` y pruebas de integración con `SynOP-Serve` están verificadas bajo `CUDA_VISIBLE_DEVICES=`. La ejecución en vivo del megakernel NVRTC en GPU y los benchmarks de hardware NVSHMEM multi-GPU quedan pendientes de disponibilidad de GPU.
:::

---

## 1. Arquitectura entre Capas (`L1` → `L1.5` → `L2` → `SynOP-Serve` Externo)

SynOP mantiene los kernels centrales de MoE estrictamente agnósticos al modelo (`INV-5`, cero crates de Rust de terceros, `#![forbid(unsafe_code)]` en `synop-dist::megamoe_ep`) mientras fusiona `Route/Dispatch → Gate/Up Grouped GEMM → SwiGLU → Down Grouped GEMM → Weighted Combine` (+ experto compartido opcional) a través de entrenamiento de un solo rango, Paralelismo de Expertos multi-rango y servicio de LLM en producción.

```mermaid
flowchart TD
    subgraph L1["L1 synop-compute::megamoe (MoE Fusionado Persistente &amp; Cuant. Escalada por Bloques)"]
        PLAN["MegaMoePersistentPlan: Lista de Trabajo CTA MegaMoeTileWorkItem &amp; Ahorro Exacto de HBM"]:::teal
        QUANT["MegaMoeQuantMode: F32 | MXFP8 W8A8 (bs=32, 3.556x) | NVFP4 W4A4 (bs=16, 5.333x)"]:::teal
        FWD["megamoe_fused_fwd / megamoe_fused_bwd (Scratch O(I)) + CUDA NVRTC megamoe.cu"]:::copper
        PLAN --> FWD
        QUANT --> FWD
    end

    subgraph L15["L1.5 synop-dist::megamoe_ep (Solapamiento Cómputo-Comunicación EP de 3 Etapas)"]
        SYM["EpSymmetricBuffer: Buffer Circular de Chunks Estilo NVSHMEM + Compresión en Cable MXFP8"]:::slate
        SCHED["MegaMoeEpOverlapScheduler: Dispatch(w) | Compute(w-1) | Combine(w-2) (Aceleración 2.250x)"]:::copper
        ALL["megamoe_ep_overlapped_all_ranks: Ejecución Particionada EP=2/4 (max_abs_err = 1.863e-9 vs EP=1)"]:::teal
        SYM --> ALL
        SCHED --> ALL
    end

    subgraph L2["L2 synop-math (Autograd en Modo Inverso)"]
        TAPE["Tape::megamoe_fused (OpRecord::MegaMoeFused) -> VJP vía megamoe_fused_bwd"]:::teal
    end

    subgraph EXT["SynOP-Serve Externo (Frontera Unidireccional INV-5)"]
        MOE["MoeDecoderLlm::set_megamoe_fused(enabled, quant_mode) | false por defecto preserva fallbacks"]:::warn
    end

    FWD --> ALL
    FWD --> TAPE
    FWD -.->|"Solo API Pública INV-5"| MOE
```

:::cards
@card [L1 MOE FUSIONADO] Fusión Persistente en Una Sola Pasada
`synop_compute::megamoe` colapsa permutación, GEMM agrupada Gate/Up, SwiGLU, GEMM agrupada Down y combinación ponderada en `megamoe_fused_fwd` + `megamoe_fused_bwd`, ahorrando `9,984 B` de HBM en formas de referencia con paridad `7.451e-9` frente a la ruta sin fusión.

@card [CUANT. POR BLOQUES] GEMM Agrupada `MXFP8` y `NVFP4`
`MegaMoeQuantizedWeights` y `quantize_dequantize_block_scaled` empaquetan pesos y activaciones en `MXFP8 (W8A8, block_size=32, 3.556x, rel_l2=0.01027)` y `NVFP4 (W4A4, block_size=16, 5.333x, rel_l2=0.03604)`.

@card [L1.5 SOLAPAMIENTO EP] Pipeline de Software de 3 Etapas
`EpSymmetricBuffer` + `MegaMoeEpOverlapScheduler` solapan `Dispatch(w)`, `Compute(w-1)` y `Combine(w-2)` (`8` oleadas frente a `18` secuenciales = aceleración `2.250x`, tasa de solapamiento `0.750`) con compresión en cable `MXFP8` (`3,680 B` ahorrados).

@card [AUTOGRAD + SERVE] VJP de `Tape` y `MoeDecoderLlm`
`Tape::megamoe_fused` conecta el VJP exacto en modo inverso (`Tape::backward == Tape::grad`), mientras el servicio externo `SynOP-Serve` expone `MoeDecoderLlm::set_megamoe_fused` (`F32` `1.79e-7`, `MXFP8` `cos_sim = 0.999993`) sin romper las rutas de respaldo.
:::

:::compare
@col a MoE Sin Fusión con Múltiples Lanzamientos y EP Síncrono
- Lanza kernels separados para la permutación de tokens, GEMM Gate/Up, SwiGLU, GEMM Down y despermutación/combinación.
- Materializa tensores intermedios F32 `[M, H]`, `[M, 2*I]`, `[M, I]` y `[M, H]` en HBM (escritura + lectura por etapa), saturando el ancho de banda de memoria.
- Ejecuta el Paralelismo de Expertos `All-to-All Dispatch → Expertos Locales → All-to-All Combine` de forma secuencial (`3 * C` oleadas para `C` chunks), deteniendo el cómputo por la latencia de red.
- Transfiere vectores ocultos de tokens FP32 completos sin comprimir a través de enlaces entre rangos.

@col b Fusión Persistente MegaMoE de SynOP y Solapamiento EP de 3 Etapas
- **Cero HBM Intermedio**: El plan de tiles CTA persistente (`MegaMoePersistentPlan`) mantiene los valores intermedios de Gate/Up/SwiGLU/Down en registros y memoria scratch compartida (`hbm_bytes_saved_vs_unfused = 2 * 4 * M * (2H + 3I)`).
- **Baja Precisión Escalada por Bloques**: Soporta `MXFP8 W8A8` (`3.556x`) y `NVFP4 W4A4` (`5.333x`) tanto para pesos/activaciones como para cargas útiles de despacho EP en cable.
- **Pipelining EP de 3 Etapas**: Solapa `Dispatch(w)`, `Compute(w-1)` y `Combine(w-2)` en `C + 2` oleadas (aceleración `2.250x` para `6` chunks).
- **Diferenciable y Limpio bajo `INV-5`**: Retropropagación fusionada exacta con scratch $O(I)$ conectada a `synop-math::Tape`, además de `MoeDecoderLlm::set_megamoe_fused` opcional en el servicio externo `SynOP-Serve`.
:::

---

## 2. Pilar 1: MoE Fusionado Persistente en Capa 1 y Cuantización Escalada por Bloques (`synop_compute::megamoe`)

### 2.1 Planificador de Tiles CTA Persistente y Eliminación Exacta de Tráfico HBM

Una capa FFN MoE sin fusión con $M = T \cdot K$ asignaciones enrutadas de token-experto, dimensión oculta $H$ y dimensión intermedia $I$ escribe y vuelve a leer cuatro tensores globales FP32 (`permuted_x [M, H]`, `gate_up [M, 2I]`, `swiglu [M, I]`, `expert_out [M, H]`). `MegaMoePersistentPlan::build(topk_ids, &cfg)` particiona los tokens enrutados por experto en tiles `MegaMoeTileWorkItem` (`expert_id`, `token_start`, `token_len`, `cta_slot`) a lo largo de `persistent_cta_count` ranuras y calcula el tráfico HBM exacto eliminado:

$$\text{hbm\_bytes\_saved\_vs\_unfused} = 2 \times 4 \times M \times (2H + 3I)$$

- **`megamoe_fused_fwd`**: Ejecuta `Route/Dispatch → Gate/Up Grouped GEMM → SwiGLU (silu(gate) * up) → Down Grouped GEMM → Weighted Combine` (más un experto compartido opcional siempre activo `(shared_w_gate_up, shared_w_down)` con compuerta sigmoide opcional mediante `MegaMoeConfig::shared_gate_sigmoid`) y devuelve `MegaMoeFwdOutput { out, plan }`.
- **Paridad Fusionada Verificada**: En la carga de validación de referencia, `megamoe_fused_fwd` elimina **`hbm_bytes_saved_vs_unfused = 9,984 B`** mientras coincide con la ruta de referencia sin fusión hasta **`max_abs_err = 7.451e-9`**.

### 2.2 Cuantización Escalada por Bloques `MXFP8 (W8A8)` y `NVFP4 (W4A4)`

`MegaMoeQuantMode`, `quantize_dequantize_block_scaled` y `MegaMoeQuantizedWeights` implementan microescalado por bloque tanto para los pesos (`w_gate_up`, `w_down`) como para las activaciones enrutadas:

| `MegaMoeQuantMode` | Formato y Libro de Códigos | `block_size` por Defecto | Compresión Medida vs. FP32 | Error `rel_l2` Medido |
| :--- | :--- | :---: | :---: | :---: |
| **`F32`** | Pesos y activaciones IEEE 754 `F32` completos | — | `1.000x` | `0.0` (línea base) |
| **`Mxfp8W8A8`** | OCP FP8 `E4M3FN` (`MXFP8_E4M3FN_MAX = 448.0`) + escala FP32 por bloque | `32` | **`3.556x`** | **`0.01027`** |
| **`Nvfp4W4A4`** | NVIDIA `NVFP4 E2M1` (`{0, 0.5, 1, 1.5, 2, 3, 4, 6}`, 2 elems/byte) + escala FP32 por bloque | `16` | **`5.333x`** | **`0.03604`** |

### 2.3 Retropropagación Fusionada Analítica Exacta y Megakernel CUDA NVRTC

- **`megamoe_fused_bwd`**: Recalcula los estados ocultos `(gate, up, swiglu)` por asignación sobre la marcha en estrictamente **$O(I)$ de memoria scratch** (cero materialización global de `[M, 2*I]` o `[M, I]`) y acumula gradientes analíticos exactos `MegaMoeBwdOutput { dx, d_topk_weights, dw_gate_up, dw_down }` en precisión `f64`. La verificación por diferencias finitas centradas confirma:
  - **`dx = 2.579e-7`** · **`d_topk_weights = 1.393e-7`** · **`dw_gate_up = 2.551e-7`** · **`dw_down = 1.581e-7`**.
- **Megakernel Persistente CUDA NVRTC (`crates/synop-compute/src/kernels/shaders/megamoe.cu`)**:
  - `synop_megamoe_persistent_fwd_f32`: Rejilla persistente de un solo lanzamiento que ejecuta `Gate/Up → SwiGLU → Down → Weighted Combine` por cada elemento de trabajo de tile CTA.
  - `synop_megamoe_shared_expert_add_f32`: Fusiona la rama residual del experto compartido siempre activo opcional directamente en el tensor de salida.

---

## 3. Pilar 2: Solapamiento Cómputo-Comunicación en Paralelismo de Expertos de Capa 1.5 (`synop_dist::megamoe_ep`)

`synop-dist::megamoe_ep` (`#![forbid(unsafe_code)]`) extiende MegaMoE fusionado persistente a lo largo de `ep_world_size` (`1..=64`) rangos de Paralelismo de Expertos, cada uno propietario de `E_local = num_experts / ep_world_size` expertos particionados (`[E_local, 2*I, H]` y `[E_local, H, I]`):

- **`EpSymmetricBuffer` Estilo NVSHMEM**: Modela `ep_world_size` ranuras simétricas de pares por chunk en vuelo (`max_inflight_chunks`, por defecto `3`), rastreando la llegada de pares mediante `ready_mask` (máscara de bits `u64`) y contabilizando `dispatched_bytes`, `combined_bytes` y `wire_bytes_saved_by_quant` a través de transferencias `EpDispatchedToken` y `EpCombinedToken`.
- **Planificador de Solapamiento en Pipeline de 3 Etapas (`MegaMoeEpOverlapScheduler`)**: Particiona los tokens en micro-chunks de tamaño `chunk_tokens` y planifica oleadas concurrentes (`EpOverlapOp`) de `EpOverlapStage::{DispatchChunk, ComputeExpertChunk, CombineChunk}`:
  - En estado estacionario, la oleada $w$ ejecuta de forma concurrente **`Dispatch(w)`**, **`Compute(w - 1)`** y **`Combine(w - 2)`**.
  - Para $C$ chunks con profundidad de anillo $\ge 3$, el total de oleadas se reduce de $3C$ oleadas secuenciales a $C + 2$ oleadas solapadas. En la carga de referencia de 6 chunks: **`8` oleadas solapadas frente a `18` oleadas secuenciales** → **`wave_speedup_ratio = 2.250x`** y **`compute_comm_overlap_ratio = 0.750`**.
- **Paridad Multi-Rango y Compresión en Cable (`megamoe_ep_overlapped_all_ranks`)**:
  - La ejecución particionada con `EP=2` y `EP=4` coincide con `megamoe_fused_fwd` de un solo rango (`EP=1`) dentro de **`max_abs_err = 1.863e-9`**.
  - Habilitar `MegaMoeQuantMode::Mxfp8W8A8` comprime los vectores de tokens despachados en el cable antes de la transferencia al buffer simétrico, registrando **`wire_bytes_saved_by_quant = 3,680 B`** con un **`rel_l2 = 0.0124`** de extremo a extremo.

:::tabs group=megamoe-api
@tab [rs-core] Rust (`synop_compute` + `synop_dist` + `synop_math::Tape`)
```rust
use synop_compute::{megamoe_fused_fwd, MegaMoeConfig, MegaMoeQuantMode};
use synop_dist::{megamoe_ep_overlapped_all_ranks, MegaMoeEpConfig, MegaMoeEpOverlapScheduler};
use synop_math::Tape;

// 1. MoE fusionado persistente L1 con cuantización escalada por bloques MXFP8 W8A8
let mut cfg = MegaMoeConfig::new(8, 2, 128, 256);
cfg.quant_mode = MegaMoeQuantMode::mxfp8_default();
let fwd = megamoe_fused_fwd(&ctx, &x, &topk_ids, &topk_weights, &w_gu, &w_dn, None, None, &cfg)?;
assert!(fwd.plan.hbm_bytes_saved_vs_unfused > 0);

// 2. Solapamiento EP de 3 etapas L1.5 (6 chunks -> 8 oleadas vs 18 secuenciales, aceleración 2.250x)
let ep_cfg = MegaMoeEpConfig::new(4, 8, 2, 128, 256, 4);
let sched = MegaMoeEpOverlapScheduler::build_schedule(24, &ep_cfg)?;
assert_eq!((sched.telemetry.total_waves, sched.telemetry.naive_sequential_waves), (8, 18));
let ep_out = megamoe_ep_overlapped_all_ranks(&ctx, &xs, &ids, &ws, &w_gus, &w_dns, &ep_cfg)?;

// 3. Autograd en modo inverso L2 mediante Tape::megamoe_fused
let y = tape.megamoe_fused(&tx, &topk_ids, &ttw, &tw_gu, &tw_dn, &MegaMoeConfig::new(8, 2, 128, 256))?;
let _ = (ep_out.wire_bytes_saved_by_quant, y.id);
```

@tab [rs-serve] Rust (`SynOP-Serve` Externo `MoeDecoderLlm`)
```rust
use synop_compute::MegaMoeQuantMode;

// Por defecto es false: preserva las rutas de respaldo sin fusión y cuantizadas existentes
assert!(!moe_model.is_megamoe_fused());

// Habilitar MoE fusionado persistente en F32 (max_err = 1.79e-7 frente a sin fusión)
moe_model.set_megamoe_fused(true, MegaMoeQuantMode::F32);
let logits_f32 = moe_model.forward(&tokens, &mut kv_cache)?;

// Cambiar a MoE fusionado escalado por bloques MXFP8 W8A8 (cos_sim = 0.999993 frente a F32)
moe_model.set_megamoe_fused(true, MegaMoeQuantMode::mxfp8_default());
let logits_mxfp8 = moe_model.forward(&tokens, &mut kv_cache)?;
```
:::

---

## 4. Pilar 3: Autograd en Modo Inverso (`synop_math::Tape::megamoe_fused`)

`synop-math` expone MegaMoE fusionado persistente como un operador diferenciable de primera clase en `Tape`:

- **`Tape::megamoe_fused(&x, &topk_ids, &topk_weights, &w_gate_up, &w_down, &cfg)`**: Ejecuta `synop_compute::megamoe_fused_fwd` durante la grabación hacia adelante y apila **`OpRecord::MegaMoeFused`** en la cinta siempre que cualquier entrada diferenciable (`x`, `topk_weights`, `w_gate_up` o `w_down`) requiera gradientes.
- **VJP Exacto en Modo Inverso**: Durante la retropropagación, `OpRecord::MegaMoeFused` delega directamente en `synop_compute::megamoe_fused_bwd`, evitando cualquier sobrecarga de activaciones `[M, 2*I]` / `[M, I]` en la cinta mientras propaga gradientes a las cuatro hojas diferenciables.
- **Precisión Numérica Verificada**:
  - Las comprobaciones por diferencias finitas centradas a lo largo de todo el grafo de `Tape` confirman: **`dx = 5.42e-6`**, **`d_topk_weights = 7.91e-6`**, **`dw_gate_up = 5.10e-6`** y **`dw_down = 2.43e-6`** (todos `< 1e-4`).
  - El barrido inverso completo **`Tape::backward`** coincide bit a bit con el selectivo **`Tape::grad`** en los cuatro tensores de gradiente.

---

## 5. Pilar 4: Integración Externa de `MoeDecoderLlm` en `SynOP-Serve` (`INV-5`)

Respetando `INV-5` (manteniendo los bucles de servicio específicos de modelo fuera del núcleo `SynOP/crates/`), el servicio externo **`SynOP-Serve`** integra `synop_compute::megamoe_fused_fwd` en **`MoeDecoderLlm`**:

- **Interruptor Opcional en Tiempo de Ejecución**: `MoeDecoderLlm::set_megamoe_fused(enabled, quant_mode)` (acompañado de `is_megamoe_fused()` y `megamoe_quant_mode()`) activa el MoE fusionado persistente de una sola pasada para capas con pesos de expertos SwiGLU densos en F32.
- **Cero Regresiones en Rutas Existentes**: La bandera toma por defecto **`false`**, preservando las rutas de respaldo de MoE denso sin fusión y expertos cuantizados siempre que esté deshabilitada o siempre que una capa utilice almacenamiento de expertos no F32/cuantizado.
- **Paridad de Servicio Verificada**:
  - **`MegaMoeQuantMode::F32`**: Los logits de extremo a extremo de `MoeDecoderLlm` coinciden con la ruta MoE sin fusión dentro de **`max_err = 1.79e-7`**.
  - **`MegaMoeQuantMode::Mxfp8W8A8 { block_size: 32 }`**: Los logits de extremo a extremo de `MoeDecoderLlm` alcanzan **`cos_sim = 0.999993`** frente a la línea base FP32.

---

## 6. Matriz de Verificación y Límite de Alcance de Hardware

| Componente / Subsistema | Métrica Medida / Invariante | Estado de Verificación |
| :--- | :--- | :--- |
| **L1 `megamoe_fused_fwd` y `MegaMoePersistentPlan`** | `hbm_bytes_saved_vs_unfused = 9,984 B`; `max_abs_err = 7.451e-9` vs. sin fusión | **Verificado (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **L1 Cuantización Escalada por Bloques `MXFP8` y `NVFP4`** | `MXFP8 (bs=32)`: `3.556x`, `rel_l2 = 0.01027`; `NVFP4 (bs=16)`: `5.333x`, `rel_l2 = 0.03604` | **Verificado (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **L1 Gradientes Analíticos `megamoe_fused_bwd`** | DF centradas: `dx = 2.579e-7`, `d_topk_weights = 1.393e-7`, `dw_gate_up = 2.551e-7`, `dw_down = 1.581e-7` | **Verificado (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **L1.5 `MegaMoeEpOverlapScheduler` y `megamoe_ep_overlapped_all_ranks`** | 6 chunks → `8` vs. `18` oleadas (`2.250x`, solapamiento `0.750`); `EP=2/4` vs. `EP=1` `max_abs_err = 1.863e-9`; ahorro en cable `MXFP8` `3,680 B` (`rel_l2 = 0.0124`) | **Verificado (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **L2 `synop-math` `Tape::megamoe_fused` (`OpRecord::MegaMoeFused`)** | DF centradas: `dx = 5.42e-6`, `d_topk_weights = 7.91e-6`, `dw_gate_up = 5.10e-6`, `dw_down = 2.43e-6`; `Tape::backward == Tape::grad` | **Verificado (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **Externo `SynOP-Serve` `MoeDecoderLlm::set_megamoe_fused`** | Por defecto `false` preserva fallbacks; `F32` `max_err = 1.79e-7`; `MXFP8 W8A8` `cos_sim = 0.999993` | **Verificado (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **CUDA NVRTC `megamoe.cu` y Hardware NVSHMEM Multi-GPU** | `synop_megamoe_persistent_fwd_f32` y `synop_megamoe_shared_expert_add_f32` compilados estáticamente | **Benchmarks en Vivo de GPU NVRTC y NVSHMEM Multi-GPU Pendientes de Disponibilidad de GPU** |

:::note Alcance de la Verificación
Todas las rutas de ejecución en CPU, comprobaciones analíticas de gradientes por diferencias finitas, pruebas de paridad multi-rango `EP=2/4`, comprobaciones de autograd `Tape::megamoe_fused` y pruebas de integración con el servicio externo `SynOP-Serve` `MoeDecoderLlm` están verificadas bajo `CUDA_VISIBLE_DEVICES=`. La ejecución en vivo en GPU del megakernel persistente NVRTC (`crates/synop-compute/src/kernels/shaders/megamoe.cu`) y los benchmarks de hardware NVSHMEM multi-GPU quedan pendientes de disponibilidad de GPU.
:::

**Documentación Complementaria**:
- [03 — Pila Central: HAL, Compute, Autograd, NN y Dominios](../guides/03-core-stack-compute-nn-domains.md)
- [04 — Modelos y Servicio de Alto Rendimiento](../guides/04-models-and-serving.md)
- [Batching Continuo, Empaquetado Varlen Sin Relleno y Adaptación YaRN](continuous-batching-varlen-and-yarn-adaptation.md)
- [Motor Nativo CUTLASS 3.x (CuTe + PVT/EVT) y SubCubic-LLM](cutlass-cute-evt-and-subcubic-llm.md)
