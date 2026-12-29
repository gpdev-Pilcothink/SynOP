# Continuous Batching, Zero-Padding-Varlen-Packing & YaRN-Langkontext-Anpassung

:::tldr
- **Ziel** | Beseitigung von Padding-Verschwendung im Serving und quadratischem $[T, T]$-Masken-/Attention-Speicher im Langkontext-Training (`32K–128K`) über L1-Compute, L3-Autograd, reines L5-Inferenz-Serving, L6-Kontexterweiterungstraining und das externe `SynOP-Serve` hinweg.
- **4 zentrale Säulen** | (1) **Zero-Padding-Varlen-Sequenz-Packing** (`varlen_pack`, `VarlenBatchPacker`, Single-Kernel-Fast-Path von `ComposableKvCache::attend_varlen_packed_layer` mit `max_abs_err < 1e-5`); (2) **Online-Continuous-Batching auf Iterationsebene** im externen `SynOP-Serve` (`LlmModel::forward_varlen_packed`, `UniversalLlmEngine::step_continuous_varlen` + PyO3-Bindings, 100% Greedy-Token-Parität); (3) **7-Varianten-YaRN-/Langkontext-RoPE-Skalierung** (`RopeScalingConfig`, `rope_scaled_varlen_{fwd,bwd}`, automatisch geladen über `UniversalHfConfig::parse_rope_scaling()`); (4) **Dokumentgepacktes Training mit $O(T)$-Speicher** (`flash_attn_varlen_bwd` CPU + Race-freies 3-stufiges CUDA-NVRTC, `Tape::{rope_scaled_varlen, flash_attn_varlen}`, `ContextExtensionTrainer`).
- **Verifikationsumfang** | Alle CPU-Pfade, Finite-Differenzen-Gradienten, Greedy-Serving-Parität sowie $O(T)$-Packing-Invarianten bei `32,768` Token sind unter `CUDA_VISIBLE_DEVICES=` verifiziert. CUDA-NVRTC-Kernel (`rope_scaled_varlen_*`, `synop_flash_attn_varlen_bwd_*`) sind statisch kompiliert und geprüft; die Live-GPU-Ausführung steht noch aus.
:::

---

## 1. Schichtenübergreifende Architektur (`L1` → `L3` → `L5` → `L6` → Externes `SynOP-Serve`)

SynOP hält die Kern-Crates strikt modellagnostisch (`INV-5`, null Trainingsschleifen in `synop-serve`, null Rust-Crates von Drittanbietern) und vereint dabei Ragged-Sequenz-Packing, Langkontext-RoPE-Skalierung und Varlen-Attention mit $O(T)$-Speicher über Inferenz und Training hinweg.

```mermaid
flowchart TD
    subgraph L1["L1 synop-compute (Ragged-Packing, 7-Varianten-RoPE & O(T)-Varlen-FlashAttn)"]
        VP["varlen_pack.rs: VarlenCuSeqlensMeta | pack_varlen_f32 | unpack_varlen_f32 | pack_varlen_slices | gather_varlen_{indices,last_tokens}"]:::teal
        RS["rope_scaling.rs: RopeScalingConfig (7 Varianten) | RopeFreqTable::build | yarn_get_mscale | rope_scaled_varlen_{fwd,bwd}"]:::teal
        FA["flash_attn_varlen_bwd: O(T)-Streaming-CPU + 3-stufiges Race-freies CUDA-NVRTC (delta -> dq -> dkv, 0 atomicAdd)"]:::copper
        VP --> RS
        RS --> FA
    end

    subgraph L3["L3 synop-math (Reverse-Mode-Autograd)"]
        TAPE["Tape::rope_scaled_varlen (OpRecord::RopeScaledVarlen) | Tape::flash_attn_varlen (OpRecord::FlashAttnVarlen)"]:::teal
    end

    subgraph L5["L5 synop-serve (Reines Inferenz-Varlen-Packing & KV-Fast-Path, INV-5)"]
        PACK["VarlenBatchPacker: pack_step_plan | pack_mixed_inputs -> VarlenPackedBatch (VarlenSeqSlot / VarlenSlotKind)"]:::copper
        CKV["ComposableKvCache::attend_varlen_packed_layer: Single-Kernel-Fast-Path + sicherer Fallback"]:::teal
        PACK --> CKV
    end

    subgraph L6["L6 synop-framework (32K-128K dokumentgepackte Längenanpassung)"]
        DOC["pack_documents_for_length_adaptation: DocumentPackedBatch (pos reset=0, -100 Grenzmaske, O(T))"]:::slate
        TRN["ContextExtensionCurriculum (4K->128K ABF+YaRN) -> ContextExtensionTrainer"]:::copper
        DOC --> TRN
    end

    subgraph EXT["Externes SynOP-Serve (Einseitige INV-5-Grenze)"]
        LLM["LlmModel::forward_varlen_packed | StandardDecoderLlm Natives Ragged-GEMM | UniversalHfConfig::parse_rope_scaling()"]:::warn
        ENG["UniversalLlmEngine: ContinuousBatchConfig | step_continuous_varlen | generate_continuous_varlen_batch (+ PyO3)"]:::warn
        LLM --> ENG
    end

    VP --> PACK
    RS --> TAPE
    FA --> TAPE
    TAPE --> TRN
    CKV -.->|"Nur öffentliche INV-5-API"| LLM
    RS -.->|"Nur öffentliche INV-5-API"| LLM
```

:::cards
@card [VARLEN PACK] Zero-Padding-Ragged-Packing
`synop_compute::varlen_pack` + `synop_serve::VarlenBatchPacker` entfernen Padding-Token zu `[total_tokens, H]` mit kumulativen `cu_seqlens` und speisen den Single-Kernel-Fast-Path von `ComposableKvCache::attend_varlen_packed_layer` (`max_abs_err < 1e-5` ggü. sequenzieller Ausführung).

@card [CONT BATCH] Online-Continuous-Batching (`INV-5`)
Das externe `SynOP-Serve` führt Chunked-Prefill + Decode gemeinsam in einem einzigen Ragged-GEMM über `LlmModel::forward_varlen_packed` und `UniversalLlmEngine::step_continuous_varlen` (+ PyO3-Bindings) aus — mit 100% Greedy-Parität und `AutoPrefixCache`-Treffern.

@card [YARN ROPE] 7-Varianten-Langkontext-RoPE
`RopeScalingConfig` (`Standard`, `Linear`, `NtkAware`, `DynamicNtk`, `YaRN`, `Llama3`, `LongRoPE`) bietet exaktes Fwd/Bwd (`5.65e-5 < 1e-4` über 36 Kombinationen) und lädt HF-`rope_scaling` automatisch in Standard-, MoE- und DeepSeek-MLA-LLMs.

@card [O(T) TRAIN] Dokumentgepacktes 32K–128K-Training
`flash_attn_varlen_bwd` (CPU + Race-freies 3-stufiges CUDA-NVRTC, null `atomicAdd`), `Tape::{rope_scaled_varlen, flash_attn_varlen}` und `ContextExtensionTrainer` eliminieren `[T, T]`-Allokationen bei `0.000e0` dokumentübergreifendem Datenleck.
:::

:::compare
@col a Dichtes gepaddetes Batching & $O(T^2)$-Maskierung
- Paddet jede Sequenz in einem Batch auf `max_seqlen` und verschwendet Linear-/FFN-FLOPs sowie HBM-Bandbreite für Pad-Token.
- Trennt Prefill- und Decode-Phasen oder blockiert aktive Decodes hinter langen eingehenden Prompts.
- Allokiert kausale bzw. Dokument-Attention-Masken der Größe `[T, T]` vorab (bei $T = 32{,}768$ verbraucht allein eine `F32`-Maske `4 GiB` pro Mikro-Batch).
- Naive Kontextextrapolation lässt die Perplexität jenseits von `orig_max_pos` ohne Frequenzband-Skalierung kollabieren.

@col b SynOP Varlen-Packing, Continuous Batching & YaRN
- **Null Padding**: Packt aktive Prefill-Chunks und Decode-Token in `[total_tokens, H]` mit `cu_seqlens`-Metadaten (`padding_tokens_saved > 0`).
- **Gemischte Iterationsschritte**: Führt Chunked-Prefill + Decode gemeinsam in einem einzigen Ragged-GEMM und einem einzigen `flash_attn_varlen`-Aufruf aus.
- **Strikt $O(T)$ Speicher**: Materialisiert niemals `[T, T]`-Masken oder Score-Matrizen; `cu_seqlens` erzwingt `0.000e0` dokumentübergreifendes Datenleck.
- **7-Varianten-RoPE + Curriculum**: Lädt HF-`rope_scaling` automatisch für das Serving und passt Modelle über gestuftes ABF + YaRN von `4K` auf `128K` an.
:::

---

## 2. Säule 1: Zero-Padding-Varlen-Sequenz-Packing (`L1` & `L5`)

### 2.1 Schicht-1-Ragged-Packing-Primitive (`synop_compute::varlen_pack`)

`synop_compute::varlen_pack` stellt mit `#![forbid(unsafe_code)]` Ragged-Sequenz-Packing, Unpacking und selektive Token-Extraktion gemeinsam für Training und Serving bereit:

- **`VarlenCuSeqlensMeta`**: Validiert Sequenzlängen je Sequenz, erstellt kumulative Offsets `cu_seqlens: Vec<i32>` (`length = num_seqs + 1`), verfolgt `max_seqlen`, `total_tokens` und `padding_tokens_saved = num_seqs * max_seqlen - total_tokens`, materialisiert `I32`-Tensoren auf dem Zielgerät (`to_i32_tensor`) und extrahiert `last_token_indices()`.
- **`pack_varlen_f32` / `unpack_varlen_f32`**: Entfernt Padding aus `[B, max_S, D]`- oder `[B, max_S, H, D]`-F32-Tensoren zu Ragged-`[total_tokens, D]` / `[total_tokens, H, D]` und stellt dichte gepaddete Layouts mit vom Aufrufer vorgegebenem `pad_value` wieder her.
- **`pack_varlen_slices`**: Konkateniert heterogene `[S_i, ...]`-Slices entlang Achse `0` zu `[total_tokens, ...]` unter Beibehaltung von Datentyp und Geräteplatzierung.
- **`gather_varlen_indices` & `gather_varlen_last_tokens`**: Extrahiert selektiv nur jene Token-Zeilen, die LM-Head-Logits benötigen (z. B. Decode-Token und letzte Token von Prefill-Chunks), bevor auf `[active_outputs, vocab_size]` projiziert wird.

### 2.2 Schicht-5-Batch-Packing & `ComposableKvCache` Single-Kernel-Fast-Path (`synop_serve`)

In Schicht 5 (`synop_serve`) verbindet `VarlenBatchPacker` den `StepSchedulePlan` des `ContinuousBatchScheduler` direkt mit der Ragged-Ausführung:

- **Deskriptoren**: `VarlenSlotKind` unterscheidet Prefill-Chunks von Decode-Schritten; jede Sequenz belegt einen `VarlenSeqSlot` innerhalb eines `VarlenPackedBatch`, der aus `VarlenSequenceInput` über `VarlenBatchPacker::pack_step_plan` oder `VarlenBatchPacker::pack_mixed_inputs` aufgebaut wird.
- **`ComposableKvCache::attend_varlen_packed_layer`**:
  1. **Single-Kernel-Fast-Path**: Verwendet die Schicht standardmäßige zusammenhängende oder paginierte dichte Attention ohne heterogene Verdrängungsrichtlinien, werden neue K/V-Token angehängt und **ein einziger** `flash_attn_varlen`-Aufruf über alle gepackten Queries sowie gecachten Keys/Values mit **kausaler Bottom-Right-Ausrichtung** abgesetzt:
     $$\text{local\_k} \le \text{local\_q} + (k_{\text{len}} - q_{\text{len}})$$
     Diese eine Ausrichtungsregel behandelt frische Prefills ($k_{\text{len}} = q_{\text{len}}$), fortgesetzte Chunked-Prefills ($k_{\text{len}} > q_{\text{len}} > 1$) und Decode-Token ($q_{\text{len}} = 1$) gleichzeitig in einem einzigen Kernel-Start.
  2. **Sicherer Richtlinien-Fallback**: Aktiviert ein gemischter Batch spezialisierte KV-Richtlinien (`DuoAttention`, `AttentionSink`, `SnapKV`, `FastKV` oder quantisierte Codecs), leitet `attend_varlen_packed_layer` automatisch über einen Slot-weisen Fallback-Pfad, ohne verdrängte oder quantisierte Caches stillschweigend zu beschädigen.
  3. **Verifizierte Parität**: Gemischte Chunked-Prefill- + Decode-Batches stimmen mit sequenzieller Anfrage-für-Anfrage-Attention innerhalb von **`max_abs_err < 1e-5`** überein.

---

## 3. Säule 2: Online-Continuous-Batching auf Iterationsebene im externen `SynOP-Serve` (`INV-5`)

Unter Wahrung von `INV-5` (modellspezifische Serving-Schleifen bleiben außerhalb von `SynOP/crates/`) verdrahtet das externe **`SynOP-Serve`** das Schicht-1/5-Varlen-Packing direkt mit dem Online-LLM-Serving für mehrere parallele Anfragen:

- **`LlmModel::forward_varlen_packed`**: Universeller Trait-Einstiegspunkt mit einem sicheren sequenziellen Standardpfad für jede Architektur sowie einer nativen **Single-GEMM-Ragged-`[total_tokens, H]`**-Implementierung in **`StandardDecoderLlm`**, die QKV, RoPE, `ComposableKvCache::attend_varlen_packed_layer`, Ausgabeprojektion und SwiGLU-MLP ohne Padding über den gepackten Token-Strom ausführt und am LM-Head ausschließlich Logit-erzeugende Zeilen einsammelt.
- **Online-Schleife der `UniversalLlmEngine`**:
  - **Konfiguration & Telemetrie**: `ContinuousBatchConfig` steuert Token-Budgets und Batch-Nebenläufigkeit; `ContinuousBatchTelemetry` erfasst kumulative `padding_tokens_saved`, `mixed_prefill_decode_steps` und Durchsatzzähler; jede Iteration liefert ein `ContinuousStepOutcome`.
  - **Lebenszyklus-API (+ PyO3-Python-Bindings)**: `submit_continuous_request` reiht Prompts ein (einschließlich laufend eintreffender Anfragen, während frühere Anfragen decodieren), `step_continuous_varlen` führt einen Chunked-Prefill- + Decode-Schritt auf Iterationsebene aus, `take_continuous_output` entnimmt abgeschlossene Sequenzen, und `generate_continuous_varlen_batch` treibt einen gesamten Batch bis zur Fertigstellung voran.
- **Verifizierte Online-Parität**: Über heterogene Prompt-Längen `(3, 11, 5, 17)`, dynamisch während des Laufs eintreffende Anfragen und `AutoPrefixCache`-Treffer hinweg erzielt das Continuous-Varlen-Serving **100% exakte Greedy-Token-Parität** gegenüber Einzelsequenz-`generate()` und bestätigt dabei **`padding_tokens_saved > 0`** sowie **`mixed_prefill_decode_steps > 0`**.

:::tabs group=varlen-api
@tab [py] Python (`SynOP-Serve` PyO3 Continuous-Varlen-Batch)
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

@tab [rs] Rust (`synop_compute` YaRN + `synop_framework` `ContextExtensionTrainer`)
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

## 4. Säule 3: YaRN & Langkontext-RoPE-Skalierung (7 Varianten + Exaktes Bwd + HF-Auto-Load)

`synop_compute::rope_scaling` implementiert alle sieben produktiven Langkontext-RoPE-Frequenzskalierungsfamilien hinter einem einheitlichen `RopeScalingConfig`-Enum und `RopeFreqTable::build`:

| Variante (`RopeScalingConfig`) | Parameter | Frequenz- & Temperaturmechanismus |
| :--- | :--- | :--- |
| **`Standard`** | *(keine)* | Basislinie $\omega_i = \theta^{-2i/d}$, `mscale = 1.0`. |
| **`Linear`** | `factor` | Positionsinterpolation (Chen et al., 2023): $\omega_i' = \omega_i / s$. |
| **`NtkAware`** | `factor` | Statische Basisskalierung $\theta' = \theta \cdot s^{d/(d-2)}$. |
| **`DynamicNtk`** | `factor`, `orig_max_pos` | Aktiviert die NTK-Basisskalierung dynamisch, sobald `active_seq_len > orig_max_pos`. |
| **`YaRN`** | `factor`, `orig_max_pos`, `beta_fast`, `beta_slow`, `mscale`, `mscale_all_dim` | NTK-by-parts-Linearrampe zwischen nieder- und hochfrequenten Wellenlängenbändern (`beta_fast = 32`, `beta_slow = 1`) plus Attention-Temperatur `yarn_get_mscale` (unterstützt Standard-YaRN und DeepSeek-V3 `mscale_all_dim`). |
| **`Llama3`** | `factor`, `low_freq_factor`, `high_freq_factor`, `orig_max_pos` | Glatte Drei-Zonen-Wellenlängenschwellen-Interpolation, wie sie von Llama-3.1/3.2/3.3 verwendet wird. |
| **`LongRoPE`** | `short_factor`, `long_factor`, `orig_max_pos`, `factor` | Dimensionsspezifische evolutionäre Faktoren (`short_factor` vs. `long_factor`) + `mscale` (Microsoft LongRoPE / Phi-3). |

### YaRN-Temperatur & exakte Rückwärtsrotation

`yarn_get_mscale(scale, mscale)` berechnet den Attention-Temperaturmultiplikator, der symmetrisch auf die Beträge der rotierten Queries und Keys angewendet wird:

$$\mathrm{mscale}(s, m) = \begin{cases} 1.0 & \text{if } s \le 1.0 \text{ or } m = 0.0 \\ 0.1 \cdot m \cdot \ln(s) + 1.0 & \text{otherwise} \end{cases}$$

Für jedes Rotationspaar $(x_a, x_b)$, das um den Winkel $\phi = p \cdot \omega_i'$ gedreht und mit $m_{\text{attn}}$ skaliert wird, wendet der Vorwärtsoperator `rope_scaled_varlen_fwd` die Transformation $m_{\text{attn}} R(\phi)$ an; sein exakter Adjungierter in `rope_scaled_varlen_bwd` wendet daher die transponierte Rotation $m_{\text{attn}} R(-\phi)$ an — und bewahrt bei Partial RoPE die Durchleitungs-Skalierung `1.0` auf den unberührten Dimensionen `rotary_dim..D`:

$$\begin{bmatrix} g_a \\ g_b \end{bmatrix} = m_{\text{attn}} \begin{bmatrix} \cos\phi & \sin\phi \\ -\sin\phi & \cos\phi \end{bmatrix} \begin{bmatrix} dy_a \\ dy_b \end{bmatrix}$$

- **Layout- & Shape-Abdeckung**: Unterstützt sowohl **3D-Ragged `[T, H, D]`** (beliebige `position_ids` pro Token für Dokumentgrenz-Resets und Continuous Batching) als auch **4D-Batched `[B, H, S, D]`**, Partial RoPE (`rotary_dim <= D`) sowie sowohl **NeoX-Half-Split**- als auch **gerade/ungerade verschachtelte** Layouts.
- **Gradientengenauigkeit**: Über **36 Layout-/Varianten-/Shape-Kombinationen** gegen zentrale finite Differenzen mit einem maximalen absoluten Fehler von **`5.65e-5 < 1e-4`** verifiziert.
- **HF-Auto-Load im externen `SynOP-Serve`**: `UniversalHfConfig::parse_rope_scaling()` parst HuggingFace-`config.json`-`rope_scaling`-Wörterbücher automatisch und injiziert die aktive `RopeScalingConfig` in **`StandardDecoderLlm`**, **`MoeDecoderLlm`** und **`DeepSeekMlaLlm`**.

---

## 5. Säule 4: Dokumentgepacktes Langkontext-Training mit $O(T)$-Speicher (`32K–128K`)

### 5.1 $O(T)$-`flash_attn_varlen_bwd` (CPU + Race-freies 3-stufiges CUDA-NVRTC)

Standard-Attention-Backward materialisiert `[T, T]`-Score-/Wahrscheinlichkeitsmatrizen und sprengt bei `32K–128K` den HBM. `synop_compute::flash_attn_varlen_bwd` berechnet Attention-Kacheln on-the-fly aus gespeicherten Log-Sum-Exp-Werten (`lse`) in strikt **$O(T)$ Speicher** neu:

- **Streaming-CPU-Kernel**: Verarbeitet jede gepackte Sequenz `[cu_q[s]..cu_q[s+1])` unabhängig voneinander mit null dokumentübergreifenden Lesezugriffen und null `[T, T]`-Allokationen.
- **Race-freie 3-stufige CUDA-NVRTC-Pipeline** (**null `atomicAdd`**, **null `[T, T]`-Allokation**):
  1. `synop_flash_attn_varlen_bwd_delta`: Berechnet $D_i = \sum_d dO_{i,d} \cdot O_{i,d}$ pro Query-Token und Head.
  2. `synop_flash_attn_varlen_bwd_dq`: Parallelisiert über Query-Zeilen `i` und akkumuliert $dQ_i$ strikt in Thread-lokalen Registern.
  3. `synop_flash_attn_varlen_bwd_dkv`: Parallelisiert über KV-Zeilen `j` (Reduktion über GQA-Query-Head-Gruppen ohne Konkurrenz) und schreibt $dK_j, dV_j$ direkt ohne Atomics.
- **Verifizierte numerische Präzision**: Über **10 Kombinationen** (MHA/GQA, kausal/nicht-kausal, heterogene `cu_seqlens`, Bottom-Right-Ausrichtung) liegt der zentrale Finite-Differenzen-Fehler zwischen **`5.75e-6` und `4.12e-5`**, bei einer **dokumentübergreifenden Gradientenisolation von `0.000e0`**.

### 5.2 Reverse-Mode-Autograd (`synop_math`)

`synop_math::Tape` stellt beide Varlen-Operatoren als erstklassige differenzierbare Primitive (`OpRecord::RopeScaledVarlen`, `OpRecord::FlashAttnVarlen`) über **`Tape::rope_scaled_varlen`** und **`Tape::flash_attn_varlen`** bereit:

- End-to-End-Autograd-Prüfungen gegen finite Differenzen bestätigen **`dq = 2.87e-5`**, **`dk = 5.65e-5`** und **`dv = 1.25e-5`**.
- Der vollständige Rückwärtsdurchlauf **`Tape::backward`** stimmt über zusammengesetzte `rope_scaled_varlen` → `flash_attn_varlen`-Graphen bitgenau mit dem selektiven **`Tape::grad`** überein.

### 5.3 Schicht-6-Längenanpassung (`synop_framework::supervised::context_extension`)

Schicht 6 setzt diese Primitive zu einem durchgängigen Trainer für fortgesetztes Pretraining im Bereich `32K–128K` zusammen:

- **`pack_documents_for_length_adaptation`**: Erzeugt `DocumentPackedBatch` in strikt **$O(T)$ Host-Speicher** (verifiziert bei **`max_seq_len = 32_768`** ohne Allokation einer `[T, T]`-Maske), setzt `position_ids` an jeder Dokumentgrenze auf `0` zurück und platziert **`-100` (`IGNORE_INDEX`)** auf jedem Dokumentende-Ziel, sodass der Next-Token-Verlust niemals über gepackte Dokumente hinweg ausblutet.
- **`ContextExtensionCurriculum`**: Steuert die gestufte Längenerweiterung (`4K → 128K`) und kombiniert ABF-`rope_theta`-Erhöhungen mit YaRN (oder einer beliebigen der 7 `RopeScalingConfig`-Varianten), stufenweiser `lr_scale` sowie Schrittbudgets.
- **`ContextExtensionTrainer`**: Führt einen echten `synop_math::Tape`-Schritt aus (`Tape::rope_scaled_varlen` → `Tape::flash_attn_varlen` → grenzmaskierte Kreuzentropie → `VerifiedGrads` → `AdamW`/`Sgd`). Live-Trainingstests konvergieren sauber von **`loss 3.6987 → 0.3051`** und belegen eine **dokumentübergreifende Logit-Abweichung von `0.00e0`**, wenn nachfolgende gepackte Dokumente mutiert werden.

---

## 6. Verifikationsmatrix & Hardware-Geltungsbereich

| Komponente / Subsystem | Gemessene Metrik / Invariante | Verifikationsstatus |
| :--- | :--- | :--- |
| **`varlen_pack` + `ComposableKvCache::attend_varlen_packed_layer`** | Gemischtes Prefill + Decode ggü. sequenziell `max_abs_err < 1e-5`; sicherer Richtlinien-Fallback | **Verifiziert (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **Externes `SynOP-Serve` `UniversalLlmEngine` Continuous Batching** | 100% Greedy-Token-Parität auf Prompts `(3, 11, 5, 17)`, laufend eintreffende Anfragen, `AutoPrefixCache`; `padding_tokens_saved > 0`, `mixed_prefill_decode_steps > 0` | **Verifiziert (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **`rope_scaled_varlen_{fwd,bwd}` (7 Varianten) & HF `parse_rope_scaling`** | 36-Kombi zentrale Finite-Diff max. Fehler `5.65e-5 < 1e-4`; Auto-Load in Standard-/MoE-/MLA-LLMs | **Verifiziert (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **`flash_attn_varlen_bwd` (CPU) & `Tape::{rope_scaled_varlen, flash_attn_varlen}`** | 10-Kombi Finite-Diff `5.75e-6 ~ 4.12e-5`; dokumentübergreifender Grad `0.000e0`; Autograd `dq=2.87e-5`, `dk=5.65e-5`, `dv=1.25e-5`, `backward == grad` | **Verifiziert (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **`ContextExtensionTrainer` + `pack_documents_for_length_adaptation`** | Strikt $O(T)$ verifiziert bei `max_seq_len = 32_768`; Verlust `3.6987 -> 0.3051`; dokumentübergreifende Logit-Diff `0.00e0` | **Verifiziert (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **CUDA-NVRTC-Kernel (`rope_scaled_varlen_*`, `synop_flash_attn_varlen_bwd_*`)** | Race-freie 3-stufige `delta`/`dq`/`dkv`-Shader-Quellen & Rust-Launch-Bindings kompilieren sauber mit null `atomicAdd` | **Statisch kompiliert & geprüft; Live-GPU-Ausführung ausstehend** |

**Begleitdokumentation**:
- [03 — Kern-Stack: HAL, Compute, Autograd, NN & Domänen](../guides/03-core-stack-compute-nn-domains.md)
- [04 — Modelle & Hochdurchsatz-Serving](../guides/04-models-and-serving.md)
- [Native CUTLASS-3.x-Engine (CuTe + PVT/EVT) & SubCubic-LLM](cutlass-cute-evt-and-subcubic-llm.md)
- [Looped-Modelle & DLoop-Beschleunigung](looped-models-and-dloop-acceleration.md)
