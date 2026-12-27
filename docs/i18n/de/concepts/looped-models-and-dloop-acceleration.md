# Looped-Architekturen, NAVER-DLoop-Spekulation & hardwarebewusste TPS-Beschleunigung

:::tldr
- **Gelöstes Problem** | Gewichtsgekoppelte Looped-Transformer (rekurrente Tiefe) erhöhen die Schlussfolgerungstiefe, ohne die Parameteranzahl zu vergrößern; naives $K$-Loop-Decoding multipliziert jedoch die HBM-Gewichtsbandbreite mit $K\times$, skaliert den Attention-KV-VRAM mit $O(K)$ und bremst spekulatives Decoding durch häufige Zielmodell-Verifikationen aus.
- **Einheitlicher Stack** | Schicht 0 (`synop-hal`) stellt CUDA-L2-Persistenz-Pinning (`L2CacheCapabilities`, `L2AccessPolicyWindow`, `StreamL2PinGuard`) bereit; Schicht 1 (`synop-compute`) liefert hybride CPU-+CUDA-NVRTC-Loop-Kernel (`gated_deltaproduct_recurrence`, `adaln_rmsnorm`, `adaptive_delta_state_update`); Schicht 3 (`synop-nn`) implementiert NAVER AI Lab **DLoop** (`arXiv:2610.07659`, ICLR 2027) für konfidenzgesteuertes Looped-Spekulations-Drafting ohne Zusatzparameter (`DLoopSpeculativeDrafter<D>`); Schicht 5 (`synop-serve`) bietet `RecurrentKvCacheMode::{PerLoop, LastLoop}`, schichtweises KV-Rewind sowie die hardwarebewusste Looped-Scheduling-Engine (`LoopedL2ResidencyPlanner`, `CrossLoopBatchScheduler`, `ContinuousDepthBatcher`, `LoopFoldPlanner`, `LoopCacheCycleBatcher`, `LoopedTpsRooflineEstimator`); Schicht 6 (`synop-framework::distill`) stellt `DepthDistillationTrainer` (24. Live-Trainer, strikt nicht-RL) bereit.
- **Plattformtrennung & Parität** | Das Kern-`SynOP` bleibt zu 100% modellagnostisch (`INV-5`). Das externe `SynOP-Serve` hostet NVIDIA Nemotron Dory 2.0 (`dory2` / `Dory2ForCausalLM`) auf Basis dieser Primitive, und alle 7 Host-Sprachen (**Rust · Python ohne NumPy · TypeScript Node-API v9 · C99/C++20 · C#/.NET 8 · Java 23 Panama FFM · Go 1.22+ cgo**) bieten verifizierte Parität.
:::

---

## 1. Der Bandbreiten-Engpass von Looped-Transformern

Die $K$-fache Wiederholung eines gewichtsgekoppelten Kernblocks pro Token tauscht Parameterbedarf gegen rekurrente Rechentiefe ein. Beim naiven Einzelsequenz-Decoding liest die Ausführung von $K$ Durchläufen den Kerngewichtstensor $W$ pro ausgegebenem Token $K$-mal aus dem HBM ($K \cdot |W|$ Bytes/Token), allokiert $K$ unabhängige KV-Cache-Schichten pro rekurrentem Attention-Block und zwingt spekulative Drafter dazu, nach jedem Draft-Burst mit dem vollständigen $K$-Loop-Zielmodell zu synchronisieren.

SynOP adressiert jeden Engpass exakt auf der zuständigen Architekturschicht und wahrt dabei strikt azyklische Crate-Grenzen:

```mermaid
flowchart LR
    L0["L0 synop-hal<br/>CUDA-L2-Pinning<br/>StreamL2PinGuard"]:::copper
    L1["L1 synop-compute<br/>GDP · AdaLN-RMSNorm<br/>Adaptive-Delta"]:::teal
    L3["L3 synop-nn<br/>DLoopSpeculativeDrafter<br/>Loop-Aware-Verlust"]:::teal
    L5["L5 synop-serve<br/>LastLoop-KV · CDB<br/>LoopFold · LoopCache"]:::copper
    L6["L6 synop-framework<br/>distill::DepthDistillation<br/>Ladder / TopTeacher"]:::slate

    L0 --> L1 --> L3 --> L5
    L3 --> L6
    L5 --> L6
```

:::compare
@col a Naive autoregressive K-Loop-Ausführung
- Streamt Kerngewichte $K$-mal pro Token aus dem HBM ($T \cdot K$ Durchläufe für $T$ Token).
- Allokiert $O(K)$ separate KV-Cache-Schichten über rekurrente Iterationen hinweg (nur `PerLoop`).
- Angehaltene Token erzeugen Warp-/Batch-Blasen, bis die langsamste Sequenz $K_{\max}$ Durchläufe abgeschlossen hat.
- Standardmäßiges spekulatives Drafting löst nach jeder einzelnen Draft-Stufe eine vollständige Zielmodell-Verifikation aus.

@col b Hardwarebewusste Looped-Beschleunigung + DLoop
- **L2-Persistenz + Folding**: Pinnt kleine Kerne oder 1–2-Schicht-Mikro-Loops im GPU-L2-SRAM (`StreamL2PinGuard`) und faltet diagonale `(t, k)`-Wellen (`LoopFoldPlanner`) von $T \cdot K$ auf $T + K - 1$ Durchläufe.
- **$O(1)$ rekurrenter KV (`LastLoop`)**: Nutzt einen einzigen KV-Slot pro rekurrenter Schicht über `ComposableKvCache::rewind_layer_sequence` wieder.
- **Nachfüllung & Verdichtung je Loop-Schritt**: `ContinuousDepthBatcher` und `DynamicHaltingCompactor` verdichten ACT-/Engram-Austritte und füllen freigewordene Slots bei `loop = 0` wieder auf.
- **Konfidenzgesteuertes DLoop**: `DLoopSpeculativeDrafter<D>` verkettet aufeinanderfolgende unverifizierte Stufen über eigene Hidden-States $\tilde{h}$ vor einer einzigen gemeinsamen Zielverifikation.
:::

---

## 2. Schicht 0: Echtes CUDA-L2-Persistenz-Pinning (`synop-hal`)

Gewichtsgekoppelte rekurrente Schichten verwenden in den Durchläufen $2, \dots, K$ denselben Parameterpuffer wieder. Schicht 0 (`crates/synop-hal/src/core/{types,device}.rs`, `crates/synop-hal/src/accel/cuda/driver/backend.rs`) stellt hardwareagnostische Primitive für L2-Cache-Persistenz bereit, die über dynamischen `libcuda`-Dispatch direkt an die CUDA-11+-Driver-API angebunden sind:

- **Fähigkeitserkennung (`L2CacheCapabilities`)**: Wird pro CUDA-Gerät über `CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE` (`108`) und `CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE` abgefragt. Meldet `l2_cache_bytes`, `max_persisting_l2_bytes`, `max_access_policy_window_bytes` und `supports_l2_pinning`. Nicht unterstützte Backends (CPU, Metal, GPUs vor Ampere) liefern sauber `L2CacheCapabilities::unsupported_with_l2(...)` mit `supports_l2_pinning = false` zurück.
- **Validiertes Stream-Fenster (`L2AccessPolicyWindow` & `L2AccessProperty`)**: Bildet direkt auf `CUaccessPolicyWindow` und `CUaccessProperty` (`Normal = 0`, `Streaming = 1`, `Persisting = 2`) ab. `L2AccessPolicyWindow::persisting(base_ptr, num_bytes, hit_ratio)` setzt `hit_prop = Persisting` sowie `miss_prop = Streaming` und weist `base_ptr == 0` bei `num_bytes > 0` (`HalError::NullPointer`) sowie nicht-endliche oder außerhalb von `[0.0, 1.0]` liegende `hit_ratio`-Werte zurück.
- **Kontext- & Stream-Treiberoperationen (`HardwareDevice`)**:
  - `set_persisting_l2_cache_size(bytes)` begrenzt `bytes` auf `max_persisting_l2_bytes` und ruft `cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, clamped)` auf.
  - `reset_persisting_l2_cache()` ruft `cuCtxResetPersistingL2Cache()` auf.
  - `set_stream_l2_access_window(stream, window)` / `clear_stream_l2_access_window(stream)` rufen `cuStreamSetAttribute(CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW)` auf.
- **RAII-Scope-Guard (`StreamL2PinGuard<'a>`)**: `StreamL2PinGuard::pin(device, stream, window)` bindet ein persistierendes L2-Fenster an `stream` und gibt es bei `Drop` oder explizitem `release()` automatisch wieder frei (`num_bytes = 0`, `Normal`).

---

## 3. Schicht 1: Hybride rekurrente & Loop-Konditionierungs-Primitive (`synop-compute`)

Schicht 1 (`crates/synop-compute/src/hybrid_ops.rs`) bietet drei dichte, modellagnostische `F32`-Rechenprimitive mit identischen Ausführungspfaden auf CPU und verschmolzenem CUDA-NVRTC sowie C99-FFI-Parität (`synop_c_compute.h`):

### 3.1 Verallgemeinertes Householder-Gated-DeltaProduct (`gated_deltaproduct_recurrence`)

Erweitert Rang-1-Gated-DeltaNet auf $n_h \ge 1$ sequenzielle Rang-1-Householder-Mikroschritte pro Token für Prefill ($S \ge 1$) und $O(1)$-Decode ($S = 1$) mit Grouped-Value Attention (`H_v % H_k == 0`, `hk = hv / (H_v / H_k)`) und aktualisiert `state: [B, H_v, D_k, D_v]` in-place:

- **Eingaben**: `q: [B, S, H_k, D_k]`, `k: [B, S, n_h, H_k, D_k]`, `v: [B, S, n_h, H_v, D_v]`, `a: [B, S, H_v]`, `b: [B, S, n_h, H_v]`, `a_log: [H_v]`, `dt_bias: [H_v]`, `allow_neg_eigval: bool`, `&mut state: [B, H_v, D_k, D_v]`.
- **Rekurrenz pro Token** ($t = 0 \dots S-1$):

$$g_t = -\exp(a_{\log}) \cdot \operatorname{softplus}(a_t + b_{\Delta t}), \qquad S \leftarrow \exp(g_t)\, S$$

Für jeden Householder-Schritt $j = 0 \dots n_h - 1$:

$$\hat{k}_{t,j} = \frac{k_{t,j}}{\sqrt{\|k_{t,j}\|_2^2 + \varepsilon}}, \qquad \beta_{t,j} = \sigma(b_{t,j}) \cdot \begin{cases} 2.0 & \text{if } \texttt{allow\_neg\_eigval} \\ 1.0 & \text{otherwise} \end{cases}$$

$$S \leftarrow S + \hat{k}_{t,j}\!\left(\beta_{t,j}\left(v_{t,j} - S^\top \hat{k}_{t,j}\right)\right)^\top, \qquad y_t = S^\top\!\left(\frac{q_t}{\sqrt{\|q_t\|_2^2 + \varepsilon}\,\sqrt{D_k}}\right)$$

Mit `allow_neg_eigval = true` lässt $\beta_{t,j} \in (0, 2)$ negative Eigenwerte im Übergangsoperator $I - \beta_{t,j}\hat{k}_{t,j}\hat{k}_{t,j}^\top$ zu (Householder-Spiegelungen für $\beta_{t,j} \to 2$) und liefert orthogonale Zustandsaktualisierungen vom Rang $n_h$ pro Token.

### 3.2 Adaptive LayerNorm RMSNorm (`adaln_rmsnorm`)

Moduliert RMSNorm-Ausgaben mittels Loop- oder Token-spezifischer Konditionierungsvektoren (`x: [..., D]`, `weight: [D]`, broadcastbare `scale`, `shift`, endliches `eps >= 0`):

$$y = \left(\frac{x}{\sqrt{\operatorname{mean}(x^2) + \varepsilon}} \odot w\right) \odot (1 + \text{scale}) + \text{shift}$$

### 3.3 Adaptive-Delta-Zustandsaktualisierung an Loop-Übergängen (`adaptive_delta_state_update`)

Interpoliert rekurrente Zustände über Loop-Grenzen hinweg (`state`, `proposal: [..., D]`, `gate_logits: [..., 1 | D]`, `base_alpha_raw: [1 | D]`):

$$\text{out} = \text{state} + \sigma(\text{gate\_logits}) \cdot \operatorname{softplus}(\text{base\_alpha\_raw}) \cdot (\text{proposal} - \text{state})$$

unter Verwendung einer numerisch stabilisierten $\operatorname{softplus}(u)$-Funktion ($u$ für $u > 20$, $e^u$ für $u < -20$, andernfalls $\ln(1 + e^u)$).

---

## 4. Schicht 3: Spekulatives Drafting — NAVER AI Lab DLoop (`arXiv:2610.07659`, ICLR 2027)

`crates/synop-nn/src/speculative_draft.rs` implementiert **DLoop: Looped Speculative Decoding** als Higher-Order-Wrapper ohne Zusatzparameter `DLoopSpeculativeDrafter<D: SpeculativeDrafter>`, der sich direkt mit `MtpModuleChain`, `DFlashBlockDiffusionDrafter`, `DSparkConfidenceDrafter` oder beliebigen eigenen `SpeculativeDrafter`-Implementierungen kombinieren lässt.

### 4.1 Übernahme unverifizierter eigener Hidden-States & Konfidenz-Gating

Jedes `DraftProposal` führt `final_hidden: Option<DenseTensor>` ($\tilde{h} \in \mathbb{R}^{B \times D}$) mit — den eigenen abschließenden, noch unverifizierten Hidden-State des Drafters für das letzte in Stufe $s$ vorgeschlagene Token. In `DLoopSpeculativeDrafter::propose_looped_draft`:

1. Führe Stufe $s$ des inneren Drafters aus und begrenze dessen Ausgabe auf `remaining = max_total_draft_tokens - total_tokens`.
2. Bewerte jedes Batch-Element über `dloop_stage_confidence(&probs[..take_k], config.metric)` und synchronisiere den Batch sicher anhand des Batch-Minimums $c_s = \min_b c_{s,b}$.
3. Hänge gedraftete Token, Wahrscheinlichkeiten, Konfidenzen und optionale Logits an; protokolliere ein `DLoopStageRecord { stage_index, tokens_proposed, confidence_score, continued_loop }`.
4. Wenn `stage_idx + 1 < max_draft_loops`, `total_tokens < max_total_draft_tokens`, `final_hidden` vorhanden ist und $c_s \ge \tau$ (`config.confidence_threshold`, Standard `-0.5`) gilt, setze `cur_ctx.last_hidden = self_hidden` und `cur_ctx.anchor_tokens = last_drafted_tokens`, während die verifizierten `DraftContext.target_layer_contexts` erhalten bleiben — damit wird Stufe $s + 1$ mit **null Aufrufen des Zielmodells** eingeleitet.
5. Gib `DLoopLoopedProposal` zurück, das `stages_executed`, `saved_target_verifies = stages_executed.saturating_sub(1)` und `stopped_by_confidence_gate` meldet.

| `DLoopConfidenceMetric`-Variante | Formel ($\varepsilon = 10^{-7}$, `f64`-Summe) | Interpretation des Standardschwellenwerts | C99-Tag (`synop_c_nn.h`) |
| :--- | :--- | :--- | :---: |
| **`SumLogProb`** *(Standard)* | $c_s = \sum_{i=1}^{K_s} \ln(\max(q_i, \varepsilon)) \le 0$ | $\tau = -0.5 \iff \prod_i q_i \ge e^{-0.5} \approx 0.6065$ | `SYNOP_NN_DLOOP_SUM_LOG_PROB` (`0`) |
| **`MeanLogProb`** | $c_s = \frac{1}{K_s}\sum_{i=1}^{K_s} \ln(\max(q_i, \varepsilon)) \le 0$ | Längenunabhängige Untergrenze der Log-Wahrscheinlichkeit pro Token | `SYNOP_NN_DLOOP_MEAN_LOG_PROB` (`1`) |
| **`ProductProb`** | $c_s = \prod_{i=1}^{K_s} \operatorname{clamp}(q_i, 0, 1) \in [0, 1]$ | Untergrenze der gemeinsamen Stufen-Akzeptanzwahrscheinlichkeit | `SYNOP_NN_DLOOP_PRODUCT_PROB` (`2`) |

### 4.2 Loop-bewusstes Training ohne Zusatzparameter (`compute_dloop_loop_aware_loss`)

Standard-Drafter, die ausschließlich auf verifizierten Ziel-Hidden-States trainiert werden, erleiden einen Verteilungs-Shift, wenn sie in den Stufen $s \ge 1$ auf selbst erzeugten Hidden-States $\tilde{h}$ konditioniert werden. `DLoopSpeculativeDrafter::run_loop_aware_training_rollout` führt `num_stages` unverifizierte verkettete Stufen aus (unter Umgehung des Inferenz-Konfidenz-Gates) und delegiert an `compute_dloop_loop_aware_loss(ctx, stage_logits, stage_targets, stage_weights)`:

$$\mathcal{L}_{\text{DLoop}} = \frac{\sum_{s=0}^{S-1} w_s \, \mathcal{L}_{\text{CE}}^{(s)}}{\sum_{s=0}^{S-1} w_s}$$

und liefert `DLoopLoopAwareLossReport` (`per_stage_ce_loss`, `weighted_total_loss`, `per_stage_mean_confidence`, `stages_trained`) mit null zusätzlichen trainierbaren Parametern zurück.

---

## 5. Schicht 5: Looped-KV-Allokation & hardwarebewusste TPS-Beschleunigung (`synop-serve`)

### 5.1 Duale rekurrente KV-Modi (`RecurrentKvCacheMode`) & schichtweises Rewind

`crates/synop-serve/src/exec/composable_kv/{spec,cache}.rs` trennt die rekurrente KV-Allokationsrichtlinie von Attention-Layouts (`Flash`, `Paged`, `AttentionSink`, `PagedAttentionSink`, `CascadePrefixPaged`) und Kompressions-Codecs (`F32`, `INT8`, `FP8`, `TurboQuant 2/3/4-bit`):

- **`RecurrentKvCacheMode::PerLoop`** (`effective_loop_slots(K) = max(K, 1)`): Allokiert einen unabhängigen KV-Schicht-Slot pro rekurrenter Loop-Iteration ($O(K)$ Attention-KV-VRAM).
- **`RecurrentKvCacheMode::LastLoop`** (`effective_loop_slots(K) = 1`): Teilt einen einzigen KV-Schicht-Slot pro rekurrenter Attention-Schicht über alle $K$ Durchläufe hinweg ($O(1)$ Attention-KV-VRAM unabhängig von `max_loops`). Bei Zwischeniterationen ruft der Aufrufer `ComposableKvCache::rewind_layer_sequence(&ctx, seq_id, layer_idx, new_len)` auf, um ausschließlich die aktiven Token-Einträge von `layer_idx` zurückzusetzen und zu überschreiben, während nicht-rekurrente Schichten und `seen_len` unberührt bleiben.

### 5.2 Looped-Spekulationsstrategien (`SpecDraftStrategy`)

`crates/synop-serve/src/exec/spec_and_lora.rs` erweitert `SpecDraftStrategy` (10 eingebaute Strategien) um zwei Looped-Varianten:

- **`SpecDraftStrategy::SelfLoopDraft { draft_loops, target_loops, max_draft_tokens }`**: Selbstspekulatives Decoding aus einem einzigen Checkpoint (`loop_draft`), das günstig mit `draft_loops` entwirft und parallel mit `target_loops` verifiziert (`1 <= draft_loops < target_loops`).
- **`SpecDraftStrategy::DLoopConfidenceGated { max_draft_loops, max_total_draft_tokens, log_prob_threshold_milli }`**: Konfidenzgesteuertes mehrstufiges DLoop-Drafting in vorzeichenbehafteten Millinats (`-500` Millinats $= -0.5$ Nats `SumLogProb`).

#### Konfidenzgesteuertes Spekulations-Verifikationsprotokoll `loop_draft` × NAVER `DLoop`

```mermaid
sequenceDiagram
    autonumber
    participant SCH as Serve-Scheduler
    participant DRF as DLoop-Drafter (k=1)
    participant KV as KV- & GDP-Zustand
    participant TGT as Ziel-Verifikation (k=4)

    SCH->>KV: Snapshot von Vor-Draft-KV-Länge & GDP
    SCH->>DRF: Stufe-1-Draft (verifiziertes h, k=1)
    DRF-->>SCH: Token t_1..t_a + Wahrsch. + h_tilde
    Note over SCH,DRF: Stufen-Gate: sum ln(q_i) >= tau (-0.5 Nats) -> fortsetzen
    SCH->>DRF: Stufen 2..M (h_tilde weiterführen, k=1)
    DRF-->>SCH: Verkettete Token + h_tilde_M
    Note over SCH,DRF: Stopp bei sum ln(q_i) < tau oder Erreichen von M (M-1 Verifikationen eingespart)
    SCH->>KV: Draft-KV zurücksetzen & GDP wiederherstellen
    SCH->>TGT: Einmalige Batch-Verifikation (t_1..t_N, k=4)
    TGT-->>SCH: Verifizierte Logits & Präfix L akzeptieren
    SCH->>KV: L akzeptierte Token + Bonus-Token festschreiben
    Note over SCH,TGT: Bitgenau verlustfreie Ausgabe wie bei vollem k=4-Decoding
```

### 5.3 Hardwarebewusste Looped-Beschleunigungs-Engine (`synop-serve::exec::cross_loop`)

`crates/synop-serve/src/exec/cross_loop.rs` (`#![forbid(unsafe_code)]`) kombiniert L2-Residenzplanung, dynamische Halting-Verdichtung, Nachfüllung je Loop-Schritt, diagonales Wavefront-Folding, zyklusausgerichtetes KV-Batching und eine geschlossene Roofline-Schätzung über sieben zusammenwirkende Beschleunigungsachsen hinweg:

```mermaid
flowchart TD
    subgraph MEM["Achsen 1-2: L2-Cache-Residenz & Pinning"]
        L2CAP["1. L0 CUDA-L2-Pinning<br/>L2AccessPolicyWindow<br/>StreamL2PinGuard"]:::copper
        L2PLN["2. LoopedL2ResidencyPlanner<br/>WholeBlock · MicroLoop<br/>oder HBM-Fallback"]:::teal
    end

    subgraph BATCH["Achsen 3-5: Wavefront-Folding, CDB & Verdichtung"]
        CDB["3. ContinuousDepthBatcher<br/>Loop-Schritt-Nachfüllung bei k=0<br/>Keine Pipeline-Blasen"]:::teal
        FOLD["4. LoopFoldPlanner<br/>Kausale Diagonale t+k=d<br/>T*K -> T+K-1 Durchläufe"]:::teal
        HALT["5. DynamicHaltingCompactor<br/>ACT-Halt + Engram-Skip<br/>CrossLoopWave-GEMM"]:::teal
    end

    subgraph SPEC["Achsen 6-7: Zyklusausgerichteter KV & Looped-Spekulation"]
        LCYC["6. LoopCacheCycleBatcher<br/>loop_idx % cycle_period<br/>LastLoop=1 · PerLoop=K"]:::teal
        DLOOP["7. loop_draft x NAVER DLoop<br/>k=1 Eigen-Hidden-Kette<br/>Konfidenzgesteuerte Verifikation"]:::copper
    end

    ROOF["LoopedTpsRooflineEstimator<br/>HBM-Traffic-Speedup · Decode-TPS<br/>Time-to-Solution-Speedup"]:::safe

    L2CAP --> L2PLN
    L2PLN -->|"Pinning- / HBM-Plan"| CDB
    L2PLN -->|"MicroLoop / Folding"| FOLD
    CDB --> HALT
    FOLD --> HALT
    HALT -->|"Zyklusausgerichteter Batch"| LCYC
    HALT -->|"Draft-Breite (4/6/8)"| DLOOP
    LCYC --> ROOF
    DLOOP --> ROOF
```

#### GPU-L2-Residenzprofile & `LoopedL2ResidencyPlanner`

| `GpuL2HardwareProfile`-Voreinstellung | Gesamt-L2 | Max. persistierender L2 | Sicheres Budget ($\min(\text{persisting}, 0.9 \cdot \text{L2})$) | HBM-Bandbreite | L2-Bandbreite |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`h100_sxm()`** (NVIDIA H100 SXM) | `50 MiB` | `38 MiB` | `38 MiB` | `3,350 GB/s` | `12,000 GB/s` |
| **`rtx_4090()`** (NVIDIA RTX 4090) | `72 MiB` | `54 MiB` | `54 MiB` | `1,008 GB/s` | `4,800 GB/s` |
| **`rtx_5090()`** (NVIDIA RTX 5090) | `96 MiB` | `72 MiB` | `72 MiB` | `1,792 GB/s` | `6,500 GB/s` |
| **`rtx_a6000_ada()`** (RTX 6000 Ada) | `96 MiB` | `72 MiB` | `72 MiB` | `960 GB/s` | `5,000 GB/s` |
| **`blackwell_b200()`** (Blackwell B200) | `126 MiB` | `96 MiB` | `96 MiB` | `8,000 GB/s` | `24,000 GB/s` |

Benutzerdefinierte oder zur Laufzeit abgefragte GPUs verwenden `GpuL2HardwareProfile::from_hal_capabilities(&caps, hbm_gbps, l2_gbps)`. Gegeben `(hw, LoopedWorkingSetSpec)`, wählt `LoopedL2ResidencyPlanner::plan`:

1. `LoopedExecutionStrategy::L2PinnedWholeBlock`: Vollständiger quantisierter Kern + aktive Experten passen in `safe_persisting_l2_budget()`; die Durchläufe $2 \dots K$ treffen den L2-SRAM.
2. `LoopedExecutionStrategy::L2PinnedMicroLoop`: 1–2-Schicht-Mikro-Loop-Blöcke werden im L2 gepinnt, sofern `supports_micro_loop == true`.
3. `LoopedExecutionStrategy::HbmBoundCrossLoopAndSelfSpec`: Das Arbeitsvolumen übersteigt den L2; empfiehlt `draft_loops = 1` und `recommended_verify_tokens` (`4`, `6` oder `8` abhängig von `l2_overflow_ratio`).

Der Aufruf `LoopedL2Plan::try_pin_buffer(&ctx, buffer)` überführt einen gepinnten Plan direkt in einen aktiven Schicht-0-`Option<StreamL2PinGuard>`.

#### Komponenten für Scheduling, Verdichtung, Folding & Roofline

- **`DynamicHaltingCompactor` & `CrossLoopBatchScheduler`**: Führen aktive Token an heterogenen Loop-Indizes in einer einzigen GEMM-Welle mit geteilten Gewichten (`CrossLoopWave`) zusammen und werten `HaltDecision::{Continue, HaltedByAct, HaltedByBudget, SkippedByEngram}` aus. Hochkonfidente Engram-N-Gramm-Nachschläge (`engram_confidence >= engram_skip_threshold`) begrenzen `target_loops = min_loops` unmittelbar vor dem Loop-Eintritt.
- **`ContinuousDepthBatcher` (CDB)**: Füllt freigewordene Ausführungs-Slots auf **Loop-Schritt-Granularität** (`step_cdb_wave` → `CdbStepReport`, `CdbStats`) direkt aus `waiting_queue` bei `loop = 0` auf und beseitigt so Pipeline-Blasen auf Iterationsebene, während verbleibende Token in derselben GEMM-Welle auf `loop + 1` vorrücken.
- **`LoopFoldPlanner`**: Plant kausale diagonale Wellenfronten `(token_idx = t, loop_idx = k)` mit $t + k = d$ (optional mit `max_fold_width`), wahrt sowohl die kausale Token-Ordnung $(t - 1, k) < (t, k)$ als auch die Loop-Ordnung $(t, k - 1) < (t, k)$ und reduziert sequenzielle HBM-Gewichtsdurchläufe selbst bei Batchgröße 1 von $T \cdot K$ auf $T + K - 1$.
- **`LoopCacheCycleBatcher`**: Richtet ausstehende `LoopCacheTokenRole::{Draft, Verify}`-Token über `nearest_matching_cycle(loop_idx, cycle_period) = loop_idx % cycle_period` (bzw. `from_recurrent_kv_mode(mode, max_loops)` mit `cycle_period = 1` für `LastLoop` und `K` für `PerLoop`) auf gemeinsam ausgeführte `LoopCacheAlignedBatch`-Durchläufe aus, die einen einzigen HBM-Gewichtslesevorgang teilen.
- **`LoopedTpsRooflineEstimator`**: Geschlossener Hardware-Roofline-Schätzer (`estimate(&LoopedRooflineInput)` → `LoopedRooflineReport`), der `naive_hbm_bytes_per_tok`, `optimized_hbm_bytes_per_tok`, `hbm_traffic_speedup`, `estimated_decode_tps` und `time_to_solution_speedup` über L2-Pinning, Cross-Loop-Batching, Selbstspekulation und latente CoT-Token-Reduktion hinweg berechnet.

---

## 6. Schicht 6: Elastische Tiefendestillation (`synop-framework::distill::depth_distillation`)

Die elastische Tiefendestillation liegt strikt im **Nicht-RL**-Modul `distill::` von Schicht 6 (`crates/synop-framework/src/distill/depth_distillation.rs`) und dient als **24. Live-Trainer** in `synop-framework`, ohne Nicht-RL-Destillation mit `rl::trainers` zu vermischen.

### 6.1 Zeitpläne (`DepthDistillationMode`) & Konfiguration (`DepthDistillationConfig`)

`depth_ladder_schedule(max_loops, mode)` erzeugt kanonische `(student_depth, teacher_depth)`-Paare für $K_{\max} \ge 2$:

- **`DepthDistillationMode::Ladder`** *(Standard)*: Paart `(k, k + 1)` für $k \in \{1, \dots, K_{\max} - 1\}$, sodass jede flachere Tiefe von ihrem unmittelbar tieferen Nachbarn destilliert, während Tiefe $K_{\max}$ gegen einen optionalen eingefrorenen Referenzanker regularisiert wird (`anchor_kl_weight`, Standard `0.05`).
- **`DepthDistillationMode::TopTeacher`**: Paart `(k, K_max)` für jede flachere Tiefe $k \in \{1, \dots, K_{\max} - 1\}$.

Standard-`DepthDistillationConfig`: `max_loops = 4`, `temperature = 1.0`, `mode = Ladder`, `divergence = OpdDivergenceKind::ForwardKl` (unterstützt außerdem `ReverseKl`, `GeneralizedJsd { beta }` und `SkewKl { alpha }`), `kl_weight = 1.0`, `ce_weight = 0.0`, `anchor_kl_weight = 0.05`.

### 6.2 Exakte `f64`-Zielfunktion, Gradienten & `loop_draft`-Akzeptanzmetrik

Für Student-Logits $z_S$, eingefrorene Teacher-Logits $z_T$, optionale eingefrorene Anker-Logits $z_A$, ein optionales Ground-Truth-Token $y$ und eine Temperatur $T > 0$ berechnet `depth_distillation_step` exakte `f64`-Verluste sowie analytische Gradienten $\partial \mathcal{L}_{\text{total}} / \partial z_S$:

$$\mathcal{L}_{\text{total}} = w_{\text{kl}} \cdot T^2 \, D\!\left(p_T^{(T)},\, p_S^{(T)}\right) + w_{\text{ce}} \left(-\ln p_S^{(1)}(y)\right) + w_{\text{anc}} \, \mathrm{KL}\!\left(p_A^{(1)} \,\|\, p_S^{(1)}\right)$$

Neben dem Verlust und `d_student_logits` meldet jeder `DepthDistillationStepOutput` die exakte theoretische 1-Token-Akzeptanzwahrscheinlichkeit für selbstspekulatives `loop_draft`:

$$p_{\text{accept}} = \sum_{v} \min\!\left(p_T^{(1)}(v),\, p_S^{(1)}(v)\right) = 1 - \frac{1}{2}\sum_{v}\left|p_T^{(1)}(v) - p_S^{(1)}(v)\right| \in [0, 1]$$

`DepthDistillationTrainer::step_multi_depth` wertet alle $K_{\max} - 1$ Paare mit Stop-Gradient auf den Teacher-Tiefen sowie Anker-/CE-Regularisierung auf Tiefe $K_{\max}$ aus, liefert `DepthDistillationBatchReport` (`per_depth_grads`, `mean_self_spec_accept_prob`, `top1_match_rate`, `depth_distill/*`-Metriken) zurück und aktualisiert laufende Akkumulatoren für `per_depth_mean_kl()` und `per_depth_mean_accept_prob()`.

---

## 7. Externe Plattform `SynOP-Serve`: NVIDIA Nemotron Dory 2.0 (`dory2`)

Im Einklang mit der Architekturgrenze `INV-5` von SynOP befinden sich modellspezifische Serving-Engines außerhalb von `SynOP/crates/` im eigenständigen **`SynOP-Serve`** (`synop-llm-serve`) und konsumieren die oben beschriebenen modellagnostischen Primitive:

```mermaid
flowchart LR
    IN["14 Eingabeschichten<br/>Embed + Hybrid-Präfix<br/>H=3072 · I=12288"]:::slate
    COND["Dory2LoopConditioner<br/>Loop k=1..K (cond=256)<br/>Dory2LoopSeam + AdaLN"]:::copper

    subgraph CORE["24 geteilte rekurrente Kernschichten (x K Durchläufe)"]
        GDP["Gated DeltaProduct<br/>Conv1d -> GDP (n_h=3)<br/>allow_neg_eigval=true"]:::teal
        GQA["FullAttention (NoPE GQA)<br/>Hq=24 · Hkv=8 · D=128<br/>ComposableKvCache"]:::teal
        MLP["Squared-ReLU-MLP<br/>down(relu(up(x))^2)<br/>AdaLN-moduliert"]:::teal
    end

    UPD["Adaptive-Delta-StateUpdate<br/>Dory2StateUpdate-Naht<br/>Wiederholung K=4 (oder ACT-Halt)"]:::copper
    KV["RecurrentKvCacheMode<br/>PerLoop O(K) vs.<br/>LastLoop O(1) Rewind"]:::safe
    OUT["14 Ausgabeschichten<br/>Finale Norm + LM-Head<br/>Vocab = 131,072"]:::slate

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

- **Architektur (`dory2` / `Dory2ForCausalLM`, offizielles 4B-Layout)**: Drei sequenzielle Abschnitte mit gemeinsamem flachem Schichtindex — **14 Eingabeschichten**, **24 geteilte rekurrente Schichten** (`n_recurrent_loops = 4`, konditioniert über `Dory2LoopConditioner`, `Dory2AdaLn`, `Dory2LoopSeam` und `Dory2StateUpdate` auf Basis von `adaln_rmsnorm` + `adaptive_delta_state_update`) sowie **14 Ausgabeschichten** (`vocab = 131,072`, `H = 3072`, `I = 12,288`, `cond_dim = 256`).
- **Hybrider Schichtmix (`Dory2LayerKind`)**:
  - `LinearAttention`: Lineares Gated-DeltaProduct-(GDP-)RNN (`causal_conv1d_silu` Kernel 4 → `gated_deltaproduct_recurrence` mit $n_h = 3$, `allow_neg_eigval = true`, `H_k = 8`, `H_v = 96`, `D_k = 64`, `D_v = 32` → `rmsnorm_gated`).
  - `FullAttention`: Grouped-Query Attention (Standard NoPE, optional RoPE, `H_q = 24`, `H_kv = 8`, `D = 128`) über alle `ComposableKvCache`-Modi und Codecs hinweg.
  - `Mlp`: Eigenständiges Squared-ReLU-MLP (`down_proj(relu(up_proj(x))^2)`).
- **Serving-Beschleunigung**: Unterstützt sowohl `RecurrentKvCacheMode::PerLoop` als auch `RecurrentKvCacheMode::LastLoop` (setzt rekurrenten Zwischen-KV über `ComposableKvCache::rewind_layer_sequence` zurück und stellt Vor-Schritt-GDP-Snapshots wieder her, sodass nur der letzte Durchlauf festgeschrieben wird), bitgenau verlustfreies selbstspekulatives Decoding aus einem Checkpoint (`loop_draft` × NAVER `DLoop`) sowie Scheduling per CDB, LoopFold und L2-Pinning.

---

## 8. End-to-End-Ausführungsfluss & polyglotte 7-Sprachen-Parität

```mermaid
sequenceDiagram
    autonumber
    participant HAL as L0 synop-hal
    participant CMP as L1 synop-compute
    participant NN as L3 DLoop-Drafter
    participant SRV as L5 synop-serve
    participant DST as L6 DepthDistill

    HAL->>CMP: StreamL2PinGuard pinnt rekurrente Kerngewichte
    SRV->>CMP: CDB-/LoopFold-Welle -> GDP + AdaLN + Adaptive-Delta
    CMP-->>NN: Hidden-States & DraftProposal.final_hidden
    NN->>NN: dloop_stage_confidence >= tau -> Stufe s+1 verketten
    NN-->>SRV: DLoopLoopedProposal -> Verifikation & LastLoop-Rewind
    SRV-->>DST: Multi-Depth-Logits (Tiefen 1..K_max)
    DST-->>HAL: d_student_logits & self_spec_accept_prob
```

| Sprache | L1 Hybrid-Loop-Compute (`GDP` / `AdaLN` / `Adaptive-Delta`) | L3/L5 `DLoop` & rekurrente KV-Richtlinie | L6 Elastische Tiefendestillation |
| :--- | :--- | :--- | :--- |
| **Rust** | `synop_compute::{gated_deltaproduct_recurrence, adaln_rmsnorm, adaptive_delta_state_update}` | `synop_nn::{DLoopSpeculativeDrafter, dloop_stage_confidence, compute_dloop_loop_aware_loss}`, `synop_serve::{RecurrentKvCacheMode, LoopedL2ResidencyPlanner, ContinuousDepthBatcher, LoopFoldPlanner, LoopCacheCycleBatcher, LoopedTpsRooflineEstimator}` | `synop_framework::distill::{DepthDistillationTrainer, DepthDistillationConfig, DepthDistillationMode, depth_distillation_step, depth_ladder_schedule}` |
| **Python** *(ohne NumPy)* | `synop.compute.{gated_deltaproduct_recurrence, adaln_rmsnorm, adaptive_delta_state_update}` | `synop.nn.dloop_stage_confidence`, `synop.serve.recurrent_kv_effective_slots` | `synop.distill.depth_distillation_step` |
| **TypeScript** *(Node-API v9)* | `compute.{gatedDeltaProductRecurrence, adalnRmsnorm, adaptiveDeltaStateUpdate}` | `nn.dloopStageConfidence`, `serve.recurrentKvEffectiveSlots` | `framework.depthDistillationStep` |
| **C99** (`synop_c_*.h`) | `synop_compute_gated_deltaproduct_recurrence`, `synop_compute_adaln_rmsnorm`, `synop_compute_adaptive_delta_state_update` | `synop_nn_dloop_stage_confidence`, `synop_serve_recurrent_kv_effective_slots` | `synop_distill_depth_step` (`SynopDepthDistillationResult`) |
| **C++20** (`synop/*.hpp`) | `synop::compute::{gated_deltaproduct_recurrence, adaln_rmsnorm, adaptive_delta_state_update}` | `synop::nn::dloop_stage_confidence`, `synop::serve::recurrent_kv_effective_slots` | `synop::rl::depth_distillation_step` |
| **C# / .NET 8** | `Compute.{GatedDeltaProductRecurrence, AdaLnRmsNorm, AdaptiveDeltaStateUpdate}` | `Nn.DLoopStageConfidence`, `Serve.RecurrentKvEffectiveSlots` | `Rl.DistillDepthStep` |
| **Java 23** *(Panama FFM)* | `Compute.{gatedDeltaProductRecurrence, adalnRmsnorm, adaptiveDeltaStateUpdate}` | `Nn.dloopStageConfidence`, `Serve.recurrentKvEffectiveSlots` | `Rl.distillDepthStep` |
| **Go 1.22+** *(cgo, 101 C99-Symbole)* | `synop.{GatedDeltaProductRecurrence, AdalnRmsnorm, AdaptiveDeltaStateUpdate}` | `synop.DLoopStageConfidence`, `synop.RecurrentKvEffectiveSlots` | `synop.DepthDistillationStep` |

:::details C99-ABI Fixed-Layout-POD, Funktionen & Enum-Tag-Konstanten
| Symbol / Konstante | Exakte Größe / Wert | Header | Semantik |
| :--- | :---: | :--- | :--- |
| `SynopDepthDistillationResult` | `56 B` (`align 8`) | `synop_c_rl.h` | `kl_loss`, `ce_loss`, `anchor_kl_loss`, `total_loss`, `self_spec_accept_prob`, `student_depth`, `teacher_depth`, `teacher_student_top1_match`, `_pad[7]` |
| `SYNOP_NN_DLOOP_*` | `0..2` (`SUM_LOG_PROB`, `MEAN_LOG_PROB`, `PRODUCT_PROB`) | `synop_c_nn.h` | `uint32_t`-Metrik-Tag für `synop_nn_dloop_stage_confidence` |
| `SYNOP_SERVE_RECURRENT_KV_*` | `0..1` (`PER_LOOP`, `LAST_LOOP`) | `synop_c_serve.h` | `uint32_t`-Modus-Tag für `synop_serve_recurrent_kv_effective_slots` |
| `SYNOP_DISTILL_MODE_*` | `0..1` (`LADDER`, `TOP_TEACHER`) | `synop_c_rl.h` | `uint32_t`-Tiefenpaarungs-Modus für `synop_distill_depth_step` |
| `SYNOP_DISTILL_DIV_*` | `0..3` (`FORWARD_KL`, `REVERSE_KL`, `JENSEN_SHANNON`, `SKEW_KL`) | `synop_c_rl.h` | `uint32_t`-Divergenz-Tag für `synop_distill_depth_step` |
| `synop_compute_gated_deltaproduct_recurrence` | C99-Funktion | `synop_c_compute.h` | Householder-GDP-Rekurrenz (`allow_neg_eigval`-Flag + In-Place-`state_inout`) |
| `synop_compute_adaln_rmsnorm` | C99-Funktion | `synop_c_compute.h` | AdaLN-modulierte RMSNorm mit broadcastbarem `scale` / `shift` |
| `synop_compute_adaptive_delta_state_update` | C99-Funktion | `synop_c_compute.h` | Gesteuerte Adaptive-Delta-Zustandsinterpolation an Loop-Übergängen |
| `synop_nn_dloop_stage_confidence` | C99-Funktion | `synop_c_nn.h` | Exakter `f64`-akkumulierter DLoop-Stufen-Konfidenzscore |
| `synop_serve_recurrent_kv_effective_slots` | C99-Funktion | `synop_c_serve.h` | Löst KV-Slots für `PerLoop` (`max_loops`) vs. `LastLoop` (`1`) auf |
| `synop_distill_depth_step` | C99-Funktion | `synop_c_rl.h` | Destillationsverlust, `d_student_logits` und `self_spec_accept_prob` für ein einzelnes `(student_depth, teacher_depth)`-Paar |
:::

---

**Verwandte Leitfäden**: [03 — Kern-Stack: HAL, Compute, NN & Domänen](../guides/03-core-stack-compute-nn-domains.md) · [04 — Modelle & Hochdurchsatz-Serving](../guides/04-models-and-serving.md) · [05 — Universelles RL & Post-Training](../guides/05-universal-rl-and-post-training.md) · [08 — Polyglotte Interop & Engines](../guides/08-polyglot-interop-and-engines.md) · [Kalibrierte System-1-Entscheidungen & RLCD](../concepts/calibrated-decisions-and-rlcd.md)
