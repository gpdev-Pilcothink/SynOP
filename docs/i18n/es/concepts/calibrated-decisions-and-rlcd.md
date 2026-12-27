# Decisiones calibradas del Sistema 1 y RLCD (`synop-serve::exec::decision` y `synop-framework::rl::calibrated_decision`)

:::tldr
- **Problema que resuelve** | La cadena de pensamiento (*chain-of-thought*) autorregresiva de texto libre impone un coste de verbalización multitoken en clasificación, enrutamiento, compuertas de seguridad y puntuación por rúbrica, además de producir confianza verbal sin calibrar.
- **Diseño unificado** | La Capa 5 (`synop-serve::exec::decision`) evalúa rutas libres de prefijos en `CandidateSuffixTrie`, primitivas tipadas `DecisionPrimitive`, calibración estadística exacta (`ECE`, `MCE`, `Brier`, `NLL`, `TemperatureScaler` mediante Newton-Raphson amortiguado) y compuertas `EscalationPolicy`; la Capa 6 (`synop-framework::rl::calibrated_decision`) entrena políticas directamente con reglas de puntuación estrictamente propias (`ProperScoringRule`), márgenes *listwise* suaves (`TreeListwiseMarginLoss`), anclaje `KL(p_θ || p_ref)` con referencia congelada y retropropagación exacta por arista de trie (`tree_path_calibrated_step`).
- **Alcance y paridad** | 100% agnóstico al modelo (`INV-5`: cero importaciones de entrenamiento en la Capa 5 y cero supuestos sobre familias de modelos en ambas capas) con FFI C99 (`synop_c_serve.h`, `synop_c_rl.h`) y enlaces para 7 lenguajes (**Rust · Python · TypeScript · C99/C++20 · C# · Java 23 · Go**).
:::

---

## 1. Decisiones calibradas del Sistema 1 frente al coste de verbalización autorregresiva

Cuando un runtime de serving necesita un veredicto acotado —aprobado/rechazado binario, selección de herramienta o ruta entre $K$ opciones, o calificación ordinal mediante rúbrica—, generar una explicación libre en lenguaje natural conlleva tres costes:

1. **Latencia de decodificación secuencial**: La generación autorregresiva ejecuta $O(L_{\text{out}})$ pasos *forward* en serie limitados por el ancho de banda de memoria antes de emitir el token final de respuesta.
2. **Fragilidad de análisis sintáctico**: Los controladores posteriores deben extraer veredictos estructurados a partir de cadenas de texto sin restricciones.
3. **Confianza sin calibrar**: Las expresiones de confianza autodeclaradas (por ejemplo, `"90% seguro"`) están débilmente acopladas a las verosimilitudes reales de secuencia e incumplen habitualmente las cotas de error de predicción selectiva.

SynOP separa las **decisiones calibradas del Sistema 1**, rápidas, de la **deliberación del Sistema 2**, costosa:

```mermaid
flowchart LR
    CTX["Logits de contexto / KV de prefijo"]:::copper
    TRIE["CandidateSuffixTrie<br/>Trie arena libre de prefijos"]:::teal
    PRIM["DecisionPrimitive<br/>Binary · Choice · OrdinalScore"]:::teal
    TEMP["TemperatureScaler<br/>u = ln(T) Newton-Raphson"]:::copper
    GATE["EscalationPolicy<br/>Confianza · Margen · Entropía"]:::slate
    S1["FastAccept (Sistema 1)<br/>Veredicto con 0 pasos extra"]:::teal
    S2["EscalateSystem2<br/>Deliberación completa / CoT"]:::copper

    CTX --> TRIE --> PRIM --> TEMP --> GATE
    GATE -->|"todas las cotas superadas"| S1
    GATE -->|"alguna cota incumplida"| S2
```

:::compare
@col a Verbalización autorregresiva (Sistema 2 siempre)
- Decodifica $L_{\text{out}}$ tokens de forma secuencial para cada solicitud, con independencia de la dificultad del problema.
- Produce texto libre sin normalizar que requiere análisis posterior mediante expresiones regulares o JSON.
- No puede optimizar directamente la calibración de probabilidades de los candidatos sin modelos de recompensa externos.

@col b Sistema 1 no autorregresivo + escalado selectivo
- **Candidatos de un solo token**: puntúa los $K$ candidatos en **$O(1)$ con cero pasos extra de decodificación** directamente desde el vector de logits al final del contexto.
- **Candidatos multitoken**: comparte cada arista de prefijo común una sola vez en un trie en arena libre de prefijos.
- Enruta las decisiones con confianza suficiente por `FastAccept` y reserva el cómputo del Sistema 2 estrictamente para los casos `EscalateSystem2`.
:::

---

## 2. `CandidateSuffixTrie` libre de prefijos en la Capa 5

`CandidateSuffixTrie` (`crates/synop-serve/src/exec/decision.rs`) compila $K$ secuencias candidatas de tokens $\{c_1, \dots, c_K\}$ en un trie compacto asignado en arena (`Vec<TrieNode>`, con raíz en el índice `0`), garantizando que cada candidato termine en una hoja mutuamente excluyente:

- **Construcción estricta (`from_candidates`)**: Rechaza listas de candidatos vacías, secuencias de tokens vacías, secuencias duplicadas y solapamientos de prefijo estricto.
- **Desambiguación con EOS (`from_candidates_with_eos`)**: Detecta en $O(\sum_k |c_k|)$ cualquier candidato que sea prefijo estricto de otro y añade `eos_token_id` al final para que cada candidato ocupe una hoja disjunta.
- **Ruta rápida de un solo token con cero pasos extra (`is_single_token_all` / `score_single_token_logits`)**: Cuando `max_depth() == 1`, calcula las log-verosimilitudes exactas sobre todo el vocabulario en `f64`:
  $$\ell_k = \log P_{\text{vocab}}(t_k \mid \text{ctx}) = z_{t_k} - \operatorname{logsumexp}_{v \in V}(z_v)$$
  seguidas de la normalización de candidatos escalada por temperatura $p_k = \operatorname{softmax}_k(\ell_k / T)$.
- **Factorización multitoken con prefijo compartido (`score_trie_log_probs`)**: Consulta `node_log_probs(parent_idx, token_id)` **como máximo una vez por arista del trie** (`unique_prefix_paths` / `internal_prefix_nodes` enumeran los prefijos internos mínimos distintos de la raíz en orden BFS) y acumula las sumas exactas desde la raíz hasta cada hoja:
  $$\ell_k = \log P(c_k \mid \text{ctx}) = \sum_{d=1}^{|c_k|} \log P\!\left(c_{k,d} \mid \text{ctx},\, c_{k,<d}\right)$$
  Cada `CandidateScoreVector` de salida informa `probabilities`, `log_probabilities`, `raw_log_likelihoods`, `best_index`, `confidence` ($\max_k p_k$), `margin` ($p_{(1)} - p_{(2)}$), la entropía de Shannon `entropy` ($H(p) = -\sum_k p_k \ln p_k$) y `normalized_entropy` ($H(p) / \ln K \in [0, 1]$).

---

## 3. Primitivas tipadas `DecisionPrimitive` y `DecisionRuntime`

La Capa 5 enlaza los tries de candidatos con esquemas de decisión fuertemente tipados (`DecisionPrimitive`) que producen variantes estructuradas de `DecisionOutput`:

| Variante de primitiva | Entradas del esquema | Salida estructurada (`DecisionOutput`) | Estadísticas clave |
| :--- | :--- | :--- | :--- |
| **`Binary`** | `positive_label`, `negative_label`, `positive_tokens`, `negative_tokens` | `BinaryDecision` | `p_positive`, `p_negative`, `verdict` (`p_positive >= p_negative`), `chosen_label`, `confidence`, `margin`, `entropy`, `normalized_entropy` |
| **`Choice`** | `labels` ($K \ge 2$), `candidate_tokens` | `ChoiceDecision` | `best_index`, `best_label`, `probabilities`, `confidence`, `margin`, `entropy`, `normalized_entropy` |
| **`OrdinalScore`** | `levels: Vec<f64>` ($K \ge 2$, finitos), `labels`, `candidate_tokens` | `OrdinalScoreDecision` | `level_probabilities`, `best_level`, `expected_score`, `score_variance`, `score_std`, además de `confidence`, `margin`, `entropy` |

Para `OrdinalScore`, el valor esperado, la varianza y la desviación estándar de dispersión se calculan directamente a partir de la distribución calibrada de niveles:

$$\mathbb{E}[L] = \sum_{k=1}^{K} \ell_k \, p_k, \qquad \operatorname{Var}(L) = \sum_{k=1}^{K} p_k \left(\ell_k - \mathbb{E}[L]\right)^2, \qquad \sigma_L = \sqrt{\operatorname{Var}(L)}$$

`DecisionRuntime` compone `TemperatureScaler`, `EscalationPolicy` y la telemetría atómica sin bloqueos `DecisionGateTelemetry` (`total_decisions`, `fast_accepted`, `escalated`, `fast_accept_rate`, `escalation_rate`) detrás de tres puntos de entrada: `evaluate_single_token`, `evaluate_trie` y `evaluate_log_scores`.

---

## 4. Calibración estadística y `TemperatureScaler` con Newton-Raphson amortiguado

### Métricas exactas de calibración multiclase (`compute_calibration_metrics`)

Dados unos vectores de probabilidad de validación $\{p_i\}_{i=1}^N$ y sus etiquetas reales $\{y_i\}_{i=1}^N$ particionados en $M$ intervalos (*bins*) de confianza de igual anchura $B_b = [b/M, (b+1)/M)$ (con el último intervalo cerrado en $1.0$):

$$\operatorname{ECE} = \sum_{b=1}^{M} \frac{|B_b|}{N} \left|\operatorname{acc}(B_b) - \operatorname{conf}(B_b)\right|, \qquad \operatorname{MCE} = \max_{b:\, |B_b| > 0} \left|\operatorname{acc}(B_b) - \operatorname{conf}(B_b)\right|$$

$$\operatorname{Brier} = \frac{1}{N} \sum_{i=1}^{N} \sum_{k=1}^{K} \left(p_{i,k} - \mathbf{1}[k = y_i]\right)^2, \qquad \operatorname{NLL} = -\frac{1}{N} \sum_{i=1}^{N} \ln\!\left(\max(p_{i,y_i},\, 10^{-15})\right)$$

### Escalado de temperatura con Newton-Raphson amortiguado sobre $u = \ln T$

`TemperatureScaler::fit_from_logits` optimiza la temperatura positiva $T = e^u$ (de forma equivalente, la temperatura inversa $\beta = e^{-u}$, acotada a $u \in [-10, 10]$) para minimizar la NLL exacta del lote:

$$\mathcal{L}(u) = \frac{1}{N} \sum_{i=1}^{N} \left(-\beta z_{i,y_i} + \operatorname{logsumexp}_k(\beta z_{i,k})\right)$$

Mediante derivadas analíticas respecto de $u$ (con $p_{i,k} = \operatorname{softmax}_k(\beta z_{i,k})$ y la variable aleatoria $Z_i \sim p_i$):

$$g(u) = \frac{d\mathcal{L}}{du} = \frac{1}{N} \sum_{i=1}^{N} \beta \left(z_{i,y_i} - \mathbb{E}_{p_i}[Z_i]\right), \qquad F(u) = \frac{\beta^2}{N} \sum_{i=1}^{N} \operatorname{Var}_{p_i}(Z_i), \qquad H(u) = \frac{d^2\mathcal{L}}{du^2} = F(u) - g(u)$$

En cada iteración, el optimizador aplica una salvaguarda de curvatura definida positiva ($\kappa = H(u)$ si $H(u) > 10^{-8}$, o en caso contrario $\max(F(u), 10^{-6})$), acota el paso de Newton $\Delta u = \operatorname{clamp}(-g/\kappa, -4, 4)$ y realiza búsqueda lineal con retroceso de Armijo ($c_1 = 10^{-4}$) hasta que $|g(u)| \le 10^{-10}$ o $|\Delta u| < 10^{-13}$.

---

## 5. `EscalationPolicy` acotada por confianza

`EscalationPolicy::evaluate` comprueba cuatro criterios ortogonales de incertidumbre frente a un `DecisionOutput` calibrado:

| Campo de umbral | Valor por defecto | Variante de incumplimiento (`EscalationReason`) | Bit de bandera C99 (`synop_c_serve.h`) |
| :--- | :---: | :--- | :--- |
| `min_confidence` | `0.70` | `LowConfidence` ($\max_k p_k < \tau_{\text{conf}}$) | `SYNOP_SERVE_ESCALATE_LOW_CONFIDENCE` (`1 << 0`) |
| `min_margin` | `0.15` | `NarrowMargin` ($p_{(1)} - p_{(2)} < \tau_{\text{margin}}$) | `SYNOP_SERVE_ESCALATE_NARROW_MARGIN` (`1 << 1`) |
| `max_normalized_entropy` | `0.65` | `HighEntropy` ($H(p)/\ln K > \tau_{H}$) | `SYNOP_SERVE_ESCALATE_HIGH_ENTROPY` (`1 << 2`) |
| `max_ordinal_std` | `None` | `HighOrdinalDispersion` ($\sigma_L > \tau_{\sigma}$, solo ordinal) | `SYNOP_SERVE_ESCALATE_HIGH_ORDINAL_DISPERSION` (`1 << 3`) |

Cuando no se incumple ningún criterio, la compuerta emite `EscalationDecision::FastAccept`; en caso contrario, emite `EscalationDecision::EscalateSystem2` adjuntando todos los motivos incumplidos para el enrutamiento posterior y la telemetría.

---

## 6. RLCD en la Capa 6: reglas de puntuación propias, KL de referencia y retropropagación en trie

La Capa 6 (`crates/synop-framework/src/rl/calibrated_decision.rs`) entrena políticas de decisión calibradas directamente sobre probabilidades de candidatos escaladas por temperatura $p = \operatorname{softmax}(s / \tau)$, tanto para objetivos duros (`DecisionTarget::Hard(y)`) como para objetivos suaves en el símplex (`DecisionTarget::Soft(q)`, donde $q \in \Delta^{K-1}$).

### Reglas de puntuación estrictamente propias (`ProperScoringRule`)

| Variante | Fórmula | Propiedad de gradiente exacto |
| :--- | :--- | :--- |
| **`LogScore`** | $\mathcal{L}_{\text{log}} = -\sum_k q_k \ln p_k$ | $\partial \mathcal{L} / \partial u_i = (\sum_k q_k) p_i - q_i$ |
| **`BrierScore`** *(por defecto)* | $\mathcal{L}_{\text{brier}} = \sum_k (p_k - q_k)^2$ | Acotada en $[0, 2]$; retropropagación exacta por el jacobiano del softmax $J_p^\top (2(p - q))$ |
| **`SphericalScore`** | $\mathcal{L}_{\text{sph}} = 1 - \frac{\langle q, p \rangle}{\|p\|_2}$ | Puntuación coseno normalizada por escala con retropropagación exacta por el jacobiano del softmax |
| **`CalibratedHybrid`** | $w_{\text{log}} \mathcal{L}_{\text{log}} + w_{\text{brier}} \mathcal{L}_{\text{brier}} + w_{\text{sph}} \mathcal{L}_{\text{sph}} + w_m \mathcal{L}_{\text{margin}}$ | Combina calibración propia con separación *listwise* suave |

### Margen *listwise* suave (`TreeListwiseMarginLoss`) y anclaje KL de referencia congelada

Para la clase objetivo $y$ entre $K \ge 2$ candidatos, sea $M_{-y} = \operatorname{logsumexp}_{k \neq y}(u_k)$ donde $u_k = s_k / \tau$:

$$\mathcal{L}_{\text{margin}}(u, y) = \operatorname{softplus}\!\left(m + M_{-y} - u_y\right) = \ln\!\left(1 + \exp(m + M_{-y} - u_y)\right)$$

Para objetivos suaves $q$, la pérdida evalúa $\sum_{y: q_y > 0} q_y \mathcal{L}_{\text{margin}}(u, y)$.

Cuando se proporcionan puntuaciones opcionales de referencia congelada $r$ junto con `kl_coef` ($\beta_{\text{KL}} \ge 0$), tanto las puntuaciones de la política como las de referencia comparten la temperatura $\tau$, de modo que $\mathrm{KL}(p_\theta \| p_{\text{ref}}) = 0$ idénticamente siempre que $s = r + c\mathbf{1}$:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{scoring}} + \beta_{\text{KL}} \sum_{k=1}^{K} p_k \left(\ln p_k - \ln p_{\text{ref},k}\right), \qquad \frac{\partial \mathrm{KL}}{\partial u_j} = p_j \left((\ln p_j - \ln p_{\text{ref},j}) - \mathrm{KL}(p_\theta \| p_{\text{ref}})\right)$$

### Retropropagación exacta por arista del trie (`tree_path_calibrated_step`)

Para candidatos multitoken que comparten aristas de trie $e$ con log-probabilidades de arista $z_e$:

$$s_k = \sum_{e \in \operatorname{path}(k)} z_e \quad\Longrightarrow\quad \frac{\partial \mathcal{L}_{\text{total}}}{\partial z_e} = \sum_{k:\, e \in \operatorname{path}(k)} \frac{\partial \mathcal{L}_{\text{total}}}{\partial s_k}$$

Dado que cada componente de la pérdida es invariante frente a desplazamientos constantes $s \mapsto s + c\mathbf{1}$, se cumple $\sum_{k=1}^K \frac{\partial \mathcal{L}_{\text{total}}}{\partial s_k} = 0$, por lo que cualquier arista de prefijo raíz compartida por los $K$ candidatos recibe automáticamente un gradiente exacto de `0.0`.

### Recompensa RL acotada estrictamente propia (`rlcd_reward_from_outcome`)

Para entrenadores de rollouts RLVR/RLCD *on-policy* (`GrpoTrainer`, `AgenticGrpoTrainer`), `rlcd_reward_from_outcome(probs, target_class, rule)` transforma probabilidades en recompensas estrictamente propias acotadas en $[0, 1]$ cuyo valor esperado bajo la distribución verdadera $q^*$ se maximiza únicamente en $p = q^*$:

- `LogScore`: $1 + \ln(\max(p_y, 10^{-12})) / (-\ln 10^{-12})$
- `BrierScore`: $1 - \frac{1}{2}\sum_k (p_k - \mathbf{1}[k = y])^2$
- `SphericalScore`: $p_y / \|p\|_2$
- `CalibratedHybrid`: promedio convexo normalizado por pesos de los términos propios (excluyendo el margen para preservar el carácter estrictamente propio).

---

## 7. Flujo extremo a extremo y matriz de invocación políglota en 7 lenguajes

```mermaid
sequenceDiagram
    autonumber
    participant Model as Logits de política / serving
    participant L5 as Capa 5 DecisionRuntime
    participant Gate as EscalationPolicy
    participant L6 as Capa 6 Objetivo RLCD

    Model->>L5: Logits de contexto o log-probs de aristas del trie
    L5->>L5: CandidateSuffixTrie + TemperatureScaler
    L5->>Gate: DecisionOutput (probs, margin, entropy)
    Gate-->>Model: FastAccept o EscalateSystem2
    Model->>L6: candidate_scores, ref_scores, target
    L6-->>Model: total_loss, d_logits / d_edge_log_probs, rlcd_reward
```

| Lenguaje | Puntuación y calibración de decisiones (Capa 5) | Compuerta de escalado (Capa 5) | Pérdida y recompensa RLCD (Capa 6) |
| :--- | :--- | :--- | :--- |
| **Rust** | `synop_serve::{CandidateSuffixTrie, DecisionPrimitive, DecisionRuntime, compute_calibration_metrics, TemperatureScaler::fit_from_logits}` | `EscalationPolicy::evaluate`, `DecisionGateTelemetry` | `synop_framework::{calibrated_decision_loss, tree_path_calibrated_step, rlcd_reward_from_outcome, evaluate_calibrated_batch}` |
| **Python** | `synop.serve.score_decision_candidates`, `compute_calibration_metrics`, `fit_temperature_newton` | `synop.serve.evaluate_escalation_gate` | `synop.rl.calibrated_decision_loss`, `synop.rl.rlcd_reward` |
| **TypeScript** | `serve.scoreDecisionCandidates`, `serve.computeCalibrationMetrics`, `serve.fitTemperatureNewton` | `serve.evaluateEscalationGate` | `rl.calibratedDecisionLoss`, `rl.rlcdReward` |
| **C99** (`synop_c_*.h`) | `synop_serve_score_decision_candidates`, `synop_serve_compute_calibration_metrics`, `synop_serve_fit_temperature_newton` | `synop_serve_evaluate_escalation_gate` | `synop_rl_calibrated_decision_loss`, `synop_rl_rlcd_reward` |
| **C++20** (`synop/*.hpp`) | `synop::serve::score_decision_candidates`, `compute_calibration_metrics`, `fit_temperature_newton` | `synop::serve::evaluate_escalation_gate` | `synop::rl::calibrated_decision_loss`, `synop::rl::rlcd_reward` |
| **C# / Unity** | P/Invoke sobre `synop_c_serve.h` (`SynopServeCalibrationMetrics`, `SynopServeDecisionSummary`) | P/Invoke sobre `synop_serve_evaluate_escalation_gate` (`SynopServeEscalationResult`) | P/Invoke sobre `synop_c_rl.h` (`SynopRlCalibratedLossResult`) |
| **Java 23 / KMP** | Panama FFM `MethodHandle` sobre `synop_c_serve.h` (`StructLayout` verificado) | Panama FFM sobre `synop_serve_evaluate_escalation_gate` | Panama FFM sobre `synop_c_rl.h` (`SynopRlCalibratedLossResult`) |
| **Go (cgo)** | `synop.ScoreDecisionCandidates`, `synop.ComputeCalibrationMetrics`, `synop.FitTemperatureNewton` | `synop.EvaluateEscalationGate` | `synop.CalibratedDecisionLoss`, `synop.RlcdReward` |

:::details PODs de disposición fija en ABI C99 y constantes de reglas
| Símbolo / Constante | Tamaño exacto / Valor | Cabecera | Campos / Semántica |
| :--- | :---: | :--- | :--- |
| `SynopServeCalibrationMetrics` | `56 B` (`align 8`) | `synop_c_serve.h` | `sample_count`, `accuracy`, `mean_confidence`, `ece`, `mce`, `brier_score`, `nll` |
| `SynopServeDecisionSummary` | `48 B` (`align 8`) | `synop_c_serve.h` | `best_index`, `confidence`, `margin`, `entropy`, `normalized_entropy`, `expected_score` |
| `SynopServeEscalationResult` | `32 B` (`align 8`) | `synop_c_serve.h` | `fast_accepted`, `reason_bits`, `_pad[6]`, `confidence`, `margin`, `normalized_entropy` |
| `SynopRlCalibratedLossResult` | `80 B` (`align 8`) | `synop_c_rl.h` | `total_loss`, `scoring_loss`, `nll`, `brier`, `spherical`, `margin_loss`, `kl_anchor`, `confidence`, `predicted_class`, `is_correct`, `_pad0[7]` |
| `SYNOP_RL_SCORING_*` | `0..3` (`LOG`, `BRIER`, `SPHERICAL`, `HYBRID`) | `synop_c_rl.h` | Etiqueta de regla `uint32_t` pasada a `synop_rl_calibrated_decision_loss` y `synop_rl_rlcd_reward` |
| `SYNOP_SERVE_ESCALATE_*` | `1<<0 .. 1<<3` | `synop_c_serve.h` | Banderas de máscara de bits rellenadas en `SynopServeEscalationResult.reason_bits` |
:::

---

**Guías relacionadas**: [04 — Modelos y serving de alto rendimiento](../guides/04-models-and-serving.md) · [05 — RL universal y post-entrenamiento](../guides/05-universal-rl-and-post-training.md) · [08 — Interoperabilidad políglota y motores](../guides/08-polyglot-interop-and-engines.md)
