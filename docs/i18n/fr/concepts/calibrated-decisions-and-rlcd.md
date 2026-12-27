# Décisions calibrées Système-1 & RLCD (`synop-serve::exec::decision` & `synop-framework::rl::calibrated_decision`)

:::tldr
- **Problème résolu** | La chaîne de pensée autorégressive en texte libre impose une taxe de verbalisation multi-jetons sur la classification, le routage, le filtrage de sûreté et la notation par grille d'évaluation, tout en produisant une confiance verbale non calibrée.
- **Conception unifiée** | La Couche 5 (`synop-serve::exec::decision`) évalue les chemins d'un `CandidateSuffixTrie` sans préfixe, les primitives typées `DecisionPrimitive`, la calibration statistique exacte (`ECE`, `MCE`, `Brier`, `NLL`, `TemperatureScaler` par Newton-Raphson amorti) et le filtrage par `EscalationPolicy` ; la Couche 6 (`synop-framework::rl::calibrated_decision`) entraîne directement les politiques à l'aide de règles de score strictement propres (`ProperScoringRule`), de marges lisses par liste (`TreeListwiseMarginLoss`), d'un ancrage de référence figé `KL(p_θ || p_ref)` et d'une rétropropagation exacte sur les arêtes du trie (`tree_path_calibrated_step`).
- **Périmètre et parité** | 100 % indépendant du modèle (`INV-5` : zéro import d'entraînement dans la Couche 5, aucune hypothèse sur la famille de modèles dans l'une ou l'autre couche), avec FFI C99 (`synop_c_serve.h`, `synop_c_rl.h`) et liaisons pour 7 langages (**Rust · Python · TypeScript · C99/C++20 · C# · Java 23 · Go**).
:::

---

## 1. Décisions calibrées Système-1 vs taxe de verbalisation autorégressive

Lorsqu'un moteur d'inférence a besoin d'un verdict borné — réussite/échec binaire, sélection d'outil ou de route parmi $K$ choix, ou note ordinale selon une grille d'évaluation — la génération d'une explication en langage naturel libre entraîne trois coûts :

1. **Latence de décodage séquentiel** : la génération autorégressive exécute $O(L_{\text{out}})$ étapes avant sérielles limitées par la bande passante mémoire avant d'émettre le jeton de réponse final.
2. **Fragilité de l'analyse syntaxique** : les contrôleurs en aval doivent extraire des verdicts structurés à partir de chaînes de texte non contraintes.
3. **Confiance non calibrée** : les expressions de confiance auto-déclarées (par exemple, `"90% sure"`) sont faiblement corrélées aux vraisemblances réelles de séquence et échouent régulièrement à respecter les bornes d'erreur en prédiction sélective.

SynOP sépare les **décisions calibrées Système-1** rapides de la **délibération Système-2** coûteuse :

```mermaid
flowchart LR
    CTX["Logits de contexte / KV de préfixe"]:::copper
    TRIE["CandidateSuffixTrie<br/>Trie d'arène sans préfixe"]:::teal
    PRIM["DecisionPrimitive<br/>Binary · Choice · OrdinalScore"]:::teal
    TEMP["TemperatureScaler<br/>u = ln(T) Newton-Raphson"]:::copper
    GATE["EscalationPolicy<br/>Confiance · Marge · Entropie"]:::slate
    S1["FastAccept (Système-1)<br/>Verdict en 0 étape supplémentaire"]:::teal
    S2["EscalateSystem2<br/>Délibération complète / CoT"]:::copper

    CTX --> TRIE --> PRIM --> TEMP --> GATE
    GATE -->|"toutes les bornes satisfaites"| S1
    GATE -->|"au moins une borne violée"| S2
```

:::compare
@col a Verbalisation autorégressive (Système-2 systématique)
- Décode séquentiellement $L_{\text{out}}$ jetons pour chaque requête, quelle que soit la difficulté du problème.
- Produit du texte libre non normalisé nécessitant un post-traitement par expression régulière ou analyseur JSON.
- Ne permet pas d'optimiser directement la calibration des probabilités candidates sans modèles de récompense externes.

@col b Système-1 non autorégressif + escalade sélective
- **Candidats mono-jeton** : évalue l'ensemble des $K$ candidats en **$O(1)$ avec zéro étape de décodage supplémentaire**, directement à partir du vecteur de logits en fin de contexte.
- **Candidats multi-jetons** : partage chaque arête de préfixe commun une seule fois dans un trie d'arène sans préfixe.
- Achemine les décisions confiantes via `FastAccept` et réserve strictement le calcul Système-2 aux cas `EscalateSystem2`.
:::

---

## 2. `CandidateSuffixTrie` sans préfixe de la Couche 5

`CandidateSuffixTrie` (`crates/synop-serve/src/exec/decision.rs`) compile $K$ séquences de jetons candidates $\{c_1, \dots, c_K\}$ en un trie compact alloué en arène (`Vec<TrieNode>`, racine à l'indice `0`) garantissant que chaque candidat se termine sur une feuille mutuellement exclusive :

- **Construction stricte (`from_candidates`)** : rejette les listes de candidats vides, les séquences de jetons vides, les séquences dupliquées et les chevauchements stricts de préfixes.
- **Désambiguïsation par EOS (`from_candidates_with_eos`)** : détecte en $O(\sum_k |c_k|)$ tout candidat qui est un préfixe strict d'un autre candidat et lui ajoute `eos_token_id` afin que chaque candidat occupe une feuille disjointe.
- **Chemin rapide mono-jeton sans étape supplémentaire (`is_single_token_all` / `score_single_token_logits`)** : lorsque `max_depth() == 1`, calcule les log-vraisemblances exactes sur tout le vocabulaire en `f64` :
  $$\ell_k = \log P_{\text{vocab}}(t_k \mid \text{ctx}) = z_{t_k} - \operatorname{logsumexp}_{v \in V}(z_v)$$
  suivies de la normalisation des candidats mise à l'échelle par la température $p_k = \operatorname{softmax}_k(\ell_k / T)$.
- **Factorisation multi-jetons à préfixe partagé (`score_trie_log_probs`)** : interroge `node_log_probs(parent_idx, token_id)` **au plus une fois par arête du trie** (`unique_prefix_paths` / `internal_prefix_nodes` énumèrent les préfixes internes minimaux non racines en parcours en largeur BFS) et accumule les sommes exactes de la racine à chaque feuille :
  $$\ell_k = \log P(c_k \mid \text{ctx}) = \sum_{d=1}^{|c_k|} \log P\!\left(c_{k,d} \mid \text{ctx},\, c_{k,<d}\right)$$
  Chaque `CandidateScoreVector` produit rapporte `probabilities`, `log_probabilities`, `raw_log_likelihoods`, `best_index`, `confidence` ($\max_k p_k$), `margin` ($p_{(1)} - p_{(2)}$), l'entropie de Shannon `entropy` ($H(p) = -\sum_k p_k \ln p_k$) et `normalized_entropy` ($H(p) / \ln K \in [0, 1]$).

---

## 3. Primitives typées `DecisionPrimitive` & `DecisionRuntime`

La Couche 5 associe les tries de candidats à des schémas de décision fortement typés (`DecisionPrimitive`) produisant des variantes structurées de `DecisionOutput` :

| Variante de primitive | Entrées du schéma | Sortie structurée (`DecisionOutput`) | Statistiques clés |
| :--- | :--- | :--- | :--- |
| **`Binary`** | `positive_label`, `negative_label`, `positive_tokens`, `negative_tokens` | `BinaryDecision` | `p_positive`, `p_negative`, `verdict` (`p_positive >= p_negative`), `chosen_label`, `confidence`, `margin`, `entropy`, `normalized_entropy` |
| **`Choice`** | `labels` ($K \ge 2$), `candidate_tokens` | `ChoiceDecision` | `best_index`, `best_label`, `probabilities`, `confidence`, `margin`, `entropy`, `normalized_entropy` |
| **`OrdinalScore`** | `levels: Vec<f64>` ($K \ge 2$, finis), `labels`, `candidate_tokens` | `OrdinalScoreDecision` | `level_probabilities`, `best_level`, `expected_score`, `score_variance`, `score_std`, ainsi que `confidence`, `margin`, `entropy` |

Pour `OrdinalScore`, l'espérance, la variance et l'écart-type de dispersion sont calculés directement à partir de la distribution calibrée des niveaux :

$$\mathbb{E}[L] = \sum_{k=1}^{K} \ell_k \, p_k, \qquad \operatorname{Var}(L) = \sum_{k=1}^{K} p_k \left(\ell_k - \mathbb{E}[L]\right)^2, \qquad \sigma_L = \sqrt{\operatorname{Var}(L)}$$

`DecisionRuntime` compose `TemperatureScaler`, `EscalationPolicy` et la télémétrie atomique sans verrou `DecisionGateTelemetry` (`total_decisions`, `fast_accepted`, `escalated`, `fast_accept_rate`, `escalation_rate`) derrière trois points d'entrée : `evaluate_single_token`, `evaluate_trie` et `evaluate_log_scores`.

---

## 4. Calibration statistique & `TemperatureScaler` par Newton-Raphson amorti

### Métriques exactes de calibration multi-classe (`compute_calibration_metrics`)

Étant donné des vecteurs de probabilités de validation $\{p_i\}_{i=1}^N$ et leurs étiquettes de vérité terrain $\{y_i\}_{i=1}^N$ partitionnés en $M$ intervalles de confiance de largeur égale $B_b = [b/M, (b+1)/M)$ (dernier intervalle fermé en $1.0$) :

$$\operatorname{ECE} = \sum_{b=1}^{M} \frac{|B_b|}{N} \left|\operatorname{acc}(B_b) - \operatorname{conf}(B_b)\right|, \qquad \operatorname{MCE} = \max_{b:\, |B_b| > 0} \left|\operatorname{acc}(B_b) - \operatorname{conf}(B_b)\right|$$

$$\operatorname{Brier} = \frac{1}{N} \sum_{i=1}^{N} \sum_{k=1}^{K} \left(p_{i,k} - \mathbf{1}[k = y_i]\right)^2, \qquad \operatorname{NLL} = -\frac{1}{N} \sum_{i=1}^{N} \ln\!\left(\max(p_{i,y_i},\, 10^{-15})\right)$$

### Mise à l'échelle de température par Newton-Raphson amorti sur $u = \ln T$

`TemperatureScaler::fit_from_logits` optimise la température positive $T = e^u$ (de manière équivalente la température inverse $\beta = e^{-u}$, bornée à $u \in [-10, 10]$) afin de minimiser la NLL exacte sur le lot :

$$\mathcal{L}(u) = \frac{1}{N} \sum_{i=1}^{N} \left(-\beta z_{i,y_i} + \operatorname{logsumexp}_k(\beta z_{i,k})\right)$$

À l'aide des dérivées analytiques par rapport à $u$ (avec $p_{i,k} = \operatorname{softmax}_k(\beta z_{i,k})$ et la variable aléatoire $Z_i \sim p_i$) :

$$g(u) = \frac{d\mathcal{L}}{du} = \frac{1}{N} \sum_{i=1}^{N} \beta \left(z_{i,y_i} - \mathbb{E}_{p_i}[Z_i]\right), \qquad F(u) = \frac{\beta^2}{N} \sum_{i=1}^{N} \operatorname{Var}_{p_i}(Z_i), \qquad H(u) = \frac{d^2\mathcal{L}}{du^2} = F(u) - g(u)$$

À chaque itération, l'optimiseur applique une garde de courbure définie positive ($\kappa = H(u)$ si $H(u) > 10^{-8}$, sinon $\max(F(u), 10^{-6})$), borne le pas de Newton $\Delta u = \operatorname{clamp}(-g/\kappa, -4, 4)$ et effectue une recherche linéaire par rebroussement d'Armijo ($c_1 = 10^{-4}$) jusqu'à $|g(u)| \le 10^{-10}$ ou $|\Delta u| < 10^{-13}$.

---

## 5. `EscalationPolicy` bornée par la confiance

`EscalationPolicy::evaluate` vérifie quatre critères d'incertitude orthogonaux sur une sortie calibrée `DecisionOutput` :

| Champ de seuil | Défaut | Variante de violation (`EscalationReason`) | Bit de drapeau C99 (`synop_c_serve.h`) |
| :--- | :---: | :--- | :--- |
| `min_confidence` | `0.70` | `LowConfidence` ($\max_k p_k < \tau_{\text{conf}}$) | `SYNOP_SERVE_ESCALATE_LOW_CONFIDENCE` (`1 << 0`) |
| `min_margin` | `0.15` | `NarrowMargin` ($p_{(1)} - p_{(2)} < \tau_{\text{margin}}$) | `SYNOP_SERVE_ESCALATE_NARROW_MARGIN` (`1 << 1`) |
| `max_normalized_entropy` | `0.65` | `HighEntropy` ($H(p)/\ln K > \tau_{H}$) | `SYNOP_SERVE_ESCALATE_HIGH_ENTROPY` (`1 << 2`) |
| `max_ordinal_std` | `None` | `HighOrdinalDispersion` ($\sigma_L > \tau_{\sigma}$, ordinal uniquement) | `SYNOP_SERVE_ESCALATE_HIGH_ORDINAL_DISPERSION` (`1 << 3`) |

Lorsqu'aucun critère n'est violé, la porte émet `EscalationDecision::FastAccept` ; sinon elle émet `EscalationDecision::EscalateSystem2` en transportant chaque motif violé pour le routage aval et la télémétrie.

---

## 6. RLCD de la Couche 6 : règles de score propres, KL de référence & rétropropagation sur trie

La Couche 6 (`crates/synop-framework/src/rl/calibrated_decision.rs`) entraîne directement les politiques de décision calibrées sur des probabilités candidates mises à l'échelle par température $p = \operatorname{softmax}(s / \tau)$, aussi bien pour des cibles strictes (`DecisionTarget::Hard(y)`) que pour des cibles souples sur le simplexe (`DecisionTarget::Soft(q)` avec $q \in \Delta^{K-1}$).

### Règles de score strictement propres (`ProperScoringRule`)

| Variante | Formule | Propriété exacte du gradient |
| :--- | :--- | :--- |
| **`LogScore`** | $\mathcal{L}_{\text{log}} = -\sum_k q_k \ln p_k$ | $\partial \mathcal{L} / \partial u_i = (\sum_k q_k) p_i - q_i$ |
| **`BrierScore`** *(par défaut)* | $\mathcal{L}_{\text{brier}} = \sum_k (p_k - q_k)^2$ | Borné dans $[0, 2]$ ; rappel exact par la jacobienne softmax $J_p^\top (2(p - q))$ |
| **`SphericalScore`** | $\mathcal{L}_{\text{sph}} = 1 - \frac{\langle q, p \rangle}{\|p\|_2}$ | Score cosinus normalisé en échelle avec rappel exact par la jacobienne softmax |
| **`CalibratedHybrid`** | $w_{\text{log}} \mathcal{L}_{\text{log}} + w_{\text{brier}} \mathcal{L}_{\text{brier}} + w_{\text{sph}} \mathcal{L}_{\text{sph}} + w_m \mathcal{L}_{\text{margin}}$ | Combine calibration propre et séparation lisse par liste |

### Marge lisse par liste (`TreeListwiseMarginLoss`) & ancrage KL de référence figé

Pour une classe cible $y$ parmi $K \ge 2$ candidats, soit $M_{-y} = \operatorname{logsumexp}_{k \neq y}(u_k)$ où $u_k = s_k / \tau$ :

$$\mathcal{L}_{\text{margin}}(u, y) = \operatorname{softplus}\!\left(m + M_{-y} - u_y\right) = \ln\!\left(1 + \exp(m + M_{-y} - u_y)\right)$$

Pour les cibles souples $q$, la perte évalue $\sum_{y: q_y > 0} q_y \mathcal{L}_{\text{margin}}(u, y)$.

Lorsque des scores de référence figés optionnels $r$ sont fournis avec `kl_coef` ($\beta_{\text{KL}} \ge 0$), les scores de la politique et ceux de la référence partagent la même température $\tau$ de sorte que $\mathrm{KL}(p_\theta \| p_{\text{ref}}) = 0$ identiquement dès que $s = r + c\mathbf{1}$ :

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{scoring}} + \beta_{\text{KL}} \sum_{k=1}^{K} p_k \left(\ln p_k - \ln p_{\text{ref},k}\right), \qquad \frac{\partial \mathrm{KL}}{\partial u_j} = p_j \left((\ln p_j - \ln p_{\text{ref},j}) - \mathrm{KL}(p_\theta \| p_{\text{ref}})\right)$$

### Rétropropagation exacte sur les arêtes du trie (`tree_path_calibrated_step`)

Pour des candidats multi-jetons partageant des arêtes de trie $e$ dotées de log-probabilités d'arête $z_e$ :

$$s_k = \sum_{e \in \operatorname{path}(k)} z_e \quad\Longrightarrow\quad \frac{\partial \mathcal{L}_{\text{total}}}{\partial z_e} = \sum_{k:\, e \in \operatorname{path}(k)} \frac{\partial \mathcal{L}_{\text{total}}}{\partial s_k}$$

Comme chaque composante de la perte est invariante par translation constante $s \mapsto s + c\mathbf{1}$, on a $\sum_{k=1}^K \frac{\partial \mathcal{L}_{\text{total}}}{\partial s_k} = 0$ ; toute arête de préfixe racine partagée par l'ensemble des $K$ candidats reçoit donc automatiquement un gradient exactement égal à `0.0`.

### Récompense RL bornée strictement propre (`rlcd_reward_from_outcome`)

Pour les entraîneurs de rollouts RLVR/RLCD en politique (`GrpoTrainer`, `AgenticGrpoTrainer`), `rlcd_reward_from_outcome(probs, target_class, rule)` projette les probabilités vers des récompenses bornées strictement propres dans $[0, 1]$ dont l'espérance sous la vraie distribution $q^*$ atteint son maximum unique en $p = q^*$ :

- `LogScore` : $1 + \ln(\max(p_y, 10^{-12})) / (-\ln 10^{-12})$
- `BrierScore` : $1 - \frac{1}{2}\sum_k (p_k - \mathbf{1}[k = y])^2$
- `SphericalScore` : $p_y / \|p\|_2$
- `CalibratedHybrid` : moyenne convexe normalisée par les poids des termes propres (en excluant la marge afin de préserver la propriété stricte).

---

## 7. Flux de bout en bout & matrice d'appels polyglotte sur 7 langages

```mermaid
sequenceDiagram
    autonumber
    participant Model as Politique / Logits d'inférence
    participant L5 as Couche 5 DecisionRuntime
    participant Gate as EscalationPolicy
    participant L6 as Couche 6 Objectif RLCD

    Model->>L5: Logits de contexte ou log-probabilités d'arêtes du trie
    L5->>L5: CandidateSuffixTrie + TemperatureScaler
    L5->>Gate: DecisionOutput (probs, margin, entropy)
    Gate-->>Model: FastAccept ou EscalateSystem2
    Model->>L6: candidate_scores, ref_scores, target
    L6-->>Model: total_loss, d_logits / d_edge_log_probs, rlcd_reward
```

| Langage | Scoring de décision & calibration (Couche 5) | Porte d'escalade (Couche 5) | Perte & récompense RLCD (Couche 6) |
| :--- | :--- | :--- | :--- |
| **Rust** | `synop_serve::{CandidateSuffixTrie, DecisionPrimitive, DecisionRuntime, compute_calibration_metrics, TemperatureScaler::fit_from_logits}` | `EscalationPolicy::evaluate`, `DecisionGateTelemetry` | `synop_framework::{calibrated_decision_loss, tree_path_calibrated_step, rlcd_reward_from_outcome, evaluate_calibrated_batch}` |
| **Python** | `synop.serve.score_decision_candidates`, `compute_calibration_metrics`, `fit_temperature_newton` | `synop.serve.evaluate_escalation_gate` | `synop.rl.calibrated_decision_loss`, `synop.rl.rlcd_reward` |
| **TypeScript** | `serve.scoreDecisionCandidates`, `serve.computeCalibrationMetrics`, `serve.fitTemperatureNewton` | `serve.evaluateEscalationGate` | `rl.calibratedDecisionLoss`, `rl.rlcdReward` |
| **C99** (`synop_c_*.h`) | `synop_serve_score_decision_candidates`, `synop_serve_compute_calibration_metrics`, `synop_serve_fit_temperature_newton` | `synop_serve_evaluate_escalation_gate` | `synop_rl_calibrated_decision_loss`, `synop_rl_rlcd_reward` |
| **C++20** (`synop/*.hpp`) | `synop::serve::score_decision_candidates`, `compute_calibration_metrics`, `fit_temperature_newton` | `synop::serve::evaluate_escalation_gate` | `synop::rl::calibrated_decision_loss`, `synop::rl::rlcd_reward` |
| **C# / Unity** | P/Invoke sur `synop_c_serve.h` (`SynopServeCalibrationMetrics`, `SynopServeDecisionSummary`) | P/Invoke sur `synop_serve_evaluate_escalation_gate` (`SynopServeEscalationResult`) | P/Invoke sur `synop_c_rl.h` (`SynopRlCalibratedLossResult`) |
| **Java 23 / KMP** | Panama FFM `MethodHandle` sur `synop_c_serve.h` (`StructLayout` vérifié) | Panama FFM sur `synop_serve_evaluate_escalation_gate` | Panama FFM sur `synop_c_rl.h` (`SynopRlCalibratedLossResult`) |
| **Go (cgo)** | `synop.ScoreDecisionCandidates`, `synop.ComputeCalibrationMetrics`, `synop.FitTemperatureNewton` | `synop.EvaluateEscalationGate` | `synop.CalibratedDecisionLoss`, `synop.RlcdReward` |

:::details POD à disposition fixe de l'ABI C99 & constantes de règles
| Symbole / Constante | Taille / Valeur exacte | En-tête | Champs / Sémantique |
| :--- | :---: | :--- | :--- |
| `SynopServeCalibrationMetrics` | `56 B` (`align 8`) | `synop_c_serve.h` | `sample_count`, `accuracy`, `mean_confidence`, `ece`, `mce`, `brier_score`, `nll` |
| `SynopServeDecisionSummary` | `48 B` (`align 8`) | `synop_c_serve.h` | `best_index`, `confidence`, `margin`, `entropy`, `normalized_entropy`, `expected_score` |
| `SynopServeEscalationResult` | `32 B` (`align 8`) | `synop_c_serve.h` | `fast_accepted`, `reason_bits`, `_pad[6]`, `confidence`, `margin`, `normalized_entropy` |
| `SynopRlCalibratedLossResult` | `80 B` (`align 8`) | `synop_c_rl.h` | `total_loss`, `scoring_loss`, `nll`, `brier`, `spherical`, `margin_loss`, `kl_anchor`, `confidence`, `predicted_class`, `is_correct`, `_pad0[7]` |
| `SYNOP_RL_SCORING_*` | `0..3` (`LOG`, `BRIER`, `SPHERICAL`, `HYBRID`) | `synop_c_rl.h` | Étiquette de règle `uint32_t` passée à `synop_rl_calibrated_decision_loss` et `synop_rl_rlcd_reward` |
| `SYNOP_SERVE_ESCALATE_*` | `1<<0 .. 1<<3` | `synop_c_serve.h` | Drapeaux de masque binaire renseignés dans `SynopServeEscalationResult.reason_bits` |
:::

---

**Guides associés** : [04 — Modèles & inférence haut débit](../guides/04-models-and-serving.md) · [05 — RL universel & post-entraînement](../guides/05-universal-rl-and-post-training.md) · [08 — Interop native polyglotte & moteurs de jeu / mobile](../guides/08-polyglot-interop-and-engines.md)
