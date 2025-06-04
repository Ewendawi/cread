# CRead

Causal inference research project investigating reading comprehension using eye-tracking data from the OneStop dataset. The project explores text simplification effects and causal mechanisms through two main lines: causal effect estimation and causal discovery.

## Features

- **Data Processing Pipeline**: Transforms raw eye-tracking data (Interest Area and fixations at word-level) into trial-level aggregated measurements
- **Bayesian Hierarchical Modeling**: Uses Bambi/PyMC for robust causal effect estimation with random effects for participants and texts
- **Causal Effect Estimation**:
  - Average Treatment Effects (ATE) via g-formula
  - Heterogeneous Treatment Effects (HTE/CATE) by reader traits and text features
  - Mediation analysis with rho-sensitivity for mechanism decomposition
- **Causal Discovery**:
  - Invariant Causal Prediction (ICP) for stable parent set discovery across environments
  - Local edge orientation for DAG structure comparison using OOD validation and bootstrap

## Onestop Datasets

### Data Structure

```mermaid
flowchart TB
  A[OneStop Materials] --> B[30 Guardian Articles]
  B --> C[162 Paragraphs]

  %% Paragraph versions
  C --> D{difficulty_level}
  D --> E["Adv
  (Advanced / Original)"]
  D --> F["Ele
  (Elementary / Simplified)"]

  %% QA assets
  C --> G[OneStopQA / STARC-style Questions]
  G --> H[3 MCQs per paragraph]
  H --> I[Total: 486 questions]
  I --> J["4 answer options
  (A / B / C / D)"]

  %% Evidence annotation
  C --> K[Auxiliary Evidence Annotations]
  K --> L[Word-level labels]
  L --> M["auxiliary_span_type ∈
  {critical, distractor, outside}"]

  %% Span indices
  K --> N[Span indices]
  N --> O["critical_span_indices
  (list of (start, end))"]
  N --> P["distractor_span_indices
  (list of (start, end))"]

  %% Token grounding
  M --> Q[(Paragraph tokens)]
  O --> Q
  P --> Q
```


### Manipulation

OneStop uses a **Latin square counterbalanced design** with 4 core manipulations:

1. **Reading Goal (Regime)**: Between-subjects
   - *Hunting*: Question preview before reading (information-seeking)
   - *Gathering*: Normal reading without preview

2. **Question Identity**: Within-paragraph
   - 1 of 3 possible questions per paragraph

3. **Text Difficulty**: Within-subject
   - *Advanced*: Original text
   - *Elementary*: Simplified version

4. **Prior Exposure**: Within-subject
   - First reading vs repeated reading (2 of 10 articles are reread)

**Counterbalancing Structure**:
- 3 article batches, each participant reads one batch
- Within each batch-regime: 30 Advanced + 30 Elementary presentations per paragraph
- Each of 3 questions presented 20 times
- Balances question×difficulty combinations

## Experiments

### A1: Average Treatment Effect (ATE)

**Question**: Does text simplification improve comprehension and reduce cognitive load?

- **Estimand**: ATE on probability scale using g-formula
  - `ATE_Y = E[Y(1)-Y(0)]` where Y = comprehension accuracy
  - `ATE_M` for mediator outcomes (reading time, regression rate)
- **Method**: Bayesian hierarchical logistic regression with random effects for participant and paragraph

- regression rate: 

**Result**: 

| Outcome | Metric (ATE / Difference) | Interpretation |
|---|---|---|
| Comprehension | +1.90% [94% HDI: 0.77%, 2.95%] | Elementary text increases the probability of a correct answer by nearly 2 percentage points. |
| Reading Time | -21.8% [94% HDI: -22.7%, -21.0%] | Simplification reduces total reading time by approximately one-fifth. |
| Regression Rate | -0.10% [94% HDI: -0.2%, 0.0%] | Minor reduction in the frequency of looking back (re-reading). |

**Why "only" +1.9% Accuracy?**

The modest accuracy gain is due to a Ceiling Effect among high-proficiency readers.

- **Baseline Performance**: Readers already achieved 83.7% accuracy on the Advanced text.
- **Reader Skill**: The average LexTALE vocabulary score was 94.4% (Median: 96.3%), indicating these are expert English users.
- **The Real Win**: For these experts, simplification doesn't make the difference between "understanding" vs "failing"; it makes the difference between "effortful" vs "effortless" processing. They achieve the same (or slightly better) result in 20% less time.



### A2: Heterogeneous Treatment Effects (HTE)

**Question**: For whom and in which texts is simplification most effective?

- **Estimand**: `CATE = E[Y(1)-Y(0) | X=x]`
- **Effect Modifiers**:
  - Reader traits: baseline speed, session accuracy, LexTALE score
  - Text features: surprisal, length, syntactic complexity, span density
- **Method**: Mixed models with T × Z interactions
- **Output**: Stratified effect sizes and policy recommendations


**Result**:
| Dimension | Moderator | Interaction Sign | Meaning | n_trials |
|---|---|---|---|---|
| Reader | LexTALE | Negative (-) | Compensatory: Benefit is highest for lower-proficiency readers. | 6,484 |
| Reader | Education | Negative (-) | Compensatory: Benefit decreases with higher education. | 22,483 |
| Text | Surprisal | Positive (+) | Bottleneck: Most effective on high-information density text. | 23,326 |
| Text | Syntax | Negative (-) | Ceiling: Benefit shrinks on extremely complex syntax. | 23,326 |
| Text | Word Freq | Positive (+) | Contextual: Benefit grows with baseline word frequency. | 23,326 |
| Persona | Age | Negative (-) | Compensatory: Slight trend for older readers to benefit more. | 23,326 |


### A3: Mediation Analysis

**Question**: Does simplification work through reducing load or improving evidence acquisition?

- **Mediators**:
  - Load mechanism: `regression_rate`, `total_reading_time`
  - Evidence mechanism: `critical_coverage`, `time_to_first_critical`, `distractor_coverage`
- **Method**: Interventional (in)direct effects with rho-sensitivity analysis
- **Critical Requirement**: Analyze separately by Regime (Hunting vs Gathering) as mechanisms differ:
  - Gathering: M → Y represents "processing depth"
  - Hunting: M → Y represents "search hit rate"
- **Temporal Constraint**: Only use Paragraph Interest Period eye movements (pre-outcome)

**Result**:
1. Cognitive Load (Reading Time)

Reading time is an extremely robust mediator in the Hunting regime.
- ACME: ~7.5% increase in correctness probability via reduced process load.
- Robustness: The effect remains significantly positive across a wide range of $\rho$, confirming that it is unlikely to be a result of unobserved confounding.

2. Evidence Search (Critical Coverage)

Mediation via critical_coverage remains minimal. This suggests that while simplification helps readers process information more efficiently (Cognitive Load), it doesn't significantly change whether they find the evidence, as both groups are highly targeted in their search.

### B1: Invariant Causal Prediction (ICP)

**Question**: Which features are stable predictors of comprehension across environments?

- **Environments**:
  - Primary: `difficulty × question_id` (6 environments)
  - Negative control: `trial_temporal_bucket` (early/mid/late for fatigue effects)
  - Stress test: `regime` (separate Hunting/Gathering due to DAG structure variation)
- **Method**: Stability testing via "with/without interaction" models
  - Stable model: Y ~ E + X_S (shared slopes)
  - Non-stable model: Y ~ E + X_S + X_S:E (environment-specific slopes)
- **Output**: Stable parent set S* with bootstrap confidence

**Result**:

Primary Environment: Difficulty × Question (Gathering Mode)

Testing if the mechanism holds regardless of text difficulty or question type.

| Feature | Stability ($p$-value) | Is Stable? | Candidate Type |
|---|---|---|---|
| critical_coverage | 0.347 | Yes | Invariant Mechanism |
| regression_rate | 0.247 | Yes | Invariant Mechanism |
| distractor_coverage | 0.139 | Yes | Invariant Mechanism |
| total_reading_time | 0.032 | No | Adaptive Strategy |
| mean_surprisal | 0.002 | No | Text Dependent |
| time_to_first_critical | < 0.001 | No | Adaptive Strategy |

Negative Control: Within-Subject Time (Fatigue/Learning)

Testing if the mechanism holds across the session (Early vs Mid vs Late).

| Feature | Stability ($p$-value) | Interpretation |
|---|---|---|
| critical_coverage | 0.139 (Stable) | Mechanism is robust to fatigue. |
| regression_rate | 0.008 (Unstable) | Re-reading behavior changes over time (likely fatigue). |
| mean_surprisal | 0.901 (Stable) | Sensitivity to surprisal doesn't drift. |

### B2: Local Edge Orientation

**Question**: What is the causal structure among treatments, mediators, and outcomes?

- **Scope**: Local DAG with 4-7 nodes (not full graph discovery)
- **Nodes**:
  - Exogenous: `difficulty`, `prior_exposure`
  - Mediators: `critical_coverage`, `regression_rate`
  - Outcome: `is_correct`
- **Hard Constraints**:
  - No X → T (treatments are exogenous)
  - No Y → M (only pre-outcome mediators)
  - Time-ordering from reading to response
- **Methods**:
  - Enumerate candidate mechanism graphs
  - OOD validation (train on one environment, test on another)
  - Bootstrap for edge stability
- **Hunting Warning**: Must control for `auxiliary_span_type` to avoid Relevance confounding
