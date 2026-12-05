# Complete computational specification

## Inputs and weighted compliance-gap score

The checklist score s is 0 (absent), 1 (partial) or 2 (full). Gap G = 50(2−s), on a 0–100 scale. Impact I is on the declared 3–5 scale and evidence uncertainty U is on the 0–1 scale. These inputs are supplied by the operator; the software does not establish their field validity. WCGP = G × I, with a possible range of 0–500.

Normalize g = G/100, i = (I−3)/2 and u = U. For each normalized input x, the three membership degrees are L(x)=max(1−2x,0), M(x)=1−|2x−1| and H(x)=max(2x−1,0). Their state anchors are 0, 0.5 and 1 and their degrees sum to one on [0,1]. Endpoint shoulders are included exactly.

## Mamdani inference

All 27 combinations of the three antecedent states have a unit-weight rule. At state anchors (a,b,c), define the design selector q=0.10+0.60a+0.20b+0.08c. Consequents are Low for q≤0.25, Moderate for 0.25<q≤0.40, Elevated for 0.40<q≤0.60, High for 0.60<q≤0.88 and Very high for q>0.88. The exact rule list is in `rules.csv`. Selector values are rounded to twelve decimal places before threshold comparison so a boundary such as 0.60 has its stated inclusive meaning.

The output membership functions are the symmetric triangles Low(0,10,20), Moderate(20,30,40), Elevated(40,50,60), High(60,70,80) and Very high(80,90,100). The theoretical display scale is 0–100; with these consequents, obtainable centroids are in [10,90]. A nonzero low-band score is a design convention, not evidence that an observed nonconformity exists when the checklist gap is zero.

Rule firing is the minimum of its three antecedent degrees. Implication clips the consequent at the firing strength. Rules for the same consequent are accumulated by maximum. The overall output is the maximum union of all activated consequent sets, followed by centroid defuzzification. Since these symmetric triangles touch only at zero endpoints, a consequent with activation h has area A=20h−10h² and fixed center c. The exact union centroid is Σ(cA)/ΣA. No numerical grid is used for production centroids.

Ordered consequent labels do not guarantee a globally monotone defuzzified surface. The implementation exports a generic three-dimensional grid diagnostic for this reason. Conclusions should concern the actual evaluated inputs and perturbations, not an unverified global monotonicity property.

## Discrete Bayesian network

There are three independent parent nodes Gap, Impact and Uncertainty, each with Low, Medium and High states, and one binary child Risk with states High and Not high. Directed edges run from each parent to Risk. They express the chosen conditional model, not an empirically identified causal graph.

All parent states have prior probability 1/3. The three membership degrees for an observed normalized input are treated as *virtual-evidence likelihoods*. For each parent, posterior state weights are proportional to prior × likelihood, with normalization. Calling the original fuzzy degrees likelihoods is a declared modelling convention; it is not a claim that membership itself is an empirical probability.

For every combination of parent-state anchors (a,b,c), P(Risk=High|a,b,c)=0.10+0.60a+0.20b+0.08c and P(Not high|a,b,c)=1−P(High|a,b,c). All 27 exact rows are supplied in `cpt.csv`. They are design-specified probabilities in [0.10,0.98], not outcome-calibrated event rates or newly elicited expert judgments.

The output is obtained by exact summation over all 27 parent-state combinations using the updated parent probabilities. With the declared independent uniform priors and triangular partition, this summation reduces algebraically to P(High|evidence)=0.10+0.60g+0.20i+0.08u. The network therefore provides an explicit probabilistic representation of a transparent additive risk mapping; it does not independently corroborate the other scores. The code checks this identity numerically.

One prospectively declared structural alternative replaces only the Bayesian CPT by P(High|a,b,c)=0.10+0.50a+0.18b+0.08c+0.12ab. It is evaluated on baseline inputs only, with the primary fuzzy rules unchanged. Its role is a limited structural comparison, not a fitted replacement or a comprehensive sensitivity analysis over all possible probability models.

## Consensus and ties

Each method ranks all requirements in decreasing score order using average ranks for ties. The consensus mean rank is the unweighted arithmetic mean of the three method ranks. Reported consensus positions use minimum/competition ranks of those mean ranks. Ties are assessed after rounding values to ten decimal places solely to suppress floating-point noise. Lower mean rank denotes higher priority.

For a top-k list, an item is guaranteed to be included if its largest tied rank is ≤k, and possibly included if its smallest tied rank is ≤k. A boundary tie can make the possible set larger than k; no arbitrary ordering is imposed. Fractional membership assigns each tied item an equal share of the remaining k places. Stability summaries report guaranteed/possible overlap and boundary-tie counts separately.

## Perturbation protocol

The baseline checklist score and gap remain fixed. Each impact and uncertainty is varied separately by multipliers 0.90 and 1.10, giving four one-at-a-time scenarios per requirement. Joint runs independently draw a Uniform(0.90,1.10) multiplier for each requirement and each of the two inputs. The default is 2,000 runs using NumPy's default_rng with seed 20261204. The impact and uncertainty arrays from every run are exported, together with scores and consensus ranks.

Impact is clipped to [3,5] and uncertainty to [0,1] after multiplication. Proposed and clipped values are both retained and clipping frequencies are reported. Clipping means endpoint inputs can have one-sided realized perturbations; the robustness interpretation is limited to this bounded domain.

Four additional global corner scenarios apply common (0.90 or1.10) multipliers to all impacts and uncertainties. They are secondary stress checks; common impact scaling alone would preserve unbounded WCGP ranks by construction.

For every method and consensus, the outputs include rank correlations with baseline, guaranteed and possible top-five retention, boundary ties, per-item rank ranges and inclusion fractions. A stable top-five set does not imply that internal ordering is unchanged or that membership functions, CPT assumptions, field scoring and external outcomes have been independently validated.
