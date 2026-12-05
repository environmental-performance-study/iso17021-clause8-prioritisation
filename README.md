# ISO/IEC 17021-1 Clause 8 prioritisation software

Python implementation of weighted compliance-gap prioritisation (WCGP), Mamdani fuzzy inference, a discrete Bayesian risk model and an equal-weight consensus ranking. The repository provides the executable program, complete model settings, all 27 fuzzy rules, the conditional probability table and installation instructions.

The program reads a local checklist CSV and writes the analysis to a local output directory. Study observations and calculated case results are kept separately from this repository.

## Installation and use

Use Python 3.12 and install the tested package versions:

```bash
python -m pip install -r requirements.txt
```

Run the analysis with your local checklist:

```bash
python reanalyse_clause8.py --input /path/to/checklist.csv --config model_config.json --output /path/to/new_private_results --runs 2000 --seed 20261204
```

An optional plotting utility reads the local results:

```bash
python make_figure.py --results /path/to/new_private_results/baseline_results.csv --output /path/to/figure.png
```

The analysis output directory must be new or empty. The figure utility writes to the image path supplied and can replace an existing image at that path. Both commands provide `--help` for their available arguments.

## Input schema

The CSV must contain at least six uniquely labelled requirements and these columns:

| Column | Definition |
| --- | --- |
| `requirement` | Unique requirement label |
| `score` | Checklist score: 0, 1 or 2 |
| `gap` | Percentage gap, equal to `(2-score)*50` |
| `impact` | Impact value in [3, 5] |
| `uncertainty` | Evidence-uncertainty value in [0, 1] |

Optional source columns are retained in the local baseline output. The program checks numerical domains, gap consistency and requirement identifiers. Assessment evidence is supplied by the operator.

## Computation and reproducibility

Mamdani inference and exact Bayesian enumeration are implemented directly with NumPy. SciPy supplies ranking and correlation functions; pandas manages tabular input and output. Matplotlib supports the optional figure.

Method scores receive descending average ranks for ties. Their three rank vectors are averaged, and the consensus uses ascending competition ranks. Top-five membership is evaluated explicitly as guaranteed, possible and fractional membership when a tie crosses the fifth position. Identifiers never resolve a ranking tie.

Sensitivity analysis varies impact and uncertainty by relative +/-10% in one-at-a-time scenarios, independent joint perturbations and four common-endpoint combinations. Values are clipped to the declared input domains, and clipping is recorded. One declared alternative Bayesian formula is evaluated at baseline inputs. The run manifest records software versions, input/source/configuration hashes and the random seed. Scenario outputs retain the perturbed inputs and corresponding scores.

The membership functions, rules, priors and probability entries are explicit modelling assumptions. Bayesian outputs are model-implied conditional risk scores with no outcome calibration. Sensitivity conclusions concern the declared model and perturbation bounds. The full mathematical specification, including the fuzzy model's ties and local non-monotonic behaviour, is documented in `METHOD_SPEC.md`.

## Repository contents

- `reanalyse_clause8.py`: input validation, model evaluation, ranking and sensitivity analysis.
- `model_config.json`: domains, memberships, priors, rules and sensitivity settings.
- `rules.csv`: all 27 fuzzy rules and selector values.
- `cpt.csv`: all 27 binary conditional-probability rows.
- `METHOD_SPEC.md`: equations and computational conventions.
- `make_figure.py`: mean-rank figure generated from local results.
- `requirements.txt`: tested dependency versions.
- `.gitignore`: excludes local data, results and document artifacts.

Keep datasets and generated results outside the repository when using or distributing the software.
