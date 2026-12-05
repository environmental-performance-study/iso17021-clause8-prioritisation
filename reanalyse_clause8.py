#!/usr/bin/env python3
"""Reanalyse a locally supplied checklist with explicit decision-aid models.

No study observations or numerical research results are embedded in this file.
Model parameters are read from model_config.json. Outputs remain local.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import itertools
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

METHODS = ("WCGP", "FIS", "BN", "Consensus")
STATES = ("Low", "Medium", "High")
OUTPUTS = ("Low", "Moderate", "Elevated", "High", "Very_high")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    def convert(x):
        if isinstance(x, dict):
            return {str(k): convert(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [convert(v) for v in x]
        if isinstance(x, np.ndarray):
            return convert(x.tolist())
        if isinstance(x, np.generic):
            return x.item()
        return x
    Path(path).write_text(json.dumps(convert(value), indent=2, allow_nan=False) + "\n")


def memberships(values):
    """L(0,0,.5), M(0,.5,1), H(.5,1,1), including both endpoints."""
    x = np.asarray(values, dtype=float)
    if not np.isfinite(x).all() or (x < 0).any() or (x > 1).any():
        raise ValueError("Normalized inputs must be finite and in [0, 1].")
    return np.stack((np.maximum(1 - 2*x, 0),
                     1 - np.abs(2*x - 1),
                     np.maximum(2*x - 1, 0)), axis=-1)


def make_model(config):
    expected_triangles = dict(zip(OUTPUTS, [[0,10,20], [20,30,40], [40,50,60], [60,70,80], [80,90,100]]))
    if config["fis_output_triangles"] != expected_triangles or config["state_anchors"] != [0, .5, 1]:
        raise ValueError("This analytic implementation requires the documented fixed membership geometry.")
    c = config["cpt_formula"]
    anchors = np.asarray(config["state_anchors"], dtype=float)
    boundaries = np.asarray(config["fis_consequent_upper_bounds"], dtype=float)
    cpt = np.empty((3, 3, 3), dtype=float)
    rules = []
    for gi, ii, ui in itertools.product(range(3), repeat=3):
        g, i, u = anchors[[gi, ii, ui]]
        p = (c["intercept"] + c["gap"]*g + c["impact"]*i +
             c["uncertainty"]*u + c.get("gap_impact", 0)*g*i)
        p = round(float(p), 12)
        if not 0 <= p <= 1:
            raise ValueError("CPT probability outside [0,1].")
        cpt[gi, ii, ui] = p
        category = int(np.searchsorted(boundaries, p, side="left"))
        if category >= 5:
            raise ValueError("FIS rule-selector ranges do not cover this CPT.")
        rules.append(dict(rule_id=len(rules)+1, gap_state=STATES[gi],
                          impact_state=STATES[ii], uncertainty_state=STATES[ui],
                          selector=p, consequent=OUTPUTS[category], weight=1.0,
                          gap_index=gi, impact_index=ii, uncertainty_index=ui,
                          consequent_index=category))
    priors = np.asarray(config["root_priors"], dtype=float)
    if priors.shape != (3, 3) or (priors <= 0).any() or not np.allclose(priors.sum(1), 1):
        raise ValueError("Three normalized positive root priors are required.")
    return cpt, rules, priors


def centroid_exact(activation):
    """Exact centroid of five disjoint symmetric triangles after min clipping.

    Triangles have centers 10,30,50,70,90 and half-width 10. Their supports
    meet only at zero-height endpoints. A triangle clipped at height h has
    area 20h-10h² and retains its center, so the union's moment is exact.
    """
    a = np.asarray(activation, dtype=float)
    areas = 20*a-10*a*a
    area = areas.sum(-1)
    moment = (areas*np.arange(10, 100, 20)).sum(-1)
    if (area <= 0).any():
        raise RuntimeError("Empty aggregated fuzzy output.")
    return moment/area


def evaluate(gap, impact, uncertainty, config, model=None):
    gap, impact, uncertainty = np.broadcast_arrays(gap, impact, uncertainty)
    cpt, rules, priors = model or make_model(config)
    if ((gap < 0) | (gap > 100)).any() or ((impact < 3) | (impact > 5)).any():
        raise ValueError("Gap/impact outside the specified domains.")
    mu = [memberships(gap/100), memberships((impact-3)/2), memberships(uncertainty)]
    activation = np.zeros(gap.shape+(5,), dtype=float)
    for rule in rules:
        fire = np.minimum(np.minimum(mu[0][..., rule["gap_index"]],
                                    mu[1][..., rule["impact_index"]]),
                          mu[2][..., rule["uncertainty_index"]])
        k = rule["consequent_index"]
        activation[..., k] = np.maximum(activation[..., k], fire)
    fis = centroid_exact(activation)
    posterior = []
    for likelihood, prior in zip(mu, priors):
        weights = likelihood*prior
        posterior.append(weights/weights.sum(-1, keepdims=True))
    # Exact summation over all 27 parent states, after virtual-evidence updating.
    bn = np.einsum("...g,...i,...u,giu->...", *posterior, cpt, optimize=True)*100
    wcgp = gap*impact
    values = np.stack((wcgp, fis, bn), axis=-1)
    # Identical numerical values are tied; 10 decimals suppress floating noise.
    ranks = np.stack([rankdata(-np.round(values[..., j], 10), axis=-1,
                               method="average") for j in range(3)], axis=-1)
    mean_rank = ranks.mean(-1)
    consensus = rankdata(np.round(mean_rank, 10), axis=-1, method="min")
    return dict(values=values, method_ranks=ranks, mean_rank=mean_rank,
                consensus=consensus, activation=activation)


def rank_metrics(result, baseline, k=5):
    """Tie-aware top-k membership: guaranteed rank_max<=k; possible rank_min<=k.

    Fractional membership assigns remaining top-k places equally within the
    boundary tie block. No row identifiers are used to break ties.
    """
    metrics = {}
    for j, method in enumerate(METHODS):
        v = -result["values"][..., j] if j < 3 else result["mean_rank"]
        b = -baseline["values"][..., j] if j < 3 else baseline["mean_rank"]
        v, b = np.round(v, 10), np.round(b, 10)
        ranks = rankdata(v, axis=-1, method="average")
        lower = rankdata(v, axis=-1, method="min")
        upper = rankdata(v, axis=-1, method="max")
        guaranteed = upper <= k
        possible = lower <= k
        fractional = np.clip((k-lower+1)/(upper-lower+1), 0, 1)
        b_lower, b_upper = rankdata(b, method="min"), rankdata(b, method="max")
        b_guaranteed = b_upper <= k
        b_possible = b_lower <= k
        br = rankdata(b, method="average")
        centered = ranks - ranks.mean(-1, keepdims=True)
        bc = br - br.mean()
        rho = np.sum(centered*bc, axis=-1)/np.sqrt(np.sum(centered**2, axis=-1)*np.sum(bc**2))
        metrics[method] = dict(ranks=ranks, guaranteed=guaranteed,
                              possible=possible, fractional=fractional,
                              boundary_tie=(possible.sum(-1) > k), spearman=rho,
                              baseline_guaranteed=b_guaranteed,
                              baseline_possible=b_possible,
                              retained_guaranteed=np.sum(guaranteed & b_guaranteed, axis=-1),
                              retained_possible=np.sum(possible & b_possible, axis=-1))
    return metrics


def load_input(path):
    data = pd.read_csv(path)
    expected = ["requirement", "score", "gap", "impact", "uncertainty"]
    missing = set(expected)-set(data.columns)
    if missing:
        raise ValueError("Missing columns: "+", ".join(sorted(missing)))
    if len(data) < 6 or data.requirement.isna().any() or data.requirement.duplicated().any():
        raise ValueError("At least six uniquely identified requirements are needed.")
    for name in expected[1:]:
        data[name] = pd.to_numeric(data[name], errors="raise")
    if not np.isfinite(data[expected[1:]].to_numpy()).all():
        raise ValueError("Missing or non-finite input.")
    if not data.score.isin([0, 1, 2]).all():
        raise ValueError("Checklist scores must be 0,1,2.")
    if not np.allclose(data.gap, (2-data.score)*50):
        raise ValueError("Gap must equal (2-score)*50.")
    if not data.impact.between(3, 5).all() or not data.uncertainty.between(0, 1).all():
        raise ValueError("Impact must be in[3,5], uncertainty in[0,1].")
    return data


def export_group(name, ids, metadata, impact, uncertainty, baseline, gap, config, output):
    clipped_i = np.clip(impact, 3, 5)
    clipped_u = np.clip(uncertainty, 0, 1)
    i_clip = impact != clipped_i
    u_clip = uncertainty != clipped_u
    result = evaluate(gap, clipped_i, clipped_u, config)
    metrics = rank_metrics(result, baseline)
    rows, per_item, summaries = [], [], {}
    for method, m in metrics.items():
        for s in range(len(impact)):
            rows.append(dict(group=name, scenario=s+1, method=method,
                             spearman=m["spearman"][s],
                             retained_guaranteed=m["retained_guaranteed"][s],
                             retained_possible=m["retained_possible"][s],
                             top5_guaranteed_size=m["guaranteed"][s].sum(),
                             top5_possible_size=m["possible"][s].sum(),
                             boundary_tie=bool(m["boundary_tie"][s]),
                             clipped_impact_count=int(i_clip[s].sum()),
                             clipped_uncertainty_count=int(u_clip[s].sum()),
                             **metadata[s]))
        for i, req in enumerate(ids):
            per_item.append(dict(group=name, method=method, requirement=req,
                                 minimum_rank=m["ranks"][:, i].min(),
                                 maximum_rank=m["ranks"][:, i].max(),
                                 guaranteed_top5_fraction=m["guaranteed"][:, i].mean(),
                                 possible_top5_fraction=m["possible"][:, i].mean(),
                                 fractional_top5_membership=m["fractional"][:, i].mean()))
        summaries[method] = dict(
            runs=len(impact), baseline_guaranteed_top5=[ids[i] for i in np.flatnonzero(m["baseline_guaranteed"])],
            baseline_possible_top5=[ids[i] for i in np.flatnonzero(m["baseline_possible"])],
            baseline_possible_size=int(m["baseline_possible"].sum()),
            retained_guaranteed_min=int(m["retained_guaranteed"].min()),
            retained_guaranteed_max=int(m["retained_guaranteed"].max()),
            all_baseline_guaranteed_retained_runs=int((m["retained_guaranteed"]==m["baseline_guaranteed"].sum()).sum()),
            retained_possible_min=int(m["retained_possible"].min()),
            boundary_tie_runs=int(m["boundary_tie"].sum()),
            spearman_min=float(m["spearman"].min()),
            spearman_median=float(np.median(m["spearman"])),
            spearman_max=float(m["spearman"].max()))
    pd.DataFrame(rows).to_csv(output/f"{name}_scenario_metrics.csv", index=False)
    pd.DataFrame(per_item).to_csv(output/f"{name}_item_stability.csv", index=False)
    # Keep actual perturbed inputs so every sensitivity run is reproducible.
    np.savez_compressed(output/f"{name}_arrays.npz", impact=clipped_i, uncertainty=clipped_u,
                        impact_proposed=impact, uncertainty_proposed=uncertainty,
                        scores=result["values"], mean_rank=result["mean_rank"],
                        consensus=result["consensus"])
    return dict(methods=summaries, proposed_impact_entries=int(impact.size),
                proposed_uncertainty_entries=int(uncertainty.size),
                clipped_impact_entries=int(i_clip.sum()), clipped_uncertainty_entries=int(u_clip.sum()),
                scenarios_with_clipping=int((i_clip.any(1)|u_clip.any(1)).sum()))


def validate_numerics(config, model, baseline, input_data):
    cpt, rules, priors = model
    rng = np.random.default_rng(813)
    checks = {"complete_27_rules": len(rules)==27,
              "normalized_binary_cpt": bool(np.allclose(cpt+(1-cpt), 1)),
              "cpt_probability_bounds": bool(((cpt >= 0)&(cpt <= 1)).all()),
              "normalized_root_priors": bool(np.allclose(priors.sum(1), 1)),
              "input_membership_partition": bool(np.allclose(memberships(np.linspace(0, 1, 1001)).sum(-1), 1)),
              "positive_fuzzy_coverage": bool((baseline["activation"].max(-1)>0).all())}
    activations = np.vstack((baseline["activation"], rng.uniform(0, 1, (30, 5))))
    exact = centroid_exact(activations)
    grid = np.linspace(0, 100, 100001)
    centers = np.arange(10, 100, 20)
    sets = np.maximum(1-np.abs(grid[:, None]-centers)/10, 0)
    numerical = []
    for activation in activations:
        aggregate = np.minimum(activation, sets).max(1)
        numerical.append(np.trapezoid(grid*aggregate, grid)/np.trapezoid(aggregate, grid))
    error = float(np.max(np.abs(exact-numerical)))
    checks["centroid_max_abs_error_vs_0p001_grid"] = error
    assert error < 2e-6, error
    c = config["cpt_formula"]
    g, i, u = input_data.gap.to_numpy()/100, (input_data.impact.to_numpy()-3)/2, input_data.uncertainty.to_numpy()
    closed = 100*(c["intercept"]+c["gap"]*g+c["impact"]*i+c["uncertainty"]*u+c.get("gap_impact", 0)*g*i)
    error_bn = float(np.max(np.abs(closed-baseline["values"][:, 2])))
    checks["bn_enumeration_max_abs_error_vs_closed_form"] = error_bn
    if np.allclose(priors, 1/3):
        assert error_bn < 1e-10
    checks["cpt_monotone_at_state_anchors"] = bool(all((np.diff(cpt, axis=a)>=-1e-12).all() for a in range(3)))
    # A monotone rule table alone does not guarantee a globally monotone centroid surface.
    grid3 = np.linspace(0, 1, 21)
    gg, ii, uu = np.meshgrid(grid3, grid3, grid3, indexing="ij")
    surf = evaluate(gg*100, 3+2*ii, uu, config)["values"][..., 1]
    checks["fis_grid_monotonicity_21_per_axis"] = {key:float(np.diff(surf, axis=a).min()) for a, key in enumerate(["gap", "impact", "uncertainty"])}
    return checks


def run(args):
    config = json.loads(args.config.read_text())
    output = args.output
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new or empty output directory.")
    output.mkdir(parents=True, exist_ok=True)
    data = load_input(args.input)
    model = make_model(config)
    gap, impact, uncertainty = (data[x].to_numpy(dtype=float) for x in ("gap", "impact", "uncertainty"))
    result = evaluate(gap, impact, uncertainty, config, model)
    final = data.copy()
    for j, key in enumerate(["wcgp", "fis_risk", "bn_percent"]):final[key] = result["values"][:, j]
    for j, key in enumerate(["wcgp_rank", "fis_rank", "bn_rank"]):final[key] = result["method_ranks"][:, j]
    final["mean_rank"] = result["mean_rank"]
    final["consensus_rank"] = result["consensus"].astype(int)
    final.to_csv(output/"baseline_results.csv", index=False, float_format="%.12g")
    correlations = {}
    for a, b in itertools.combinations(range(3), 2):
        correlations[f"{METHODS[a]}_{METHODS[b]}"] = float(spearmanr(result["values"][:, a], result["values"][:, b]).statistic)
    # A prespecified baseline-only structural BN check; retain the primary FIS rules.
    alternative_config = dict(config)
    alternative_config["cpt_formula"] = config["bn_structural_alternative"]
    alternative_cpt, _, _ = make_model(alternative_config)
    alternate = evaluate(gap, impact, uncertainty, config,
                         (alternative_cpt, model[1], model[2]))
    comparison = pd.DataFrame(dict(requirement=data.requirement,
                         primary_bn_percent=result["values"][:, 2],
                         alternative_bn_percent=alternate["values"][:, 2],
                         primary_bn_rank=result["method_ranks"][:, 2],
                         alternative_bn_rank=alternate["method_ranks"][:, 2],
                         primary_consensus=result["consensus"],
                         alternative_consensus=alternate["consensus"],
                         primary_mean_rank=result["mean_rank"],
                         alternative_mean_rank=alternate["mean_rank"]))
    comparison.to_csv(output/"bn_structural_alternative.csv", index=False, float_format="%.12g")
    alternative_metrics = rank_metrics(alternate, result)
    structural_summary = {method:dict(spearman=float(m["spearman"]),
                              guaranteed_top5_count=int(m["guaranteed"].sum()),
                              possible_top5_count=int(m["possible"].sum()),
                              retained_guaranteed=int(m["retained_guaranteed"]),
                              boundary_tie=bool(m["boundary_tie"]))
                          for method, m in alternative_metrics.items()}
    rules = pd.DataFrame(model[1])
    rules.drop(columns=["gap_index", "impact_index", "uncertainty_index", "consequent_index"]).to_csv(output/"rules.csv", index=False)
    cpt_rows = []
    for gi, ii, ui in itertools.product(range(3), repeat=3):
        p = model[0][gi, ii, ui]
        cpt_rows.append(dict(gap_state=STATES[gi], impact_state=STATES[ii], uncertainty_state=STATES[ui], p_high=p, p_not_high=1-p))
    pd.DataFrame(cpt_rows).to_csv(output/"cpt.csv", index=False, float_format="%.12g")
    write_json(output/"numerical_validation.json", validate_numerics(config, model, result, data))
    ids = data.requirement.tolist()
    iscen, uscen, meta = [], [], []
    for item in range(len(data)):
        for variable in ("impact", "uncertainty"):
            for factor in (.9, 1.1):
                ic, uc = impact.copy(), uncertainty.copy()
                (ic if variable=="impact" else uc)[item] *= factor
                iscen.append(ic);uscen.append(uc)
                meta.append(dict(varied_requirement=ids[item], varied_input=variable, multiplier=factor))
    groups = {}
    groups["one_at_a_time"] = export_group("one_at_a_time", ids, meta, np.asarray(iscen), np.asarray(uscen), result, gap, config, output)
    rng = np.random.default_rng(args.seed)
    factors = rng.uniform(.9, 1.1, size=(args.runs, len(data), 2))
    groups["joint_random"] = export_group("joint_random", ids, [{} for _ in range(args.runs)], impact*factors[..., 0], uncertainty*factors[..., 1], result, gap, config, output)
    stress = list(itertools.product((.9, 1.1), repeat=2))
    groups["global_corners"] = export_group("global_corners", ids, [dict(impact_multiplier=a, uncertainty_multiplier=b) for a,b in stress], np.asarray([impact*a for a,b in stress]), np.asarray([uncertainty*b for a,b in stress]), result, gap, config, output)
    summary = dict(model_status="New explicitly specified reanalysis; not reproduction of an undocumented implementation", n_requirements=len(data), counts={str(k):int((data.score==k).sum()) for k in [0,1,2]}, score_total=int(data.score.sum()), score_possible=2*len(data), conformity_percent=float(data.score.sum()/(2*len(data))*100), gap_percent=float(100-data.score.sum()/(2*len(data))*100), correlations=correlations, bn_structural_alternative=structural_summary, sensitivity=groups)
    write_json(output/"summary.json", summary)
    write_json(output/"run_manifest.json", dict(status="complete",input_sha256=sha256(args.input), config_sha256=sha256(args.config), source_sha256=sha256(__file__), seed=args.seed, joint_runs=args.runs, one_at_a_time_runs=4*len(data), global_corner_runs=4, python_version=platform.python_version(), package_versions={n:importlib.metadata.version(n) for n in ["numpy","scipy","pandas"]}, interpretation="Sensitivity is conditional on this specified design, fixed checklist gaps and bounded perturbations; no external outcome calibration or independent expert validation is claimed.", output_files=sorted(x.name for x in output.iterdir())))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--runs", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20261204)
    args = p.parse_args()
    if args.runs < 1:
        p.error("--runs must be positive")
    run(args)
