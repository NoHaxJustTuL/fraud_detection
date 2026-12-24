"""``fraudrt train`` and ``fraudrt evaluate`` (M3a); ``transfer`` / ``ablate`` (M3b) are added below.

* ``transfer`` -> ``reports/metrics/transfer.json`` + ``reports/figures/transfer_*.png`` (frozen artifacts only).
* ``ablate --dataset ulb|zenodo_v7 [--suite full|key]`` -> ``reports/metrics/ablate_<ds>.json`` + figures:
  post-hoc stress tests with the frozen config, evaluated on test; nothing flows back into the artifact.

* ``train --dataset ulb|zenodo_v7 [--quick]`` -> ``models/<ds>-lgbm-<ts>/`` + ``<ds>-latest`` symlink +
  ``reports/metrics/train_<ds>.json`` + ``reports/figures/model_<ds>_iterations.png``. Uses train/val only.
* ``evaluate --dataset ... [--model REF]`` -> ``reports/metrics/eval_<ds>.json`` + PR and reliability figures.
  Reads the frozen artifact and scores test once.

``--quick`` is for smoke runs only: one grid point and a 200-round cap; it writes ``train_<ds>_quick.json``
and does not move ``<ds>-latest`` (evaluate it with ``--model <model_id>``). The default is the full grid.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fraudrt.config import Config, canonical_dataset

DATASET_CHOICES = ("ulb", "zenodo", "zenodo_v7")


def _path_overrides(args: argparse.Namespace) -> dict:
    return {"paths.models": args.models_dir, "paths.reports": args.reports_dir}


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--dataset", required=True, choices=DATASET_CHOICES, help="dataset to use")
    p.add_argument("--models-dir", default=None, help="override paths.models")
    p.add_argument("--reports-dir", default=None, help="override paths.reports (metrics/ and figures/ inside)")
    p.set_defaults(overrides=_path_overrides)


def register(sub: argparse._SubParsersAction) -> None:
    t = sub.add_parser("train", help="fit LR + the LightGBM grid on train/val and save a frozen artifact")
    _add_common(t)
    t.add_argument("--quick", action="store_true",
                   help="smoke run: 1 grid point, 200 rounds; writes train_<ds>_quick.json, keeps <ds>-latest")
    t.add_argument("--no-latest", action="store_true", help="do not repoint <ds>-latest at the new artifact")
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("evaluate", help="score the test split once with a frozen artifact")
    _add_common(e)
    e.add_argument("--model", default=None, help="model id or path (default <ds>-latest)")
    e.add_argument("--bootstrap", type=int, default=1000, help="bootstrap resamples B (default 1000)")
    e.add_argument("--cv", choices=("auto", "on", "off"), default="auto",
                   help="random 5-fold CV optimism check (auto: ULB only)")
    e.add_argument("--no-shap", action="store_true", help="skip global mean |SHAP|")
    e.add_argument("--no-unsupervised", action="store_true", help="skip IsolationForest / Mahalanobis")
    e.set_defaults(func=cmd_evaluate)

    # ---- M3b: `transfer` and `ablate` are registered here by a later milestone (fraudrt.modeling.transfer /
    # ---- fraudrt.modeling.ablations). Keep train/evaluate above unchanged.
    x = sub.add_parser("transfer", help="cross-score the frozen ULB and Zenodo artifacts; shift, drift and OOD "
                                        "statistics -> reports/metrics/transfer.json")
    x.add_argument("--ulb-model", default="ulb-latest", help="ULB model id or path (default ulb-latest)")
    x.add_argument("--zenodo-model", default="zenodo_v7-latest", help="Zenodo model id or path")
    x.add_argument("--threads", type=int, default=4, help="LightGBM threads for the domain classifier (default 4)")
    x.add_argument("--models-dir", default=None, help="override paths.models")
    x.add_argument("--reports-dir", default=None, help="override paths.reports (metrics/ and figures/ inside)")
    x.add_argument("--no-figures", action="store_true", help="skip reports/figures/transfer_*.png")
    x.set_defaults(func=cmd_transfer, overrides=_path_overrides)

    a = sub.add_parser("ablate", help="post-hoc stress tests with the frozen config, evaluated on test "
                                      "-> reports/metrics/ablate_<ds>.json")
    _add_common(a)
    a.add_argument("--model", default=None, help="model id or path (default <ds>-latest)")
    a.add_argument("--suite", choices=("full", "key"), default="full",
                   help="full (default) or key: Zenodo's four key ablations / ULB without SMOTE")
    a.add_argument("--threads", type=int, default=4, help="LightGBM threads (default 4)")
    a.add_argument("--rounds", type=int, default=None,
                   help="cap LightGBM rounds (default: the artifact's k; a cap is reported as REDUCED)")
    a.add_argument("--bootstrap", type=int, default=1000, help="bootstrap resamples B for CIs (default 1000)")
    a.add_argument("--no-figures", action="store_true", help="skip reports/figures/ablate_<ds>_*.png")
    a.set_defaults(func=cmd_ablate)


def _write_report(cfg: Config, report: dict, out: Path) -> None:
    """Write a report JSON with its artifact and figure paths stored relative to the project root."""
    from fraudrt.modeling.artifact import dump_json

    if "artifact" in report:
        report["artifact"] = cfg.rel(report["artifact"])
    if "figures" in report:
        report["figures"] = [cfg.rel(f) for f in report["figures"]]
    dump_json(report, out)


def cmd_train(args: argparse.Namespace, cfg: Config) -> int:
    from fraudrt.data.loaders import load_processed, raw_md5s
    from fraudrt.modeling import lgbm
    from fraudrt.modeling.evaluate import plot_iterations

    ds = canonical_dataset(args.dataset)
    df = load_processed(ds, cfg)
    manifest = Path(cfg.paths.processed) / "manifest.json"
    processed_md5 = json.loads(manifest.read_text()).get(ds, {}).get("md5") if manifest.is_file() else None
    points = lgbm.grid_points(lgbm.QUICK_GRID_VALUES if args.quick else lgbm.FULL_GRID_VALUES)
    max_rounds = lgbm.QUICK_MAX_ROUNDS if args.quick else lgbm.MAX_ROUNDS
    print(f"training {ds}: LR grid + {len(points)} LightGBM configs x {max_rounds} rounds (train/val only)")
    res = lgbm.train_artifact(
        df,
        ds,
        models_dir=cfg.paths.models,
        audit={"base_rate": cfg.audit.base_rate_for(ds), "near_miss_rate": cfg.audit.near_miss_rate,
               "near_miss_frac": cfg.audit.near_miss_frac},
        data_md5={name: md5 for name, md5 in raw_md5s(cfg.paths.raw).items() if name.startswith(ds)},
        points=points,
        max_rounds=max_rounds,
        quick=args.quick,
        update_latest=not (args.no_latest or args.quick),
        extra={"processed_md5": {f"{ds}.parquet": processed_md5}},
    )
    suffix = "_quick" if args.quick else ""
    fig = plot_iterations(Path(cfg.paths.figures) / f"model_{ds}_iterations{suffix}.png", res.grid,
                          f"{ds}: val curves of the chosen config (val is in-sample to selection)")
    res.report["figures"] = [str(fig)]
    out = Path(cfg.paths.metrics) / f"train_{ds}{suffix}.json"
    _write_report(cfg, res.report, out)

    m, val = res.metadata, res.report["metrics_val"]
    pol = m["policy"]
    print(f"model    {m['model_id']}  ({cfg.rel(res.path)})")
    print(f"choice   {m['grid_choice']}  k={m['best_iteration']} (cap {m['grid']['max_rounds']})")
    print(f"val      PR-AUC {val['lgbm']['pr_auc']:.4f}  ROC-AUC {val['lgbm']['roc_auc']:.4f}  "
          f"(LR C={res.baseline.C:g} {res.baseline.class_weight}: {val['baseline_lr']['pr_auc']:.4f})  "
          "[in-sample to selection]")
    print(f"platt    a={m['calibration']['a']:.4f} b={m['calibration']['b']:.4f}")
    print(f"policy   t_block={pol['t_block']} t_review={pol['t_review']} "
          f"expected alerts/1000={pol['expected_alerts_per_1000']:.3f}")
    for note in m["notes"]:
        if note.startswith(("SEPARABILITY", "k hit", "QUICK", "no BLOCK")):
            print(f"NOTE     {note}")
    print(f"wrote    {cfg.rel(out)}, {cfg.rel(fig)}")
    if args.quick:
        print(f"         (--quick: {ds}-latest unchanged; evaluate with --model {m['model_id']})")
    return 0


def cmd_evaluate(args: argparse.Namespace, cfg: Config) -> int:
    from fraudrt.data.loaders import load_processed
    from fraudrt.modeling.artifact import load_artifact
    from fraudrt.modeling.evaluate import evaluate_artifact

    ds = canonical_dataset(args.dataset)
    art = load_artifact(args.model or f"{ds}-latest", cfg.paths.models)
    if art.dataset != ds:
        print(f"error: model {art.model_id} was trained on {art.dataset}, not {ds} (cross-scoring is `transfer`)")
        return 2
    quick = bool(art.metadata.get("grid", {}).get("quick"))
    cv = args.cv == "on" or (args.cv == "auto" and ds == "ulb" and not quick)
    df = load_processed(ds, cfg)
    report = evaluate_artifact(
        art, df, B=args.bootstrap, cv=cv, shap=not args.no_shap, unsupervised=not args.no_unsupervised,
        figures_dir=None if quick else Path(cfg.paths.figures),
    )
    out = Path(cfg.paths.metrics) / f"eval_{ds}{'_quick' if quick else ''}.json"
    _write_report(cfg, report, out)

    rk, pol = report["ranking"], report["policy"]["metrics"]
    ap, lr, d = rk["lgbm"]["pr_auc"], rk["baseline_lr"]["pr_auc"], rk["delta_pr_auc_lgbm_minus_lr"]
    print(f"model    {art.model_id}  k={report['best_iteration']}  test n={report['n']:,} "
          f"known frauds={report['known_frauds']}")
    print(f"PR-AUC   LightGBM {ap['point']:.4f} [{ap['ci95'][0]:.3f}, {ap['ci95'][1]:.3f}]   "
          f"LR {lr['point']:.4f} [{lr['ci95'][0]:.3f}, {lr['ci95'][1]:.3f}]   "
          f"ROC-AUC {rk['lgbm']['roc_auc']['point']:.4f}")
    print(f"delta    {d['point']:+.4f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]: {d['interpretation']}")
    print(f"policy   alerts {pol['alerts']} ({pol['alerts_per_1000']:.2f}/1000, "
          f"{pol['alerts_per_event_day']:.0f}/event-day)  BLOCK {pol['block']['n']} @ precision "
          f"{pol['block']['precision']:.3f}  recall of known frauds {pol['recall_known_frauds']:.3f}  "
          f"net savings {pol['savings']['net']:,.0f} (BLOCK-only {pol['savings']['block_only']['net']:,.0f})")
    if report.get("incumbent"):
        inc = report["incumbent"]
        print(f"incumbent (agreement with logged labels) TP {inc['block_tp']} FP {inc['block_fp']} "
              f"FN {inc['block_fn']} AP {inc['pr_auc_fraud_probability']:.3f}")
    if report.get("random_cv"):
        print(f"random CV PR-AUC {report['random_cv']['mean_pr_auc']:.4f} (optimism check, reported only)")
    off = [k for k, v in report["planning_check"].items() if v["ok"] is False]
    print(f"planning check: {'all within tolerance' if not off else 'OFF: ' + ', '.join(off)}")
    print(f"wrote    {cfg.rel(out)}" + "".join(f", {f}" for f in report.get("figures", [])))
    return 0


def _planning_line(checks: dict) -> str:
    off = [k for k, v in checks.items() if v["ok"] is False]
    missing = [k for k, v in checks.items() if v["ok"] is None]
    line = "all within tolerance" if not off else "OFF: " + ", ".join(off)
    return line + (f" (not run: {', '.join(missing)})" if missing else "")


def cmd_transfer(args: argparse.Namespace, cfg: Config) -> int:
    from fraudrt.data.loaders import load_processed
    from fraudrt.modeling.artifact import load_artifact
    from fraudrt.modeling.transfer import run_transfer

    ulb = load_artifact(args.ulb_model, cfg.paths.models)
    zen = load_artifact(args.zenodo_model, cfg.paths.models)
    if (ulb.dataset, zen.dataset) != ("ulb", "zenodo_v7"):
        print(f"error: expected a ulb and a zenodo_v7 model, got {ulb.dataset} / {zen.dataset}")
        return 2
    mon = cfg.monitor
    report = run_transfer(
        ulb, load_processed("ulb", cfg), zen, load_processed("zenodo_v7", cfg),
        window=mon.window_n, psi_warn=mon.psi_warn, psi_alarm=mon.psi_alarm, min_n_alarm=mon.min_n_alarm,
        poisson_p=mon.poisson_p, num_threads=args.threads,
        figures_dir=None if args.no_figures else Path(cfg.paths.figures),
    )
    out = Path(cfg.paths.metrics) / "transfer.json"
    _write_report(cfg, report, out)

    uz, zu = report["ulb_on_zenodo"], report["zenodo_on_ulb"]
    dc, dr = report["domain_classifier"], report["drift"]
    sp = dr["score_psi"]
    ood = report["ood_false_positives"]
    print(f"ULB model on Zenodo {uz['target_splits']}: PR-AUC {uz['ranking']['lgbm']['pr_auc']:.4f} ROC-AUC "
          f"{uz['ranking']['lgbm']['roc_auc']:.4f}; alerts {uz['alerts']['model_only']['alerts_per_1000']:.2f}/1000 "
          f"vs expected {uz['policy']['expected_alerts_per_1000_val']:.2f} ({uz['ratio_to_expected']:.2f}x) and ULB "
          f"test {uz['own_test_alerts_per_1000']:.2f} ({uz['ratio_to_own_test']:.2f}x)")
    print(f"Zenodo model on ULB test: PR-AUC LightGBM {zu['ranking']['lgbm']['pr_auc']:.4f}, "
          f"LR {zu['ranking']['baseline_lr']['pr_auc']:.4f}")
    print(f"feature shift: {report['feature_shift']['n_psi_ge_0.25']}/{report['feature_shift']['n_features']} "
          f"features with PSI >= 0.25; domain classifier ROC-AUC LightGBM {dc['lgbm']['roc_auc']:.4f}, "
          f"LR {dc['lr']['roc_auc']:.4f} (held out)")
    for key in ("ulb_own_test", "zenodo_own_test", "zenodo_through_ulb_test"):
        s = sp[key]["summary"]
        print(f"score PSI {key:<24} p50 {s['p50']:.4f} max {s['max']:.4f} over {s['n']} windows; prefix "
              + " ".join(f"{n}:{v:.2f}" for n, v in sp[key]["prefix"].items()))
    at = dr["alert_rate_test"]["ulb_own_test"]
    fp = dr["feature_psi"]["ulb_own_test"]["max_over_all_features"]
    print(f"Poisson alert-rate test on ULB test: {at['every_tx']['alarms']} alarms in {at['every_tx']['n_tests']:,} "
          f"tests (every tx), {at['non_overlapping']['alarms']} in {at['non_overlapping']['n_windows']} windows; "
          f"raw-feature PSI >= alarm in {fp['frac_windows_ge_alarm']:.0%} of windows (informational)")
    print(f"OOD false positives: ULB {ood['ulb']['ood']}/{ood['ulb']['rows']:,}, Zenodo "
          f"{ood['zenodo_v7']['ood']}/{ood['zenodo_v7']['rows']:,} (val+test)")
    print(f"planning check: {_planning_line(report['planning_check'])}")
    print(f"wrote    {cfg.rel(out)}" + "".join(f", {f}" for f in report.get("figures", []))
          + f"  ({report['seconds']:.0f}s)")
    return 0


def cmd_ablate(args: argparse.Namespace, cfg: Config) -> int:
    from fraudrt.data.loaders import load_processed
    from fraudrt.modeling.ablations import default_plan, run_ablations
    from fraudrt.modeling.artifact import load_artifact

    ds = canonical_dataset(args.dataset)
    art = load_artifact(args.model or f"{ds}-latest", cfg.paths.models)
    if art.dataset != ds:
        print(f"error: model {art.model_id} was trained on {art.dataset}, not {ds}")
        return 2
    plan = default_plan(ds, args.suite)
    if args.rounds is not None:
        from dataclasses import replace

        plan = replace(plan, rounds=args.rounds)
    print(f"ablate {ds}: families {', '.join(plan.families)}; frozen config {art.metadata['grid_choice']}, "
          f"{plan.rounds or art.metadata['best_iteration']} rounds, {args.threads} threads (post-hoc, test split)")
    report = run_ablations(art, load_processed(ds, cfg), suite=args.suite, plan=plan, num_threads=args.threads,
                           B=args.bootstrap, figures_dir=None if args.no_figures else Path(cfg.paths.figures))
    out = Path(cfg.paths.metrics) / f"ablate_{ds}.json"
    _write_report(cfg, report, out)

    def f(x: float | None) -> str:
        return "   -  " if x is None else f"{x:.4f}"

    for fam, items in report["summary"].items():
        for it in items:
            lg, lr = it["lgbm"], it["lr"]
            spread = f"  [n={it['n']}, LightGBM min {f(lg['min'])}]" if it["n"] > 1 and lg else ""
            print(f"{fam:<15} {it['name']:<42} LightGBM {f(lg and lg['mean'])}  LR {f(lr and lr['mean'])}{spread}")
    print(f"planning check: {_planning_line(report['planning_check'])}")
    print(f"wrote    {cfg.rel(out)}" + "".join(f", {p}" for p in report.get("figures", []))
          + f"  ({report['seconds']:.0f}s)")
    return 0
