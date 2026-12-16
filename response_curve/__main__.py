"""Run preprocessing, data checks, training, evaluation, figures, and tables from the command line."""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent
CONFIG = json.loads((ROOT / 'config' / 'experiments.json').read_text())
CORE = PKG / 'core'


def script(*parts):
    return str(PKG.joinpath(*parts))


def run(cmd, log=None):
    """Run one script; raise if it fails. Output goes to `log` (or the console)."""
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
    cmd = [sys.executable] + [str(c) for c in cmd]
    if log is None:
        subprocess.run(cmd, check=True, env=env)
        return
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    with open(log, 'w') as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    if r.returncode != 0:
        raise RuntimeError(f'failed ({r.returncode}): {" ".join(cmd)}  -> see {log}')


def run_jobs(jobs, workers):
    """jobs: list of (name, out_dir, cmd, log). Skips jobs whose out_dir has a .done marker."""
    todo = [j for j in jobs if not (Path(j[1]) / '.done').exists()]
    print(f'  {len(jobs) - len(todo)} of {len(jobs)} jobs already finished, {len(todo)} to run', flush=True)

    def one(job):
        name, out, cmd, log = job
        t0 = time.time()
        run(cmd, log)
        (Path(out) / '.done').touch()
        print(f'  done {name} ({time.time() - t0:.0f}s)', flush=True)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for f in [ex.submit(one, j) for j in todo]:
            f.result()


# Commands.
def cmd_preprocess(a):
    work = Path(a.work)
    os.environ['NP'] = str(a.workers)
    run([script('preprocessing', 'run_preprocess_zip.py'), PKG / 'preprocessing', a.raw, work])
    run([script('preprocessing', 'merge_pp.py'), PKG / 'preprocessing', work / 'pkl', a.out])


def cmd_quality(a):
    work, out, proc = Path(a.out) / 'audit', Path(a.out), Path(a.processed)
    run([script('data_quality', 'raw_audit.py'), a.raw, proc / 'QC_participants.csv', work])
    run([script('data_quality', 'long_sess.py'), a.raw, work / 'long_sessions.csv'])
    run(
        [
            script('data_quality', 'data_validation.py'),
            proc / 'ALL_participants_1h.xlsx',
            work / 'raw_audit.pkl',
            proc / 'QC_participants.csv',
            out,
        ]
    )


def train_jobs(a, out):
    C, cv, logs = CONFIG, out / 'cv', out / 'logs'
    common = [
        '--n-folds',
        C['n_folds'],
        '--seeds',
        a.seeds,
        '--epochs',
        a.epochs,
        '--exclude',
        C['exclude'],
        '--split-seed',
        C['split_seed'],
    ]
    jobs = []
    for bb in a.backbones:
        for h in a.heads:
            for k in a.folds:
                d = cv / 'main' / f'{bb}_{h}_fold{k}'
                jobs.append(
                    (
                        d.name,
                        d,
                        [
                            script('training', 'train_backbones.py'),
                            CORE,
                            a.data,
                            d,
                            '--backbone',
                            bb,
                            '--heads',
                            h,
                            '--fold',
                            k,
                            '--lambda-c',
                            C['lambda_c'],
                        ]
                        + common,
                        logs / f'{d.name}.log',
                    )
                )
    if 'consistency' in a.parts:
        for k in a.folds:
            d = cv / 'consistency_lstm' / f'fold{k}'
            jobs.append(
                (
                    f'consistency_lstm_fold{k}',
                    d,
                    [
                        script('training', 'train_lstm_compare.py'),
                        CORE,
                        a.data,
                        d,
                        '--models',
                        'lstm_dynamics',
                        '--input-days',
                        C['input_days'],
                        '--hier',
                        '--fold',
                        k,
                    ]
                    + common,
                    logs / f'consistency_lstm_fold{k}.log',
                )
            )
    if 'sensitivity' in a.parts:
        S = C['sensitivity']
        for opt, vals, sub, tag in (
            ('--input-days', S['input_days'], 'input_length', 'in'),
            ('--horizon', S['horizon'], 'horizon', 'h'),
        ):
            for v in vals:
                for k in a.folds:
                    d = cv / sub / 'raw' / f'{S["backbone"]}_{tag}{v}_fold{k}'
                    jobs.append(
                        (
                            f'{sub}_{d.name}',
                            d,
                            [
                                script('training', 'train_backbones.py'),
                                CORE,
                                a.data,
                                d,
                                '--backbone',
                                S['backbone'],
                                '--heads',
                                ','.join(S['heads']),
                                opt,
                                v,
                                '--fold',
                                k,
                            ]
                            + common,
                            logs / f'{sub}_{d.name}.log',
                        )
                    )
    if 'sensitivity' in a.parts:
        for name, st in C['sensitivity']['training_settings'].items():
            if name.startswith('_'):
                continue
            for k in a.folds:
                d = cv / 'training_settings' / 'raw' / f'{C["sensitivity"]["backbone"]}_{name}_fold{k}'
                jobs.append(
                    (
                        f'training_settings_{d.name}',
                        d,
                        [
                            script('training', 'train_backbones.py'),
                            CORE,
                            a.data,
                            d,
                            '--backbone',
                            C['sensitivity']['backbone'],
                            '--heads',
                            ','.join(st['heads']),
                            '--fold',
                            k,
                        ]
                        + st['args']
                        + common,
                        logs / f'training_settings_{d.name}.log',
                    )
                )
    if 'holdout' in a.parts:
        Hc, hd = C['holdout'], out / 'holdout'
        ho = [
            '--seeds',
            a.seeds,
            '--epochs',
            a.epochs,
            '--exclude',
            C['exclude'],
            '--split-seed',
            C['split_seed'],
            '--n-train',
            Hc['n_train'],
        ]
        for m in Hc['lstm_models']:
            d = hd / 'lstm_compare' / m
            jobs.append(
                (
                    f'holdout_{m}',
                    d,
                    [
                        script('training', 'train_lstm_compare.py'),
                        CORE,
                        a.data,
                        d,
                        '--models',
                        m,
                        '--input-days',
                        C['input_days'],
                        '--hier',
                        '--predict-train',
                    ]
                    + ho,
                    logs / f'holdout_{m}.log',
                )
            )
        for bb in a.backbones:
            d = hd / 'backbones' / bb
            jobs.append(
                (
                    f'holdout_{bb}',
                    d,
                    [
                        script('training', 'train_backbones.py'),
                        CORE,
                        a.data,
                        d,
                        '--backbone',
                        bb,
                        '--heads',
                        ','.join(Hc['backbone_heads']),
                    ]
                    + ho,
                    logs / f'holdout_{bb}.log',
                )
            )
    return jobs


def evaluate(a, out):
    cv, logs, tab = out / 'cv', out / 'logs', out / 'tables'
    full = (
        set(a.backbones) == set(CONFIG['backbones'])
        and set(a.heads) == set(CONFIG['heads'])
        and len(a.folds) == CONFIG['n_folds']
    )
    print('[evaluate] metrics and DM tests', flush=True)
    run(
        [script('evaluation', 'evaluate_backbones.py'), cv / 'main', cv / 'eval', 'dyncons'],
        logs / 'evaluate_backbones.log',
    )
    check_reference(cv / 'eval' / 'metrics_summary.csv', out / 'reproduction_check.json')
    sk_folds = [cv / 'main' / f'gru_dyncons_fold{k}' for k in a.folds]
    if all((d / 'predictions.csv').exists() for d in sk_folds):
        # s, k of the best-performing backbone (GRU response curve model), all out of sample.
        run([script('training', 'merge_folds.py'), cv / 'gru_dyncons_merged'] + sk_folds)
        print('[evaluate] response types and s, k (GRU response curve model)', flush=True)
        run(
            [
                script('analysis', 'type_analysis.py'),
                a.data,
                cv / 'gru_dyncons_merged',
                cv / 'types',
                'gru_dyncons',
            ],
            logs / 'type_analysis.log',
        )
        if full:
            run([script('evaluation', 'evaluate_extra.py'), cv / 'eval'], logs / 'evaluate_extra.log')
            run(
                [script('evaluation', 'weighted_average.py'), cv / 'eval', cv / 'main', cv / 'types'],
                logs / 'weighted_average.log',
            )
    sens = (cv / 'input_length' / 'raw').exists() and (cv / 'horizon' / 'raw').exists()
    if sens:
        print('[evaluate] sensitivity analyses', flush=True)
        run(
            [
                script('evaluation', 'evaluate_inputlen.py'),
                cv / 'input_length' / 'raw',
                cv / 'main',
                cv / 'main',
                cv / 'input_length',
            ],
            logs / 'evaluate_inputlen.log',
        )
        run(
            [
                script('evaluation', 'evaluate_horizon.py'),
                cv / 'horizon' / 'raw',
                cv / 'main',
                cv / 'main',
                cv / 'horizon',
            ],
            logs / 'evaluate_horizon.log',
        )
        if (cv / 'training_settings' / 'raw').exists():
            run(
                [
                    script('evaluation', 'evaluate_hparam.py'),
                    cv / 'training_settings' / 'raw',
                    cv / 'main',
                    cv / 'training_settings',
                ],
                logs / 'evaluate_hparam.log',
            )
    if full and sens:
        print('[evaluate] person-level bootstrap CIs', flush=True)
        tab.mkdir(parents=True, exist_ok=True)
        run([script('evaluation', 'bootstrap_ci.py'), cv, tab], logs / 'bootstrap_ci.log')
    if (out / 'holdout' / 'lstm_compare').exists():
        run(
            [
                script('analysis', 'person_params.py'),
                a.data,
                out / 'holdout' / 'lstm_compare',
                out / 'holdout' / 'backbones',
                out / 'holdout' / 'person_params',
            ],
            logs / 'person_params.log',
        )
    return full and sens and is_complete(out)


def is_complete(out):
    """True when every evaluation output that the figures and tables read is present."""
    need = [
        'cv/eval/mse_by_type.csv',
        'cv/types/sk_by_type_tests.csv',
        'cv/input_length/metrics_summary.csv',
        'cv/horizon/metrics_summary.csv',
        'cv/training_settings/metrics_summary.csv',
        'tables/bootstrap_ci_metrics.csv',
        'holdout/person_params/param_identifiability.csv',
    ]
    return all((Path(out) / f).exists() for f in need)


def figures(a, out):
    fig, tab, logs = out / 'figures', out / 'tables', out / 'logs'
    fig.mkdir(parents=True, exist_ok=True)
    print('[figures] figures and tables', flush=True)
    run([script('figures', 'table1.py'), out, tab / 'table1.csv', a.data], logs / 'table1.log')
    for s in ('make_fig_architecture.py', 'make_fig_model_plain.py', 'make_fig_collection.py'):
        run([script('figures', s), fig], logs / f'{s[:-3]}.log')
    run([script('figures', 'make_figures_en.py'), out, tab, fig, a.data], logs / 'make_figures_en.log')
    run(
        [script('figures', 'export_tables.py'), out, tab, tab / 'table1.csv', tab / 'manuscript'],
        logs / 'export_tables.log',
    )


def check_reference(metrics_csv, out_json, rtol=1e-3):
    """Compare MSE, MAPE and R2 (all samples, seed means) with the values reported in the manuscript."""
    ref = pd.read_csv(ROOT / 'config' / 'reference_metrics.csv')
    got = pd.read_csv(metrics_csv)
    m = ref.merge(got, on=['subset', 'backbone', 'head'], suffixes=('_ref', ''))
    rows = []
    for _, r in m.iterrows():
        d = {
            k: float(abs(r[f'{k}_mean'] - r[f'{k}_mean_ref']) / abs(r[f'{k}_mean_ref']))
            for k in ('MSE', 'MAPE', 'R2')
        }
        rows.append(
            dict(
                backbone=r.backbone,
                head=r['head'],
                MSE=float(r.MSE_mean),
                MSE_reference=float(r.MSE_mean_ref),
                max_rel_diff=max(d.values()),
                matched=bool(max(d.values()) <= rtol),
            )
        )
    res = dict(compared=len(rows), matched=sum(r['matched'] for r in rows), tolerance=rtol, models=rows)
    Path(out_json).write_text(json.dumps(res, indent=1))
    print(
        f'  reference metrics: {res["matched"]} of {res["compared"]} compared models within {rtol:.0e} -> {out_json}',
        flush=True,
    )


def cmd_reproduce(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    a.parts = set(CONFIG_PARTS) - set(a.skip)
    if 'train' in a.stages:
        jobs = train_jobs(a, out)
        print(f'[train] {len(jobs)} jobs, {a.workers} parallel workers', flush=True)
        run_jobs(jobs, a.workers)
    complete = is_complete(out)
    if 'evaluate' in a.stages:
        complete = evaluate(a, out)
    if 'figures' in a.stages:
        if complete:
            figures(a, out)
        else:
            print(
                '[figures] skipped: figures and tables need the complete run (all backbones, heads, folds, sensitivity, holdout)'
            )


CONFIG_PARTS = ('consistency', 'sensitivity', 'holdout')


def main():
    ap = argparse.ArgumentParser(prog='python -m response_curve')
    sub = ap.add_subparsers(dest='command', required=True)
    p = sub.add_parser('preprocess', help='Raw logs (zip of per-participant CSV files) -> dataset_1h.npz')
    p.add_argument('--raw', required=True)
    p.add_argument('--out', default='data/processed')
    p.add_argument('--work', default='data/interim')
    p.add_argument('--workers', type=int, default=3)
    p.set_defaults(func=cmd_preprocess)
    p = sub.add_parser('quality', help='Data reliability checks')
    p.add_argument('--raw', required=True)
    p.add_argument('--processed', default='data/processed')
    p.add_argument('--out', default='runs/quality')
    p.set_defaults(func=cmd_quality)
    p = sub.add_parser('reproduce', help='Train, evaluate, and build figures and tables')
    p.add_argument('--data', default='data/processed/dataset_1h.npz')
    p.add_argument('--out', default='runs/full')
    p.add_argument('--workers', type=int, default=2, help='Parallel single-thread training jobs')
    p.add_argument('--stages', default='train,evaluate,figures', type=lambda s: s.split(','))
    p.add_argument('--backbones', default=','.join(CONFIG['backbones']), type=lambda s: s.split(','))
    p.add_argument('--heads', default=','.join(CONFIG['heads']), type=lambda s: s.split(','))
    p.add_argument(
        '--folds',
        default=','.join(map(str, range(CONFIG['n_folds']))),
        type=lambda s: [int(x) for x in s.split(',')],
    )
    p.add_argument('--seeds', type=int, default=CONFIG['seeds'])
    p.add_argument('--epochs', type=int, default=CONFIG['epochs'])
    p.add_argument(
        '--skip',
        default='',
        type=lambda s: [x for x in s.split(',') if x],
        help='Comma-separated parts to skip: ' + ', '.join(CONFIG_PARTS),
    )
    p.set_defaults(func=cmd_reproduce)
    a = ap.parse_args()
    a.func(a)


if __name__ == '__main__':
    main()
