"""Recompute the manuscript from frozen probabilities; never load pickled arrays."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from cgap.data import FILES as DATA_FILES, PUB, load
from conformal_baseline import ece, qhat, score_all
from qba_core import (Run, boot_runs, conformal_sets, group_sums, hit, holm,
                      interval, log_power, oof, tail_p, threshold, topk, weighted_budget)
from qba_split import split_source

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'experiments'
OUT = ROOT / 'reports' / 'qba'
SEED, REPS = 20261117, 4000
SYSTEMS = ('Base', '1.5B', '7B')
SETTINGS = [('Beetle UA', 'beetle', 'ua', 5), ('Beetle UQ', 'beetle', 'uq', 5),
            ('SciEnts UQ', 'scientsbank', 'uq', 3), ('SciEnts UD', 'scientsbank', 'ud', 3)]
FILES = {}


def archive(path):
    path = EXP / path
    FILES[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return np.load(path, allow_pickle=False)


def read_run(name, y, group, cy=None, questions=None):
    with archive(name + '/preds.npz') as z:
        if not np.array_equal(z['y_true'], y) or (cy is not None and not np.array_equal(z['dev_y_true'], cy)):
            raise ValueError('Label alignment: ' + name)
        if questions is not None and not np.array_equal(z['question'], questions):
            raise ValueError('Question alignment: ' + name)
        return Run(z['prob'].astype(float), y, group, z['dev_prob'].astype(float), z['dev_y_true'])


def pooled(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def summary(r):
    p, y = r.p, r.y
    cp = r.sets()
    n = cp.sum(1)
    budget = p >= threshold(p)
    b = budget.sum(1)
    hits = hit(budget, y)
    single = b == 1
    grid = np.unique(np.r_[np.arange(1, 100) / 100, p.max(1).round(3)])
    grid = grid[grid > np.sort(p.ravel())[-2 * len(p) - 1]] if p.shape[1] > 2 else grid
    grid_t = grid.min() if len(grid) else np.inf
    selected = np.argsort(-p.max(1), kind='stable')[:single.sum()]
    return dict(single_error_mass=((~hits) & single).mean(),
                selective_acc=(p[selected].argmax(1) == y[selected]).mean() if single.any() else None,
                cov=hit(cp, y).mean(), size=n.mean(), full=(n == p.shape[1]).mean(),
                single=(n == 1).mean(), ece=ece(p, y)['ece'], acc=(p.argmax(1) == y).mean(),
                f1=f1_score(y, p.argmax(1), labels=np.arange(p.shape[1]), average='macro', zero_division=0),
                budget=hits.mean(), bsize=b.mean(), bsingle=single.mean(),
                sacc=hits[single].mean() if single.any() else None,
                non_single_miss=((~hits) & ~single).mean(),
                above=(b > 2).mean(), empty=(b == 0).mean(),
                top=topk(p, y).mean(), grid=hit(p >= grid_t, y).mean())


def mean_summary(runs):
    rows = [summary(r) for r in runs]
    return {k: float(np.mean([r[k] for r in rows])) if all(r[k] is not None for r in rows) else None for k in rows[0]}


def cross_cal(runs, splits):
    # Each question participates in exactly one evaluation fold per repetition.
    matrix = []
    for fold_ids in splits:
        scores = []
        for r in runs:
            assigned = fold_ids[r.group]
            sets = np.zeros_like(r.p, dtype=bool)
            for fold in np.unique(fold_ids):
                assess = assigned == fold
                sets[assess] = conformal_sets(r.p[assess], r.p[~assess], r.y[~assess])
            scores.append([hit(sets, r.y).mean(), sets.sum(1).mean()])
        matrix.append(np.mean(scores, axis=0))
    return dict(cov=float(np.mean(matrix, axis=0)[0]), size=float(np.mean(matrix, axis=0)[1]),
                range=np.quantile(matrix, [.1, .9], axis=0)[:, 0].tolist())


def iid_control(runs):
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(20):
        a, b = np.array_split(rng.permutation(len(runs[0].p)), 2)
        vals.append(np.mean([hit(conformal_sets(r.p[b], r.p[a], r.y[a]), r.y[b]).mean() for r in runs]))
    return float(np.mean(vals))


def diagnostics(runs, draws, splits):
    result = mean_summary(runs)
    aps = []
    for seed in range(20):
        rng = np.random.default_rng(SEED + seed)
        for r in runs:
            s = score_all(r.cal, 'aps', rng)
            cut = qhat(hit(s, r.cy), .1)
            sets = score_all(r.p, 'aps', rng) <= cut
            aps.append([hit(sets, r.y).mean(), sets.sum(1).mean()])
    result['aps'] = np.mean(aps, axis=0).tolist()
    all_hits = np.mean([hit(r.sets(), r.y) for r in runs], axis=0)
    g, y = runs[0].group, runs[0].y
    ng = np.bincount(g)
    equal = (1 / ng)[None, :]
    result.update(ncal=[len(r.cy) for r in runs], seeds=[summary(r) for r in runs],
                  iid=iid_control(runs), cross=cross_cal(runs, splits),
                  equal_cov=float(np.mean(group_sums(all_hits, g) / ng)),
                  equal_budget=float(np.mean([weighted_budget(r, equal)[0] for r in runs])),
                  worst=float(np.min(group_sums(all_hits, g) / ng)),
                  by_class=[float(all_hits[y == k].mean()) if (y == k).any() else None for k in range(5)],
                  hist=np.mean([np.bincount((r.p >= threshold(r.p)).sum(1), minlength=6) / len(y) for r in runs], axis=0).tolist())
    fold_sets = [oof(r) for r in runs]
    result['oof'] = float(np.mean([hit(s, y).mean() for s in fold_sets]))
    result['oof_size'] = float(np.mean([s.sum(1).mean() for s in fold_sets]))
    result['ci'] = interval(draws[:, 0])
    result['top_gain_ci'] = interval(draws[:, 1] - draws[:, 2])
    rng = np.random.default_rng(SEED)
    answer_ci = interval(np.concatenate([all_hits[rng.integers(len(y), size=(100, len(y)))].mean(1)
                                         for _ in range(REPS // 100)]))
    result['answer_ci'] = answer_ci
    result['width_ratio'] = float(np.ptp(result['ci']) / np.ptp(answer_ci))
    return result


def joint_draws(runs, source_groups, question_weights, basic, rng):
    """Sensitivity resampling observed runs and their calibration questions.

    Each selected run retains its own fitted parameters. Source resampling
    cannot remove development-set reuse or generate new fitted checkpoints.
    """
    n = len(question_weights)
    counts = rng.multinomial(len(runs), [1 / len(runs)] * len(runs), size=n)
    out = np.zeros((n, 2))
    for j, (r, groups) in enumerate(zip(runs, source_groups)):
        g = np.unique(groups, return_inverse=True)[1]
        cal = r.cal[np.arange(len(g)), r.cy]
        idx = np.argsort(cal)
        gold = r.p[np.arange(len(r.y)), r.y]
        for start in range(0, n, 100):
            sl = slice(start, start + 100)
            w = rng.multinomial(g.max() + 1, np.bincount(g) * 0. + 1 / (g.max() + 1), size=len(counts[sl]))
            mult = w[:, g[idx]]
            # The descending score of rank ceil(.9*(n+1)) is at this ascending offset.
            size = mult.sum(1)
            offset = size - ((9 * (size + 1) + 9) // 10)
            rank = (mult.cumsum(1) <= offset[:, None]).sum(1)
            cut = np.where(offset < 0, -np.inf, cal[idx[rank]])
            test = question_weights[sl][:, r.group]
            cov = (test * (gold >= cut[:, None])).sum(1) / test.sum(1)
            out[sl, 0] += counts[sl, j] * cov
            out[sl, 1] += counts[sl, j] * basic[j, sl, 1]
    return out / len(runs)


def pair(a, b, stats, draws, sensitivity):
    d = draws[a] - draws[b]
    aux = sensitivity[a] - sensitivity[b]
    row = dict(a=a, b=b, opposite=float((d[:, 0] * d[:, 1] < 0).mean()))
    for j, metric in enumerate(('cov', 'budget')):
        row[metric] = stats[a][metric] - stats[b][metric]
        row[metric + '_ci'] = interval(d[:, j])
        row[metric + '_p'] = tail_p(d[:, j])
        row[metric + '_sensitivity'] = interval(aux[:, j])
    return row


def scale(runs):
    result = {}
    for gamma in (.25, 1, 32):
        rows = []
        for r in runs:
            p, cal = log_power(r.p, gamma), log_power(r.cal, gamma)
            cp = conformal_sets(p, cal, r.cy)
            naive = conformal_sets(-(1 - np.exp(p)), -(1 - np.exp(cal)), r.cy)
            rows.append(dict(cov=hit(cp, r.y).mean(), size=cp.sum(1).mean(),
                             naive_cov=hit(naive, r.y).mean(), naive_size=naive.sum(1).mean(),
                             budget=hit(p >= threshold(p), r.y).mean(), top=topk(p, r.y).mean()))
        result[str(gamma)] = pooled(rows)
    return result


def matched(runs, indices, llm_rows):
    rows = []
    for j, source in enumerate(indices):
        common, enc, llm = np.intersect1d(source, llm_rows, return_indices=True)
        if not len(common):
            raise ValueError('No matched calibration rows')
        row = {'n': len(common)}
        for name, models in runs.items():
            r, take = (models[j], enc) if len(models) > 1 else (models[0], llm)
            sets = conformal_sets(r.p, r.cal[take], r.cy[take])
            row[name] = float(hit(sets, r.y).mean())
        rows.append(row)
    return rows


def audit(setting, ds, sp, seeds, suffix):
    for key in ('train', 'test_' + sp):
        path = PUB / DATA_FILES[ds][key]
        FILES[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    train, test = load(ds, 'train'), load(ds, 'test_' + sp)
    if not train.uid.is_unique or not test.uid.is_unique or train.uid.isin(test.uid).any():
        raise ValueError(f'{setting}: expected distinct training and test row IDs')
    y = test.label.to_numpy()
    questions, g = np.unique(test.question.to_numpy(), return_inverse=True)
    keep = ~test.question.isin(train.question).to_numpy()
    llm_rows = np.random.default_rng(20261109).choice(len(train), 300, replace=False)
    cal_indices, base = [], []
    for i in range(seeds):
        name = f'v4-{ds}-{sp}-base-s{i}' + (f'-{suffix}' if suffix else '')
        meta = json.loads((EXP / name / 'metrics.json').read_text(encoding='utf8'))
        if suffix:
            if not meta.get('independent_calibration'):
                raise ValueError('Expected independent calibration for ' + name)
            tr, val, cal = split_source(train, test, 'test_' + sp, meta['split_seed'], meta['dev_frac'], meta['cal_frac'])
            index = json.loads((EXP / name / 'splits.json').read_text(encoding='utf8'))
            with np.load(EXP / name / 'preds.npz', allow_pickle=False) as saved:
                if not np.array_equal(saved['cal_uid'], cal.uid) or not np.array_equal(saved['cal_question'], cal.question):
                    raise ValueError(f'{name}: calibration identity mismatch')
            for key, part in zip(('train','validation','calibration','test'), (tr,val,cal,test)):
                if part.uid.tolist() != index[key]:
                    raise ValueError(f'{name}: mismatched {key} UID list')
        else:
            _, _, cal = split_source(train, test, 'test_' + sp, i, .1, 0.)
        cal_indices.append(np.flatnonzero(train.uid.isin(cal.uid)))
        base.append(read_run(name, y, g, cal.label, test.question))
    arms = {'Base': base}
    for model in SYSTEMS[1:]:
        name = f'Qwen2.5-{model}-Instruct'
        path = f'scientsbank_ud_llm-{name}' if sp == 'ud' else f'llmprob-{name}-{ds}-test_{sp}'
        arms[model] = [read_run(path, y, g, train.label.iloc[llm_rows], test.question)]
    rng = np.random.default_rng(SEED)
    G = len(questions)
    weights = rng.multinomial(G, np.full(G, 1 / G), size=REPS)
    folds = [rng.permutation(G) % 5 for _ in range(100)]
    stats, boot, aux = {}, {}, {}
    for name, runs in arms.items():
        draws = boot_runs(runs, weights)
        boot[name] = draws.mean(0)
        stats[name] = diagnostics(runs, boot[name], folds)
        if name == 'Base':
            groups = [train.question.iloc[ix].to_numpy() for ix in cal_indices]
            aux[name] = joint_draws(runs, groups, weights, draws, rng)
    # Both LLMs use identical source rows: pair their calibration draws too.
    for name in SYSTEMS[1:]:
        aux[name] = joint_draws(arms[name], [train.question.iloc[llm_rows].to_numpy()], weights,
                                boot[name][None], np.random.default_rng(SEED + 1))
    pairs = [pair(a, b, stats, boot, aux) for a, b in itertools.combinations(SYSTEMS, 2)]
    budgets = np.arange(101) / 20
    curves = {name: [float(np.mean([hit(r.p >= threshold(r.p, B), y).mean() for r in runs]))
                     for B in budgets] for name, runs in arms.items()}
    result = dict(n=len(y), groups=G, classes=np.bincount(y, minlength=5).tolist(), repeated_texts=int(len(np.unique(g[~keep]))),
                  repeated_answers=int((~keep).sum()), systems=stats, pairs=pairs,
                  matched=matched(arms, cal_indices, llm_rows), budgets=budgets.tolist(), curves=curves,
                  scale={name: scale(runs) for name, runs in arms.items()})
    if keep.any() and not keep.all():
        result['strict_text'] = {name: mean_summary([r.subset(keep) for r in runs]) for name, runs in arms.items()}
    if suffix:
        return result
    if ds == 'beetle':
        nli = [read_run(f'v4-beetle-{sp}-large-mnli-s{i}', y, g, r.cy, test.question) for i, r in enumerate(base)]
        nli_boot = boot_runs(nli, weights)
        draws = nli_boot.mean(0)
        # Matched training seeds and common source rows within each backbone pair.
        def sensitivity(models, samples):
            return joint_draws(models, groups, weights, samples, np.random.default_rng(SEED + 2))[:, 0]
        nli_sens = sensitivity(nli, nli_boot) - sensitivity(base, boot_runs(base, weights))
        result['NLI'] = diagnostics(nli, draws, folds)
        result['NLI']['sensitivity'] = interval(nli_sens)
        result['NLI']['difference'] = result['NLI']['cov'] - stats['Base']['cov']
        result['NLI']['diff_ci'] = interval(draws[:, 0] - boot['Base'][:, 0])
        differences = np.mean([hit(u.sets(), y).astype(float) - hit(v.sets(), y) for u, v in zip(nli, base)], axis=0)
        residuals = group_sums(differences - differences.mean(), g) / len(y)
        signs = np.random.default_rng(SEED).choice([-1., 1.], size=(REPS, G))
        result['NLI']['wild'] = interval(differences.mean() + (signs @ residuals) * np.sqrt(G / (G - 1)))
        result['scale']['NLI'] = scale(nli)
    if setting == 'Beetle UQ':
        result['controls'] = {'100': mean_summary([read_run('_cap_e1_f100_s0', y, g, base[0].cy, test.question)])}
        for frac in ('065', '050'):
            models = []
            for i, r in enumerate(base):
                name = f'cap-beetle-uq-f{frac}-s{i}'
                meta = json.loads((EXP / name / 'metrics.json').read_text('utf8'))
                if meta['epochs'] != 1 or meta['train_frac'] != int(frac)/100:
                    raise ValueError(name)
                models.append(read_run(name, y, g, r.cy, test.question))
            d = boot_runs(models, weights).mean(0) - boot['7B']
            result['controls'][frac] = dict(**mean_summary(models), diff_ci=interval(d[:, 1]),
                matched=matched({**arms, 'Base': models}, cal_indices, llm_rows))
        for model in SYSTEMS[1:]:
            name = f'llmcontrols-Qwen2.5-{model}-Instruct-beetle-test_uq-permuted'
            result['controls']['perm' + model] = mean_summary([read_run(name, y, g)])
        result['controls']['LoRA'] = mean_summary([read_run('llmprob-Qwen2.5-7B-Instruct-beetle-test_uq-ce_lora-beetle-s0', y, g)])
    if setting in ('Beetle UQ', 'SciEnts UD'):
        result['prompts'] = {model: [summary(read_run(f'prompt-Qwen2.5-{model}-Instruct-{ds}-test_{sp}-p{i}', y, g,
                                      train.label.iloc[llm_rows])) for i in range(3)] for model in SYSTEMS[1:]}
    return result


def external():
    with archive('mnli_genre/probs.npz') as z:
        rng = np.random.default_rng(20261112)
        a = np.sort(rng.choice(len(z['Ym']), 2000, replace=False))[:200]
        b = np.sort(rng.choice(len(z['Yx']), 2000, replace=False))
        y, cy = z['Yx'][b], z['Ym'][a]
        g = np.arange(len(y))
        mnli = {'NLI': summary(Run(z['Px'][b].astype(float), y, g, z['Pm'][a].astype(float), cy))}
    for model in SYSTEMS[1:]:
        mnli[model] = summary(read_run(f'mnli_llm-Qwen2.5-{model}-Instruct', y, g, cy))
    mohler = {}
    for model in SYSTEMS:
        rows = []
        for seed in range(5 if model == 'Base' else 1):
            pieces = []
            for fold in range(5):
                path = f'fold{fold}_s{seed}' if model == 'Base' else f'llm_{model}_fold{fold}'
                with archive(f'mohler_cv/{path}/preds.npz') as z:
                    y = z['y_true']
                    pieces.append(Run(z['prob'].astype(float), y, np.zeros(len(y), int), z['dev_prob'].astype(float), z['dev_y_true']))
            p = np.concatenate([r.p for r in pieces])
            y = np.concatenate([r.y for r in pieces])
            if len(y) != 2273:
                raise ValueError('Incomplete Mohler folds')
            if model == 'Base' and seed == 0:
                reference = pieces
            if not all(np.array_equal(r.y, s.y) and np.array_equal(r.cy, s.cy) for r, s in zip(pieces, reference)):
                raise ValueError('Mohler alignment')
            cp = np.concatenate([r.sets() for r in pieces])
            rows.append(dict(cov=hit(cp, y).mean(), size=cp.sum(1).mean(), full=cp.all(1).mean(),
                             budget=hit(p >= threshold(p), y).mean(), top=topk(p, y).mean(),
                             f1=f1_score(y, p.argmax(1), average='macro', labels=range(5), zero_division=0)))
        mohler[model] = pooled(rows)
    return {'Mohler': mohler, 'MNLI': mnli}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--suffix', help='Independent calibration runs, saved separately from the frozen audit')
    suffix = parser.parse_args().suffix
    if suffix and not suffix.replace('-', '').isalnum():
        parser.error('Invalid run suffix')
    data = {'seed': SEED, 'draws': REPS, 'suffix': suffix, 'settings': {}}
    for args in SETTINGS:
        print(args[0], flush=True)
        data['settings'][args[0]] = audit(*args, suffix)
    rows = [r for v in data['settings'].values() for r in v['pairs']]
    for metric in ('cov', 'budget'):
        adjusted = holm([r[metric + '_p'] for r in rows])
        for r, val in zip(rows, adjusted):
            r[metric + '_holm'] = float(val)
        print(metric, int((adjusted < .05).sum()), 'of', len(rows), 'below .05')
    if not suffix:
        data['external'] = external()
    data['inputs'] = FILES
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / ('audit.json' if not suffix else f'audit-{suffix}.json')
    out.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print(out)


if __name__ == '__main__':
    main()
