"""Render all manuscript data rows and figures from the audited JSON."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports' / 'qba'
TABLES = ROOT / 'tables'
FIGURES = ROOT / 'figures'


def f(x):
    return '---' if x is None else f'{x:.3f}'


def ci(values):
    return '$[' + ','.join(f'{v:+.3f}' for v in values) + ']$'


def fmt_p(value):
    return r'$\leq 0.006$' if value <= .006 else f(value)


def table(name, rows):
    lines = [r'\addlinespace' if row is None else ' & '.join(row) + r' \\' for row in rows]
    (TABLES / f'qba_{name}.tex').write_text('\n'.join(lines) + '\n', 'utf8')


def fields(s, keys):
    return [f(s[k]) for k in keys.split()]


def render(data, archived):
    settings = data['settings']
    rows = {k: [] for k in ['main', 'pairs', 'risk', 'sensitivity', 'calibration', 'threshold',
                             'seeds', 'classes', 'scale', 'prompts', 'backbone', 'hist', 'protocol']}
    for label, entry in settings.items():
        for name in ['main', 'pairs', 'risk', 'sensitivity', 'calibration', 'threshold', 'classes', 'hist']:
            if rows[name]:
                rows[name].append(None)
        for j, (model, s) in enumerate(entry['systems'].items()):
            prefix = [label if not j else '', model]
            rows['main'].append(prefix + fields(s, 'f1 cov size full ece top budget'))
            rows['risk'].append(prefix + fields(s, 'bsingle sacc selective_acc above single_error_mass'))
            rows['hist'].append(prefix + list(map(f, s['hist'])))
            rows['threshold'].append(prefix + fields(s, 'grid budget bsize oof oof_size equal_cov equal_budget') + [ci(s['top_gain_ci'])])
            mean_matched = np.mean([t[model] for t in entry['matched']])
            rows['calibration'].append(prefix + [f(s['iid']), f(s['cov']), f(mean_matched), f(s['cross']['cov']),
                                               f(s['cross']['size']), *map(f, s['aps'])])
            rows['classes'].append(prefix + [*map(f, s['by_class']), f(s['worst'])])
        base = entry['systems']['Base']
        old = archived['settings'][label]
        old_base = old['systems']['Base']
        rows['protocol'].append([label, *fields(old_base, 'cov size budget'), *fields(base, 'cov size budget'),
                                 f"${base['budget'] - old_base['budget']:+.3f}$"])
        values = [f(r['cov']) for r in base['seeds']]
        rows['seeds'].append([label, *values, *(['---'] * (5-len(values))), ci(base['ci']), f'{base["width_ratio"]:.2f}'])
        if 'NLI' in old:
            nli = old['NLI']
            rows['backbone'].append([label, f(old_base['cov']), f(nli['cov']), f(nli['difference']),
                                     ci(nli['diff_ci']), ci(nli['wild']), ci(nli['sensitivity'])])
        for j, p in enumerate(entry['pairs']):
            prefix = [label if j == 0 else '', p['a'] + ' $-$ ' + p['b']]
            cells = []
            for key in ['cov', 'budget']:
                cells.extend([f'${p[key]:+.3f}$', ci(p[key + '_ci']), fmt_p(p[key + '_holm'])])
            rows['pairs'].append(prefix + cells)
            rows['sensitivity'].append(prefix + [ci(p['cov_sensitivity']), ci(p['budget_sensitivity']), f(p['opposite'])])
        for j, (model, s) in enumerate(entry['scale'].items()):
            rows['scale'].append([label if j == 0 else '', model, f(s['0.25']['cov']), f(s['1']['cov']),
                                  *fields(s['32'], 'cov size naive_cov naive_size top')])
        for model, prompts in old.get('prompts', {}).items():
            for i, s in enumerate(prompts):
                rows['prompts'].append([label if i == 0 else '', model if i == 0 else '', str(i), *fields(s, 'cov size full budget')])
    for k, v in rows.items():
        table(k, v)
    buq = settings['Beetle UQ']
    legacy = archived['settings']['Beetle UQ']
    controls = legacy['controls']
    table('controls', [[title, str(n), *fields(s, 'f1 top budget'), ci(s['diff_ci']) if 'diff_ci' in s else '---']
                       for title, n, s in [('Base, archived', 5, legacy['systems']['Base']), ('Base, 1 epoch', 1, controls['100']),
                                           (r'Base, 65\%', 5, controls['065']), (r'Base, 50\%', 5, controls['050']),
                                           ('7B, zero-shot', 1, buq['systems']['7B']), ('7B, LoRA', 1, controls['LoRA'])]])
    table('external', [[task, model, *fields(s, 'f1 cov size full top budget')]
                       for task, systems in archived['external'].items() for model, s in systems.items()])
    table('clean', [[model, *fields(s, 'cov size top budget')] for model,s in buq['strict_text'].items()])
    table('matched', [[str(i), str(m['n']), *fields(m, 'Base 1.5B 7B')]
                      for i, m in enumerate(buq['matched'])])
    with (OUT / 'curves.csv').open('w', newline='', encoding='utf8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['split','B','Base','1.5B','7B'])
        for label, a in settings.items():
            for i, b in enumerate(a['budgets']):
                writer.writerow([label, b, *[v[i] for v in a['curves'].values()]])


mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans','Arial'],
                     'font.size':8,'pdf.fonttype':42, 'svg.fonttype':'none', 'svg.hashsalt':'qba',
                     'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,
                     'axes.edgecolor':'#868686','axes.labelcolor':'#191919', 'xtick.color':'#333333',
                     'ytick.color':'#333333','text.color':'#191919','legend.frameon':False})


def save(fig, name):
    fig.savefig(FIGURES / f'qba_{name}.pdf', metadata={'CreationDate':None, 'ModDate':None})
    fig.savefig(OUT / f'{name}.svg', metadata={'Date':None})
    fig.savefig(OUT / f'{name}.png', dpi=300)
    plt.close(fig)


def plots(settings):
    colors = ['#216ac2', '#d85c22', '#009c80']
    labels = ['RoBERTa-base', 'Qwen2.5-1.5B', 'Qwen2.5-7B']
    fig, axes = plt.subplots(1, 4, figsize=(6.3, 2.32), sharey=True)
    fig.subplots_adjust(left=.086, right=.98, bottom=.225, top=.742, wspace=.17)
    for ax, (name, s) in zip(axes, settings.items()):
        ax.set_title(name, fontsize=8.2, weight='bold', pad=5)
        ax.set(xlim=(0,5), ylim=(-.015,1.025), xticks=range(6), yticks=np.arange(0,1.01,.25))
        ax.grid(axis='y', color='#e1e4e7', linewidth=.5)
        ax.axvline(2, color='#858585', lw=.7, ls=':')
        ax.tick_params(length=2, pad=2, labelsize=7)
        for j, curve in enumerate(s['curves'].values()):
            ax.plot(s['budgets'], curve, color=colors[j], ls=['-', '--', '-.'][j], lw=1.35,
                    marker=['o','s','^'][j], markevery=[40], markersize=4.4, markeredgecolor='white',
                    markeredgewidth=.5, label=labels[j])
    axes[0].set_ylabel('Budgeted coverage')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=3, handlelength=2.5, borderaxespad=.12)
    fig.text(.53,.034,'Mean set-size budget B',ha='center')
    save(fig, 'curves')
    fig, ax = plt.subplots(figsize=(3.02, 2.03))
    fig.subplots_adjust(left=.252,right=.951,top=.81,bottom=.242)
    ax.axvline(0, color='#777777', lw=.8, ls=':')
    ax.set(xlim=(-.16,.45), xticks=[-.1,0,.1,.2,.3,.4], yticks=range(4), yticklabels=list(settings)[::-1], ylim=(-.45,3.45))
    for j, (key, text) in enumerate([('cov', 'Marginal'), ('budget', 'Budgeted')]):
        for i, s in enumerate(settings.values()):
            p = next(r for r in s['pairs'] if (r['a'], r['b']) == ('Base', '7B'))
            lo, hi = p[key + '_ci']
            x = p[key]
            ax.errorbar(x, 3 - i + (.14 if j == 0 else -.14), xerr=[[x-lo],[hi-x]], color=colors[j],
                        fmt=['o','s'][j], ms=4, lw=1.15, capsize=2, label=text if i == 0 else None)
    ax.tick_params(length=2, labelsize=7, pad=2)
    ax.set_xlabel('RoBERTa-base minus Qwen2.5-7B', labelpad=4, fontsize=7.2)
    fig.legend(*ax.get_legend_handles_labels(), loc='upper center', ncol=2, fontsize=7.5, borderaxespad=.2)
    save(fig, 'paired')


def load_audits():
    verified = json.loads((OUT / 'verification-strict.json').read_text('utf8'))
    audits = []
    for name, suffix in [('audit-strict.json', 'strict'), ('audit.json', None)]:
        raw = (OUT / name).read_bytes()
        data = json.loads(raw)
        if data['suffix'] != suffix or hashlib.sha256(raw).hexdigest() != verified['audits'][name]:
            raise ValueError(f'{name}: run qba_verify_strict.py before rendering')
        audits.append(data)
    return audits


if __name__ == '__main__':
    current, archive = load_audits()
    render(current, archive)
    plots(current['settings'])
