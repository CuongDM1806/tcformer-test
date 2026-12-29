"""E1 notebooks scored offline and online from one training (variant ``offline_online``).

    python notebooks/make_offline_online_notebooks.py

Template: notebooks/<dataset>-seeds/ssm_dan-tr_source_only_seed0[_S01-12].ipynb (environment,
data, training and result cells). Writes notebooks/<dataset>-seeds/<run>_seed<k>[_S<a>-<b>].ipynb for

* ``ssm_dan-offline_online`` (Zhou2016, OpenBMI): SSM-UDA (``no_tta_*``), SSM-OFF (``test_*``),
  SSM-ON (``online_test_*``) and Stage 1 on the online trials (``causal_no_tta_*``);
* ``ssm_dan-source_only_tta-offline_online`` (all four datasets): SSM-SO (``no_tta_*``),
  offline IM-TTA (``test_*``), SSM-ZON (``online_test_*``) and SSM-SO on the online trials
  (``causal_no_tta_*``).

Training and offline scoring keep the offline preprocessing; online scores on Zhou2016 and OpenBMI read
the evaluation session preprocessed causally (``causal_online_test``, ssm_dan.data.causal).
"""
import copy
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = (0, 1, 2)
NAMES = {'bcic2a': 'BCI IV-2a', 'bcic2b': 'BCI IV-2b', 'zhou2016': 'Zhou2016', 'openbmi': 'OpenBMI (Lee2019_MI)'}
RUNS = {
    'ssm_dan-offline_online': dict(
        variant='offline_online', datasets=('zhou2016', 'openbmi'),
        parts=('1-12', '13-24', '25-36', '37-45', '46-54'),
        label='E1 SSM-UDA / SSM-ON / SSM-OFF: one SSM-DAN training, scored offline and online'),
    'ssm_dan-source_only_tta-offline_online': dict(
        variant='source_only_tta,offline_online', datasets=('bcic2a', 'bcic2b', 'zhou2016', 'openbmi'),
        parts=('1-14', '15-28', '29-41', '42-54'),
        label='E1 SSM-SO / SSM-ZON: one source-only training, scored without IM-TTA, offline and online'),
}
COLUMNS = {
    'ssm_dan-offline_online': [
        ('no_tta_acc', 'SSM-UDA (G1)'), ('test_acc', 'SSM-OFF (G4)'), ('online_test_acc', 'SSM-ON (G3)'),
        ('causal_no_tta_acc', 'G1 causal'), ('online_no_tta_acc', 'online no upd')],
    'ssm_dan-source_only_tta-offline_online': [
        ('no_tta_acc', 'SSM-SO (G0)'), ('online_test_acc', 'SSM-ZON (G2)'), ('test_acc', 'IM-TTA offl'),
        ('causal_no_tta_acc', 'G0 causal'), ('online_no_tta_acc', 'online no upd')],
}


def source(cell):
    return ''.join(cell['source'])


def set_source(cell, text):
    cell['source'] = text.splitlines(keepends=True)


def intro(dataset, run, seed, subjects):
    part = '' if subjects == 'all' else f', subjects {subjects}'
    spec = RUNS[run]
    rows = '\n'.join(f'| `{metric}` | {label} |' for metric, label in COLUMNS[run])
    causal = ('The online scores read session ' + ('3' if dataset == 'zhou2016' else '2') +
              ' of the target preprocessed **causally**: the training band-pass in minimum-phase form run forward'
              + (', CAR, every 10th sample (1000 -> 100 Hz)' if dataset == 'openbmi' else '') +
              ' (`causal_online_test`, `ssm_dan/data/causal.py`). Training and the offline scores keep the '
              'zero-phase filter and resampling of the paper.'
              ) if dataset in ('zhou2016', 'openbmi') else (
              'BCI IV data are used at their recorded 250 Hz without filtering, so the online scores read the same '
              'trials as the offline ones.')
    openbmi = ('\n\n**OpenBMI data for the online scores**: one `openbmi_causal_SXX.npz` per target subject in '
               '`data/openbmi_causal/` (session 2 only). Files found in attached inputs are used; the others are '
               'built before training from the raw session-2 recording (~0.6 GB per subject, deleted afterwards) '
               'and saved to the output (`data/openbmi_causal/`): attach that output to later sessions.'
               ) if dataset == 'openbmi' else ''
    return f"""# {NAMES[dataset]}: `{run}` (seed {seed}{part})

**{spec['label']}** (`--method ssm_dan --variant {spec['variant']}`).

One Stage-1 training per target subject; the same Stage-1 weights are scored

| Result key | E1 row |
|---|---|
{rows}

`online_*`: the evaluation trials one at a time in recording order, each predicted before the update
(window 8, 1 InfoMax step on the BatchNorm affine parameters; `online_no_tta_*`: the same stream without the
update). `causal_no_tta_*`: the Stage-1 model as stored, without IM-TTA, on the online trials.

{causal}{openbmi}

Every number is read from the run's own records, `results/{dataset}/{run}/seed{seed}/subjects/SXX.json`.
Runs on Kaggle (GPU T4 x2, **Internet on**). If the session ends before every fold is finished, run the
notebook again with the earlier output attached (*Add Input -> Your Work -> Notebook Output*): finished folds
are copied over and skipped.
"""


RESULT_COLUMNS = """columns = []                                  # (header, run, metric)
for name, records in RECORDS.items():
    columns.append((name, name, 'test_acc'))
    for metric, label in (('no_tta_acc', 'no TTA'), ('all_sessions_acc', 'all sessions')):
        if any(metric in r for r in records.values()):
            columns.append((f'{name} | {label}', name, metric))
"""


def result_columns(run):
    pairs = ', '.join(f"('{m}', '{l}')" for m, l in COLUMNS[run])
    return f"""columns = []                                  # (header, run, metric)
for name, records in RECORDS.items():
    for metric, label in ({pairs},):
        if any(metric in r for r in records.values()):
            columns.append((label, name, metric))
"""


def build(dataset, run, seed, subjects):
    folder = HERE / f'{dataset}-seeds'
    template = folder / ('ssm_dan-tr_source_only_seed0_S01-12.ipynb' if dataset == 'openbmi'
                         else 'ssm_dan-tr_source_only_seed0.ipynb')
    nb = copy.deepcopy(json.loads(template.read_text()))
    cells = nb['cells']
    set_source(cells[0], intro(dataset, run, seed, subjects))
    settings = source(cells[2])
    old_experiments = next(line for line in settings.splitlines() if line.startswith('EXPERIMENTS'))
    old_subjects = next(line for line in settings.splitlines() if line.startswith('SUBJECTS'))
    old_seed = next(line for line in settings.splitlines() if line.startswith('SEED'))
    settings = settings.replace(old_experiments, f"EXPERIMENTS = [('ssm_dan', '{RUNS[run]['variant']}')]"
                                                 f"   # {RUNS[run]['label']}")
    settings = settings.replace(old_subjects, f"SUBJECTS = '{subjects}'        # 'all' | '3' | '1-4' | '1,5,9'")
    settings = settings.replace(old_seed, f'SEED = {seed}')
    set_source(cells[2], settings)
    found = False
    for cell in cells:
        if cell['cell_type'] == 'code' and RESULT_COLUMNS in source(cell):
            set_source(cell, source(cell).replace(RESULT_COLUMNS, result_columns(run)))
            found = True
        if cell['cell_type'] == 'code':
            cell['outputs'], cell['execution_count'] = [], None
        if cell['cell_type'] == 'code' and "REFERENCE = 'ssm_dan'" in source(cell):
            set_source(cell, source(cell).replace("REFERENCE = 'ssm_dan'", f"REFERENCE = '{run}'"))
    if not found:
        raise RuntimeError(f'{template}: result cell not found')
    suffix = '' if subjects == 'all' else '_S' + '-'.join(f'{int(x):02d}' for x in subjects.split('-'))
    path = folder / f'{run}_seed{seed}{suffix}.ipynb'
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + '\n')
    return path


def main():
    written = []
    for run, spec in RUNS.items():
        for dataset in spec['datasets']:
            for seed in SEEDS:
                for subjects in (spec['parts'] if dataset == 'openbmi' else ('all',)):
                    written.append(build(dataset, run, seed, subjects))
    for path in written:
        print(path.relative_to(HERE.parent))


if __name__ == '__main__':
    main()
