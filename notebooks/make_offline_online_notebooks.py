"""E1 and E4 notebooks scored offline and online from one training (variant ``offline_online``).

    python notebooks/make_offline_online_notebooks.py

Template: notebooks/<dataset>-seeds/ssm_dan-tr_source_only_seed0[_S01-12].ipynb (environment,
data, training and result cells). Writes notebooks/<dataset>-seeds/<run>_seed<k>[_S<a>-<b>].ipynb for

* ``ssm_dan-offline_online`` (Zhou2016, OpenBMI): SSM-UDA (``no_tta_*``), SSM-OFF (``test_*``),
  SSM-ON (``online_test_*``) and Stage 1 on the online trials (``causal_no_tta_*``);
* ``ssm_dan-source_only_tta-offline_online`` (all four datasets): SSM-SO (``no_tta_*``),
  offline IM-TTA (``test_*``), SSM-ZON (``online_test_*``) and SSM-SO on the online trials
  (``causal_no_tta_*``);
* ``ssm_dan-tr-offline_online`` and ``ssm_dan-tr_source_only_tta-offline_online`` (all four datasets): the
  same with the transformer-swap backbone, TR-UDA / TR-OFF / TR-ON and TR-SO / TR-ZON;
* ``ssm_dan-<no_adv|no_mmd|no_tmmd|no_aligner>-offline_online`` (BCI IV-2a, OpenBMI): E4, SSM-DAN without one
  loss or module, scored like ``ssm_dan-offline_online``.

Training and offline scoring keep the offline preprocessing; online scores on Zhou2016 and OpenBMI read
the evaluation session preprocessed causally (``causal_online_test``, ssm_dan.data.causal).

Folds already trained are not trained again: the Stage-1 checkpoints of the earlier runs in ``REUSE``
(``results/<dataset>/<run>/seed<k>/checkpoints`` in any attached input, e.g. the Kaggle Dataset of saved
checkpoints or an earlier notebook output) are scored offline and online; only folds without one are trained.
``SKIP``: notebooks not written because their results exist (BCI IV-2a seed 0 source-only, offline and
online: no filtering on BCI IV, so the earlier online score stands).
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
    'ssm_dan-tr-offline_online': dict(
        variant='tr,offline_online', datasets=('bcic2a', 'bcic2b', 'zhou2016', 'openbmi'),
        parts=('1-12', '13-24', '25-36', '37-54'),
        label='E1 TR-UDA / TR-ON / TR-OFF: one training of SSM-DAN with the transformer-swap backbone, '
              'scored offline and online'),
    'ssm_dan-tr_source_only_tta-offline_online': dict(
        variant='tr_source_only_tta,offline_online', datasets=('bcic2a', 'bcic2b', 'zhou2016', 'openbmi'),
        parts=('1-14', '15-28', '29-41', '42-54'),
        label='E1 TR-SO / TR-ZON: one source-only training of the transformer-swap backbone, scored without '
              'IM-TTA, offline and online'),
}
REUSE = {
    'ssm_dan-offline_online': ['ssm_dan', 'ssm_dan-offline_online'],
    'ssm_dan-source_only_tta-offline_online': ['ssm_dan-source_only', 'ssm_dan-source_only_tta',
                                               'ssm_dan-source_only_tta-offline_online'],
    'ssm_dan-tr-offline_online': ['ssm_dan-tr', 'ssm_dan-tr-offline_online'],
    'ssm_dan-tr_source_only_tta-offline_online': ['ssm_dan-tr_source_only', 'ssm_dan-tr_source_only_tta',
                                                  'ssm_dan-tr_source_only_tta-offline_online'],
}
# E4: SSM-DAN without one loss or module. OpenBMI needs ~1.8 h per fold on a T4: at most 10 folds per
# notebook (5 rounds on two GPUs, ~9 h), which leaves time for the causal files and the scoring.
E4_COLUMNS = [('no_tta_acc', 'Stage 1 (G1)'), ('online_test_acc', 'online (G3)'), ('test_acc', 'offline (G4)'),
              ('causal_no_tta_acc', 'G1 causal'), ('online_no_tta_acc', 'online no upd')]
for _variant, _removed in (('no_adv', 'the adversarial loss'), ('no_mmd', 'the feature MK-MMD loss'),
                           ('no_tmmd', 'the temporal MK-MMD loss'), ('no_aligner', 'the residual aligner')):
    _run = f'ssm_dan-{_variant}-offline_online'
    RUNS[_run] = dict(
        variant=f'{_variant},offline_online', datasets=('bcic2a', 'openbmi'), sheet='E4',
        parts=('1-10', '11-20', '21-30', '31-38', '39-46', '47-54'),
        label=f'E4 {_variant.upper()}: SSM-DAN without {_removed}, scored offline and online from one training')
    REUSE[_run] = [f'ssm_dan-{_variant}', _run]
SKIP = {('ssm_dan-source_only_tta-offline_online', 'bcic2a', 0)}
COLUMNS = {
    'ssm_dan-offline_online': [
        ('no_tta_acc', 'SSM-UDA (G1)'), ('test_acc', 'SSM-OFF (G4)'), ('online_test_acc', 'SSM-ON (G3)'),
        ('causal_no_tta_acc', 'G1 causal'), ('online_no_tta_acc', 'online no upd')],
    'ssm_dan-source_only_tta-offline_online': [
        ('no_tta_acc', 'SSM-SO (G0)'), ('online_test_acc', 'SSM-ZON (G2)'), ('test_acc', 'IM-TTA offl'),
        ('causal_no_tta_acc', 'G0 causal'), ('online_no_tta_acc', 'online no upd')],
    'ssm_dan-tr-offline_online': [
        ('no_tta_acc', 'TR-UDA (G1)'), ('test_acc', 'TR-OFF (G4)'), ('online_test_acc', 'TR-ON (G3)'),
        ('causal_no_tta_acc', 'G1 causal'), ('online_no_tta_acc', 'online no upd')],
    'ssm_dan-tr_source_only_tta-offline_online': [
        ('no_tta_acc', 'TR-SO (G0)'), ('online_test_acc', 'TR-ZON (G2)'), ('test_acc', 'IM-TTA offl'),
        ('causal_no_tta_acc', 'G0 causal'), ('online_no_tta_acc', 'online no upd')],
}
COLUMNS.update({run: E4_COLUMNS for run, spec in RUNS.items() if spec.get('sheet') == 'E4'})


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
    reuse = ', '.join(f'`{r}`' for r in REUSE[run])
    return f"""# {NAMES[dataset]}: `{run}` (seed {seed}{part})

**{spec['label']}** (`--method ssm_dan --variant {spec['variant']}`).

One Stage-1 training per target subject; the same Stage-1 weights are scored

| Result key | {spec.get('sheet', 'E1')} row |
|---|---|
{rows}

`online_*`: the evaluation trials one at a time in recording order, each predicted before the update
(window 8, 1 InfoMax step on the BatchNorm affine parameters; `online_no_tta_*`: the same stream without the
update). `causal_no_tta_*`: the Stage-1 model as stored, without IM-TTA, on the online trials.

{causal}{openbmi}

**No retraining of finished folds**: Stage-1 checkpoints of the earlier runs ({reuse}) found in the
attached inputs (`results/{dataset}/<run>/seed{seed}/checkpoints`, e.g. the Kaggle Dataset of saved checkpoints)
are scored offline and online without training; the offline scores then repeat the earlier ones. Only
folds without such a checkpoint are trained.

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


TRAIN_MD = """## 5. Score earlier checkpoints, train the missing folds

`REUSE_FROM = 'auto'` looks in `/kaggle/input` for `results/<dataset>/<run>/seed<k>/checkpoints` of the runs in
`REUSE_RUNS`. A checkpoint is used only if it is the right network (SSM-DAN with its adaptation head for
`offline_online`, the source-only backbone for `source_only_tta`); it is copied into this run's `checkpoints/`
and scored offline and online with `stage1_checkpoints` (no training). The other pending folds are trained
here, then scored the same way. Logs: `results/<dataset>/<run>/seed<k>/logs/`.
"""

TRAIN_CODE = """import glob, shutil, time
import torch

budget = TIME_BUDGET_H if TIME_BUDGET_H is not None else (11.5 if platform.name in ('kaggle', 'colab') else None)
started = time.monotonic()
failed = {}

def hours_left():
    return None if budget is None else budget - (time.monotonic() - started) / 3600

NAME, RUN = next(iter(CONFIGS.items()))
RUN_DIR = RESULTS / DATASET / NAME / f'seed{SEED}'
CHECKPOINTS = RUN_DIR / 'checkpoints'
CHECKPOINTS.mkdir(parents=True, exist_ok=True)
ADAPTATION_KEYS = ('aligner.', 'domain_discriminator.', 'domain_norm.')
WANT_ADAPTATION = RUN['config']['model'] == 'SSMDAN'

if REUSE_FROM == 'auto':
    REUSE_DIRS = []
    for earlier in REUSE_RUNS:
        pattern = f'results/{DATASET}/{earlier}/seed{SEED}/checkpoints'
        REUSE_DIRS += [Path(p) for depth in range(0, 7) for p in sorted(glob.glob('/kaggle/input/' + '*/' * depth + pattern))]
else:
    REUSE_DIRS = [Path(REUSE_FROM)] if REUSE_FROM else []
print('Earlier Stage-1 checkpoints:', [str(d) for d in REUSE_DIRS] or 'none (every fold trained here)')

pending = [s for s in TARGETS if not results.is_done(RUN_DIR, s)]
reused = []
for subject in pending:
    for directory in REUSE_DIRS:
        options = [directory / f'S{subject:02d}.ckpt'] + sorted(directory.glob(f'subject_{subject}_best-*.ckpt'))
        options = [p for p in options if p.exists()]
        if len(options) != 1:
            continue
        keys = torch.load(options[0], map_location='cpu', weights_only=False)['state_dict'].keys()
        if any(k.startswith(ADAPTATION_KEYS) for k in keys) != WANT_ADAPTATION:
            print(f'S{subject}: {options[0]} is not a {RUN["config"]["model"]} checkpoint; not used')
            continue
        shutil.copy2(options[0], CHECKPOINTS / f'S{subject:02d}.ckpt')
        reused.append(subject)
        break
to_train = [s for s in pending if s not in reused]
print('Scored from earlier checkpoints (no training):', reused or 'none')
print('Trained here:', to_train or 'none')

def launch_run(subjects, overrides):
    left = hours_left()
    if left is not None and left < 0.5:
        print(f'{NAME} {subjects} not started: {left:.1f} h left', flush=True)
        return
    try:
        launch.run(RUN['method'], DATASET, variant=RUN['variant'], subjects=','.join(map(str, subjects)), seed=SEED,
                   gpus=GPUS, overrides=overrides, mode=RUN['mode'], time_budget_h=left, platform=platform)
    except Exception as error:
        failed[str(subjects)] = repr(error)
        print(f'{NAME} {subjects} FAILED: {error!r}', flush=True)

if reused:
    launch_run(reused, OVERRIDES + [f'stage1_checkpoints={CHECKPOINTS}'])
if to_train:
    launch_run(to_train, OVERRIDES)
print(f'Finished in {(time.monotonic() - started) / 3600:.2f} h.', f'Failed: {failed}' if failed else '')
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
    nb = copy.deepcopy(json.loads(template.read_text(encoding='utf-8')))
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
    settings = settings.rstrip('\n') + '\n' + (
        f"REUSE_RUNS = {REUSE[run]!r}   # earlier runs whose Stage-1 checkpoints are scored, not retrained\n"
        "REUSE_FROM = 'auto'     # 'auto': search /kaggle/input; '' = train every fold; or a checkpoint folder\n")
    set_source(cells[2], settings)
    train_md = next(i for i, c in enumerate(cells) if c['cell_type'] == 'markdown' and source(c).startswith('## 5.'))
    set_source(cells[train_md], TRAIN_MD)
    set_source(cells[train_md + 1], TRAIN_CODE)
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
    path.write_bytes((json.dumps(nb, indent=1, ensure_ascii=False) + '\n').encode('utf-8'))
    return path


def main():
    written = []
    for run, spec in RUNS.items():
        for dataset in spec['datasets']:
            for seed in SEEDS:
                if (run, dataset, seed) in SKIP:
                    continue
                for subjects in (spec['parts'] if dataset == 'openbmi' else ('all',)):
                    written.append(build(dataset, run, seed, subjects))
    for path in written:
        print(path.relative_to(HERE.parent))


if __name__ == '__main__':
    main()
