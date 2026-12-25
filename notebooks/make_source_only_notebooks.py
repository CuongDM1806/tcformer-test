"""Source-only SSM-DAN backbone notebooks: one training on the sources, evaluated without and with IM-TTA.

    python notebooks/make_source_only_notebooks.py

Writes notebooks/<dataset>/ssm_dan-source_only_tta.ipynb (all subjects) for bcic2a, bcic2b,
zhou2016 and openbmi, and notebooks/openbmi-seeds/ssm_dan-source_only_tta_seed0_S01-18 /
S19-37 / S38-54.ipynb. Template: notebooks/<dataset>/ssm_dan-no_ra-no_da.ipynb (environment and data cells).

Each notebook
1. trains `ssm_dan --variant source_only_tta`: the source-only backbone (SSMSourceOnly, the
   paper's source-only model: no RA, no adaptation head, labeled sources only), and scores it
   - without IM-TTA (`no_tta_*`, access group G0, source-only), and
   - with IM-TTA offline on the whole evaluation session (`test_*`, G4);
   IM-TTA updates only the gamma/beta of the backbone BatchNorm layers, with SSM-DAN's settings;
2. reloads those checkpoints and runs `--variant source_only_tta,online_tta`: the evaluation trials
   one at a time in recording order (`test_*`: online IM-TTA, G2 zero-prior online;
   `no_tta_*`: the same stream with batch statistics only, no gradient step);
3. prints accuracy, kappa, macro-F1 and the cost (parameters, MACs, training time, prediction and
   update latency, peak memory) read from the runs' own records.
"""
import copy
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASETS = ('bcic2a', 'bcic2b', 'zhou2016', 'openbmi')
OPENBMI_PARTS = ('1-18', '19-37', '38-54')
SEED = 0

NAMES = {'bcic2a': 'BCI IV-2a', 'bcic2b': 'BCI IV-2b', 'zhou2016': 'Zhou2016', 'openbmi': 'OpenBMI (Lee2019_MI)'}


def lines(text):
    return text.strip('\n').splitlines(keepends=True)


def intro(dataset, subjects):
    part = '' if subjects == 'all' else f', subjects {subjects}'
    return f"""# {NAMES[dataset]}: SSM-DAN source-only backbone, without and with IM-TTA (seed {SEED}{part})

**One training of the source-only backbone on the labeled sources, four evaluations of the same weights.**

| Run | Evaluation | Target data used before the test | Access group |
|---|---|---|---|
| `ssm_dan-source_only_tta`, `no_tta_*` | the source-only model as trained | none | G0 source-only |
| `ssm_dan-source_only_tta`, `test_*` | IM-TTA offline on the whole evaluation session | none (the evaluation session itself) | G4 offline |
| `ssm_dan-source_only_tta-online_tta`, `no_tta_*` | online, batch statistics of the last 8 trials, no update | none | G2 zero-prior online |
| `ssm_dan-source_only_tta-online_tta`, `test_*` | online IM-TTA: trials one at a time in recording order, 1 step on the last 8 trials after each prediction | none | G2 zero-prior online |

The model is the paper's source-only network (`SSMSourceOnly`: SSM-DAN backbone + classifier; no RA,
no AutoDIAL, no aligner, no domain head), trained on the labeled source subjects with the checkpoint
chosen by source-validation accuracy. IM-TTA changes only the affine parameters (gamma, beta) of
its BatchNorm layers, with SSM-DAN's IM-TTA settings (5 steps, lr 1e-4, diversity weight 1; online:
window 8, 1 step). The online run reloads the checkpoints (`stage1_checkpoints`), so all
evaluations share the weights.

Recorded per target subject (`results/{dataset}/<run>/seed{SEED}/subjects/SXX.json`): accuracy, kappa,
macro-F1 (also without IM-TTA), the logits of every evaluation trial in recording order
(`predictions/SXX.npz`), parameters, MACs, training time, single-trial latency on CPU and GPU
(median, p95), Stage-2 time (offline: the whole adaptation; online: every prediction and every
update, median and p95), peak GPU memory of training and of the evaluation, peak process memory, the code
commit, GPU and CPU names. Checkpoints: `checkpoints/SXX.ckpt`.

Runs on Kaggle (GPU T4 x2, **Internet on**). If the session ends before every fold is finished, run
the notebook again with the earlier output attached (*Add Input -> Your Work -> Notebook Output*):
finished folds are copied over and skipped.

1. Settings
2. Get the code
3. Python environment
4. Data
5. Source-only training + offline evaluation, then online evaluation on the same checkpoints
6. Results per subject: accuracy, kappa, macro-F1
7. Cost: parameters, MACs, time, latency, memory
8. Tables for `seed_runs/add_run.py`
"""


def settings(dataset, subjects):
    workers = "WORKERS = 3             # OpenBMI subjects built at the same time, if any must be built from raw data\n" \
        if dataset == 'openbmi' else ''
    return f"""DATASET = '{dataset}'
TRAIN = ('ssm_dan', 'source_only_tta')                  # source-only backbone; no_tta = G0, test = offline IM-TTA (G4)
ONLINE = ('ssm_dan', 'source_only_tta,online_tta')      # same checkpoints, online IM-TTA (G2)
EXPERIMENTS = [TRAIN, ONLINE]
SUBJECTS = '{subjects}'        # 'all' | '3' | '1-4' | '1,5,9'
SEED = {SEED}
GPUS = [0, 1]           # Kaggle T4 x2; one GPU: [0]
MODE = 'paper'          # 'paper': folds launched as in the reported runs; 'per_fold' | 'one_process'
OVERRIDES = []          # e.g. ['max_epochs=2'] for a quick check
{workers}TIME_BUDGET_H = None    # None: 11.5 h on Kaggle/Colab, no limit elsewhere
BRANCH = 'main'
REUSE_FROM = 'auto'     # 'auto': checkpoints of an earlier ssm_dan-source_only run of this seed attached under
                        # /kaggle/input (Add Input -> that notebook's output) are evaluated, not retrained;
                        # '' or none found: train here. A folder path also works.

if REUSE_FROM == 'auto':
    import glob
    pattern = f'results/{{DATASET}}/ssm_dan-source_only/seed{{SEED}}/checkpoints'
    found = [p for depth in range(0, 6) for p in sorted(glob.glob('/kaggle/input/' + '*/' * depth + pattern))]
    REUSE_FROM = found[0] if found else ''
print('Earlier source-only checkpoints:', REUSE_FROM or 'none (training here)')
"""


TRAIN_MD = """## 5. Training + offline evaluation, then online evaluation

If `REUSE_FROM` holds checkpoints of an earlier `ssm_dan-source_only` run (same network, same keys), they are
copied into this run's `checkpoints/` and only evaluated: the no-TTA score then equals the earlier
source-only result, and no training time is recorded (it is in the earlier records). A checkpoint from
another network (e.g. the full SSM-DAN `source_only_head`) is refused. Folds without such a checkpoint are trained:
`TRAIN` trains every pending fold (BCI IV and Zhou2016: all folds in one process on the first GPU;
OpenBMI: one process per fold, one fold per GPU at a time) and scores it without and with offline IM-TTA.
Then `ONLINE` loads each fold's checkpoint from `results/<dataset>/ssm_dan-source_only_tta/seed<k>/checkpoints`
and runs the online stream (no training). Folds without a checkpoint yet are left for the next session.
"""

TRAIN_CODE = """import re, time

budget = TIME_BUDGET_H if TIME_BUDGET_H is not None else (11.5 if platform.name in ('kaggle', 'colab') else None)
started = time.monotonic()
failed = {}

def hours_left():
    return None if budget is None else budget - (time.monotonic() - started) / 3600

def launch_run(experiment, subjects, overrides):
    name = cfg.run_name(experiment[0], [v.strip() for v in experiment[1].split(',') if v.strip()])
    left = hours_left()
    if left is not None and left < 0.5:
        print(f'{name} not started: {left:.1f} h left', flush=True)
        return
    run = CONFIGS[name]
    try:
        launch.run(run['method'], DATASET, variant=run['variant'], subjects=subjects, seed=SEED, gpus=GPUS,
                   overrides=overrides, mode=run['mode'], time_budget_h=left, platform=platform)
    except Exception as error:
        failed[name] = repr(error)
        print(f'{name} FAILED: {error!r}', flush=True)

TRAIN_NAME = cfg.run_name(TRAIN[0], TRAIN[1].split(','))
ONLINE_NAME = cfg.run_name(ONLINE[0], ONLINE[1].split(','))

CHECKPOINTS = RESULTS / DATASET / TRAIN_NAME / f'seed{SEED}' / 'checkpoints'
CHECKPOINTS.mkdir(parents=True, exist_ok=True)

def own_checkpoints():
    return sorted(int(m.group(1)) for p in CHECKPOINTS.glob('S*.ckpt') if (m := re.fullmatch(r'S(\\d+)\\.ckpt', p.name)))

# 0. Earlier source-only checkpoints: check that they are SSMSourceOnly weights, copy them in as S<id>.ckpt
reused = []
if REUSE_FROM:
    import shutil, torch
    source = Path(REUSE_FROM)
    for subject in TARGETS:
        if (CHECKPOINTS / f'S{subject:02d}.ckpt').exists():
            continue
        candidates = [source / f'S{subject:02d}.ckpt'] + sorted(source.glob(f'subject_{subject}_best-*.ckpt'))
        candidates = [c for c in candidates if c.exists()]
        if len(candidates) != 1:
            continue
        keys = torch.load(candidates[0], map_location='cpu', weights_only=False)['state_dict'].keys()
        if any(k.startswith(('aligner.', 'domain_discriminator.', 'domain_norm.')) for k in keys):
            print(f'S{subject}: {candidates[0].name} is not a source-only backbone checkpoint; trained here')
            continue
        shutil.copy2(candidates[0], CHECKPOINTS / f'S{subject:02d}.ckpt')
        reused.append(subject)
    print('Evaluated from the earlier checkpoints (no training):', reused or 'none')

# 1. No-TTA and offline IM-TTA scores: earlier checkpoints evaluated, the other folds trained
if reused:
    launch_run(TRAIN, ','.join(map(str, reused)), OVERRIDES + [f'stage1_checkpoints={CHECKPOINTS}'])
to_train = [s for s in TARGETS if s not in reused]
if to_train:
    launch_run(TRAIN, ','.join(map(str, to_train)), OVERRIDES)

# 2. Online IM-TTA on the same checkpoints, for every fold that has one
ready = [s for s in TARGETS if s in own_checkpoints()]
missing = [s for s in TARGETS if s not in ready]
if missing:
    print("No checkpoint yet (online run left for the next session):", missing)
if ready:
    launch_run(ONLINE, ','.join(map(str, ready)), OVERRIDES + [f'stage1_checkpoints={CHECKPOINTS}'])

print(f'Finished in {(time.monotonic() - started) / 3600:.2f} h.', f'Failed: {failed}' if failed else '')
"""

RESULTS_MD = """## 6. Results per subject

Read from each run's `subjects/SXX.json`. Accuracy (%) on the evaluation session for the four
evaluations of the same source-only weights, then mean, population SD over the finished subjects,
mean kappa and mean macro-F1 (%).
"""

RESULTS_CODE = """import numpy as np

def run_records(name):
    return {r['subject_id']: r for r in results.load_subjects(RESULTS / DATASET / name / f'seed{SEED}')}

RECORDS = {name: run_records(name) for name in (TRAIN_NAME, ONLINE_NAME)}
EVALUATIONS = [   # (header, run, prefix)
    ('G0 no TTA', TRAIN_NAME, 'no_tta'),
    ('G4 IM-TTA offline', TRAIN_NAME, 'test'),
    ('G2 online, stats only', ONLINE_NAME, 'no_tta'),
    ('G2 IM-TTA online', ONLINE_NAME, 'test'),
]

def value(run, subject, key):
    v = RECORDS[run].get(subject, {}).get(key)
    return None if v is None else float(v)

width = max(len(h) for h, _, _ in EVALUATIONS) + 1
print(f'{"subject":>8}', *[f'{h:>{width}}' for h, _, _ in EVALUATIONS])
for subject in TARGETS:
    cells = [value(run, subject, f'{prefix}_acc') for _, run, prefix in EVALUATIONS]
    print(f'{"S" + str(subject):>8}', *[f'{"-" if v is None else f"{v * 100:.2f}":>{width}}' for v in cells])

def stat(label, key, function, scale=100, digits=2):
    cells = []
    for _, run, prefix in EVALUATIONS:
        values = [value(run, s, f'{prefix}_{key}') for s in TARGETS]
        values = [v for v in values if v is not None]
        cells.append(f'{function(values) * scale:.{digits}f}' if values else '-')
    print(f'{label:>8}', *[f'{c:>{width}}' for c in cells])

stat('mean', 'acc', np.mean)
stat('SD', 'acc', np.std)
stat('kappa', 'kappa', np.mean, scale=1, digits=3)
stat('F1 (%)', 'macro_f1', np.mean)
stat('folds', 'acc', len, scale=1, digits=0)
"""

COST_MD = """## 7. Cost

Mean over the finished folds of each run (median and p95 are per fold, then averaged). Prediction
latency: one forward pass of a single trial (batch 1, 500 timed passes). Offline Stage 2: the whole
IM-TTA on the evaluation session. Online: per trial, the prediction (window forward) and the update
(all IM steps on the window). MACs: matmul/convolution operators of one single-trial forward pass.
"""

COST_CODE = """ROWS = [
    ('parameters', 'param_count', 1, 0),
    ('MACs (M)', 'macs_m', 1, 2),
    ('train (min/fold)', 'train_time_min', 1, 2),
    ('CPU pred median (ms)', 'cpu_latency_median_ms', 1, 2),
    ('CPU pred p95 (ms)', 'cpu_latency_p95_ms', 1, 2),
    ('GPU pred median (ms)', 'gpu_latency_median_ms', 1, 2),
    ('GPU pred p95 (ms)', 'gpu_latency_p95_ms', 1, 2),
    ('offline IM-TTA (s/session)', 'adapt_time_s', 1, 2),
    ('online pred median (ms)', 'online_predict_ms_median', 1, 2),
    ('online pred p95 (ms)', 'online_predict_ms_p95', 1, 2),
    ('online update median (ms)', 'online_update_ms_median', 1, 2),
    ('online update p95 (ms)', 'online_update_ms_p95', 1, 2),
    ('training peak GPU (MB)', 'stage1_peak_gpu_mb', 1, 0),
    ('Stage 2 peak GPU (MB)', 'stage2_peak_gpu_mb', 1, 0),
    ('peak process RSS (MB)', 'peak_rss_mb', 1, 0),
]
label_width = max(len(r[0]) for r in ROWS)
print(f'{"":{label_width}}', *[f'{name:>32}' for name in RECORDS])
for label, key, scale, digits in ROWS:
    cells = []
    for name, records in RECORDS.items():
        values = [float(r[key]) for r in records.values() if r.get(key) is not None]
        cells.append(f'{np.mean(values) * scale:.{digits}f}' if values else '-')
    print(f'{label:{label_width}}', *[f'{c:>32}' for c in cells])
for name, records in RECORDS.items():
    for key in ('commit', 'gpu_name', 'cpu_name', 'torch_version'):
        seen = sorted({str(r.get(key)) for r in records.values() if r.get(key) is not None})
        if seen:
            print(f'{name} {key}: {", ".join(seen)}')
"""

PASTE_MD = """## 8. Tables for `seed_runs/add_run.py`

Each run's `summary.csv` (one row per subject, then mean and std), with spaces between the values: copy
a block and paste it into `python3 seed_runs/add_run.py <run> <dataset> <seed>`.
"""

PASTE_CODE = """import csv
for name in RECORDS:
    directory = RESULTS / DATASET / name / f'seed{SEED}'
    if not RECORDS[name]:
        print(f'{name}: no finished folds')
        continue
    results.summarize(directory)
    print(f'===== {name} {DATASET} {SEED}')
    with open(directory / 'summary.csv', encoding='utf-8') as f:
        for row in csv.reader(f):
            print(' '.join(cell if cell != '' else 'nan' for cell in row))
"""

END_MD = """Checkpoints are in `results/<dataset>/ssm_dan-source_only_tta/seed<k>/checkpoints/`, the logits of every
evaluation trial in each run's `predictions/`, the resolved configuration in `config.yaml`. On Kaggle,
save a version of the notebook to keep `/kaggle/working`; attach that output to the next session to
continue unfinished runs.
"""


def markdown(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': lines(text)}


def code(text):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': lines(text)}


def build(dataset, subjects):
    template = json.loads((HERE / dataset / 'ssm_dan-no_ra-no_da.ipynb').read_text(encoding='utf-8'))
    cells = template['cells']
    nb = copy.deepcopy(template)
    # Kept from the template: 1 "## 1. Settings", 3-4 get the code, 5-6 environment, 7-8 data.
    nb['cells'] = ([markdown(intro(dataset, subjects)), cells[1], code(settings(dataset, subjects))]
                   + [copy.deepcopy(c) for c in cells[3:9]]
                   + [markdown(TRAIN_MD), code(TRAIN_CODE), markdown(RESULTS_MD), code(RESULTS_CODE),
                      markdown(COST_MD), code(COST_CODE), markdown(PASTE_MD), code(PASTE_CODE), markdown(END_MD)])
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            cell['outputs'], cell['execution_count'] = [], None
    return nb


def write(path, nb):
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(path.relative_to(HERE))


def main():
    for dataset in DATASETS:
        write(HERE / dataset / 'ssm_dan-source_only_tta.ipynb', build(dataset, 'all'))
    for part in OPENBMI_PARTS:
        first, last = part.split('-')
        write(HERE / 'openbmi-seeds' / f'ssm_dan-source_only_tta_seed{SEED}_S{int(first):02d}-{int(last):02d}.ipynb',
              build('openbmi', part))


if __name__ == '__main__':
    main()
