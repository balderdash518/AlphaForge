"""Run the AlphaForge paper protocol: yearly retraining with test years 2018-2022 (splits AF2018-AF2022 of the
AlphaData snapshot), CSI300 and CSI500, seeds 0-4, mining then dynamic combination. Jobs whose prediction file
already exists are skipped, so the script can be restarted.

    python run_paper_protocol.py --snapshot=cn_2026.11b --workers=3
"""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

SPLITS = ['AF2018', 'AF2019', 'AF2020', 'AF2021', 'AF2022']
INSTRUMENTS = ['csi300', 'csi500']


def run_job(snapshot, split, instruments, seed, save_name, zoo_size, n_factors, window):
    run = f"{save_name}_{instruments}_{split}_{seed}"
    pred = f"out/{run}/pred_{split}_{n_factors}_{window}_{seed}.pt"
    if os.path.exists(pred):
        return run, 'skipped', 0.
    os.makedirs('logs', exist_ok=True)
    common = [f'--instruments={instruments}', f'--snapshot={snapshot}', f'--split={split}',
              f'--seeds=[{seed}]', f'--save_name={save_name}']
    env = {**os.environ, 'PYTHONUNBUFFERED': '1', 'MLFLOW_DISABLE_AGENT_HINT': '1'}
    t0 = time.time()
    for stage, cmd in [('train', ['train_AFF.py', f'--zoo_size={zoo_size}']),
                       ('combine', ['combine_AFF.py', f'--n_factors={n_factors}', f'--window={window}'])]:
        with open(f'logs/{run}_{stage}.log', 'w', encoding='utf-8') as log:
            code = subprocess.run([sys.executable, *cmd, *common], stdout=log, stderr=subprocess.STDOUT, env=env).returncode
        if code != 0:
            return run, f'{stage} failed ({code})', time.time() - t0
    return run, 'done', time.time() - t0


def main(snapshot='cn_2026.11b', workers=3, seeds='[0,1,2,3,4]', save_name='paper', zoo_size=100, n_factors=10,
         window='inf'):
    seeds = eval(seeds) if isinstance(seeds, str) else list(seeds)
    # seed outermost, so concurrent jobs load different (split, instruments) data and never race on the pkl cache
    jobs = [(snapshot, sp, ins, seed, save_name, zoo_size, n_factors, window)
            for seed in seeds for sp in SPLITS for ins in INSTRUMENTS]
    print(f'{len(jobs)} jobs, {workers} workers', flush=True)
    with ThreadPoolExecutor(workers) as ex:
        futures = [ex.submit(run_job, *j) for j in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            run, status, secs = f.result()
            print(f'[{time.strftime("%H:%M")}] {i}/{len(jobs)} {run}: {status} ({secs / 60:.1f} min)', flush=True)


if __name__ == '__main__':
    import fire
    fire.Fire(main)
