"""Aggregate the paper-protocol runs as exp_AFF_calc_result.ipynb does: for each seed, concatenate the daily IC of
the five test years (2018-2022) and average it; then report the mean and std over seeds (paper Table 1).

    python eval_paper_protocol.py --snapshot=cn_2026.11b
"""
import os

import pandas as pd
import torch

from alphagen.utils.correlation import batch_pearsonr, batch_spearmanr
from alphagen_generic.features import target
from gan.utils.data import get_data_by_dates, get_split_dates, use_snapshot
from run_paper_protocol import INSTRUMENTS, SPLITS

PAPER = {'csi300': {'ic': (4.40, 0.56), 'ric': (5.89, 0.69)}, 'csi500': {'ic': (2.84, 0.58), 'ric': (5.57, 0.58)}}


def main(snapshot='cn_2026.11b', seeds='[0,1,2,3,4]', save_name='paper', n_factors=10, window='inf',
         out='out/paper_protocol_results.csv'):
    seeds = eval(seeds) if isinstance(seeds, str) else list(seeds)
    use_snapshot(snapshot)
    rows = []
    for ins in INSTRUMENTS:
        for split in SPLITS:
            data_all, _, _, _, data_test, _, _ = get_data_by_dates(*get_split_dates(snapshot, split),
                                                                   instruments=ins, target=target, freq='day')
            tgt = target.evaluate(data_all)[-data_test.n_days:]
            for seed in seeds:
                pred = torch.load(f'out/{save_name}_{ins}_{split}_{seed}/pred_{split}_{n_factors}_{window}_{seed}.pt').to(tgt.device)
                ic = torch.nan_to_num(batch_pearsonr(pred, tgt), nan=0).cpu()
                ric = torch.nan_to_num(batch_spearmanr(pred, tgt), nan=0).cpu()
                rows += [{'instruments': ins, 'split': split, 'seed': seed, 'day': i, 'ic': a.item(), 'ric': b.item()}
                         for i, (a, b) in enumerate(zip(ic, ric))]
    daily = pd.DataFrame(rows)
    daily.to_csv(out.replace('.csv', '_daily.csv'), index=False)

    def summarize(g):
        return pd.Series({'ic': g.ic.mean() * 100, 'ric': g.ric.mean() * 100,
                          'icir': g.ic.mean() / g.ic.std(), 'ricir': g.ric.mean() / g.ric.std()})

    per_seed = daily.groupby(['instruments', 'seed']).apply(summarize)
    table = per_seed.groupby('instruments').agg(['mean', 'std'])
    per_year = daily.groupby(['instruments', 'split', 'seed']).apply(summarize).groupby(['instruments', 'split']).mean()
    table.to_csv(out)
    per_year.to_csv(out.replace('.csv', '_by_year.csv'))

    pd.set_option('display.width', 200)
    print('per year (mean over seeds, %):\n', per_year.round(3))
    print('\nTable 1 comparison (mean (std) over seeds, %):')
    for ins in INSTRUMENTS:
        t = table.loc[ins]
        p = PAPER[ins]
        print(f"{ins}: IC {t[('ic','mean')]:.2f} ({t[('ic','std')]:.2f})  vs paper {p['ic'][0]} ({p['ic'][1]});  "
              f"RankIC {t[('ric','mean')]:.2f} ({t[('ric','std')]:.2f})  vs paper {p['ric'][0]} ({p['ric'][1]});  "
              f"ICIR {t[('icir','mean')]:.3f}  RankICIR {t[('ricir','mean')]:.3f}")


if __name__ == '__main__':
    import fire
    fire.Fire(main)
