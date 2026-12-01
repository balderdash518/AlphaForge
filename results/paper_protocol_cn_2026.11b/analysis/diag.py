"""Where does the gap to Table 1 come from? Per test year: single-factor IC of each zoo (sign fixed on the training
period), static combinations, the dynamic combination, simple benchmark factors and label coverage."""
import os, sys
sys.path.insert(0, os.getcwd())
os.environ['ALPHADATA_ROOT'] = r'E:\yifei\Alphadata'
import numpy as np, pandas as pd, torch
from gan.utils import load_pickle, get_blds_list_df
from gan.utils.builder import exprs2tensor
from gan.utils.data import use_snapshot, get_split_dates, get_data_by_dates
from alphagen.data.expression import *
from alphagen_generic.features import target, close, volume, vwap, high
from alphagen.utils.correlation import batch_pearsonr, batch_spearmanr

use_snapshot('cn_2026.11b')
ret1 = close / Ref(close, 1) - 1
BENCH = {
    'reversal_20d': Constant(0.) - (close / Ref(close, 20) - 1),
    'neg_mean_volume_20d': Constant(0.) - ts_mean(volume, 20),
    'neg_vol_20d': Constant(0.) - ts_std(ret1, 20),
    'neg_corr_close_volume_10d': Constant(0.) - ts_corr(close, volume, 10),
}

def ic_of(f, t):
    return torch.nan_to_num(batch_pearsonr(f, t), nan=0.)

rows, frows = [], []
for ins in ['csi300', 'csi500']:
    for split in ['AF2018', 'AF2019', 'AF2020', 'AF2021', 'AF2022']:
        d = get_data_by_dates(*get_split_dates('cn_2026.11b', split), instruments=ins, target=target, freq='day')
        data_all, data_valid, data_test = d[0], d[2], d[4]
        nt, nv = data_test.n_days, data_valid.n_days
        tgt = target.evaluate(data_all)
        tr = slice(0, len(tgt) - nv - nt - 21)          # training days whose label stays inside the training period
        te = slice(len(tgt) - nt, len(tgt))
        cov = torch.isfinite(tgt[te]).float().mean().item()
        for name, e in BENCH.items():
            f = e.evaluate(data_all)
            rows.append(dict(ins=ins, split=split, seed=-1, kind='bench:' + name,
                             train_ic=ic_of(f[tr], tgt[tr]).mean().item() * 100, test_ic=ic_of(f[te], tgt[te]).mean().item() * 100))
        for seed in range(5):
            run = f'out/paper_{ins}_{split}_{seed}'
            zoo = load_pickle(f'{run}/z_bld_zoo_final.pkl')
            df = get_blds_list_df([zoo])
            # one factor at a time on the GPU; keep only the test slice, on the CPU
            tr_l, te_l, Fte = [], [], []
            for e in df['exprs']:
                f = exprs2tensor([e], data_all, normalize=True)[..., 0]
                f.nan_to_num_(nan=0., posinf=0., neginf=0.)
                tr_l.append(ic_of(f[tr], tgt[tr]).mean()); te_l.append(ic_of(f[te], tgt[te]).mean())
                Fte.append(f[te].cpu())
                del f
            tr_ic, te_ic = torch.stack(tr_l), torch.stack(te_l)
            F = torch.stack(Fte, dim=-1)
            torch.cuda.empty_cache()
            tr_ic, te_ic = tr_ic.cpu(), te_ic.cpu()
            sign = torch.sign(tr_ic)
            adj = (te_ic * sign).cpu().numpy() * 100
            order = torch.argsort(tr_ic.abs(), descending=True)
            for k in range(F.shape[-1]):
                frows.append(dict(ins=ins, split=split, seed=seed, expr=str(df['exprs'].iloc[k]),
                                  train_ic=tr_ic[k].item() * 100, test_ic_signed=adj[k]))
            ew_all = (F * sign).mean(-1).to(tgt.device)
            ew_top = (F[..., order[:10]] * sign[order[:10]]).mean(-1).to(tgt.device)
            pred = torch.load(f'{run}/pred_{split}_10_inf_{seed}.pt').to(tgt.device)
            for kind, f in [('static_equal_weight_all', ew_all), ('static_equal_weight_top10', ew_top), ('dynamic_AFF', pred)]:
                rows.append(dict(ins=ins, split=split, seed=seed, kind=kind, train_ic=np.nan,
                                 test_ic=ic_of(f, tgt[te]).mean().item() * 100))
            rows.append(dict(ins=ins, split=split, seed=seed, kind='zoo_mean_single_factor', train_ic=tr_ic.abs().mean().item() * 100,
                             test_ic=float(adj.mean()), keep_sign=float((adj > 0).mean()), zoo=F.shape[-1], label_cov=cov))
        print(ins, split, 'done', flush=True)

out = 'out/diag'
os.makedirs(out, exist_ok=True)
r = pd.DataFrame(rows); r.to_csv(f'{out}/diag_rows.csv', index=False)
pd.DataFrame(frows).to_csv(f'{out}/diag_factors.csv', index=False)
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 30)
print(r.pivot_table(index=['ins', 'split'], columns='kind', values='test_ic', aggfunc='mean').round(2))
z = r[r.kind == 'zoo_mean_single_factor'].groupby(['ins', 'split'])[['train_ic', 'test_ic', 'keep_sign', 'zoo', 'label_cov']].mean()
print(z.round(3))
print(r[r.kind.str.startswith('bench')].pivot_table(index=['ins', 'split'], columns='kind', values='train_ic').round(2))
