from alphagen_generic.features import open_
from gan.utils import Builders
from alphagen_generic.features import *
from alphagen.data.expression import *

import os
import pandas as pd

QLIB_PATH = {
    'day':'path/for/qlib',
}


def alphadata_root():
    return os.path.expanduser(os.environ.get("ALPHADATA_ROOT", "~/alphadata"))


def use_snapshot(snapshot, anchor="last"):
    """Point Qlib at the AlphaData export of `snapshot` (AlphaForge's original data is forward-adjusted, so anchor 'last')
    and return its provenance."""
    qlib_path = os.path.join(alphadata_root(), "exports", snapshot, f"qlib-{anchor}")
    if not os.path.isdir(qlib_path):
        raise FileNotFoundError(f"{qlib_path} not found; run `python -m alphadata export qlib {snapshot} --anchor {anchor}`")
    os.environ["ALPHAFORGE_QLIB_PATH"] = qlib_path
    source = open(os.path.join(qlib_path, "SOURCE.txt"), encoding="utf-8").read()
    sha = source.split("sha256 ")[1].split(")")[0] if "sha256 " in source else ""
    return {"snapshot": snapshot, "qlib_path": qlib_path, "snapshot_sha256": sha}


def get_split_dates(snapshot, split):
    """(train, valid, test) date pairs of `split` from the snapshot's frozen splits.yaml."""
    import yaml
    path = os.path.join(alphadata_root(), "snapshots", snapshot, "splits.yaml")
    with open(path, encoding="utf-8") as f:
        splits = yaml.safe_load(f)
    if split not in splits:
        raise KeyError(f"split {split} not in {path}: {list(splits)}")
    s = splits[split]
    return tuple(s["train"]), tuple(s["valid"]), tuple(s["test"])


def year_dates(train_start, train_end, valid_year, test_year):
    return ((f"{train_start}-01-01", f"{train_end}-12-31"),
            (f"{valid_year}-01-01", f"{valid_year}-12-31"),
            (f"{test_year}-01-01", f"{test_year}-12-31"))


def _qlib_tag():
    # keep caches of different snapshots apart
    path = os.environ.get("ALPHAFORGE_QLIB_PATH") or os.environ.get("QLIB_PATH_CN")
    if not path:
        return "default"
    parts = os.path.normpath(path).split(os.sep)
    return "_".join(parts[-2:])


def get_data_by_dates(
    train_dates, valid_dates, test_dates,
    instruments=None, target=None, freq=None, train_only=False,
                    ):
    """Load the train/valid/test StockData. With train_only, nothing after the training period is loaded
    (apart from the label horizon StockData reads past its end date)."""
    from gan.utils import load_pickle,save_pickle
    get_data_my = StockData

    train_start,train_end = train_dates
    valid_start,valid_end = valid_dates
    test_start,test_end = test_dates
    # two years of history before valid/test, as in the original year-based split
    valid_head_start = (pd.Timestamp(valid_start) - pd.DateOffset(years=2)).strftime("%Y-01-01")
    test_head_start = (pd.Timestamp(test_start) - pd.DateOffset(years=2)).strftime("%Y-01-01")

    name = instruments + '_pkl_' + str(target).replace('/','_').replace(' ','') + '_' + freq
    name = f"{_qlib_tag()}_{name}_{train_start}_{train_end}_{valid_start}_{valid_end}_{test_start}_{test_end}"
    os.makedirs(f"pkl/{name}",exist_ok=True)

    def load(part, start, end):
        path = f'pkl/{name}/{part}.pkl'
        try:
            return load_pickle(path)
        except Exception:
            print(f'{part} not cached, load from qlib')
            d = get_data_my(instruments, start, end,raw = True,qlib_path = QLIB_PATH,freq=freq)
            save_pickle(d,path)
            return d

    data = load('data', train_start, train_end)
    if train_only:
        return None,data,None,None,None,None,name
    data_valid = load('data_valid', valid_start, valid_end)
    data_valid_withhead = load('data_valid_withhead', valid_head_start, valid_end)
    data_test = load('data_test', test_start, test_end)
    data_test_withhead = load('data_test_withhead', test_head_start, test_end)
    data_all = load('data_all', train_start, test_end)
    return data_all,data,data_valid,data_valid_withhead,data_test,data_test_withhead,name


def get_data_by_year(
    train_start = 2010,train_end=2019,valid_year=2020,test_year =2021,
    instruments=None, target=None,freq=None,
                    ):
    return get_data_by_dates(*year_dates(train_start, train_end, valid_year, test_year),
                             instruments=instruments, target=target, freq=freq)
