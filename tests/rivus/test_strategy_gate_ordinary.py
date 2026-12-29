"""Everyday strategy code that reuses words the check also restricts is accepted."""

import pytest

from rivus.core.strategies.validation.ast_validator import validate_strategy_ast

_HEADER = "import numpy as np\nimport pandas as pd\n"
_Z = "def zscore(c):\n    return (c - c.mean()) / c.std()\n"
_CASES: dict[str, str] = {
    "01 rolling literals": _HEADER
    + "class S:\n"
    + "    def run(self, df):\n"
    + "        return df['close'].rolling(20).mean() / df['close'].rolling(60).std()\n",
    "02 load column, lambda": _HEADER
    + "class S:\n"
    + "    def run(self, df):\n"
    + "        df['load'] = df['mw']\n"
    + "        return df.apply(lambda r: r['load'] * 2, axis=1)\n",
    "03 load column, literal agg": _HEADER
    + "class S:\n"
    + "    def run(self, df):\n"
    + "        return df.groupby('zone').agg({'load': 'mean'}).rename(columns={'load': 'avg'})\n",
    "04 helper apply, df[hist]": _HEADER
    + _Z
    + "class S:\n"
    + "    def run(self, df):\n"
    + "        df['hist'] = df['close'].diff()\n"
    + "        return df[['hist']].apply(zscore)\n",
    "05 helper apply, dict key hist": _HEADER
    + _Z
    + "class S:\n"
    + "    def run(self, df):\n"
    + "        z = df.apply(zscore)\n"
    + "        return {'hist': z}\n",
    "06 helper apply, list col load": _HEADER
    + _Z
    + "class S:\n"
    + "    def run(self, df):\n"
    + "        cols = ['load', 'price']\n"
    + "        return df[cols].apply(zscore)\n",
    "07 builtin apply, dict key save": _HEADER
    + "class S:\n"
    + "    def run(self, df):\n"
    + "        return {'save': df.apply(max), 'n': len(df)}\n",
    "08 own helper method, key query": _HEADER
    + "class S:\n"
    + "    def _f(self, c):\n"
    + "        return c.rank()\n"
    + "    def run(self, df):\n"
    + "        return {'query': df.apply(self._f)}\n",
    "09 helper apply, rename to plot": _HEADER
    + _Z
    + "class S:\n"
    + "    def run(self, df):\n"
    + "        return df.rename(columns={'p': 'plot'}).transform(zscore)\n",
    "10 np.ref apply, key hist": _HEADER
    + "class S:\n"
    + "    def run(self, df):\n"
    + "        return {'hist': df.apply(np.mean), 'load': df.transform(np.log1p)}\n",
    "11 own transform method": _HEADER
    + "class S:\n"
    + "    def transform(self, x):\n"
    + "        return x - x.mean()\n"
    + "    def run(self, df):\n"
    + "        y = self.transform(df['close'])\n"
    + "        return {'hist': y, 'load': 1, 'save': False}\n",
    "12 own apply method": _HEADER
    + "class S:\n"
    + "    def apply(self, x):\n"
    + "        return x * 2\n"
    + "    def run(self, df):\n"
    + "        y = self.apply(df['close'])\n"
    + "        return {'query': 'momentum', 'eval': y}\n",
    "13 inherited transform": _HEADER
    + "class Base:\n"
    + "    def transform(self, x):\n"
    + "        return x - x.mean()\n"
    + "class S(Base):\n"
    + "    def run(self, df):\n"
    + "        y = self.transform(df['close'])\n"
    + "        return {'hist': y}\n",
    "14 composed scaler.transform": _HEADER
    + "class Scaler:\n"
    + "    def transform(self, x):\n"
    + "        return x / x.std()\n"
    + "class S:\n"
    + "    def run(self, df):\n"
    + "        self.scaler = Scaler()\n"
    + "        v = self.scaler.transform(df['close'])\n"
    + "        return {'load': v}\n",
    "15 groupby transform variable": _HEADER
    + "class S:\n"
    + "    def run(self, df):\n"
    + "        how = 'mean'\n"
    + "        df['m'] = df.groupby('s')['close'].transform(how)\n"
    + "        return {'hist': df['m']}\n",
    "16 strings load/save, no apply": _HEADER
    + "class S:\n"
    + "    def run(self, df):\n"
    + "        mode = 'load'\n"
    + "        state = {'save': 1, 'hist': [], 'plot': None}\n"
    + "        return mode, state\n",
    "17 log messages": _HEADER
    + "class S:\n"
    + "    def run(self, df):\n"
    + "        self.note = 'save'\n"
    + "        return df.rolling(5).apply(lambda w: w[-1] - w[0], raw=True)\n",
    "18 signal dict kwargs": _HEADER
    + "class S:\n"
    + "    def run(self, df):\n"
    + "        opts = {'axis': 1}\n"
    + "        out = df.apply(np.nanmax, **opts)\n"
    + "        return {'load': out}\n",
    "19 helper apply, column load subscript": _HEADER
    + _Z
    + "class S:\n"
    + "    def run(self, df):\n"
    + "        df['z'] = df[['load']].apply(zscore)\n"
    + "        return df['load']\n",
    "20 helper apply, df.get(load)": _HEADER
    + _Z
    + "class S:\n"
    + "    def run(self, df):\n"
    + "        v = df.get('load')\n"
    + "        return v.to_frame().apply(zscore)\n",
    "21 helper apply, drop(columns=load)": _HEADER
    + _Z
    + "class S:\n"
    + "    def run(self, df):\n"
    + "        return df.drop(columns='load').apply(zscore)\n",
    "22 sort_values(by=load) with agg var": _HEADER
    + "class S:\n"
    + "    def run(self, df):\n"
    + "        fn = self.cfg_fn\n"
    + "        return df.sort_values('load').agg(fn)\n",
    "23 eval/query words as metadata": _HEADER
    + "class S:\n"
    + "    def run(self, df):\n"
    + "        meta = {'eval': 0.1, 'query': 'x'}\n"
    + "        return df['close'].pct_change(), meta\n",
    "24 pivot_table aggfunc literal": _HEADER
    + "class S:\n"
    + "    def run(self, df):\n"
    + "        return df.pivot_table(values='load', index='t', columns='zone', aggfunc='sum')\n",
    "25 named agg": _HEADER
    + "class S:\n"
    + "    def run(self, df):\n"
    + "        return df.groupby('s').agg(load=('mw', 'sum'), "
    + "hist=pd.NamedAgg(column='x', aggfunc='last'))\n",
    "26 helper apply, self.hist attr": _HEADER
    + _Z
    + "class S:\n"
    + "    def __init__(self):\n"
    + "        self.hist = []\n"
    + "    def run(self, df):\n"
    + "        self.hist.append(df.apply(zscore))\n",
    "27 to_numpy/to_dict/to_frame": _HEADER
    + "class S:\n"
    + "    def run(self, df):\n"
    + "        return df['close'].to_numpy(), df.to_dict('records'), df['close'].to_frame(), "
    + "np.where(df['a'] > 0, 1, -1)\n",
    "28 map/pipe/where": _HEADER
    + "class S:\n"
    + "    def run(self, df):\n"
    + "        return df.pipe(lambda d: d.where(d > 0)).fillna(0).map(lambda v: v)\n",
    "29 config attr named agg": _HEADER
    + "class S:\n"
    + "    def run(self, df):\n"
    + "        how = self.config.agg\n"
    + "        return {'hist': df['close'].rolling(3).agg(how)}\n",
    "30 helper apply, f-string column": _HEADER
    + _Z
    + "class S:\n"
    + "    def run(self, df):\n"
    + "        for n in (5, 10):\n"
    + "            df[f'load_{n}'] = df['load'].rolling(n).mean()\n"
    + "        return df.apply(zscore)\n",
}


_SDK_HEADER = (
    "from __future__ import annotations\nimport math\n"
    "from dataclasses import dataclass, field\nimport numpy as np\nimport pandas as pd\n"
    "from rivus_sdk import StrategyBase, Signal, SignalType\n"
)


def _strategy(source: str) -> str:
    return _SDK_HEADER + source


_STRATEGIES: dict[str, str] = {
    "01 macd with hist column": _strategy("""
class Macd(StrategyBase):
    def on_bar(self, bars):
        close = bars['close']
        macd = close.ewm(span=12).mean() - close.ewm(span=26).mean()
        signal = macd.ewm(span=9).mean()
        hist = macd - signal
        frame = pd.DataFrame({'macd': macd, 'signal': signal, 'hist': hist})
        last = frame.iloc[-1].apply(float)
        return 1.0 if last['hist'] > 0 else -1.0
"""),
    "02 power load forecast, transform(shift,1)": _strategy("""
class LoadSpread(StrategyBase):
    def features(self, df):
        df['load_prev'] = df.groupby('zone')['load'].transform('shift', 1)
        df['ramp'] = df['load'] - df['load_prev']
        df['score'] = df.groupby('zone')['ramp'].transform(self.cfg.scaler)
        return df
"""),
    "03 config-driven agg + load": _strategy("""
class Agg(StrategyBase):
    def __init__(self, params):
        self.params = params
    def on_bar(self, df):
        daily = df.resample('1D').agg(self.params['aggs'])
        return daily['load'].iloc[-1]
"""),
    "04 math func with kwargs, load": _strategy("""
class LogLoad(StrategyBase):
    def on_bar(self, df):
        x = df['load'].apply(math.log, args=(10,))
        return x.tail(1)
"""),
    "05 zscore helper with window kwarg": _strategy("""
def zscore(s: pd.Series, window: int = 20) -> pd.Series:
    return (s - s.rolling(window).mean()) / s.rolling(window).std()

class Z(StrategyBase):
    def on_bar(self, df):
        z = df.groupby('symbol')['close'].transform(zscore, window=48)
        return {'z': z, 'load': df.get('load')}
"""),
    "06 rolling apply with args, transform attr": _strategy("""
class R(StrategyBase):
    def on_bar(self, df):
        kind = self.params.transform
        out = df['load'].rolling(24).apply(np.ptp, raw=True)
        return out if kind else -out
"""),
    "07 dict of funcs loop": _strategy("""
FUNCS = {'mean': np.mean, 'std': np.std}

class F(StrategyBase):
    def on_bar(self, df):
        out = {}
        for name, fn in FUNCS.items():
            out[name] = df['load'].rolling(10).apply(fn, raw=True)
        return out
"""),
    "08 pandas method string with ddof": _strategy("""
class S8(StrategyBase):
    def on_bar(self, df):
        vol = df.groupby('symbol')['ret'].transform('std', ddof=0)
        how = self.how
        level = df['load'].rolling(5).agg(how)
        return vol, level
"""),
    "09 helper passed as parameter": _strategy("""
def resample_last(df, how):
    return df.resample('1h').agg(how)

class S9(StrategyBase):
    def on_bar(self, df):
        return resample_last(df, {'price': 'last', 'load': 'sum'})
"""),
    "10 self.hist deque and apply lambda var": _strategy("""
class S10(StrategyBase):
    def __init__(self):
        self.hist: list[float] = []
    def on_bar(self, df):
        self.hist.append(float(df['close'].iloc[-1]))
        rank = lambda s: s.rank(pct=True)
        return df[['close']].apply(rank)
"""),
    "11 scipy-free winsorize with kwargs": _strategy("""
def winsorize(col, lo, hi):
    return col.clip(col.quantile(lo), col.quantile(hi))

class S11(StrategyBase):
    def on_bar(self, df):
        clipped = df[['load', 'price']].apply(winsorize, lo=0.01, hi=0.99)
        return clipped
"""),
    "12 imported numpy func + args": _strategy("""
from numpy import percentile

class S12(StrategyBase):
    def on_bar(self, df):
        return df['load'].rolling(100).apply(percentile, raw=True, args=(90,))
"""),
    "13 dataclass config, eval/query metadata": _strategy("""
@dataclass
class Cfg:
    fast: int = 10
    stats: list[str] = field(default_factory=lambda: ['mean', 'std'])

class S13(StrategyBase):
    def on_bar(self, df):
        cfg = Cfg()
        table = df.groupby('symbol')['close'].agg(cfg.stats)
        return table, {'query': 'momentum', 'eval': 'daily'}
"""),
    "14 self.strategy.apply style": _strategy("""
class Filter:
    def apply(self, signals, book):
        return signals.where(book > 0, 0)

class S14(StrategyBase):
    def __init__(self):
        self.filter = Filter()
    def on_bar(self, df):
        sig = self.filter.apply(df['signal'], df['load'])
        return {'load': df['load'], 'signal': sig}
"""),
    "15 pct_change via functools partial": _strategy("""
from functools import partial

class S15(StrategyBase):
    def on_bar(self, df):
        change = partial(pd.Series.pct_change, periods=24)
        return df[['load', 'price']].apply(change)
"""),
    "16 per-row apply to method with extra args": _strategy("""
class S16(StrategyBase):
    def _size(self, row, cap):
        return min(cap, row['load'] / 1000.0)
    def on_bar(self, df):
        sizes = df.apply(self._size, axis=1, args=(5.0,))
        return sizes
"""),
    "18 named agg with load columns": _strategy("""
class S18(StrategyBase):
    def on_bar(self, df):
        g = df.groupby('zone').agg(load=('load', 'max'), price=('price', np.median))
        spread = df.groupby('zone')['price'].transform('diff', 1)
        return g, spread
"""),
    "19 logger, state save flag": _strategy("""
import logging
log = logging.getLogger(__name__)

class S19(StrategyBase):
    def on_bar(self, df):
        ema = df['close'].ewm(span=5).mean()
        action = 'save' if ema.iloc[-1] > ema.iloc[-2] else 'load'
        log.info('action %s', action)
        combined = df[['close', 'open']].agg(['mean', 'std'])
        return action, combined
"""),
    "20 loop over windows, getter-like lambda": _strategy("""
class S20(StrategyBase):
    def on_bar(self, df):
        feats = {}
        for w, how in ((5, 'mean'), (20, 'std')):
            feats[f'load_{w}'] = df['load'].rolling(w).agg(how)
        feats['hist'] = df['close'].diff().round(2)
        return pd.DataFrame(feats)
"""),
}
_CASES |= _STRATEGIES


@pytest.mark.parametrize("name", sorted(_CASES))
def test_an_ordinary_strategy_is_accepted(name: str) -> None:
    assert validate_strategy_ast(_CASES[name]) is None
