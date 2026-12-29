"""The strategy source check refuses the file readers and writers of the allowed libraries, by every
way source code can name an attribute.
"""

from __future__ import annotations

import pytest

from rivus.core.strategies.validation.ast_validator import validate_strategy_ast

_IMPORTS = "import numpy as np\nimport pandas as pd\n"


@pytest.mark.parametrize(
    ("source", "name"),
    [
        ("pd.DataFrame().to_string(buf='f')", "to_string"),
        ("pd.Series(dtype=float).to_string('f')", "to_string"),
        ("np.zeros(1).dump('f')", "dump"),
        ("pd.ExcelFile('f')", "ExcelFile"),
        ("pd.DataFrame().plot().figure.savefig('f')", "savefig"),
        ("pd.DataFrame().plot(backend='b')", "plot"),
        ("pd.Series(dtype=float).hist()", "hist"),
        ("pd.DataFrame().boxplot()", "boxplot"),
        ("from numpy import load as reader\nalias = reader\nalias('f')", "load"),
        ("from numpy import save\nwrite = save\nwrite('f', 1)", "save"),
        ("from pandas import read_csv as r\nalias = r", "read_csv"),
        ("match pd.DataFrame():\n    case pd.DataFrame(to_csv=write):\n        pass", "to_csv"),
        ("match 1:\n    case object(__class__=c):\n        pass", "__class__"),
        ("match 1:\n    case object(format=f):\n        pass", "format"),
        ("match np.zeros(1):\n    case object(_private=p):\n        pass", "_private"),
        ("match 1:\n    case X(write):\n        pass", "positional class patterns"),
        ("pd.DataFrame().apply('to_csv', path_or_buf='f')", "to_csv"),
        ("pd.DataFrame().agg({'a': 'to_string'})", "to_string"),
        ("method = 'to_json'\npd.Series(dtype=float).agg(method)", "to_json"),
        ("pd.DataFrame().apply('eval', expr='1')", "eval"),
        ("pd.DataFrame().apply(func='hist')", "hist"),
        ("pd.DataFrame().agg(['sum', 'plot'])", "plot"),
        ("pd.DataFrame().agg(out=('a', 'to_csv'))", "to_csv"),
        ("pd.DataFrame().agg(out=pd.NamedAgg('a', 'to_json'))", "to_json"),
        ("method: str = 'to_json'\npd.Series(dtype=float).agg(method)", "to_json"),
        ("run = pd.DataFrame().apply\nrun('to_csv')", "to_csv"),
        ("pd.DataFrame().apply(**{'func': 'to_csv'})", "to_csv"),
        ("pd.DataFrame().pivot_table(aggfunc='to_string')", "to_string"),
        ("for name in ['to_csv']:\n    pd.DataFrame().agg(name)", "to_csv"),
        ("pd.DataFrame().transform('query')", "query"),
        ("f = 'load'\npd.Series(dtype=float).apply(f, allow_pickle=True)", "allow_pickle"),
        (
            "class Base:\n    def apply(self, x):\n        return x\n"
            "class Base(pd.Series):\n    pass\n"
            "class S(Base):\n    def run(self):\n        return self.apply('eval')",
            "eval",
        ),
        ("pd.DataFrame().apply('apply', args=('to_csv',))", "to_csv"),
        ("pd.DataFrame().apply('apply', args=('eval',))", "eval"),
        ("d = {}\nd['to_csv'] = 1\npd.DataFrame().apply(list(d)[0])", "to_csv"),
        ("z = [0]\nz[0 if (n := 'to_csv') else 0]\npd.DataFrame().apply(n)", "to_csv"),
        ("class S(pd.Series):\n    def __fspath__(self):\n        return 'p'", "__fspath__"),
        ("S = type('S', (pd.Series,), dict(__fspath__=lambda s: 'p'))", "__fspath__"),
        ("pd.Series(dtype=float).apply('savetxt')", "savetxt"),
        ("pd.Series(dtype=float).apply('load')", "load"),
        ("pd.DataFrame().pivot_table(aggfunc='eval')", "eval"),
        ("pd.DataFrame().agg({'a': 'load'})", "load"),
        ("pd.DataFrame().agg(x=('c', 'eval'))", "eval"),
        ("pd.DataFrame().agg(x=pd.NamedAgg('c', 'eval'))", "eval"),
        (
            "class S:\n    def apply(self, x):\n        return x\n"
            "    def run(self, df):\n        return df.apply('eval')",
            "eval",
        ),
        ("class S:\n    def hist(self):\n        return pd.DataFrame().hist()", "hist"),
        ("def f(frame):\n    return hist(frame)", "hist"),
        ("def load(x):\n    return x\nload(1)", "load"),
        (
            "class S(np.ndarray):\n    dump: int\n    def run(self):\n        self.dump('p')",
            "dump",
        ),
        (
            "class A:\n    savefig = 1\nclass S:\n    def run(self):\n        self.savefig('p')",
            "savefig",
        ),
    ],
)
def test_file_access_is_refused(source: str, name: str) -> None:
    error = validate_strategy_ast(_IMPORTS + source)

    assert error is not None and name in error, error


def test_an_ordinary_match_pattern_and_conversion_are_still_accepted() -> None:
    source = (
        _IMPORTS
        + "match pd.Timestamp(0):\n    case pd.Timestamp(year=1970):\n        pass\n"
        + "pd.DataFrame().to_numpy()\nnp.histogram(np.zeros(2))\n"
        + "match 'a':\n    case str() as name:\n        pass\n"
        + "pd.Series(dtype=float).agg('mean')\n"
    )

    assert validate_strategy_ast(source) is None


@pytest.mark.parametrize(
    "source",
    [
        "df = pd.DataFrame()\ndf['hist'] = 1.0\nvalue = df['hist']",
        "kind = 'query'\nrules = {'eval': 1}\ncolumns = ['plot', 'hist']",
        "pd.DataFrame().agg({'hist': 'sum'})",
        "class S:\n    def transform(self, x):\n        return x\n"
        "    def run(self, d):\n        return {'hist': self.transform(d), 'eval': 1}",
        "columns = ['load', 'save']\nframe = pd.DataFrame()['load']",
        "pd.DataFrame().agg(total=('hist', 'sum'))",
        "pd.DataFrame().apply(lambda row: row['hist'], axis=1)",
        "class Macd:\n    def __init__(self):\n        self.hist = []\n"
        "    def add(self, x):\n        self.hist.append(x)\n        return self.hist[-1]",
        "class S:\n    def transform(self, x):\n        return x\n"
        "    def run(self):\n        return self.transform('hist')",
        "def hist(m, s):\n    return m - s\nvalue = hist(1.0, 2.0)",
        "def plot(x):\n    return x\ndef dump(x):\n    return plot(x)\ndump(savefig := 1)",
        "def run(savefig):\n    return savefig(1)",
        "class S:\n    hist = 5\n    boxplot: int = 1\n"
        "    def run(self):\n        return self.hist + self.boxplot",
        "class S:\n    def plot(self):\n        return 1\n"
        "    def run(self):\n        return self.plot()",
    ],
)
def test_the_same_words_as_data_are_accepted(source: str) -> None:
    assert validate_strategy_ast(_IMPORTS + source) is None


def test_self_does_not_unlock_a_plot_method_the_strategy_never_assigns() -> None:
    source = "class Frame(pd.DataFrame):\n    def draw(self):\n        return self.hist()"

    assert "hist" in str(validate_strategy_ast(_IMPORTS + source))


def test_an_own_name_does_not_unlock_the_same_name_deeper_on_self() -> None:
    source = "class S:\n    hist = 5\n    def draw(self):\n        return self.frame.hist()"

    assert "hist" in str(validate_strategy_ast(_IMPORTS + source))
