import polars as pl
import pytest
from fake_kkbox import write

from churn.data import make_sample
from churn.run import build_tables


@pytest.fixture(scope="session")
def raw(tmp_path_factory):
    folder = tmp_path_factory.mktemp("raw")
    write(folder, members=3000)
    return folder


@pytest.fixture(scope="session")
def sample(raw, tmp_path_factory):
    folder = tmp_path_factory.mktemp("sample")
    make_sample(raw, folder, share=1)
    return folder


@pytest.fixture(scope="session")
def frames(sample):
    return [pl.read_parquet(sample / f"{name}.parquet") for name in ("payments", "members", "labels")]


@pytest.fixture(scope="session")
def tables(sample):
    return build_tables(sample)
