import pytest

from encore_py.data.convert import convert
from encore_py.data.eventfile import read_events
from encore_py.data.synthetic import write_synthetic


@pytest.fixture(scope="session")
def source(tmp_path_factory):
    return write_synthetic(tmp_path_factory.mktemp("yambda"))


@pytest.fixture(scope="session")
def events_path(source, tmp_path_factory):
    path = tmp_path_factory.mktemp("events") / "events.bin"
    convert(source, path)
    return path


@pytest.fixture(scope="session")
def events(events_path):
    return read_events(events_path)
