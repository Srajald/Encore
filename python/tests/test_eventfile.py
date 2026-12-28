import numpy as np
import polars as pl

from encore_py.data.artists import convert as convert_artists
from encore_py.data.artists import read_track_artists
from encore_py.data.convert import SOURCES, convert
from encore_py.data.eventfile import LISTEN, event_type, is_organic


def test_every_source_row_is_kept(source, events):
    total = sum(pl.read_parquet(source / f"{name}.parquet").height for name in SOURCES)
    assert len(events) == total


def test_records_follow_the_documented_order(events):
    keys = np.stack([events["ts"], events["uid"], event_type(events)], axis=1).astype(np.int64)
    step = np.diff(keys, axis=0)
    first_change = np.argmax(step != 0, axis=1)
    assert (step[np.arange(len(step)), first_change] >= 0).all()


def test_listen_fields_round_trip(source, events):
    listens = pl.read_parquet(source / "listens.parquet")
    ours = events[event_type(events) == LISTEN]
    assert ours["ratio"].astype(np.int64).sum() == listens["played_ratio_pct"].sum()
    assert ours["track_len"].astype(np.int64).sum() == listens["track_length_seconds"].sum()
    assert is_organic(ours).sum() == listens["is_organic"].sum()


def test_conversion_is_byte_identical(source, events_path, tmp_path):
    again = tmp_path / "again.bin"
    convert(source, again)
    assert again.read_bytes() == events_path.read_bytes()


def test_track_artists_are_sorted_and_complete(source, tmp_path):
    mapping = source.parent.parent / "artist_item_mapping.parquet"
    assert convert_artists(mapping, tmp_path / "track_artists.bin") == 3000
    tracks, artists = read_track_artists(tmp_path / "track_artists.bin")
    assert (np.diff(tracks.astype(np.int64)) > 0).all()
    assert (artists == tracks // 20).all()
