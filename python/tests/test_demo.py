import json

from encore_py.demo import collect, write


def test_collects_the_reports_that_exist_and_skips_the_rest(tmp_path):
    (tmp_path / "trace.json").write_text(json.dumps({"listeners": [{"id": 7, "plays": []}]}))
    (tmp_path / "latency.json").write_text(json.dumps({"title": "Engine </script> G1", "rates": []}))
    (tmp_path / "notes.json").write_text("{}")   # not a report the page knows

    data = collect(tmp_path, "Generated data")
    assert set(data) == {"dataset", "trace", "latency"}
    assert data["trace"]["listeners"][0]["id"] == 7

    write(data, tmp_path / "demo" / "data.js")
    text = (tmp_path / "demo" / "data.js").read_text()
    assert text.startswith("window.ENCORE = {") and text.endswith("};\n")
    # A closing script tag inside a string would end the page's script early.
    assert "</script>" not in text
    assert json.loads(text[len("window.ENCORE = "):-2]) == data
