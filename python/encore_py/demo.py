"""Collects the figures the demo page shows into one file, demo/data.js.

Each report can leave its figures as JSON (`--json`). This gathers whichever of
them exist in a folder:

    trace.json     DemoTrace: a few listeners' test-day plays with the lists recommended before each
    ranker.json    RankerReport: retrieval alone against retrieval plus ranker
    latency.json   LoadTest: latency at each request rate, and where a request's time goes
    index.json     IndexReport: recall against latency for the Java index
    hnswlib.json   index_reference: the same curve for hnswlib
    bias.json      eval.bias: every model against organic and recommendation-driven plays

The page is static and reads the result with a plain script tag, so it opens
from a file as well as from a web server. A panel whose file is missing says so."""

import argparse
import json
from pathlib import Path

PARTS = ("trace", "ranker", "latency", "index", "hnswlib", "bias")


def collect(folder: Path, dataset: str) -> dict:
    data = {"dataset": dataset}
    for part in PARTS:
        path = folder / f"{part}.json"
        if path.exists():
            data[part] = json.loads(path.read_text())
    return data


def write(data: dict, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    # "</" cannot appear inside a script; no figure contains it, but a title could.
    body = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    out.write_text(f"window.ENCORE = {body};\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path("build/demo"), help="folder holding the JSON files")
    parser.add_argument("--out", type=Path, default=Path("demo/data.js"))
    parser.add_argument("--dataset", default="Yambda-50M",
                        help="what the figures were measured on; shown at the top of the page")
    args = parser.parse_args()
    data = collect(args.dir, args.dataset)
    write(data, args.out)
    found = [part for part in PARTS if part in data]
    print(f"wrote {args.out} with {', '.join(found) if found else 'no figures'}"
          + (f"; missing {', '.join(p for p in PARTS if p not in data)}" if len(found) < len(PARTS) else ""))


if __name__ == "__main__":
    main()
