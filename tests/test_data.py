import hashlib
import io
import zipfile
from pathlib import Path

import pytest

from anli_bench.data import (
    ANLI_DIRNAME,
    _safe_extract,
    download,
    load,
    load_split,
    subsample,
)


def test_load_maps_fields_and_labels(data_dir):
    exs = load_split("r3", "test", data_dir)
    assert len(exs) == 1200
    ex = exs[0]
    assert ex.round == "r3" and ex.split == "test"
    assert ex.premise.startswith("Premise") and ex.label == "entailment"
    assert {e.label for e in exs} == {"entailment", "neutral", "contradiction"}
    assert ex.genre == "news"
    assert len(load(("r1", "r2", "r3"), "dev", data_dir)) == 3200


def test_load_rejects_incomplete_split(data_dir):
    path = data_dir / ANLI_DIRNAME / "R1" / "dev.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n")
    with pytest.raises(ValueError, match="expected 1000"):
        load_split("r1", "dev", data_dir)


def test_load_unknown_round_and_missing_data(tmp_path):
    with pytest.raises(ValueError):
        load_split("r4", "dev", tmp_path)
    with pytest.raises(FileNotFoundError, match="anli-bench download"):
        load_split("r1", "dev", tmp_path)


def test_subsample_is_deterministic_per_round_and_nested(data_dir):
    exs = load(("r1", "r2", "r3"), "dev", data_dir)
    a = subsample(exs, 20, seed=0)
    assert a == subsample(exs, 20, seed=0)
    assert len(a) == 60 and {e.round for e in a} == {"r1", "r2", "r3"}
    bigger = {e.uid for e in subsample(exs, 50, seed=0)}
    assert {e.uid for e in a} <= bigger
    assert {e.uid for e in subsample(exs, 20, seed=1)} != {e.uid for e in a}
    assert subsample(exs, None) == exs


def _zip_bytes(members: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, text in members.items():
            zf.writestr(name, text)
    return buf.getvalue()


def test_safe_extract_rejects_path_traversal(tmp_path):
    z = tmp_path / "evil.zip"
    z.write_bytes(_zip_bytes({f"{ANLI_DIRNAME}/../../evil.txt": "x"}))
    with pytest.raises(ValueError, match="unsafe"):
        _safe_extract(z, tmp_path / "out")
    assert not (tmp_path / "evil.txt").exists()


def test_download_verifies_checksum(tmp_path):
    payload = _zip_bytes({f"{ANLI_DIRNAME}/R1/dev.jsonl": "{}\n", "other/ignored.txt": "x"})
    src = tmp_path / "src.zip"
    src.write_bytes(payload)
    url = Path(src).as_uri()

    with pytest.raises(ValueError, match="checksum"):
        download(tmp_path / "bad", url=url, sha256="0" * 64)
    assert not (tmp_path / "bad" / f"{ANLI_DIRNAME}.zip").exists()

    root = download(tmp_path / "good", url=url, sha256=hashlib.sha256(payload).hexdigest())
    assert (root / "R1" / "dev.jsonl").exists()
    assert not (tmp_path / "good" / "other").exists()
