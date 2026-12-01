import json
from unittest.mock import Mock

import pytest

from dega_knowledge.cli import main
from dega_knowledge.evaluation import EvaluationCase, evaluate, load_cases
from dega_knowledge.models import DocumentChunk, SearchResult


def test_evaluation_requires_matching_source_and_page():
    pipeline = Mock()
    pipeline.search.return_value = [
        SearchResult(DocumentChunk("id", "evidence", "book.pdf", 7, 0, "sha"), 0.2)
    ]
    cases = [
        EvaluationCase("right page", "book.pdf", (7,)),
        EvaluationCase("wrong page", "book.pdf", (8,)),
        EvaluationCase("wrong source", "other.pdf", (7,)),
    ]
    report = evaluate(pipeline, cases)
    assert report["passed"] == 1
    assert report["recall_at_k"] == 1 / 3
    assert report["results"][0]["matched_rank"] == 1


@pytest.mark.parametrize(
    "value",
    [[], {}, [3], [{"question": "q", "expected_source": "s", "expected_pages": [0]}]],
)
def test_invalid_evaluation_input_rejected(tmp_path, value):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        load_cases(path)


def test_cli_rejects_lower_quality_gate_before_loading(monkeypatch, tmp_path, capsys):
    path = tmp_path / "cases.json"
    monkeypatch.setattr("sys.argv", ["knowledge", "evaluate", str(path), "--min-recall", "0.5"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "quality gate is 80%" in capsys.readouterr().err


def test_cli_nonzero_evaluation_gate(monkeypatch, tmp_path, capsys):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps([{"question": "q", "expected_source": "s", "expected_pages": [1]}]))
    pipeline = Mock()
    pipeline.search.return_value = []
    monkeypatch.setattr("dega_knowledge.cli.create_pipeline", lambda config: pipeline)
    monkeypatch.setattr("sys.argv", ["knowledge", "evaluate", str(path)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 1
    assert json.loads(capsys.readouterr().out)["recall_at_k"] == 0
