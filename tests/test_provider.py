from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from knowledge_retrieval.retrieval import grounded_answer, openai_embed


@pytest.mark.parametrize("operation", ["ingest", "search"])
@pytest.mark.parametrize("count", [0, 2])
def test_embedding_response_needs_one_vector_without_cli_output_or_index_changes(
    tmp_path, monkeypatch, capsys, operation, count,
):
    import sqlite3

    from knowledge_retrieval.cli import main
    from knowledge_retrieval.retrieval import Store

    path = tmp_path / "knowledge.db"
    source = tmp_path / "runbook.md"
    source.write_text("updated recovery procedure", encoding="utf-8")
    store = Store(str(path), embed=lambda text: [1.0, 0.0])
    store.ingest("demo", source.name, "original incident recovery")
    with sqlite3.connect(path) as db:
        before = {table: db.execute(f"SELECT * FROM {table}").fetchall()
                  for table in ("chunks", "chunk_fts", "vectors")}
    client = Mock()
    client.embeddings.create.return_value = SimpleNamespace(
        data=[SimpleNamespace(embedding=[1.0, 0.0]) for _ in range(count)])
    monkeypatch.setattr("openai.OpenAI", Mock(return_value=client))
    arguments = ["knowledge", "--db", str(path), "--embeddings", operation, "--tenant", "demo"]
    arguments += [str(source)] if operation == "ingest" else ["incident", "--answer"]
    monkeypatch.setattr("sys.argv", arguments)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "model returned an unexpected number of embeddings" in captured.err
    assert "Traceback" not in captured.err
    client.embeddings.create.assert_called_once()
    client.responses.create.assert_not_called()
    client.close.assert_called_once_with()
    with sqlite3.connect(path) as db:
        for table, rows in before.items():
            assert db.execute(f"SELECT * FROM {table}").fetchall() == rows


@pytest.mark.parametrize("operation", ["answer", "embedding"])
@pytest.mark.parametrize("fail", [False, True])
def test_provider_clients_close_after_success_or_failure(monkeypatch, operation, fail):
    client = Mock()
    monkeypatch.setattr("openai.OpenAI", Mock(return_value=client))
    if operation == "answer":
        call = client.responses.create
        call.return_value = SimpleNamespace(output_text="Recovery [one].")
        invoke = lambda: grounded_answer("Recovery?", [{"id": "one", "text": "Recovered"}])
        expected = "Recovery [one]."
    else:
        call = client.embeddings.create
        call.return_value = SimpleNamespace(data=[SimpleNamespace(embedding=[1.0, 0.0])])
        invoke = lambda: openai_embed("Recovered")
        expected = [1.0, 0.0]
    if fail:
        call.side_effect = RuntimeError("provider unavailable")
        with pytest.raises(RuntimeError, match="provider unavailable"):
            invoke()
    else:
        assert invoke() == expected
    client.close.assert_called_once_with()


def test_answer_without_hits_does_not_open_provider_client(monkeypatch):
    factory = Mock()
    monkeypatch.setattr("openai.OpenAI", factory)
    assert grounded_answer("Recovery?", []) == "I could not find relevant material."
    factory.assert_not_called()


@pytest.mark.parametrize("answer", ["", " \t\n"])
def test_blank_provider_answer_is_rejected_without_cli_output(
    tmp_path, monkeypatch, capsys, answer,
):
    from knowledge_retrieval.cli import main
    from knowledge_retrieval.retrieval import Store

    path = tmp_path / "knowledge.db"
    Store(str(path)).ingest("demo", "runbook.md", "incident recovery procedure")
    client = Mock()
    client.responses.create.return_value = SimpleNamespace(output_text=answer)
    monkeypatch.setattr("openai.OpenAI", Mock(return_value=client))
    monkeypatch.setattr("sys.argv", ["knowledge", "--db", str(path), "search",
                                    "--tenant", "demo", "incident", "--answer"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "model returned no answer text" in captured.err
    assert "Traceback" not in captured.err
    client.responses.create.assert_called_once()
    client.close.assert_called_once_with()


@pytest.mark.parametrize("reference", ["[invented]", "[]", "[", "]", "[[{id}]]",
                                       "[{id}] [invented]", "[{id}] [unfinished"])
def test_invalid_answer_citations_do_not_emit_partial_cli_results(
    tmp_path, monkeypatch, capsys, reference,
):
    from knowledge_retrieval.cli import main
    from knowledge_retrieval.retrieval import Store

    path = tmp_path / "knowledge.db"
    store = Store(str(path))
    store.ingest("demo", "runbook.md", "incident recovery procedure")
    key = store.search("demo", "incident")[0]["id"]
    client = Mock()
    client.responses.create.return_value = SimpleNamespace(
        output_text="Private generated answer " + reference.format(id=key))
    monkeypatch.setattr("openai.OpenAI", Mock(return_value=client))
    monkeypatch.setattr("sys.argv", ["knowledge", "--db", str(path), "search",
                                    "--tenant", "demo", "incident", "--answer"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "model returned invalid chunk citations" in captured.err
    assert "Private generated answer" not in captured.err
    client.close.assert_called_once_with()
    assert store.search("demo", "incident")[0]["id"] == key


@pytest.mark.parametrize("answer", ["Recovery [one]. Follow the runbook [two] [one].",
                                   "I could not find enough evidence to answer."])
def test_valid_citations_and_uncited_abstentions_are_preserved(monkeypatch, answer):
    client = Mock()
    client.responses.create.return_value = SimpleNamespace(output_text=answer)
    monkeypatch.setattr("openai.OpenAI", Mock(return_value=client))
    hits = [{"id": "one", "text": "Recovered"}, {"id": "two", "text": "Runbook"}]
    assert grounded_answer("Recovery?", hits) == answer
    client.close.assert_called_once_with()
