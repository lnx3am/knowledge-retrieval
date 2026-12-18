import hashlib
import sqlite3

import pytest

from knowledge_retrieval.langchain_tool import make_search_tool
from knowledge_retrieval.retrieval import Store


def test_reingestion_commit_failure_preserves_all_indexes_and_can_retry(tmp_path, monkeypatch):
    embedded = []

    def embed(text):
        embedded.append(text)
        return [1.0, 0.0]

    store = Store(str(tmp_path / "knowledge.db"), embed=embed)
    store.ingest("demo", "runbook", "original outage procedure", size=2)
    before = store.search("demo", "outage")
    connect = sqlite3.connect
    with connect(store.path) as db:
        snapshot = {table: db.execute(f"SELECT * FROM {table}").fetchall()
                    for table in ("chunks", "chunk_fts", "vectors")}
    monkeypatch.setattr(sqlite3, "connect",
                        lambda *args, **kwargs: connect(*args, **{**kwargs, "timeout": 0}))
    embedded.clear()
    # A reader lets every replacement write finish, then blocks the commit.
    with connect(store.path) as reader:
        reader.execute("BEGIN")
        reader.execute("SELECT * FROM chunks").fetchall()
        with pytest.raises(sqlite3.OperationalError) as exc:
            store.ingest("demo", "runbook", "replacement outage procedure", size=2)
        assert exc.value.sqlite_errorcode == sqlite3.SQLITE_BUSY
        assert embedded == ["replacement outage", "procedure"]
    with connect(store.path) as db:
        for table, rows in snapshot.items():
            assert db.execute(f"SELECT * FROM {table}").fetchall() == rows
    assert store.search("demo", "outage") == before

    assert store.ingest("demo", "runbook", "replacement outage procedure", size=2) == 2
    hits = store.search("demo", "outage")
    assert {hit["text"] for hit in hits} == {"replacement outage", "procedure"}
    with connect(store.path) as db:
        ids = sorted((hit["id"],) for hit in hits)
        for table in ("chunks", "chunk_fts", "vectors"):
            assert db.execute(f"SELECT id FROM {table} ORDER BY id").fetchall() == ids


@pytest.mark.parametrize("replacing", [False, True])
def test_mixed_embedding_dimensions_roll_back_entire_document(tmp_path, replacing):
    store = Store(str(tmp_path / "knowledge.db"), embed=lambda text: [1.0, 0.0])
    if replacing:
        store.ingest("demo", "runbook", "original outage procedure", size=2)
    before = store.search("demo", "outage")
    with sqlite3.connect(store.path) as db:
        snapshot = {table: db.execute(f"SELECT * FROM {table}").fetchall()
                    for table in ("chunks", "chunk_fts", "vectors")}

    embeddings = iter([[1.0, 0.0], [1.0]])
    store.embed = lambda text: next(embeddings)
    with pytest.raises(ValueError, match="embedding dimensions changed"):
        store.ingest("demo", "runbook", "replacement outage procedure", size=2)

    with sqlite3.connect(store.path) as db:
        for table, rows in snapshot.items():
            assert db.execute(f"SELECT * FROM {table}").fetchall() == rows
    store.embed = lambda text: [1.0, 0.0]
    assert store.search("demo", "outage") == before
    assert store.ingest("demo", "runbook", "replacement outage procedure", size=2) == 2
    assert all("original" not in hit["text"] for hit in store.search("demo", "outage"))


def test_overlapping_source_replacements_keep_all_indexes_consistent(tmp_path, monkeypatch):
    store = Store(str(tmp_path / "knowledge.db"), embed=lambda text: [1.0])
    store.ingest("demo", "runbook", "original", size=1)
    connect = sqlite3.connect
    interleave = True
    retry = False

    class ReplacementCursor:
        def __init__(self, cursor):
            self.cursor = cursor

        def __iter__(self):
            return iter(self.fetchall())

        def fetchall(self):
            nonlocal interleave, retry
            rows = self.cursor.fetchall()
            interleave = False
            # Force another replacement after the old IDs have been read. A write
            # lock must defer it until this replacement has committed.
            try:
                store.ingest("demo", "runbook", "competing replacement", size=1)
            except sqlite3.OperationalError as exc:
                assert exc.sqlite_errorcode == sqlite3.SQLITE_BUSY
                retry = True
            return rows

    class InterleavedConnection(sqlite3.Connection):
        def execute(self, statement, parameters=()):
            cursor = super().execute(statement, parameters)
            if interleave and statement.startswith("SELECT id FROM chunks"):
                return ReplacementCursor(cursor)
            return cursor

    monkeypatch.setattr(sqlite3, "connect", lambda *args, **kwargs: connect(
        *args, **{**kwargs, "factory": InterleavedConnection, "timeout": 0}))
    store.ingest("demo", "runbook", "final", size=1)
    if retry:
        store.ingest("demo", "runbook", "competing replacement", size=1)
    with connect(store.path) as db:
        chunks = db.execute("SELECT id FROM chunks").fetchall()
        assert sorted(db.execute("SELECT id FROM chunk_fts").fetchall()) == sorted(chunks)
        assert sorted(db.execute("SELECT id FROM vectors").fetchall()) == sorted(chunks)
    assert {hit["text"] for hit in store.search("demo", "replacement")} == (
        {"competing", "replacement"} if retry else {"final"})


@pytest.mark.parametrize("embeddings", [False, True])
def test_search_uses_one_snapshot_during_reingestion(tmp_path, monkeypatch, embeddings):
    from contextlib import closing

    store = Store(str(tmp_path / "knowledge.db"),
                  embed=(lambda text: [1.0]) if embeddings else None)
    with closing(sqlite3.connect(store.path)) as db:
        db.execute("PRAGMA journal_mode=WAL")
    store.ingest("demo", "runbook", "outage response procedure")
    before = store.search("demo", "outage")
    connect = sqlite3.connect
    replaced = False

    class ReindexingConnection(sqlite3.Connection):
        def execute(self, sql, parameters=()):
            nonlocal replaced
            if sql.startswith("SELECT id,source,body") and not replaced:
                replaced = True
                # Commit a real replacement between the lexical and chunk reads.
                store.ingest("demo", "runbook", "")
            return super().execute(sql, parameters)

    monkeypatch.setattr(sqlite3, "connect", lambda *args, **kwargs: connect(
        *args, **{**kwargs, "factory": ReindexingConnection}))
    assert store.search("demo", "outage") == before
    assert replaced
    assert store.search("demo", "outage") == []


@pytest.mark.parametrize("invalid", [{1: 0.5}, (1.0,), "1", 1.0, None])
def test_embedding_containers_cannot_corrupt_index(tmp_path, invalid):
    store = Store(str(tmp_path / "knowledge.db"), embed=lambda text: [1.0])
    store.ingest("demo", "runbook", "original outage procedure")
    store.embed = lambda text: invalid
    with pytest.raises(ValueError, match="embedding must be a list"):
        store.ingest("demo", "runbook", "replacement instructions")
    with pytest.raises(ValueError, match="embedding must be a list"):
        store.search("demo", "outage")
    store.embed = lambda text: [1.0]
    assert [hit["text"] for hit in store.search("demo", "outage")] == [
        "original outage procedure",
    ]


@pytest.mark.parametrize("invalid", [[True], ["1.0"], [None]])
def test_nonnumeric_embeddings_cannot_replace_existing_index(tmp_path, invalid):
    store = Store(str(tmp_path / "knowledge.db"), embed=lambda text: [1.0])
    store.ingest("demo", "runbook", "original outage procedure")
    store.embed = lambda text: invalid
    with pytest.raises(ValueError, match="embedding values must be numbers"):
        store.ingest("demo", "runbook", "replacement instructions")
    store.embed = lambda text: [1.0]
    hits = store.search("demo", "outage")
    assert [hit["text"] for hit in hits] == ["original outage procedure"]
    store.embed = lambda text: invalid
    with pytest.raises(ValueError, match="embedding values must be numbers"):
        store.search("demo", "outage")


def test_tenant_filter_and_reingestion(tmp_path):
    store = Store(str(tmp_path / "knowledge.db"))
    store.ingest("a", "one", "The incident handoff checklist names an owner and next action")
    store.ingest("b", "secret", "The incident handoff checklist contains a private token")
    assert [hit["source"] for hit in store.search("a", "incident handoff checklist")] == ["one"]
    assert [hit["source"] for hit in make_search_tool(store, "a").invoke({"query": "incident handoff"})] == ["one"]
    store.ingest("a", "one", "Replacement content only")
    assert store.search("a", "incident handoff checklist") == []


def test_vector_finds_synonym(tmp_path):
    def embed(text):
        return [1.0, 0.0] if "outage" in text or "downtime" in text else [0.0, 1.0]

    store = Store(str(tmp_path / "vectors.db"), embed=embed)
    store.ingest("a", "runbook", "outage response procedure")
    assert store.search("a", "downtime")[0]["source"] == "runbook"


@pytest.mark.parametrize("query", ["قطعی", "停机"])
def test_queries_without_ascii_tokens_can_use_tenant_filtered_vectors(tmp_path, query):
    vectors = {"outage procedure": [1.0, 0.0], "billing procedure": [0.0, 1.0],
               "private procedure": [1.0, 0.0], query: [1.0, 0.0]}
    store = Store(str(tmp_path / "vectors.db"), embed=vectors.__getitem__)
    store.ingest("demo", "runbook", "outage procedure")
    store.ingest("demo", "billing", "billing procedure")
    store.ingest("other", "private", "private procedure")
    hits = store.search("demo", query)
    assert [(hit["tenant"], hit["source"]) for hit in hits] == [("demo", "runbook")]
    store.embed = None
    assert store.search("demo", query) == []


@pytest.mark.parametrize("query", ["", " \t\n"])
def test_blank_queries_do_not_request_embeddings(tmp_path, query):
    store = Store(str(tmp_path / "vectors.db"), embed=lambda text: [1.0])
    store.ingest("demo", "runbook", "outage procedure")
    store.embed = lambda text: pytest.fail("blank queries must not request embeddings")
    assert store.search("demo", query) == []


def test_vector_ranking_normalizes_magnitude_and_omits_nonpositive_scores(tmp_path):
    vectors = {"query": [1.0, 0.0], "closest": [1.0, 0.0], "large": [10.0, 10.0],
               "opposite": [-1.0, 0.0], "orthogonal": [0.0, 1.0], "zero": [0.0, 0.0]}
    store = Store(str(tmp_path / "vectors.db"), embed=vectors.__getitem__)
    for source in ["zero", "large", "orthogonal", "opposite", "closest"]:
        store.ingest("demo", source, source)
    # No token overlap: ranking and filtering must come entirely from vectors.
    assert [hit["source"] for hit in store.search("demo", "query")] == ["closest", "large"]


@pytest.mark.parametrize("magnitude", [1e-300, 1e300, 1.7e308])
def test_vector_ranking_handles_extreme_finite_magnitudes(tmp_path, magnitude):
    vectors = {"query": [magnitude, magnitude], "closest": [magnitude, magnitude],
               "partial": [magnitude, 0.0], "opposite": [-magnitude, -magnitude],
               "zero": [0.0, 0.0]}
    store = Store(str(tmp_path / "vectors.db"), embed=vectors.__getitem__)
    for source in ["zero", "partial", "opposite", "closest"]:
        store.ingest("demo", source, source)
    assert [hit["source"] for hit in store.search("demo", "query")] == ["closest", "partial"]


def test_empty_reingestion_removes_stale_chunks(tmp_path):
    store = Store(str(tmp_path / "knowledge.db"))
    store.ingest("a", "runbook", "incident handoff checklist")
    assert store.ingest("a", "runbook", "   ") == 0
    assert store.search("a", "incident handoff") == []
    with pytest.raises(ValueError, match="positive"):
        store.ingest("a", "runbook", "text", size=0)


@pytest.mark.parametrize("count", [True, False, 1.0, 1.5, "1", None])
def test_invalid_counts_are_rejected_before_database_or_embedding_work(tmp_path, monkeypatch, count):
    store = Store(str(tmp_path / "knowledge.db"),
                  embed=lambda text: pytest.fail("invalid counts must not invoke embeddings"))
    monkeypatch.setattr("knowledge_retrieval.retrieval.sqlite3.connect",
                        lambda *args, **kwargs: pytest.fail("invalid counts must not open SQLite"))
    with pytest.raises(TypeError, match="chunk size must be an integer"):
        store.ingest("a", "runbook", "incident recovery", size=count)
    with pytest.raises(TypeError, match="search limit must be an integer"):
        store.search("a", "incident", limit=count)


def test_negative_search_limit_is_rejected(tmp_path):
    store = Store(str(tmp_path / "knowledge.db"))
    store.ingest("a", "runbook", "incident handoff checklist")
    with pytest.raises(ValueError, match="limit"):
        store.search("a", "incident", limit=-1)


def test_zero_search_limit_skips_embedding(tmp_path):
    calls = []

    def embed(text):
        calls.append(text)
        return [1.0, 0.0]

    store = Store(str(tmp_path / "vectors.db"), embed=embed)
    store.ingest("a", "runbook", "outage response procedure")
    calls.clear()
    assert store.search("a", "downtime", limit=0) == []
    assert calls == []


@pytest.mark.parametrize("pairs", [
    [("a:b", "c"), ("a", "b:c")],
    [("a:b", "c"), ("a%3Ab", "c")],
])
def test_chunk_ids_distinguish_tenant_source_boundaries(tmp_path, pairs):
    store = Store(str(tmp_path / "knowledge.db"))
    for tenant, source in pairs:
        assert store.ingest(tenant, source, "incident handoff checklist") == 1
    hits = [store.search(tenant, "incident") for tenant, source in pairs]
    assert [rows[0]["source"] for rows in hits] == [source for tenant, source in pairs]
    assert hits[0][0]["id"] != hits[1][0]["id"]
    # Replacing one tenant's source must leave the other tenant's chunks intact.
    store.ingest(*pairs[0], "replacement content")
    assert store.search(pairs[0][0], "incident") == []
    assert store.search(pairs[1][0], "incident")[0]["id"] == hits[1][0]["id"]


def test_chunk_ids_remain_stable_without_reserved_characters(tmp_path):
    store = Store(str(tmp_path / "knowledge.db"))
    store.ingest("demo", "handoff.md", "incident handoff checklist")
    expected = hashlib.sha256(b"demo:handoff.md:0").hexdigest()[:20]
    assert store.search("demo", "handoff")[0]["id"] == expected


def test_failed_embedding_reingestion_preserves_original_index(tmp_path):
    def embed(text):
        if "failure" in text:
            raise RuntimeError("embedding unavailable")
        return [1.0, 0.0]

    store = Store(str(tmp_path / "vectors.db"), embed=embed)
    store.ingest("demo", "runbook", "original outage procedure", size=3)
    with sqlite3.connect(store.path) as db:
        before = {table: db.execute(f"SELECT * FROM {table}").fetchall()
                  for table in ("chunks", "chunk_fts", "vectors")}
    # Fail after writing a replacement chunk, exercising rollback of deletes and inserts.
    with pytest.raises(RuntimeError, match="embedding unavailable"):
        store.ingest("demo", "runbook", "replacement outage procedure failure", size=3)
    with sqlite3.connect(store.path) as db:
        for table, rows in before.items():
            assert db.execute(f"SELECT * FROM {table}").fetchall() == rows
    assert store.search("demo", "original")[0]["text"] == "original outage procedure"


@pytest.mark.parametrize("use_embeddings", [False, True])
def test_tied_results_keep_order_after_reingestion(tmp_path, use_embeddings):
    store = Store(str(tmp_path / "knowledge.db"),
                  embed=(lambda text: [1.0, 0.0]) if use_embeddings else None)
    # Exceed the candidate cutoff to exercise tie ordering before truncation.
    for index in range(35):
        store.ingest("demo", f"source-{index}", "incident handoff checklist")
    before = store.search("demo", "incident")
    store.ingest("demo", before[0]["source"], before[0]["text"])
    assert store.search("demo", "incident") == before


def test_vector_search_filters_tenants_before_dimension_checks(tmp_path):
    def embed(text):
        # Simulate a different embedding model used for another tenant.
        return [1.0, 0.0, 0.0] if "private" in text else [1.0, 0.0]

    store = Store(str(tmp_path / "vectors.db"), embed=embed)
    store.ingest("demo", "runbook", "outage response procedure")
    store.ingest("other", "secret", "private outage response procedure")
    # No lexical overlap: only the vector path can find this synonym.
    hits = make_search_tool(store, "demo").invoke({"query": "downtime"})
    assert [(hit["tenant"], hit["source"], hit["text"]) for hit in hits] == [
        ("demo", "runbook", "outage response procedure")]


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf"),
                                     pytest.param(10**400, id="oversized-positive"),
                                     pytest.param(-(10**400), id="oversized-negative")])
def test_nonfinite_embedding_reingestion_preserves_original_index(tmp_path, invalid):
    store = Store(str(tmp_path / "vectors.db"), embed=lambda text: [1.0, 0.0])
    store.ingest("demo", "runbook", "original outage procedure")
    before = store.search("demo", "outage")
    store.embed = lambda text: [invalid, 0.0]
    with pytest.raises(ValueError, match="embedding values must be finite"):
        store.ingest("demo", "runbook", "replacement outage procedure")
    store.embed = lambda text: [1.0, 0.0]
    assert store.search("demo", "outage") == before


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf"),
                                     pytest.param(10**400, id="oversized-positive"),
                                     pytest.param(-(10**400), id="oversized-negative")])
@pytest.mark.parametrize("location", ["query", "stored"])
def test_search_rejects_nonfinite_embeddings(tmp_path, invalid, location):
    store = Store(str(tmp_path / "vectors.db"), embed=lambda text: [1.0, 0.0])
    store.ingest("demo", "runbook", "outage response procedure")
    if location == "query":
        store.embed = lambda text: [invalid, 0.0]
    else:
        import json
        with sqlite3.connect(store.path) as db:
            db.execute("UPDATE vectors SET vector=?", (json.dumps([invalid, 0.0]),))
    with pytest.raises(ValueError, match="embedding values must be finite"):
        store.search("demo", "downtime")


@pytest.mark.parametrize("location", ["ingest", "query", "stored"])
def test_empty_embeddings_are_rejected(tmp_path, location):
    store = Store(str(tmp_path / "vectors.db"), embed=lambda text: [1.0, 0.0])
    store.ingest("demo", "runbook", "original outage procedure")
    if location == "stored":
        with sqlite3.connect(store.path) as db:
            db.execute("UPDATE vectors SET vector='[]'")
    else:
        store.embed = lambda text: []
    with pytest.raises(ValueError, match="at least one dimension"):
        if location == "ingest":
            store.ingest("demo", "runbook", "replacement outage procedure")
        else:
            store.search("demo", "downtime")
    if location == "ingest":
        store.embed = lambda text: [1.0, 0.0]
        assert store.search("demo", "original")[0]["text"] == "original outage procedure"


@pytest.mark.parametrize("location", ["query", "stored"])
def test_embedding_dimension_mismatch_requires_reindexing(tmp_path, location):
    store = Store(str(tmp_path / "vectors.db"), embed=lambda text: [1.0, 0.0])
    store.ingest("demo", "runbook", "outage response procedure")
    if location == "query":
        store.embed = lambda text: [1.0]
    else:
        with sqlite3.connect(store.path) as db:
            db.execute("UPDATE vectors SET vector='[1.0]'")
    with pytest.raises(ValueError, match="embedding dimensions changed; reindex documents"):
        store.search("demo", "downtime")
    # A failed search must leave the index usable after fixing the model or reindexing.
    store.embed = lambda text: [1.0, 0.0]
    store.ingest("demo", "runbook", "outage response procedure")
    assert store.search("demo", "downtime")[0]["source"] == "runbook"


@pytest.mark.parametrize("tenant,source", [("", "runbook"), (" \t", "runbook"),
                                          ("demo", ""), ("demo", " \n")])
def test_blank_ingestion_identity_leaves_index_unchanged(tmp_path, tenant, source):
    calls = []
    store = Store(str(tmp_path / "knowledge.db"), embed=lambda text: calls.append(text) or [1.0])
    store.ingest("demo", "runbook", "original outage procedure")
    before = store.search("demo", "outage")
    calls.clear()
    with pytest.raises(ValueError, match="tenant and source cannot be blank"):
        store.ingest(tenant, source, "replacement outage procedure")
    assert calls == []
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT tenant,source,body FROM chunks").fetchall() == [
            ("demo", "runbook", "original outage procedure")]
    assert store.search("demo", "outage") == before


def test_connections_close_after_ingestion_search_and_rollback(tmp_path, monkeypatch):
    connections = []
    connect = sqlite3.connect

    def track_connection(*args, **kwargs):
        connection = connect(*args, **kwargs)
        connections.append(connection)
        return connection

    monkeypatch.setattr(sqlite3, "connect", track_connection)
    store = Store(str(tmp_path / "knowledge.db"), embed=lambda text: [1.0])
    store.ingest("demo", "runbook", "original outage procedure")
    before = store.search("demo", "outage")

    def unavailable(text):
        raise RuntimeError("embedding unavailable")

    store.embed = unavailable
    with pytest.raises(RuntimeError, match="embedding unavailable"):
        store.ingest("demo", "runbook", "replacement outage procedure")
    store.embed = lambda text: [1.0]
    assert store.search("demo", "outage") == before
    assert connections
    for connection in connections:
        with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
            connection.execute("SELECT 1")


@pytest.mark.parametrize("tenant", ["", " ", "\t\n"])
@pytest.mark.parametrize("query,limit", [("handoff", 5), ("", 5), ("handoff", 0)])
def test_blank_search_tenant_is_rejected_before_io(tmp_path, monkeypatch, tenant, query, limit):
    store = Store(str(tmp_path / "knowledge.db"))
    monkeypatch.setattr("knowledge_retrieval.retrieval.sqlite3.connect",
                        lambda *args, **kwargs: pytest.fail("invalid tenant must not open database"))
    with pytest.raises(ValueError, match="tenant cannot be blank"):
        store.search(tenant, query, limit)


def test_lexical_search_does_not_read_stored_vectors(tmp_path, monkeypatch):
    store = Store(str(tmp_path / "knowledge.db"), embed=lambda text: [1.0])
    store.ingest("demo", "runbook", "outage response procedure")
    store.embed = None
    connect = sqlite3.connect

    def lexical_connection(*args, **kwargs):
        db = connect(*args, **kwargs)
        # A lexical search should work without permission to read the vector index.
        db.set_authorizer(lambda action, table, *rest: sqlite3.SQLITE_DENY
                          if action == sqlite3.SQLITE_READ and table == "vectors"
                          else sqlite3.SQLITE_OK)
        return db

    monkeypatch.setattr(sqlite3, "connect", lexical_connection)
    assert store.search("demo", "outage")[0]["source"] == "runbook"
