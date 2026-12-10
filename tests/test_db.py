from training_lab.db import connect


def test_connect_creates_file_and_queries(tmp_path):
    db_file = tmp_path / "sub" / "t.duckdb"
    with connect(db_file) as con:
        assert con.execute("SELECT 42").fetchone() == (42,)
    assert db_file.exists()
