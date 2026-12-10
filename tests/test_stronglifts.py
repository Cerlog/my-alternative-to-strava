import duckdb

from training_lab.transform.stronglifts import build_stronglifts


def test_no_export_yet_gives_empty_table(tmp_path):
    con = duckdb.connect()
    assert build_stronglifts(con, tmp_path / "missing") == 0
    assert con.execute("SELECT count(*) FROM stronglifts_raw").fetchone() == (0,)


def test_loads_csv_columns_as_text(tmp_path):
    (tmp_path / "export.csv").write_text("Date,Exercise,Weight\n2026-11-01,Squat,60\n")
    con = duckdb.connect()
    assert build_stronglifts(con, tmp_path) == 1
    assert con.execute("SELECT Exercise, Weight, source_file FROM stronglifts_raw").fetchone() == (
        "Squat", "60", "export.csv",
    )


def test_overlapping_exports_count_once(tmp_path):
    """Every StrongLifts export has the full history: uploading a newer one must not double the old days."""
    import os

    import duckdb

    from training_lab.transform.stronglifts import build_stronglifts

    head = ("Date (yyyy/mm/dd),Workout,Workout Name,Exercise,Duration (hours),Start Time (h:mm),"
            "Workout Volume (KG),Set 1 (Reps),Set 1 (KG)\n")
    old = tmp_path / "StrongLifts20261101.csv"
    old.write_text(head + "2026/10/30,1,Workout A,Squat,1,8:00 AM,300,5,60\n")
    new = tmp_path / "StrongLifts20261201.csv"
    new.write_text(head + "2026/10/30,1,Workout A,Squat,1,8:00 AM,300,5,60\n"
                          "2026/11/02,2,Workout B,Squat,1,8:00 AM,312.5,5,62.5\n")
    os.utime(old, (1_700_000_000, 1_700_000_000))  # the older export was saved first
    con = duckdb.connect()
    build_stronglifts(con, tmp_path)
    assert con.execute("SELECT count(*) FROM stronglifts_sets").fetchone()[0] == 2
    assert con.execute("SELECT count(*) FROM stronglifts_workouts").fetchone()[0] == 2
    assert set(r[0] for r in con.execute("SELECT DISTINCT source_file FROM stronglifts_sets").fetchall()) == {new.name}
