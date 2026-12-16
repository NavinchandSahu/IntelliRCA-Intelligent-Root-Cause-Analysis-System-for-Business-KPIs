from core.db import add_upload, delete_upload, get_engine, get_upload, list_uploads, update_kpis


def make_engine(tmp_path):
    return get_engine(f"sqlite:///{(tmp_path / 't.db').as_posix()}")


def test_table_created_automatically_and_dedup(tmp_path):
    e = make_engine(tmp_path)
    assert list_uploads(e) == []
    id1, created1 = add_upload(e, file_name="a.csv", stored_name="h_a.csv", digest="h" * 64, size=10)
    id2, created2 = add_upload(e, file_name="a_copy.csv", stored_name="h_a.csv", digest="h" * 64, size=10)
    assert created1 and not created2 and id1 == id2
    id3, created3 = add_upload(e, file_name="a.csv", stored_name="z_a.csv", digest="z" * 64, size=11)
    assert created3 and id3 != id1  # same name, different content -> new row
    assert len(list_uploads(e)) == 2


def test_update_get_delete(tmp_path):
    e = make_engine(tmp_path)
    uid, _ = add_upload(e, file_name="a.csv", stored_name="s.csv", digest="q" * 64, size=1)
    update_kpis(e, uid, 5, {"revenue": 10.0, "cost": 4.0, "profit": 6.0})
    row = get_upload(e, uid)
    assert row["n_rows"] == 5 and row["profit"] == 6.0
    delete_upload(e, uid)
    assert get_upload(e, uid) is None
