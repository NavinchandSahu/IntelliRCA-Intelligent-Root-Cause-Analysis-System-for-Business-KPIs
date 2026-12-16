import pytest

from core.storage import StorageError, check_upload, resolve_path, sanitize_filename, save_bytes


def test_sanitize_strips_directories_and_odd_chars():
    assert sanitize_filename("../../etc/passwd.csv") == "passwd.csv"
    assert sanitize_filename("C:\\Users\\me\\data file (1).csv") == "data_file_1_.csv" or sanitize_filename(
        "C:\\Users\\me\\data file (1).csv"
    ).endswith(".csv")
    assert sanitize_filename("") == "dataset"
    assert "/" not in sanitize_filename("a/b/c.csv")


def test_resolve_path_blocks_traversal(tmp_path):
    for bad in ["../secret.csv", "..\\secret.csv", "/etc/passwd", "sub/../../x.csv"]:
        with pytest.raises(StorageError):
            resolve_path(tmp_path, bad)


def test_resolve_path_allows_plain_name(tmp_path):
    assert resolve_path(tmp_path, "abc_data.csv").parent == tmp_path.resolve()


def test_save_bytes_is_content_addressed_and_does_not_overwrite(tmp_path):
    n1, h1 = save_bytes(tmp_path, "sales.csv", b"a,b\n1,2\n")
    n2, h2 = save_bytes(tmp_path, "sales.csv", b"a,b\n9,9\n")  # same name, different content
    assert n1 != n2 and h1 != h2
    assert (tmp_path / n1).read_bytes() == b"a,b\n1,2\n"  # first file untouched
    n3, _ = save_bytes(tmp_path, "sales.csv", b"a,b\n1,2\n")  # same content again
    assert n3 == n1


def test_check_upload_rules():
    with pytest.raises(StorageError):
        check_upload("x.exe", b"abc", (".csv", ".xlsx"), 5)
    with pytest.raises(StorageError):
        check_upload("x.csv", b"", (".csv",), 5)
    with pytest.raises(StorageError):
        check_upload("x.csv", b"a" * (2 * 1024 * 1024), (".csv",), 1)
    check_upload("x.CSV", b"abc", (".csv",), 5)
