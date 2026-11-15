import pytest

from cheme_slm.tools import check_env as ce


@pytest.mark.parametrize(
    ("found", "minimum", "ok"),
    [
        ("12.8", "12.8", True),
        ("12.10", "12.8", True),
        ("12.6", "12.8", False),
        ("13.0", "12.8", True),
    ],
)
def test_version_compare_is_numeric_not_lexical(found, minimum, ok):
    assert ce.version_at_least(found, minimum) is ok


def test_parse_version_rejects_garbage():
    with pytest.raises(ValueError):
        ce.parse_version("none")


@pytest.mark.parametrize(
    ("path", "bad"),
    [
        ("/mnt/c/Users/x/repo", True),
        ("/mnt/d/data", True),
        ("/home/x/repo", False),
        ("/mnt/wsl/x", False),
    ],
)
def test_under_mnt_c(path, bad):
    assert ce.under_mnt_c(path) is bad


def test_cpu_profile_passes_here(tmp_path):
    checks = ce.run_checks("cpu", cwd=tmp_path)
    ok, lines = ce.summarize(checks)
    assert ok, "\n".join(lines)
    assert any(c.name == "cpu_profile" for c in checks)


def test_filesystem_check_is_a_warning_only():
    c = ce.check_filesystem("/mnt/c/Users/x")
    assert c.warn and not c.ok
    ok, _ = ce.summarize([c])
    assert ok


def test_main_cpu_exit_code():
    assert ce.main(["--profile", "cpu"]) == 0
