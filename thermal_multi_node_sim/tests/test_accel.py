"""Tests of tcs.accel: the lazy Numba import, the fallback and its warning, and thermal.py."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from tcs import accel

TOOL_DIR = Path(__file__).resolve().parent.parent
NEEDS_NUMBA = pytest.mark.skipif(
    not accel.numba_available(), reason=f"Numba is not available: {accel.fallback_reason()}"
)


def _probe(
    tmp_path: Path, code: str, env_set: dict[str, str], env_drop: tuple[str, ...] = ()
) -> subprocess.CompletedProcess[str]:
    """Run code as a script file in a fresh interpreter with tcs importable."""
    script = tmp_path / "probe.py"
    script.write_text(code, encoding="utf-8")
    env = dict(os.environ)
    env.pop("TCS_NO_NUMBA", None)
    env["NUMBA_CACHE_DIR"] = str(tmp_path / "numba_cache")
    for name in env_drop:
        env.pop(name, None)
    env.update(env_set)
    env["PYTHONPATH"] = str(TOOL_DIR)
    return subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )


@NEEDS_NUMBA
def test_available_reports_compiled() -> None:
    """With Numba installed the kernel name is compiled and there is no reason."""
    assert accel.kernel_name() == "compiled"
    assert accel.fallback_reason() is None


@NEEDS_NUMBA
def test_jit_compiles_and_divides_like_numpy(tmp_path: Path) -> None:
    """jit compiles a small function; a division by zero gives inf instead of raising."""
    code = (
        "from tcs import accel\n"
        "@accel.jit\n"
        "def add(a: float, b: float) -> float:\n"
        "    return a + 2.0 * b\n"
        "@accel.jit\n"
        "def div(a: float, b: float) -> float:\n"
        "    return a / b\n"
        "print(accel.kernel_name(), type(add).__module__.split('.')[0])\n"
        "print(add(1.0, 3.0), div(1.0, 0.0))\n"
    )
    result = _probe(tmp_path, code, {})
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0] == "compiled numba"
    assert lines[1] == "7.0 inf"


def test_no_numba_variable_forces_fallback(tmp_path: Path) -> None:
    """TCS_NO_NUMBA=1 gives the numpy kernel, an unchanged function and a named reason."""
    code = (
        "import sys\n"
        "from tcs import accel\n"
        "def f(x: float) -> float:\n"
        "    return x\n"
        "print(accel.kernel_name(), accel.jit(f) is f, 'numba' in sys.modules)\n"
        "print(accel.fallback_reason())\n"
    )
    result = _probe(tmp_path, code, {"TCS_NO_NUMBA": "1"})
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0] == "numpy True False"
    assert "TCS_NO_NUMBA" in lines[1]


def test_blocked_import_forces_fallback(tmp_path: Path) -> None:
    """A failed import of numba gives the numpy kernel and names the import failure."""
    code = (
        "import sys\n"
        "sys.modules['numba'] = None\n"
        "from tcs import accel\n"
        "def f(x: float) -> float:\n"
        "    return x\n"
        "print(accel.kernel_name(), accel.jit(f) is f)\n"
        "print(accel.fallback_reason())\n"
    )
    result = _probe(tmp_path, code, {})
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0] == "numpy True"
    assert "import numba failed" in lines[1]
    assert "halted" in lines[1]


@NEEDS_NUMBA
def test_jit_ignores_test_hook() -> None:
    """Under set_disabled(True) jit still compiles while the kernel reports numpy."""

    def f(x: float) -> float:
        return x

    accel.set_disabled(True)
    try:
        decorated = accel.jit(f)
        available = accel.numba_available()
        name = accel.kernel_name()
    finally:
        accel.set_disabled(False)
    assert decorated is not f
    assert type(decorated).__module__.split(".")[0] == "numba"
    assert available is False
    assert name == "numpy"


def test_warn_fallback_once_on_stderr(capsys: pytest.CaptureFixture[str]) -> None:
    """warn_fallback writes one stderr line on the first call and nothing afterwards."""
    accel.set_disabled(True)
    try:
        assert accel.kernel_name() == "numpy"
        assert accel.fallback_reason() == "disabled"
        accel.warn_fallback()
        first = capsys.readouterr()
        accel.warn_fallback()
        second = capsys.readouterr()
    finally:
        accel.set_disabled(False)
    assert first.out == ""
    lines = first.err.splitlines()
    assert len(lines) == 1
    assert "Numba is not available (disabled)" in lines[0]
    assert "minutes" in lines[0]
    assert second.out == ""
    assert second.err == ""


def test_import_alone_does_not_import_numba(tmp_path: Path) -> None:
    """Importing tcs.accel does not import numba."""
    code = "import sys\nimport tcs.accel\nprint('numba' in sys.modules)\n"
    result = _probe(tmp_path, code, {})
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"


@NEEDS_NUMBA
def test_cache_dir_default_and_kept(tmp_path: Path) -> None:
    """NUMBA_CACHE_DIR defaults to .cache/numba of the tool folder; a set value is kept."""
    code = (
        "import os\n"
        "from tcs import accel\n"
        "accel.numba_available()\n"
        "import numba\n"
        "print(os.environ['NUMBA_CACHE_DIR'])\n"
        "print(numba.config.CACHE_DIR)\n"
    )
    unset = _probe(tmp_path, code, {}, env_drop=("NUMBA_CACHE_DIR",))
    assert unset.returncode == 0, unset.stderr
    expected = str(TOOL_DIR / ".cache" / "numba")
    assert unset.stdout.splitlines() == [expected, expected]
    preset = _probe(tmp_path, code, {"NUMBA_CACHE_DIR": str(tmp_path / "mine")})
    assert preset.returncode == 0, preset.stderr
    assert preset.stdout.splitlines()[0] == str(tmp_path / "mine")


@pytest.mark.parametrize("preset", [None, "4"])
def test_thermal_script_sets_thread_variables(tmp_path: Path, preset: str | None) -> None:
    """thermal.py sets OPENBLAS_NUM_THREADS to 1 unless the caller set it."""
    code = (
        "import os, runpy, sys\n"
        f"runpy.run_path({str(TOOL_DIR / 'thermal.py')!r})\n"
        "print(os.environ['OPENBLAS_NUM_THREADS'], os.environ['OMP_NUM_THREADS'],\n"
        "      os.environ['MKL_NUM_THREADS'], 'numpy' in sys.modules)\n"
    )
    drop = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    env_set = {} if preset is None else {"OPENBLAS_NUM_THREADS": preset}
    result = _probe(tmp_path, code, env_set, env_drop=drop)
    assert result.returncode == 0, result.stderr
    expected_openblas = "1" if preset is None else preset
    assert result.stdout.split() == [expected_openblas, "1", "1", "False"]
