import ctypes
import os
from ctypes import c_char_p, c_int, c_size_t


def _find_lib():
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    candidates = [
        os.path.join(here, "build", "lib", "liblancius.a"),
        os.path.join(here, "build", "lib", "liblancius.so"),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    # Fall back to system-installed library.
    return "lancius"


_LIB_PATH = _find_lib()


class LanciusModel:
    def __init__(self, path):
        self.path = path
        # The C API is invoked through the CLI for now; this object keeps the
        # model path and delegates execution to the `lancius` binary.
        if not os.path.exists(path):
            raise FileNotFoundError(path)

    def info(self):
        import subprocess
        cli = _find_cli()
        r = subprocess.run([cli, "info", self.path], capture_output=True, text=True)
        return r.stdout

    def run_static(self, fill="zero"):
        import subprocess
        cli = _find_cli()
        r = subprocess.run([cli, "run", self.path, "--mode", "static", "--fill", fill],
                           capture_output=True, text=True)
        return r.stdout


def _find_cli():
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cand = os.path.join(here, "build", "bin", "lancius")
    if os.path.exists(cand):
        return cand
    return "lancius"


def load_model(path):
    return LanciusModel(path)


def model_info(path):
    return load_model(path).info()


def run_static(path, fill="zero"):
    return load_model(path).run_static(fill)
