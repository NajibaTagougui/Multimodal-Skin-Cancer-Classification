import os as _os, pathlib as _pl
try:  # Python 3.10: pathlib binds os.mkdir as a method; keep whatever os.mkdir is, but bind it as a staticmethod
    if hasattr(_pl, "_NormalAccessor"): _pl._NormalAccessor.mkdir = staticmethod(lambda p, mode=0o777: _os.mkdir(p, mode))
except Exception: pass
