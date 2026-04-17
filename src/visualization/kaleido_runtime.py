from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def ensure_kaleido_runtime() -> None:
    """
    Configures a self-contained Kaleido runtime for WSL/user-space environments.

    Kaleido v1 needs an external Chrome binary plus a handful of native libraries.
    On WSL, these dependencies are often missing system-wide. We vendor the missing
    shared libraries under runtime/kaleido-libs and point Kaleido to the Chrome
    binary it already downloaded into the virtualenv.
    """
    project_root = Path(__file__).resolve().parents[2]
    local_lib_dir = project_root / "runtime" / "kaleido-libs" / "usr" / "lib" / "x86_64-linux-gnu"
    if local_lib_dir.exists():
        current = os.environ.get("LD_LIBRARY_PATH", "")
        parts = [str(local_lib_dir), *[p for p in current.split(":") if p]]
        deduped: list[str] = []
        seen: set[str] = set()
        for part in parts:
            if not part or part in seen:
                continue
            seen.add(part)
            deduped.append(part)
        os.environ["LD_LIBRARY_PATH"] = ":".join(deduped)

    browser_path = os.environ.get("BROWSER_PATH")
    if browser_path and Path(browser_path).exists():
        return

    try:
        import kaleido

        chrome_path = kaleido.get_chrome_sync()
        if chrome_path:
            os.environ["BROWSER_PATH"] = str(chrome_path)
    except Exception:
        # Leave image export to fail gracefully if Kaleido itself is unavailable.
        return
