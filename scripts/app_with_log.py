"""Testing only: run app.py unchanged and log each action, message, error and page time.

  python -m streamlit run scripts/app_with_log.py     # log: artifacts/app_actions.log
"""
import runpy
import sys
import time
import traceback
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vaidhai import registry  # noqa: E402

LOG = ROOT / "artifacts" / "app_actions.log"
KINDS = {"error": "ERROR", "warning": "WARNING", "success": "OK", "info": "INFO"}


def write(kind, text):
    line = f"{time.strftime('%H:%M:%S')}  {kind:<8} {' '.join(str(text).split())[:300]}"
    print(line, file=sys.stderr, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def state():
    return {str(k): getattr(v, "name", None) or repr(v) for k, v in st.session_state.items()
            if not str(k).startswith("_log")}


before = st.session_state.get("_log_state")
if before is None:
    write("OPEN", "page opened")
for k, v in state().items():
    if before and v != "False" and (before.get(k, v) != v or (k not in before and v == "True")):
        write("ACTION", f"{k} = {v}")

old, new = st.session_state.get("_log_msgs", []), []
originals = {name: getattr(st, name) for name in KINDS}


def logged(name):
    def wrapper(body="", *args, **kwargs):
        new.append((name, str(body)))
        if new[-1] not in old:
            write(KINDS[name], body)
        return originals[name](body, *args, **kwargs)
    return wrapper


def noting_folder(self, reg, matter_id=None, *args, **kwargs):
    if matter_id != st.session_state.get("_log_folder", "unset"):
        write("ACTION", f"client folder = {matter_id or 'public law only'}")
    st.session_state["_log_folder"] = matter_id
    access_init(self, reg, matter_id, *args, **kwargs)


access_init = registry.Access.__init__
start = time.perf_counter()
try:
    registry.Access.__init__ = noting_folder
    for name in KINDS:
        setattr(st, name, logged(name))
    runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
    after = state()
    st.session_state["_log_state"], st.session_state["_log_msgs"] = after, new
    write("DONE", f"page ready in {time.perf_counter() - start:.1f} s")
except Exception:
    write("CRASH", traceback.format_exc()[-300:])
    raise
finally:
    registry.Access.__init__ = access_init
    for name, original in originals.items():
        setattr(st, name, original)
