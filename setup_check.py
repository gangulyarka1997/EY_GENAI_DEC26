"""
LEVEL 0 — Boarding check.   Run:  python setup_check.py

Checks your lab is ready and gives you your Level 0 proof code. ~1 minute.
"""
import importlib
import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def ok(msg):   print(f"  ✅ {msg}")
def bad(msg):  print(f"  ❌ {msg}")


print("\n=== LEVEL 0 · Boarding check ===\n")
checks = {}

# 1. Python + packages ---------------------------------------------------------
checks["Python 3.10 or newer"] = sys.version_info >= (3, 10)
(ok if checks["Python 3.10 or newer"] else bad)(f"Python {sys.version.split()[0]} ({sys.executable})")
need = {"openai": "openai", "dotenv": "python-dotenv", "pydantic": "pydantic", "numpy": "numpy"}
missing = [m for m in need if importlib.util.find_spec(m) is None]
if missing:
    print(f"     Installing {missing} ...")
    pkgs = [need[m] for m in missing]
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs])
    if r.returncode:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--user", *pkgs])
    importlib.invalidate_caches()
    missing = [m for m in missing if importlib.util.find_spec(m) is None]
checks["Packages installed"] = not missing
(ok if not missing else bad)("Packages installed" if not missing else f"Still missing {missing} — tell the trainer")

# 2. Who are you + key file ------------------------------------------------------
from _shared.progress import load_student, save_result  # noqa: E402
cfg = load_student()
ok(f"You are {cfg['student_name']}  ·  lab ID {cfg['student_id']}")

from _shared.llm import client, CHAT_MODEL, EMBED_MODEL, ENV_FILE  # noqa: E402
checks["Key file (.env) found"] = ENV_FILE.exists()
(ok if ENV_FILE.exists() else bad)(f"Key file: {ENV_FILE}" if ENV_FILE.exists() else "No .env found — tell the trainer")

# 3. Azure calls --------------------------------------------------------------
chat_ok = embed_ok = False
if ENV_FILE.exists():
    try:
        r = client.chat.completions.create(
            model=CHAT_MODEL, max_tokens=5,
            messages=[{"role": "user", "content": "Reply with exactly: READY"}])
        chat_ok = "READY" in (r.choices[0].message.content or "").upper()
        ok(f"Chat model '{CHAT_MODEL}' replied: {r.choices[0].message.content!r}")
    except SystemExit as e:
        bad(f"Chat call failed. {e}")
    try:
        e = client.embeddings.create(model=EMBED_MODEL, input=["hello Meridian"])
        embed_ok = len(e.data[0].embedding) > 100
        ok(f"Embedding model '{EMBED_MODEL}' returned {len(e.data[0].embedding)} numbers")
    except SystemExit as ex:
        bad(f"Embedding call failed. {ex}")
checks["Chat model reachable"] = chat_ok
checks["Embedding model reachable"] = embed_ok

basic = all(checks.values())
save_result(1, "L0", "Boarding check", basic, False, checks, {"python": sys.version.split()[0]})
