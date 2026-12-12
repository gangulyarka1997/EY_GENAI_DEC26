"""
Builds your progress file:  progress/day<N>.json
(Quest downloads from ~/Downloads + every lab result). The trainer collects it.

    python sync.py            → newest day you have work for
    python sync.py --day 2

You don't have to run this — the trainer's collection runs it for you.
It's safe to run any time to check what will be collected.
"""
import argparse
import glob
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
HALVES = ("fn", "an")  # forenoon / afternoon Quest pages


def find_quest(day, half, sid):
    pats = [str(Path.home() / "Downloads" / f"day{day}{half}_quest*.json"),
            str(ROOT / f"day{day}{half}_quest*.json")]
    files = sorted({f for p in pats for f in glob.glob(p)}, key=os.path.getmtime, reverse=True)
    for f in files:
        try:
            d = json.loads(Path(f).read_text(encoding="utf-8"))
        except Exception:
            continue
        if not sid or str(d.get("student_id", "")).lower() == sid.lower():
            return f, d
    return None, None


def build(day, quiet=False):
    say = (lambda *a: None) if quiet else print
    cfg_p = ROOT / "student_config.json"
    cfg = json.loads(cfg_p.read_text()) if cfg_p.exists() else {}
    sid = cfg.get("student_id", "")
    sub = ROOT / "submissions" / f"day{day}"
    sub.mkdir(parents=True, exist_ok=True)

    quests = {}
    for half in HALVES:
        f, q = find_quest(day, half, sid)
        saved = sub / f"quest_{half}.json"
        if q:
            shutil.copy(f, saved)
        elif saved.exists():
            q = json.loads(saved.read_text(encoding="utf-8"))
        if q:
            quests[half] = {k: q.get(k) for k in ("xp", "summary", "bonus", "updated_at", "student_name", "student_id")}
            sid = sid or q.get("student_id", "")
            cfg.setdefault("student_name", q.get("student_name"))
            say(f"  ✅ Quest {half.upper()}: XP {q.get('xp', 0)}")
        else:
            say(f"  ⚠️  Quest {half.upper()}: no download yet (Quest page → ⬇ Progress)")

    labs, tok, attacks = {}, {"prompt": 0, "completion": 0, "embedding": 0, "usd": 0.0}, []
    for lf in sorted(sub.glob("L*.json")):
        d = json.loads(lf.read_text(encoding="utf-8"))
        labs[d["lab"]] = {k: d.get(k) for k in ("basic_pass", "stretch_pass", "express", "attempts", "ran_at")}
        if "score" in d.get("details", {}):
            labs[d["lab"]]["score"] = d["details"]["score"]
        t = d.get("tokens", {})
        tok["prompt"] += t.get("prompt_tokens", 0)
        tok["completion"] += t.get("completion_tokens", 0)
        tok["embedding"] += t.get("embedding_tokens", 0)
        tok["usd"] = round(tok["usd"] + d.get("usd_estimate", 0), 5)
        attacks += d.get("details", {}).get("my_attacks", [])
        say(f"  ✅ {d['lab']}: basic={'pass' if d['basic_pass'] else 'not yet'}  stretch={'pass' if d['stretch_pass'] else '-'}")

    progress = {
        "schema": "ey-progress-v2", "day": day,
        "student_id": sid, "student_name": cfg.get("student_name") or sid,
        "synced_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "xp": sum((q.get("xp") or 0) for q in quests.values()),
        "quest": quests, "labs": labs, "tokens": tok, "attacks": [a[:200] for a in attacks[:3]],
    }
    out = ROOT / "progress" / f"day{day}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(progress, separators=(",", ":")), encoding="utf-8")
    say(f"\n  Saved {out.relative_to(ROOT)} — the trainer will collect it.")
    return out


def latest_day():
    days = [int(p.name[3:]) for p in (ROOT / "submissions").glob("day*") if any(p.glob("*.json"))]
    return max(days) if days else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", type=int)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    build(a.day or latest_day(), a.quiet)
