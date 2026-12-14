"""解析結果などの置き場所"""
import os

DATA = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~/.local/share"), "pitchcut")
RUNS = os.path.join(DATA, "runs")
