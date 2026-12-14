"""Google スプレッドシートへ送る(シートに付けた Apps Script の受け口へ。sheets/pitchcut_receiver.gs)"""
import json, os, re, urllib.error, urllib.request

from datadir import DATA

PATH = os.path.join(DATA, "sheets.json")


def load():
    try:
        with open(PATH, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save(cfg):
    os.makedirs(DATA, exist_ok=True)
    with open(PATH + ".tmp", "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=1)
    os.replace(PATH + ".tmp", PATH)


def check_url(url):
    # 送り先は Apps Script のウェブアプリだけ(手元で試すときの 127.0.0.1 は許す)
    if not re.match(r"^https://script\.google\.com/macros/s/[\w-]+/exec$|^http://127\.0\.0\.1:\d+/", url or ""):
        raise ValueError("ウェブアプリの URL(https://script.google.com/macros/s/…/exec)を入れてください")


def call(url, payload, timeout=60):
    check_url(url)
    req = urllib.request.Request(url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                                 headers={"Content-Type": "text/plain;charset=utf-8"}, method="POST")
    try:   # Apps Script は別の URL へ移して返事をするので、移った先を GET で読む(urllib はそうする)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read().decode("utf-8", "ignore")
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"スプレッドシートにつながりませんでした({e.code})。URL とデプロイの「アクセスできるユーザー: 全員」を確かめてください")
    except urllib.error.URLError as e:
        raise RuntimeError(f"スプレッドシートにつながりませんでした: {e.reason}")
    try:
        res = json.loads(body)
    except ValueError:
        raise RuntimeError("受け口から思った返事が来ませんでした。デプロイの「アクセスできるユーザー」を「全員」にしてください")
    if not res.get("ok"):
        raise RuntimeError(res.get("error") or "スプレッドシートに書けませんでした")
    return res


def ping(url, token):
    return call(url, {"action": "ping", "token": token})


def send(rows, cfg=None, header=None):
    """rows: [{'key': 球ごとに決まった名前, 'values': [日付, …]}]。header: 空のシートの1行目に書く見出し"""
    cfg = cfg or load()
    if not (cfg.get("url") and cfg.get("token") and cfg.get("sheet")):
        raise RuntimeError("スプレッドシート連携がまだ設定されていません(結果一覧の「スプレッドシート連携」)")
    return call(cfg["url"], {"action": "append", "token": cfg["token"], "sheet": cfg["sheet"], "rows": rows, "header": header or []})
