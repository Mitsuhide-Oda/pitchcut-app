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
    # 送り先は Apps Script のウェブアプリだけ(Google Workspace の /a/macros/ドメイン/ も)。
    # 手元の偽物で試すときだけ、環境変数 PITCHCUT_SHEETS_TEST=1 で 127.0.0.1 を許す
    ok = re.match(r"^https://script\.google\.com/(macros|a/macros/[\w.-]+)/s/[\w-]+/exec$", url or "")
    if not ok and os.environ.get("PITCHCUT_SHEETS_TEST") == "1":
        ok = re.match(r"^http://127\.0\.0\.1:\d+/sheets-mock$", url or "")
    if not ok:
        raise ValueError("ウェブアプリの URL(https://script.google.com/macros/s/…/exec)を入れてください")


def call(url, payload, timeout=180):   # 1試合分は書き込みに時間がかかる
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
    except TimeoutError:
        raise RuntimeError("返事が来るまでに時間がかかりすぎました。シートには書けていることがあるので、確かめてからもう一度送ってください(同じ球は上書きになります)")
    try:
        res = json.loads(body)
    except ValueError:
        raise RuntimeError("受け口から思った返事が来ませんでした。デプロイの「アクセスできるユーザー」を「全員」にしてください")
    if not res.get("ok"):
        raise RuntimeError(res.get("error") or "スプレッドシートに書けませんでした")
    return res


def ping(url, token):
    return call(url, {"action": "ping", "token": token})


def send(rows, cfg=None, header=None, scopes=None):
    """rows: [{'key': '日付|イニング|投手|番号', 'values': [日付, …]}]。header: 空のシートの1行目に書く見出し。
    scopes: 送り直す範囲('日付|イニング|投手|')。その範囲で今回送らなかった球の行は消す"""
    cfg = cfg or load()
    if not (cfg.get("url") and cfg.get("token") and cfg.get("sheet")):
        raise RuntimeError("スプレッドシート連携がまだ設定されていません(結果一覧の「スプレッドシート連携」)")
    return call(cfg["url"], {"action": "append", "token": cfg["token"], "sheet": cfg["sheet"], "rows": rows, "header": header or [], "scopes": scopes or []})
