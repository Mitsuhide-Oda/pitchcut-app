"""ほかのソフトとのやりとり。形式の説明は docs/FORMAT.md
- 1イニングの結果を、外向けの決まった形(JSON)にする: export_inning
- ほかのソフトで付けた1球ごとの記録(CSV)を読み込み、日付とイニングで結果に結びつける: parse_records / find_records"""
import csv, io, re, unicodedata

FORMAT, VERSION = "pitchcut", 1

# 記録の CSV の列。見出しは大文字・小文字、空白、_ の違いを気にしない
COLS = {
    "date": ("日付", "試合日", "date"), "game": ("試合", "対戦相手", "相手", "game", "opponent"), "inning": ("イニング", "回", "inning"),
    "half": ("表裏", "half"), "number": ("番号", "投球番号", "number", "pitchnumber"), "pitcher": ("投手", "投手名", "pitcher"),
    "batter": ("打者名", "打者", "batter", "battername"), "side": ("打者左右", "打席", "左右", "batterside", "stand"),
    "type": ("球種", "type", "pitchtype"), "location": ("コース番号", "location"), "result": ("結果", "投球結果", "result"),
    "note": ("備考", "メモ", "note"),
}
SIDE = {"右": "右", "右打": "右", "右打者": "右", "r": "右", "right": "右", "左": "左", "左打": "左", "左打者": "左", "l": "左", "left": "左",
        "両": "両", "両打": "両", "s": "両", "switch": "両"}
HALF = {"表": "表", "top": "表", "t": "表", "裏": "裏", "bottom": "裏", "bot": "裏", "b": "裏"}


def norm(s):
    return re.sub(r"[\s_\-]+", "", unicodedata.normalize("NFKC", str(s or ""))).lower()


def parse_date(s):
    s = unicodedata.normalize("NFKC", str(s or "")).strip()
    m = re.match(r"(\d{4})\s*[-/._年]\s*(\d{1,2})\s*[-/._月]\s*(\d{1,2})(?!\d)", s) or re.fullmatch(r"(\d{4})(\d\d)(\d\d)", s)
    if not m or not (1 <= int(m[2]) <= 12 and 1 <= int(m[3]) <= 31): return None
    return f"{m[1]}/{int(m[2]):02d}/{int(m[3]):02d}"


def parse_inning(s, half=""):
    """'5回裏' '5裏' '5' 'bottom 5' 'B5' → (5, '裏')。表裏が分からなければ ''"""
    s = norm(s)
    m = re.fullmatch(r"(\d{1,2})(?:回|inning)?(?:の)?(表|裏|top|bottom|bot|t|b)?", s) or None
    if m: n, h = int(m[1]), m[2]
    else:
        m = re.fullmatch(r"(top|bottom|bot|t|b)(\d{1,2})", s)
        if not m: return None
        n, h = int(m[2]), m[1]
    return (n, HALF.get(norm(half)) or HALF.get(h or "", "")) if n else None


def decode(raw):
    """UTF-8 か、日本語版 Excel の「CSV」(Shift_JIS)"""
    for enc in ("utf-16",) if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig", "cp932"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    raise ValueError("文字コードを読めませんでした。UTF-8 の CSV で保存し直してください")


def parse_records(raw):
    """CSV の中身 → ([{date, game, no, half, rows}], 注意の列)。直せない間違いがあれば、何行目かを添えて ValueError"""
    text = decode(raw)
    head = text.split("\n", 1)[0]
    rd = csv.reader(io.StringIO(text, newline=""), delimiter=max(",\t;", key=head.count))
    try:
        table = [(rd.line_num, r) for r in rd]
    except csv.Error as e:
        raise ValueError(f"CSV として読めませんでした({e})")
    table = [(n, r) for n, r in table if any(c.strip() for c in r)]
    if not table: raise ValueError("ファイルが空です")
    names = {norm(a): k for k, v in COLS.items() for a in v}
    at = {}
    for i, h in enumerate(table[0][1]):
        k = names.get(norm(h))
        if k and k not in at: at[k] = i
    miss = [n for k, n in (("date", "日付"), ("inning", "イニング")) if k not in at]
    if miss: raise ValueError(f"1行目に「{'」「'.join(miss)}」の列がありません")
    out, bad, odd = {}, [], {"side": [], "location": []}
    for line, r in table[1:]:
        g = lambda k: r[at[k]].strip() if k in at and at[k] < len(r) else ""
        d, inn = parse_date(g("date")), parse_inning(g("inning"), g("half"))
        if not d or not inn:
            bad.append(f"{line}行目の{'日付' if not d else 'イニング'}「{g('date') if not d else g('inning')}」"); continue
        row = {k: g(k) for k in ("number", "pitcher", "batter", "type", "result", "note")}
        row["side"] = SIDE.get(norm(g("side")), "")
        if g("side") and not row["side"]: odd["side"].append(line)
        loc = unicodedata.normalize("NFKC", g("location"))
        row["cell"] = int(loc) - 1 if re.fullmatch(r"\d{1,2}", loc) and 1 <= int(loc) <= 25 else None
        if loc and row["cell"] is None: odd["location"].append(line)
        out.setdefault((d, g("game"), *inn), []).append(row)
    if bad: raise ValueError("読めない行があります: " + "、".join(bad[:5]) + (f" ほか{len(bad) - 5}行" if len(bad) > 5 else ""))
    if not out: raise ValueError("記録の行がありません")
    res = []
    for (d, game, n, h), rows in sorted(out.items(), key=lambda x: x[0]):
        num = [unicodedata.normalize("NFKC", x["number"]) for x in rows]
        if all(re.fullmatch(r"\d+", x) for x in num) and len({int(x) for x in num}) == len(num):   # イニングの通し番号なら、その順に
            rows = [x for _, x in sorted(zip(map(int, num), rows), key=lambda x: x[0])]
        res.append({"date": d, "game": game, "no": n, "half": h, "rows": rows})
    warn = [f"{name}を読めなかったので空にした行: {'、'.join(map(str, odd[k][:5]))}{' ほか' if len(odd[k]) > 5 else ''}"
            for k, name in (("side", "打者の左右"), ("location", "コース番号")) if odd[k]]
    return res, warn


def merge_records(old, new):
    """同じ日付・試合・イニングは、新しい方に置き換える"""
    k = lambda x: (x["date"], norm(x["game"]), x["no"], x["half"])
    have = {k(x) for x in new}
    return sorted([x for x in old if k(x) not in have] + new, key=k)


def find_records(recs, date, inning, folder="", pitcher=""):
    """その結果に当たる記録の行。なければ []。どれか決められないとき(同じ日の2試合など)も []"""
    d, inn = parse_date(date), parse_inning(inning)
    if not d or not inn: return []
    c = [x for x in recs if x["date"] == d and x["no"] == inn[0]]
    c = [x for x in c if x["half"] == inn[1]] or [x for x in c if not x["half"] or not inn[1]]
    if len(c) > 1: c = [x for x in c if x["game"] and norm(x["game"]) in norm(folder)]
    if len(c) != 1: return []
    rows = c[0]["rows"]; who = {norm(r["pitcher"]) for r in rows if r["pitcher"]}
    if len(who) > 1 and norm(pitcher) in who:   # 途中で投手が代わった回は、その投手の球だけ
        rows = [r for r in rows if norm(r["pitcher"]) == norm(pitcher)]
    return rows


# ---------- 書き出し ----------
MECH = {"top_h": "hand_height_top", "elb_p": "elbow_height_landing", "rel_h": "hand_height_release", "stride": "stride"}


def export_inning(st, folder="", records=()):
    """確認画面の内容を、外向けの形にする。手元の PC の場所(フォルダのパス)は入れない"""
    import pitchtype
    job, res, rv = st.get("job") or {}, st.get("result") or {}, st.get("review") or {}
    en = lambda s: {"右": "R", "左": "L"}.get(s)
    throws = rv.get("throws") or job.get("throws")
    feats = pitchtype.run_features(res)
    src = {pitchtype.key(p): p for p in res.get("pitches", [])}
    lead = res.get("lead") or 4
    ps = [p for p in (rv.get("pitches") if rv.get("pitches") is not None else res.get("pitches", [])) if not p.get("del")]
    inn = parse_inning(job.get("inning") or res.get("inning") or "")
    out, bat = [], None
    for i, p in enumerate(ps):
        q = src.get(pitchtype.key(p), {}); t = q.get("track") or {}; m = q.get("mech") or {}; r = records[i] if i < len(records) else None
        bat = p.get("bat") or bat
        side = p.get("bat") or (r or {}).get("side") or bat
        if side == "両": side = {"右": "左", "左": "右"}.get(throws)
        cell = p.get("cell"); f = feats.get(pitchtype.key(p))
        out.append({
            "number": i + 1, "video": p.get("name"), "time": p.get("t"),
            "start": p["start"] if p.get("start") is not None else round(max(p["t"] + 0.5 - lead, 0), 1),
            "added_by_hand": bool(p.get("added")), "batter_side": en(side), "type": p.get("type") or None,
            "location": None if cell in (None, "") else {"number": cell + 1, "row": cell // 5 + 1, "column": cell % 5 + 1,
                                                        "strike_zone": 1 <= cell // 5 <= 3 and 1 <= cell % 5 <= 3},
            "track": {"release_time": t.get("release"), "speed_kmh": t.get("kmh"), "drop": round(f[1] * 100, 1) if f else None,
                      "partial": bool(t.get("part")), "points": [[a[0], a[1], a[2]] for a in t.get("pts", [])]} if t else None,
            "mechanics": {b: m.get(a) for a, b in MECH.items()} if m.get("conf", 0) >= 0.5 else None,
            "record": {"pitcher": r["pitcher"] or None, "batter": r["batter"] or None, "batter_side": {"右": "R", "左": "L", "両": "S"}.get(r["side"]),
                       "type": r["type"] or None, "location": None if r["cell"] is None else r["cell"] + 1, "result": r["result"] or None, "note": r["note"] or None} if r else None,
        })
    return {
        "format": FORMAT, "version": VERSION,
        "date": (parse_date(job.get("date") or res.get("date")) or "").replace("/", "-") or None, "game": folder or None,
        "inning": {"number": inn[0], "half": {"表": "top", "裏": "bottom"}.get(inn[1])} if inn else None,
        "pitcher": {"name": job.get("pitcher") or None, "throws": en(throws)}, "reviewed": bool(rv),
        "recorded_pitches": len(records) or res.get("n_rec"),
        "videos": [{"name": v.get("video"), "rotate": v.get("rotate")} for v in res.get("videos", [])],
        "pitches": out,
    }
