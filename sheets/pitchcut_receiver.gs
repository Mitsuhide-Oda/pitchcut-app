/**
 * PITCHCUT から送った記録を、スプレッドシートに書き込む受け口(Google Apps Script)。
 *
 * 1. PITCHCUT の「結果一覧」→「スプレッドシート連携」で「受け口のコードをコピー」を押す。
 * 2. スプレッドシートの「拡張機能」→「Apps Script」を開き、もとからある中身を消してこのコードを貼り、保存する。
 *    (すでに別のスクリプトがある場合は、script.google.com で新しいプロジェクトを作って貼り、
 *     下の SPREADSHEET_ID にスプレッドシートの ID(URL の /d/ と /edit の間)を入れる)
 * 3. 関数「setup」を選んで実行し、許可を求められたら許可する。実行ログに「合言葉」が出る。
 * 4. 「デプロイ」→「新しいデプロイ」→ 種類「ウェブアプリ」、実行するユーザー「自分」、
 *    アクセスできるユーザー「全員」でデプロイし、出てきたウェブアプリの URL を控える。
 * 5. PITCHCUT の「スプレッドシート連携」に、URL と合言葉を入れる。
 *
 * 合言葉を知らない人からの書き込みは受け付けない。
 * 書いた行には印(開発者メタデータ)を付けておき、同じ球をもう一度送るとその行を上書きする。
 * 印は行に付くので、行を挿入・削除しても見失わない(並べ替えたときに印が一緒に動くかは確かめていない)。
 * 送り直したイニングで、前に送ったのに今回は送らなかった球(除外した球)の行は消す。
 */
const SPREADSHEET_ID = '';   // 空なら、このスクリプトを付けたスプレッドシート
const KEY = 'pitchcut';      // 行に付ける印の名前

function setup() {
  const p = PropertiesService.getScriptProperties();
  let t = p.getProperty('PITCHCUT_TOKEN');
  if (!t) { t = Utilities.getUuid(); p.setProperty('PITCHCUT_TOKEN', t); }
  book_();   // スプレッドシートを開く許可もここで求める
  Logger.log('合言葉: ' + t);
}

function doGet() { return out_({ ok: false, error: 'PITCHCUT からは POST で送ります' }); }

function doPost(e) {
  let req;
  try { req = JSON.parse(e.postData.contents); } catch (err) { return out_({ ok: false, error: '送られた内容が読めません' }); }
  try {
    return out_(handle_(req));
  } catch (err) {
    return out_({ ok: false, error: 'スプレッドシートに書けませんでした: ' + err });
  }
}

function book_() { return SPREADSHEET_ID ? SpreadsheetApp.openById(SPREADSHEET_ID) : SpreadsheetApp.getActiveSpreadsheet(); }

function out_(o) { return ContentService.createTextOutput(JSON.stringify(o)).setMimeType(ContentService.MimeType.JSON); }

function handle_(req) {
  const t = PropertiesService.getScriptProperties().getProperty('PITCHCUT_TOKEN');
  if (!t || !req || req.token !== t) return { ok: false, error: '合言葉が違います' };
  const ss = book_();
  if (req.action === 'ping') return { ok: true, title: ss.getName(), sheets: ss.getSheets().map(s => s.getName()) };
  if (req.action !== 'append') return { ok: false, error: '知らない操作です: ' + req.action };
  const sh = ss.getSheetByName(req.sheet);
  if (!sh) return { ok: false, error: 'シート「' + req.sheet + '」がありません' };
  const lock = LockService.getScriptLock();
  if (!lock.tryLock(20000)) return { ok: false, error: 'ほかの送信を書き込んでいます。少し待ってからもう一度送ってください' };
  try {
    // 空のシートに初めて送るときは、1行目に見出しを書く
    if (req.header && req.header.length && lastRow_(sh) === 0) sh.getRange(1, 1, 1, req.header.length).setValues([req.header]);
    // 前に送った行を、行に付けた印で探す
    const found = {};
    sh.createDeveloperMetadataFinder().withKey(KEY).find().forEach(md => {
      const loc = md.getLocation();
      if (loc.getLocationType() === SpreadsheetApp.DeveloperMetadataLocationType.ROW) found[md.getValue()] = loc.getRow().getRow();
    });
    const rows = req.rows || [], sent = {};
    rows.forEach(it => { sent[it.key] = true; });
    let updated = 0;
    const fresh = [];
    rows.forEach(it => {
      const r = found[it.key];
      if (r) { sh.getRange(r, 1, 1, it.values.length).setValues([it.values]); updated++; }
      else fresh.push(it);
    });
    // 新しい球は、A 列(日付)が入っている最後の行の下にまとめて足し、行に印を付ける
    if (fresh.length) {
      const w = Math.max.apply(null, fresh.map(it => it.values.length));
      // 印のある行より下に足す(前の送信が途中で止まると、印だけで中身のない行が残ることがある)
      const next = Math.max.apply(null, Object.keys(found).map(k => found[k]).concat(lastRow_(sh))) + 1;
      const short = next + fresh.length - 1 - sh.getMaxRows();
      if (short > 0) sh.insertRowsAfter(sh.getMaxRows(), short);   // シートの行が足りなければ増やす
      // 印を先に付ける。途中で止まっても、送り直せば同じ行に書くので重複しない
      fresh.forEach((it, i) => sh.getRange((next + i) + ':' + (next + i)).addDeveloperMetadata(KEY, it.key));
      sh.getRange(next, 1, fresh.length, w).setValues(fresh.map(it => it.values.concat(Array(w - it.values.length).fill(''))));
    }
    // 送り直した範囲(イニングと投手)にあって、今回は送らなかった球の行を消す(除外した球)
    const scopes = req.scopes || [];
    const drop = Object.keys(found).filter(k => !sent[k] && scopes.some(s => k.indexOf(s) === 0))
      .map(k => found[k]).sort((a, b) => b - a);
    drop.forEach(r => sh.deleteRow(r));
    return { ok: true, added: fresh.length, updated: updated, removed: drop.length };
  } finally {
    lock.releaseLock();
  }
}

// A 列(日付)が入っている最後の行。ほかの列に数式が下まで入っていても、その下には足さない
function lastRow_(sh) {
  const n = sh.getLastRow();
  if (!n) return 0;
  const a = sh.getRange(1, 1, n, 1).getDisplayValues();
  for (let i = a.length - 1; i >= 0; i--) if (String(a[i][0]).trim() !== '') return i + 1;
  return 0;
}
