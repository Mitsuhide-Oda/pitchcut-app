/**
 * PITCHCUT から送った記録を、スプレッドシートに書き込む受け口(Google Apps Script)。
 *
 * 1. スプレッドシートの「拡張機能」→「Apps Script」を開き、このファイルの中身をそのまま貼って保存する。
 *    (すでに別のスクリプトがある場合は、script.google.com で新しいプロジェクトを作って貼り、
 *     下の SPREADSHEET_ID にスプレッドシートの ID(URL の /d/ と /edit の間)を入れる)
 * 2. 関数「setup」を選んで実行し、許可を求められたら許可する。実行ログに「合言葉」が出る。
 * 3. 「デプロイ」→「新しいデプロイ」→ 種類「ウェブアプリ」、実行するユーザー「自分」、
 *    アクセスできるユーザー「全員」でデプロイし、出てきたウェブアプリの URL を控える。
 * 4. PITCHCUT の「結果一覧」→「スプレッドシート連携」に、URL と合言葉を入れる。
 *
 * 合言葉を知らない人からの書き込みは受け付けない。同じ球をもう一度送ると、前に書いた行を上書きする
 * (行を並べ替えたり消したりして見つからないときは、新しい行として足す)。
 */
const SPREADSHEET_ID = '';            // 空なら、このスクリプトを付けたスプレッドシート
const INDEX_SHEET = '_pitchcut';      // 送った球と行の対応を覚えておく、隠したシート

function setup() {
  const p = PropertiesService.getScriptProperties();
  let t = p.getProperty('PITCHCUT_TOKEN');
  if (!t) { t = Utilities.getUuid(); p.setProperty('PITCHCUT_TOKEN', t); }
  book_();   // スプレッドシートを開く許可もここで求める
  Logger.log('合言葉: ' + t);
}

function doGet(e) { return out_(handle_({ action: 'ping', token: (e.parameter || {}).token })); }

function doPost(e) {
  let req;
  try { req = JSON.parse(e.postData.contents); } catch (err) { return out_({ ok: false, error: '送られた内容が読めません' }); }
  return out_(handle_(req));
}

function book_() { return SPREADSHEET_ID ? SpreadsheetApp.openById(SPREADSHEET_ID) : SpreadsheetApp.getActiveSpreadsheet(); }

function out_(o) { return ContentService.createTextOutput(JSON.stringify(o)).setMimeType(ContentService.MimeType.JSON); }

function handle_(req) {
  const t = PropertiesService.getScriptProperties().getProperty('PITCHCUT_TOKEN');
  if (!t || !req || req.token !== t) return { ok: false, error: '合言葉が違います' };
  const ss = book_();
  if (req.action === 'ping') {
    return { ok: true, title: ss.getName(), sheets: ss.getSheets().map(s => s.getName()).filter(n => n !== INDEX_SHEET) };
  }
  if (req.action !== 'append') return { ok: false, error: '知らない操作です: ' + req.action };
  const sh = ss.getSheetByName(req.sheet);
  if (!sh) return { ok: false, error: 'シート「' + req.sheet + '」がありません' };
  const lock = LockService.getScriptLock();
  lock.waitLock(30000);
  try {
    let idx = ss.getSheetByName(INDEX_SHEET);
    if (!idx) { idx = ss.insertSheet(INDEX_SHEET); idx.appendRow(['key', 'sheet', 'row']); idx.hideSheet(); }
    const known = {};
    idx.getDataRange().getValues().slice(1).forEach(v => { known[v[0] + '|' + v[1]] = v[2]; });
    // 空のシートに初めて送るときは、1行目に見出しを書く
    if (req.header && req.header.length && lastRow_(sh) === 0) sh.getRange(1, 1, 1, req.header.length).setValues([req.header]);
    let next = lastRow_(sh) + 1, added = 0, updated = 0;
    const newIdx = [];
    (req.rows || []).forEach(item => {
      const vals = item.values, r = known[item.key + '|' + req.sheet];
      // 前に書いた行が、同じ日付・イニングのままなら上書き(並べ替えなどで変わっていたら新しく足す)
      if (r && same_(sh.getRange(r, 1, 1, 3).getDisplayValues()[0], vals)) {
        sh.getRange(r, 1, 1, vals.length).setValues([vals]); updated++;
      } else {
        sh.getRange(next, 1, 1, vals.length).setValues([vals]);
        newIdx.push([item.key, req.sheet, next]); next++; added++;
      }
    });
    if (newIdx.length) idx.getRange(idx.getLastRow() + 1, 1, newIdx.length, 3).setValues(newIdx);
    return { ok: true, added: added, updated: updated };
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

function same_(cells, vals) {
  const norm = s => String(s).replace(/[-.]/g, '/').replace(/\/0(\d)/g, '/$1').trim();
  return norm(cells[0]) === norm(vals[0]) && String(cells[2]).trim() === String(vals[2]).trim();
}
