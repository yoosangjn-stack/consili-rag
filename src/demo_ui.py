"""Local Korean browser demo for the extractive answer stage (127.0.0.1 only, standard library only).

    python src/demo_ui.py --db <DB> --model-dir <E5 모델 폴더> [--port 8765]

The encoder is loaded once at start. Each POST /answer opens the DB read-only, runs
answer.answer_question, and closes it. All content is rendered server-side and HTML-escaped.
"""

import argparse
import sys
from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs

import answer
from hybrid_search import load_encoder, open_readonly
from search_errors import SearchFailure

HOST = "127.0.0.1"
DEFAULT_PORT = 8765
EXAMPLE = "새 판은 며칠 안에 등록해야 하나요?"
MAX_QUESTION_CHARS = 300
MAX_BODY_BYTES = 4096  # a 300-char Korean question is at most ~2.7 KB percent-encoded
FORM_TYPE = "application/x-www-form-urlencoded"

CSP = ("default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; "
       "base-uri 'none'; frame-ancestors 'none'")

CSS = """
:root{--ink:#1d1b18;--muted:#6b655c;--paper:#faf8f4;--card:#fff;--rule:#e4dfd6;--accent:#2f4b7c;
--ok:#1f6b45;--ok-bg:#eef6f1;--warn:#8a5a00;--warn-bg:#fbf4e6;--err:#a12a2a;--err-bg:#fbecec;
--serif:"Noto Serif KR","Nanum Myeongjo","Batang","AppleMyungjo",serif;
--sans:"Pretendard","Apple SD Gothic Neo","Malgun Gothic","Noto Sans KR",system-ui,sans-serif;
--mono:ui-monospace,"Cascadia Mono",Consolas,"D2Coding",monospace}
@media (prefers-color-scheme:dark){:root{--ink:#ece8e1;--muted:#a59f95;--paper:#161513;--card:#1f1d1a;
--rule:#34312c;--accent:#9db6e6;--ok:#7fd0a3;--ok-bg:#16261d;--warn:#e6c06b;--warn-bg:#2a2315;
--err:#f09a9a;--err-bg:#2c1818}}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--paper);color:var(--ink);font:17px/1.7 var(--sans);word-break:keep-all;
overflow-wrap:anywhere}
.wrap{max-width:44rem;margin:0 auto;padding:2.5rem 1.25rem 4rem}
header{border-bottom:2px solid var(--ink);padding-bottom:.9rem;margin-bottom:2rem}
.kicker{font-size:.8rem;letter-spacing:.14em;color:var(--muted);margin:0}
h1{font:700 2rem/1.25 var(--serif);margin:.2rem 0 0}
h2{font:700 1.05rem/1.4 var(--serif);margin:0 0 .6rem}
label{display:block;font-weight:600;margin-bottom:.4rem}
textarea{width:100%;min-height:6.5rem;padding:.8rem .9rem;font:inherit;color:inherit;background:var(--card);
border:1px solid var(--rule);border-radius:6px;resize:vertical}
textarea:focus-visible,button:focus-visible{outline:3px solid var(--accent);outline-offset:2px}
.row{display:flex;flex-wrap:wrap;gap:.75rem;align-items:center;justify-content:space-between;margin-top:.7rem}
.hint{color:var(--muted);font-size:.85rem;margin:0}
button{font:600 1rem var(--sans);color:#fff;background:var(--accent);border:0;border-radius:6px;
padding:.7rem 1.6rem;min-height:44px;cursor:pointer}
@media (prefers-color-scheme:dark){button{color:#111}}
section.result{margin-top:2.25rem}
.panel{background:var(--card);border:1px solid var(--rule);border-left:4px solid var(--ok);border-radius:6px;
padding:1.1rem 1.2rem}
.panel.refusal{border-left-color:var(--warn);background:var(--warn-bg)}
.panel.error{border-left-color:var(--err);background:var(--err-bg)}
.tag{display:inline-block;font-size:.75rem;font-weight:700;letter-spacing:.06em;padding:.1rem .55rem;
border-radius:999px;margin-bottom:.5rem;background:var(--ok-bg);color:var(--ok)}
.refusal .tag{background:transparent;color:var(--warn);border:1px solid currentColor}
.error .tag{background:transparent;color:var(--err);border:1px solid currentColor}
.q{color:var(--muted);font-size:.92rem;margin:0 0 .6rem}
.answer{font:500 1.2rem/1.75 var(--serif);margin:0}
.note{margin:.4rem 0 0;color:var(--muted);font-size:.92rem}
ol.cites{list-style:none;padding:0;margin:1.4rem 0 0}
ol.cites li{border-top:1px solid var(--rule);padding:.9rem 0}
dl.meta{display:grid;grid-template-columns:max-content 1fr;gap:.15rem .9rem;margin:0 0 .5rem;font-size:.85rem}
dl.meta dt{color:var(--muted)}
dl.meta dd{margin:0;font-family:var(--mono)}
blockquote{margin:0;padding:.2rem 0 .2rem .9rem;border-left:2px solid var(--rule);font-family:var(--serif)}
footer{margin-top:3rem;color:var(--muted);font-size:.8rem;border-top:1px solid var(--rule);padding-top:.8rem}
@media (max-width:480px){body{font-size:16px}h1{font-size:1.6rem}.wrap{padding-top:1.5rem}button{width:100%}}
"""


def _page(question, result_html):
    q = escape(question, quote=True)
    return f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="no-referrer">
<title>Consili · 규정 질의</title>
<style>{CSS}</style>
</head>
<body>
<main class="wrap">
<header>
<p class="kicker">CONSILI · 로컬 데모</p>
<h1>규정에 묻기</h1>
</header>
<form method="post" action="/answer" accept-charset="utf-8">
<label for="q">질문</label>
<textarea id="q" name="question" maxlength="{MAX_QUESTION_CHARS}" required
 aria-describedby="q-hint">{q}</textarea>
<div class="row">
<p id="q-hint" class="hint">문서 한 줄을 그대로 인용해 답합니다. 최대 {MAX_QUESTION_CHARS}자.</p>
<button type="submit">묻기</button>
</div>
</form>
{result_html}
<footer>이 컴퓨터(127.0.0.1)에서만 동작합니다. 외부로 전송되는 데이터는 없습니다.</footer>
</main>
</body>
</html>"""


def _result_section(inner):
    return (f'<section class="result" aria-live="polite" aria-labelledby="result-h">'
            f'<h2 id="result-h">결과</h2>{inner}</section>')


def _citation(c):
    rows = [("문서", c.get("doc_id")), ("버전", c.get("version")), ("행", c.get("line"))]
    if c.get("article"):
        rows.append(("조항", f"제{c['article']}조"))
    if c.get("paragraph"):
        rows.append(("항", c["paragraph"]))
    if c.get("item"):
        rows.append(("호", c["item"]))
    meta = "".join(f"<dt>{escape(k)}</dt><dd>{escape(str(v))}</dd>" for k, v in rows if v is not None)
    return (f'<li><dl class="meta">{meta}</dl>'
            f'<blockquote>{escape(str(c.get("excerpt", "")))}</blockquote></li>')


def render_answered(question, result):
    cites = "".join(_citation(c) for c in result.get("citations", []))
    return _result_section(
        f'<div class="panel"><span class="tag">답변</span>'
        f'<p class="q">질문: {escape(question)}</p>'
        f'<p class="answer">{escape(str(result.get("answer", "")))}</p>'
        f'<h2 style="margin-top:1.4rem">근거</h2><ol class="cites">{cites}</ol></div>')


def render_refusal(question):
    return _result_section(
        f'<div class="panel refusal"><span class="tag">근거 없음</span>'
        f'<p class="q">질문: {escape(question)}</p>'
        f'<p class="answer">{escape(answer.NO_EVIDENCE)}</p>'
        f'<p class="note">질문에 맞는 문서 줄을 찾지 못해 답하지 않았습니다. 표현을 바꿔 다시 물어보세요.</p></div>')


def render_error(title, detail, question=None):
    q = f'<p class="q">질문: {escape(question)}</p>' if question else ""
    return _result_section(
        f'<div class="panel error" role="alert"><span class="tag">오류</span>{q}'
        f'<p class="answer">{escape(title)}</p><p class="note">{escape(detail)}</p></div>')


class DemoHandler(BaseHTTPRequestHandler):
    server_version = "ConsiliDemo"
    sys_version = ""
    protocol_version = "HTTP/1.1"

    # set on the class by main()
    db_path = None
    encoder = None
    port = DEFAULT_PORT

    def _send(self, status, body_html, extra_headers=()):
        data = body_html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", CSP)
        for name, value in extra_headers:
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _host_ok(self):
        """Reject foreign Host headers (DNS rebinding): only 127.0.0.1 / localhost on our port."""
        host = (self.headers.get("Host") or "").strip().lower()
        return host in {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}

    def _fail(self, status, title, detail, question=""):
        self.close_connection = True
        self._send(status, _page(question or EXAMPLE, render_error(title, detail, question or None)),
                   [("Connection", "close")])

    def do_GET(self):
        if not self._host_ok():
            return self._fail(400, "허용되지 않은 주소입니다.", "127.0.0.1 또는 localhost로 접속하세요.")
        if self.path == "/answer":
            self.send_response(303)
            self.send_header("Location", "/")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.path not in ("/", "/index.html"):
            return self._fail(404, "페이지를 찾을 수 없습니다.", "첫 화면으로 돌아가 질문하세요.")
        self._send(200, _page(EXAMPLE, ""))

    do_HEAD = do_GET

    def do_POST(self):
        if not self._host_ok():
            return self._fail(400, "허용되지 않은 주소입니다.", "127.0.0.1 또는 localhost로 접속하세요.")
        if self.path != "/answer":
            return self._fail(404, "페이지를 찾을 수 없습니다.", "첫 화면으로 돌아가 질문하세요.")
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != FORM_TYPE:
            return self._fail(415, "지원하지 않는 요청 형식입니다.", "화면의 질문 양식으로 보내 주세요.")
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return self._fail(411, "요청 길이가 없습니다.", "Content-Length가 필요합니다.")
        try:
            length = int(raw_len)
        except ValueError:
            return self._fail(400, "요청 길이가 올바르지 않습니다.", "Content-Length는 정수여야 합니다.")
        if length < 0:
            return self._fail(400, "요청 길이가 올바르지 않습니다.", "Content-Length는 0 이상이어야 합니다.")
        if length > MAX_BODY_BYTES:
            return self._fail(413, "질문이 너무 깁니다.", f"요청 본문은 {MAX_BODY_BYTES}바이트 이하여야 합니다.")
        body = self.rfile.read(length)
        if len(body) != length:
            return self._fail(400, "요청이 중간에 끊겼습니다.", "다시 시도하세요.")
        try:
            text = body.decode("utf-8")
            fields = parse_qs(text, keep_blank_values=True, strict_parsing=False,
                              encoding="utf-8", errors="strict", max_num_fields=4)
        except (UnicodeDecodeError, ValueError):
            return self._fail(400, "UTF-8 질문만 받을 수 있습니다.", "양식으로 다시 보내 주세요.")
        values = fields.get("question", [])
        if len(values) != 1:
            return self._fail(400, "질문 항목이 없습니다.", "질문을 하나만 입력하세요.")
        question = values[0].replace("\r\n", "\n").strip()
        if not question:
            return self._send(400, _page("", render_error("질문을 입력하세요.", "빈 질문에는 답할 수 없습니다.")))
        if len(question) > MAX_QUESTION_CHARS:
            return self._send(400, _page(question[:MAX_QUESTION_CHARS], render_error(
                "질문이 너무 깁니다.", f"{MAX_QUESTION_CHARS}자 이하로 줄여 주세요.")))
        status, html = self._answer(question)
        self._send(status, _page(question, html))

    def _answer(self, question):
        db = None
        try:
            db = open_readonly(Path(self.db_path))
            result = answer.answer_question(db, self.encoder, question)
        except SearchFailure as failure:
            sys.stderr.write(f"[demo_ui] {failure.code} step={failure.step}: {failure.message}\n")
            return 503, render_error(f"검색을 실행하지 못했습니다 ({failure.code}).", failure.message, question)
        except ValueError as exc:
            return 400, render_error("질문을 처리할 수 없습니다.", str(exc), question)
        except Exception as exc:  # never leak a traceback to the page
            sys.stderr.write(f"[demo_ui] unexpected {type(exc).__name__}: {exc}\n")
            return 500, render_error("내부 오류가 발생했습니다.", f"{type(exc).__name__} — 서버 로그를 확인하세요.",
                                     question)
        finally:
            if db is not None:
                db.close()
        if result.get("status") == "answered" and result.get("citations"):
            return 200, render_answered(question, result)
        return 200, render_refusal(question)

    def log_message(self, fmt, *args):  # request line only; the question body is never logged
        sys.stderr.write(f"[demo_ui] {self.address_string()} {fmt % args}\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Consili 로컬 브라우저 데모 (127.0.0.1 전용)")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True, help="multilingual-e5-large 로컬 모델 스냅숏")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("port는 1~65535 사이여야 합니다.")
    try:
        open_readonly(args.db).close()  # fail fast on a wrong DB path before loading the model
        print("모델을 불러오는 중입니다…", file=sys.stderr)
        encoder = load_encoder(Path(args.model_dir))
    except SearchFailure as failure:
        print(f"[FAIL] {failure.code}: {failure.message}\naction: {failure.action}", file=sys.stderr)
        return failure.exit_code
    DemoHandler.db_path = str(args.db)
    DemoHandler.encoder = encoder
    DemoHandler.port = args.port
    httpd = HTTPServer((HOST, args.port), DemoHandler)  # single-threaded: one shared encoder, no races
    print(f"http://{HOST}:{args.port}/ 에서 열렸습니다. 종료: Ctrl+C", file=sys.stderr)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
