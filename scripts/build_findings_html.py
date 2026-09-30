import base64, mimetypes, os, re, sys, markdown

SRC = "/bigtemp/rnx2bc/spatial-wm/FINDINGS.md"
OUT = "/bigtemp/rnx2bc/spatial-wm/FINDINGS.html"
ROOT = os.path.dirname(SRC)

text = open(SRC, encoding="utf-8").read()

md = markdown.Markdown(extensions=[
    "tables", "fenced_code", "codehilite", "toc", "attr_list",
    "sane_lists", "md_in_html", "footnotes",
    "pymdownx.superfences", "pymdownx.tilde", "pymdownx.caret",
], extension_configs={
    "toc": {"permalink": False, "toc_depth": "2-3"},
    "codehilite": {"noclasses": True, "pygments_style": "friendly"},
})
body = md.convert(text)
toc = md.toc

missing = []
def inline(m):
    pre, path, post = m.group(1), m.group(2), m.group(3)
    if re.match(r'^(https?:|data:)', path):
        return m.group(0)
    full = path if os.path.isabs(path) else os.path.join(ROOT, path)
    if not os.path.isfile(full):
        missing.append(path); return m.group(0)
    mime = mimetypes.guess_type(full)[0] or "application/octet-stream"
    b64 = base64.b64encode(open(full, "rb").read()).decode()
    return f'{pre}data:{mime};base64,{b64}{post}'

body = re.sub(r'(<img[^>]*\ssrc=")([^"]+)(")', inline, body)

CSS = """
:root{--bg:#fff;--fg:#1a1a1a;--mut:#5c5c5c;--line:#e0ddd6;--accent:#8a5a2b;--code:#f6f4ef;--th:#f0ede6}
@media print{:root{--line:#bbb}nav.toc{display:none}body{max-width:none}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.65 Charter,Georgia,"Times New Roman",serif;
     -webkit-font-smoothing:antialiased}
.wrap{display:flex;align-items:flex-start;gap:2.5rem;max-width:1400px;margin:0 auto;padding:2.5rem 1.5rem 6rem}
nav.toc{position:sticky;top:2.5rem;flex:0 0 260px;max-height:calc(100vh - 5rem);overflow:auto;
        font:13px/1.5 ui-sans-serif,system-ui,sans-serif;border-right:1px solid var(--line);padding-right:1.2rem}
nav.toc ul{list-style:none;margin:0;padding-left:.85rem}
nav.toc>ul{padding-left:0}
nav.toc a{color:var(--mut);text-decoration:none;display:block;padding:.18rem 0}
nav.toc a:hover{color:var(--accent)}
main{flex:1 1 auto;min-width:0;max-width:52rem}
h1{font-size:2.1rem;line-height:1.2;margin:0 0 .6rem;letter-spacing:-.01em}
h2{font-size:1.45rem;margin:2.8rem 0 .8rem;padding-top:.9rem;border-top:1px solid var(--line);letter-spacing:-.01em}
h3{font-size:1.15rem;margin:1.9rem 0 .5rem}
h4{font-size:1rem;margin:1.4rem 0 .4rem;color:var(--mut)}
p,li{margin:.65rem 0}
a{color:var(--accent)}
hr{border:0;border-top:1px solid var(--line);margin:2rem 0}
blockquote{margin:1rem 0;padding:.1rem 0 .1rem 1rem;border-left:3px solid var(--line);color:var(--mut)}
code{font:.87em/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;background:var(--code);
     padding:.12em .35em;border-radius:3px}
pre{background:var(--code);border:1px solid var(--line);border-radius:6px;padding:.9rem 1rem;overflow-x:auto}
pre code{background:none;padding:0;font-size:.82rem;line-height:1.55}
.tw{overflow-x:auto;margin:1.1rem 0;border:1px solid var(--line);border-radius:6px}
table{border-collapse:collapse;width:100%;font:13px/1.45 ui-sans-serif,system-ui,sans-serif}
th,td{padding:.45rem .7rem;text-align:left;border-bottom:1px solid var(--line);white-space:nowrap}
th{background:var(--th);font-weight:600;position:sticky;top:0}
tr:last-child td{border-bottom:0}
td:not(:first-child),th:not(:first-child){text-align:right;font-variant-numeric:tabular-nums}
img{max-width:100%;height:auto;display:block;margin:1.2rem auto;border:1px solid var(--line);border-radius:4px}
.meta{color:var(--mut);font:13px/1.5 ui-sans-serif,system-ui,sans-serif;margin-bottom:2rem}
"""

html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Charts Without a Map — spatial-wm findings</title>
<style>{CSS}</style></head>
<body><div class="wrap">
<nav class="toc">{toc}</nav>
<main>{body}</main>
</div>
<script>
document.querySelectorAll('main table').forEach(t=>{{
  if(t.parentElement.classList.contains('tw'))return;
  const d=document.createElement('div');d.className='tw';
  t.parentNode.insertBefore(d,t);d.appendChild(t);
}});
</script>
</body></html>"""

open(OUT, "w", encoding="utf-8").write(html)
print(f"wrote {OUT}  {os.path.getsize(OUT)/1e6:.2f} MB")
print("images inlined:", body.count("data:image"))
if missing: print("MISSING:", missing)
