#!/usr/bin/env python3
"""
Render FINDINGS.md into the self-contained HTML mirror published as an Artifact.

  python3 scripts/build_artifact.py --out runs/aug21/findings.html

The published mirror had gone stale at §17 and its source HTML was lost with an earlier
session's scratchpad, so this script *is* the source from here on: rerun it and republish
to the same artifact URL whenever FINDINGS.md changes.

Two things it does that a plain markdown conversion would not:

  * **The bracketed tag on each section heading becomes a status chip.** `[REFUTED]`,
    `[KEY RESULT]`, `[CORRECTIONS]` and the rest are already load-bearing in the document
    — they say what kind of claim the section is making — so they are lifted out of the
    heading text and colour-coded rather than left as punctuation.
  * **Every referenced figure is inlined as a data URI.** The artifact CSP blocks external
    hosts, and the figures live on a filesystem the page will never see.

Design plan, recorded so a later pass does not silently drift from it:

  Colour   Drawn from the subject's own vernacular -- a bathymetric survey chart, since
           the document is about sea crossings, straits and where a route can and cannot
           go. Cool paper ground (#EFF3F4) rather than neutral grey, deep slate ink
           (#15242B), a chart-line teal accent (#0E7C86), and three semantic hues that
           encode the document's own section tags: sea-green for results that stand,
           iron-red for retractions and null results, ochre for caveats and open
           questions. The dark theme re-grounds on #0C1418 with the accent lifted to
           #4FBFC6 so it holds on both grounds.
  Type     Instrument Serif for the masthead and rail wordmark -- a high-contrast face
           with the look of an engraved instrument plate, used once and large; IBM Plex
           Sans for body and headings, which is engineering-document vernacular rather
           than the default grotesque; IBM Plex Mono for chips, section tags and every
           table cell, with tabular numerals, because more than half this document is
           numbers in columns.
  Layout   A sticky section rail on the left (121 entries -- the document is 26 sections
           deep and unnavigable without it) against a single 68ch measure for prose.
           Tables and figures break the measure and scroll inside their own containers,
           so the body never scrolls sideways. Section tags become chips because they
           already carry information -- what kind of claim the section makes -- rather
           than decoration.
"""
from __future__ import annotations
import argparse, base64, html, mimetypes, re, sys
from pathlib import Path

import mistune

ROOT = Path(__file__).resolve().parents[1]

# tag -> chip class. The families are the document's own: a result that stands, a result
# that was withdrawn, a piece of method, a piece of scaffolding.
CHIP = {
    "KEY RESULT": "good", "CONFIRMED": "good", "SUMMARY": "good",
    "GATE · KEY RESULT": "good", "METHOD · KEY RESULT": "good",
    "REFUTED": "bad", "REFUTED MECHANISM": "bad", "NULL RESULT": "bad",
    "EXCLUDED": "bad", "CORRECTIONS": "bad", "CAVEAT": "warn",
    "OPEN": "warn", "IN PROGRESS": "warn", "REFRAMING": "warn",
}
TAG_RE = re.compile(r"\s*\[([A-Z][A-Z ·]*[A-Z])\]\s*$")


def slug(t):
    s = re.sub(r"[^a-z0-9]+", "-", t.lower()).strip("-")
    return s[:60] or "s"


class Renderer(mistune.HTMLRenderer):
    def __init__(self, base: Path):
        super().__init__(escape=False)
        self.base = base
        self.toc = []

    def heading(self, text, level, **attrs):
        chip = ""
        m = TAG_RE.search(text)
        if m:
            tag = m.group(1)
            text = text[:m.start()]
            chip = (f'<span class="chip {CHIP.get(tag, "plain")}">'
                    f'{html.escape(tag)}</span>')
        plain = re.sub(r"<[^>]+>", "", text).strip()
        sid = slug(plain)
        if level <= 3:
            self.toc.append((level, plain, sid))
        return (f'<h{level} id="{sid}"><a class="anchor" href="#{sid}"'
                f' aria-label="link to this section">#</a>{text}{chip}</h{level}>\n')

    def image(self, text, url, title=None):
        p = (self.base / url) if not url.startswith(("http", "data:")) else None
        if p is not None and p.exists():
            mime = mimetypes.guess_type(p.name)[0] or "image/png"
            url = (f"data:{mime};base64,"
                   + base64.b64encode(p.read_bytes()).decode())
        else:
            print(f"  !! figure missing, left as text: {url}", file=sys.stderr)
            return f'<p class="missing-fig">[figure unavailable: {html.escape(url)}]</p>'
        cap = f'<figcaption>{text}</figcaption>' if text else ""
        return f'<figure><img src="{url}" alt="{html.escape(text)}">{cap}</figure>'

    def table(self, text):
        return f'<div class="tw"><table>{text}</table></div>\n'


CSS = """
:root{
  --ground:#EFF3F4; --surface:#FFFFFF; --sunk:#E4EBED;
  --ink:#15242B; --ink2:#4E656F; --ink3:#7A929C;
  --accent:#0E7C86; --accent-soft:#DCEEEF;
  --warn:#8A5A00; --warn-soft:#F6EBD6;
  --bad:#A5393B; --bad-soft:#F6E2E2;
  --good:#0E6B57; --good-soft:#DCEFE9;
  --rule:#CBD8DD; --rule-soft:#DFE8EB;
  --shadow:0 1px 2px rgba(21,36,43,.06),0 8px 24px -12px rgba(21,36,43,.18);
}
@media (prefers-color-scheme:dark){
  :root:not([data-theme="light"]){
    --ground:#0C1418; --surface:#111D22; --sunk:#0A1216;
    --ink:#DAE6EA; --ink2:#9DB2BB; --ink3:#6E858F;
    --accent:#4FBFC6; --accent-soft:#0E2E33;
    --warn:#D69B2E; --warn-soft:#2E2413;
    --bad:#E0797B; --bad-soft:#331A1B;
    --good:#4FBE9F; --good-soft:#0D2A24;
    --rule:#22343C; --rule-soft:#1A2A31;
    --shadow:0 1px 2px rgba(0,0,0,.4),0 8px 24px -12px rgba(0,0,0,.6);
  }
}
:root[data-theme="dark"]{
  --ground:#0C1418; --surface:#111D22; --sunk:#0A1216;
  --ink:#DAE6EA; --ink2:#9DB2BB; --ink3:#6E858F;
  --accent:#4FBFC6; --accent-soft:#0E2E33;
  --warn:#D69B2E; --warn-soft:#2E2413;
  --bad:#E0797B; --bad-soft:#331A1B;
  --good:#4FBE9F; --good-soft:#0D2A24;
  --rule:#22343C; --rule-soft:#1A2A31;
  --shadow:0 1px 2px rgba(0,0,0,.4),0 8px 24px -12px rgba(0,0,0,.6);
}
*{box-sizing:border-box}
body{
  margin:0; background:var(--ground); color:var(--ink);
  font-family:"IBM Plex Sans",ui-sans-serif,system-ui,sans-serif;
  font-size:16px; line-height:1.62;
  -webkit-font-smoothing:antialiased;
}
.wrap{display:grid; grid-template-columns:clamp(210px,20vw,272px) minmax(0,1fr);
      gap:0; align-items:start; max-width:1400px; margin:0 auto}
/* ---- rail ---- */
.rail{position:sticky; top:0; height:100vh; overflow-y:auto; padding:2.4rem 1.1rem 3rem 1.6rem;
      border-right:1px solid var(--rule); background:var(--ground)}
.rail .mark{font-family:"Instrument Serif",Georgia,serif; font-size:1.42rem; line-height:1.15;
      letter-spacing:.01em; margin:0 0 .15rem}
.rail .sub{font-family:"IBM Plex Mono",ui-monospace,monospace; font-size:.66rem;
      letter-spacing:.14em; text-transform:uppercase; color:var(--ink3); margin:0 0 1.6rem}
.rail ol{list-style:none; margin:0; padding:0; display:flex; flex-direction:column; gap:.1rem}
.rail a{display:block; padding:.2rem .45rem; border-radius:3px; text-decoration:none;
      color:var(--ink2); font-size:.795rem; line-height:1.32; border-left:2px solid transparent}
.rail a:hover{background:var(--sunk); color:var(--ink)}
.rail a.lv3{padding-left:1.15rem; font-size:.735rem; color:var(--ink3)}
.rail a.on{color:var(--accent); border-left-color:var(--accent); background:var(--accent-soft)}
.rail a:focus-visible,main a:focus-visible{outline:2px solid var(--accent); outline-offset:2px}
/* ---- page ---- */
main{padding:2.4rem clamp(1.1rem,3.4vw,3.4rem) 8rem; min-width:0}
.masthead{border-bottom:1px solid var(--rule); padding-bottom:1.6rem; margin-bottom:2.4rem}
.masthead h1{font-family:"Instrument Serif",Georgia,serif; font-weight:400;
      font-size:clamp(2.4rem,5.2vw,3.9rem); line-height:1.02; margin:0 0 .5rem;
      letter-spacing:-.012em; text-wrap:balance}
.masthead p{margin:0; color:var(--ink2); max-width:64ch}
.meta{font-family:"IBM Plex Mono",ui-monospace,monospace; font-size:.68rem;
      letter-spacing:.13em; text-transform:uppercase; color:var(--ink3); margin-bottom:.7rem}
main>*{max-width:68ch}
main>.tw,main>figure,main>hr{max-width:100%}
h2,h3,h4{font-family:"IBM Plex Sans",ui-sans-serif,sans-serif; text-wrap:balance;
      line-height:1.22; scroll-margin-top:1.2rem; position:relative}
h2{font-size:1.5rem; font-weight:600; letter-spacing:-.011em;
   margin:3.4rem 0 1rem; padding-top:1.5rem; border-top:1px solid var(--rule)}
h3{font-size:1.11rem; font-weight:600; margin:2.2rem 0 .6rem; color:var(--ink)}
h4{font-size:.95rem; font-weight:600; margin:1.5rem 0 .4rem; color:var(--ink2)}
.anchor{position:absolute; left:-1.05rem; color:var(--rule); text-decoration:none;
      opacity:0; font-weight:400}
h2:hover .anchor,h3:hover .anchor,h4:hover .anchor{opacity:1}
p{margin:0 0 1.05rem}
a{color:var(--accent); text-underline-offset:2px; text-decoration-thickness:1px}
strong{font-weight:600; color:var(--ink)}
ul,ol{margin:0 0 1.05rem; padding-left:1.25rem}
li{margin:.28rem 0}
hr{border:0; border-top:1px solid var(--rule); margin:2.6rem 0}
blockquote{margin:1.2rem 0; padding:.15rem 0 .15rem 1.05rem;
      border-left:2px solid var(--accent); color:var(--ink2)}
code{font-family:"IBM Plex Mono",ui-monospace,monospace; font-size:.845em;
      background:var(--sunk); padding:.1em .34em; border-radius:3px;
      border:1px solid var(--rule-soft)}
pre{background:var(--sunk); border:1px solid var(--rule); border-radius:5px;
      padding:.9rem 1rem; overflow-x:auto; margin:0 0 1.2rem; max-width:100%}
pre code{background:none; border:0; padding:0; font-size:.8rem; line-height:1.55}
/* ---- tables ---- */
.tw{overflow-x:auto; margin:0 0 1.5rem; border:1px solid var(--rule);
      border-radius:5px; background:var(--surface); box-shadow:var(--shadow)}
table{border-collapse:collapse; width:100%; font-size:.815rem;
      font-variant-numeric:tabular-nums}
th,td{padding:.42rem .72rem; text-align:left; border-bottom:1px solid var(--rule-soft);
      white-space:nowrap; vertical-align:top}
thead th{background:var(--sunk); font-weight:600; font-size:.7rem; letter-spacing:.05em;
      text-transform:uppercase; color:var(--ink2); position:sticky; top:0;
      border-bottom:1px solid var(--rule)}
tbody tr:last-child td{border-bottom:0}
tbody tr:hover td{background:var(--sunk)}
td code{font-size:.78em; white-space:nowrap}
/* ---- chips ---- */
.chip{display:inline-block; margin-left:.55rem; vertical-align:.16em;
      font-family:"IBM Plex Mono",ui-monospace,monospace; font-size:.6rem;
      letter-spacing:.1em; text-transform:uppercase; font-weight:500;
      padding:.2rem .46rem; border-radius:3px; white-space:nowrap;
      background:var(--sunk); color:var(--ink2); border:1px solid var(--rule)}
.chip.good{background:var(--good-soft); color:var(--good); border-color:transparent}
.chip.bad{background:var(--bad-soft); color:var(--bad); border-color:transparent}
.chip.warn{background:var(--warn-soft); color:var(--warn); border-color:transparent}
/* ---- figures ---- */
figure{margin:1.6rem 0 2rem; max-width:100%}
figure img{width:100%; height:auto; display:block; border:1px solid var(--rule);
      border-radius:5px; background:var(--surface)}
figcaption{font-size:.775rem; color:var(--ink3); margin-top:.5rem; max-width:68ch}
.missing-fig{font-family:"IBM Plex Mono",ui-monospace,monospace; font-size:.75rem;
      color:var(--ink3)}
@media (max-width:900px){
  .wrap{grid-template-columns:1fr}
  .rail{position:static; height:auto; border-right:0; border-bottom:1px solid var(--rule);
        max-height:none; padding-bottom:1.6rem}
  .rail ol{display:grid; grid-template-columns:repeat(auto-fill,minmax(170px,1fr)); gap:.05rem}
  .rail a.lv3{display:none}
}
@media (prefers-reduced-motion:reduce){*{animation:none!important; transition:none!important}}
"""

JS = """
(function(){
  var links=[].slice.call(document.querySelectorAll('.rail a'));
  var map={}; links.forEach(function(a){map[a.getAttribute('href').slice(1)]=a;});
  var heads=[].slice.call(document.querySelectorAll('main h2[id],main h3[id]'));
  if(!heads.length) return;
  var cur=null;
  function upd(){
    var y=window.scrollY+120, best=heads[0];
    for(var i=0;i<heads.length;i++){ if(heads[i].offsetTop<=y) best=heads[i]; else break; }
    var a=map[best.id];
    if(a&&a!==cur){ if(cur)cur.classList.remove('on'); a.classList.add('on'); cur=a; }
  }
  var t=null;
  window.addEventListener('scroll',function(){ if(t)return;
    t=requestAnimationFrame(function(){t=null;upd();}); },{passive:true});
  upd();
})();
"""


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", default=str(ROOT/"FINDINGS.md"))
    p.add_argument("--out", default=str(ROOT/"runs"/"aug21"/"findings.html"))
    a = p.parse_args(argv)

    md_text = Path(a.src).read_text()
    # the H1 and its standfirst become the masthead rather than body copy
    lines = md_text.split("\n")
    h1 = next((l[2:].strip() for l in lines if l.startswith("# ")), "Findings")
    i = lines.index("# " + h1)
    lead, j = [], i + 1
    while j < len(lines) and not lines[j].startswith("## "):
        lead.append(lines[j]); j += 1
    body_md = "\n".join(lines[j:])
    lead_md = "\n".join(lead).strip()

    rend = Renderer(ROOT)
    md = mistune.create_markdown(renderer=rend,
                                 plugins=["table", "strikethrough", "url"])
    body = md(body_md)
    lead_html = mistune.create_markdown(
        renderer=Renderer(ROOT), plugins=["table", "strikethrough"])(lead_md)

    toc = "\n".join(
        f'<li><a class="lv{lv}" href="#{sid}">{html.escape(t)}</a></li>'
        for lv, t, sid in rend.toc if lv <= 3)

    out = f"""<title>{html.escape(h1)}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Instrument+Serif&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>{CSS}</style>
<div class="wrap">
  <nav class="rail" aria-label="Sections">
    <p class="mark">{html.escape(h1)}</p>
    <p class="sub">findings record</p>
    <ol>{toc}</ol>
  </nav>
  <main>
    <header class="masthead">
      <p class="meta">spatial world models &middot; corpus design</p>
      <h1>{html.escape(h1)}</h1>
      {lead_html}
    </header>
    {body}
  </main>
</div>
<script>{JS}</script>
"""
    Path(a.out).write_text(out)
    kb = Path(a.out).stat().st_size / 1024
    print(f"wrote {a.out}  {kb:,.0f} KiB  ({len(rend.toc)} nav entries)")
    if kb > 15000:
        print("  !! over the 16 MB artifact cap")
    return 0


if __name__ == "__main__":
    sys.exit(main())
