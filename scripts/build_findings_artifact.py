#!/usr/bin/env python3
"""FINDINGS.md -> artifact HTML, reusing the published design system."""
import base64, mimetypes, os, re, markdown

SRC="/bigtemp/rnx2bc/spatial-wm/FINDINGS.md"
ROOT=os.path.dirname(SRC)
HEAD="/tmp/claude-7944845/-bigtemp-rnx2bc/cc0f4621-1eab-4d8d-9bf7-bd5527580e36/scratchpad/design_head.html"
OUT="/tmp/claude-7944845/-bigtemp-rnx2bc/cc0f4621-1eab-4d8d-9bf7-bd5527580e36/scratchpad/findings_artifact.html"

text=open(SRC,encoding="utf-8").read()
text=re.sub(r'<!--.*?-->','',text,flags=re.S)          # drop the header comment
m=re.search(r'^# (.+)$',text,re.M); title=m.group(1).strip() if m else "Findings"
# lede = paragraphs between H1 and first H2
after=text[m.end():] if m else text
lede=after[:after.find('\n## ')].strip()
body_md=after[after.find('\n## '):]

md=markdown.Markdown(extensions=["tables","fenced_code","toc","attr_list","sane_lists","footnotes"],
    extension_configs={"toc":{"permalink":False,"toc_depth":"2-3"}})
lede_html=markdown.markdown(lede,extensions=["tables"])
body=md.convert(body_md)

# --- chips: turn trailing [TAG · TAG] in headings into chip spans ---
CHIP={"KEY RESULT":"good","CONFIRMED":"good","SUMMARY":"good","PASS":"good",
      "NULL RESULT":"bad","REFUTED":"bad","RETRACTED":"bad","CORRECTIONS":"bad",
      "CAVEAT":"warn","RESTATED":"warn","SCOPE":"warn","OPEN":"warn"}
def chipify(mm):
    lvl,attrs,inner=mm.group(1),mm.group(2),mm.group(3)
    t=re.search(r'\[([A-Z0-9 ·\-·/,&;]+)\]\s*$',inner)
    if not t: return mm.group(0)
    tags=[x.strip() for x in re.split(r'[··]',t.group(1)) if x.strip()]
    inner=inner[:t.start()].rstrip()
    sp=''.join(f'<span class="chip {CHIP.get(tg.upper(),"plain")}">{tg}</span>' for tg in tags)
    return f'<h{lvl}{attrs}>{inner}{sp}</h{lvl}>'
body=re.sub(r'<h([23])([^>]*)>(.*?)</h\1>',chipify,body,flags=re.S)

# --- anchors ---
body=re.sub(r'<h([234]) id="([^"]+)">',
  lambda x:f'<h{x.group(1)} id="{x.group(2)}">'
           f'<a class="anchor" href="#{x.group(2)}" aria-label="link to this section">#</a>',body)

# --- tables in scroll wrappers ---
body=body.replace('<table>','<div class="tw"><table>').replace('</table>','</table></div>')

# --- inline images as base64, wrapped in <figure> ---
def img(mm):
    pre,path,post=mm.group(1),mm.group(2),mm.group(3)
    if re.match(r'^(https?:|data:)',path): return mm.group(0)
    full=path if os.path.isabs(path) else os.path.join(ROOT,path)
    if not os.path.isfile(full): return mm.group(0)
    mime=mimetypes.guess_type(full)[0] or "application/octet-stream"
    b64=base64.b64encode(open(full,'rb').read()).decode()
    return f'{pre}data:{mime};base64,{b64}{post}'
body=re.sub(r'(<img[^>]*\ssrc=")([^"]+)(")',img,body)
body=re.sub(r'<p>(<img[^>]+>)</p>',r'<figure>\1</figure>',body)

# --- rail from the TOC, stripping chip markup out of link text ---
def rail(tocdiv):
    items=[]
    for lvl,href,txt in re.findall(r'<li><a href="#([^"]+)">(?P<d>)(.*?)</a>',tocdiv):
        pass
    # simpler: walk the toc html
    for mm in re.finditer(r'<a href="#([^"]+)">(.*?)</a>',tocdiv,re.S):
        href,txt=mm.group(1),re.sub(r'<[^>]+>','',mm.group(2))
        txt=re.sub(r'\s*\[[A-Z0-9 ·\-/,&;]+\]\s*$','',txt).strip()
        items.append((href,txt))
    return items

toc_items=rail(md.toc)
# level: §N headings are lv2, others lv3
rail_html=[]
for href,txt in toc_items:
    lv='lv2' if re.match(r'^§?\d+\s*—',txt) or txt.startswith('§') else 'lv3'
    rail_html.append(f'<li><a class="{lv}" href="#{href}">{txt}</a></li>')
rail_html='<ol>'+'\n'.join(rail_html)+'</ol>'

head=open(HEAD,encoding="utf-8").read()
status=re.search(r'^(corpus .+?)$',lede,re.M)
html=f"""<title>{title}</title>
{head}
<div class="wrap">
  <nav class="rail" aria-label="Sections">
    <p class="mark">{title}</p>
    <p class="sub">findings record</p>
    {rail_html}
  </nav>
  <main>
    <header class="masthead">
      <p class="meta">spatial world models &middot; corpus design</p>
      <h1>{title}</h1>
      {lede_html}
    </header>
{body}
  </main>
</div>
<script>
// highlight the rail entry for the section in view
const links=[...document.querySelectorAll('.rail a')];
const byId=new Map(links.map(a=>[a.getAttribute('href').slice(1),a]));
const obs=new IntersectionObserver(es=>{{
  es.forEach(e=>{{
    if(!e.isIntersecting) return;
    links.forEach(a=>a.classList.remove('on'));
    const a=byId.get(e.target.id); if(a){{a.classList.add('on');
      a.scrollIntoView({{block:'nearest'}});}}
  }});
}},{{rootMargin:'0px 0px -80% 0px',threshold:0}});
document.querySelectorAll('main h2[id],main h3[id]').forEach(h=>obs.observe(h));
</script>"""
open(OUT,"w",encoding="utf-8").write(html)
print(f"wrote {OUT}  {os.path.getsize(OUT)/1e6:.2f} MB")
print("rail entries:",len(toc_items),"| images:",html.count('data:image'),
      "| tables:",html.count('<table>'))
