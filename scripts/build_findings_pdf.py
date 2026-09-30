#!/usr/bin/env python3
"""FINDINGS.md -> LaTeX -> PDF via lualatex. Self-contained; no pandoc."""
import os, re, subprocess, sys, shutil

SRC  = "/bigtemp/rnx2bc/spatial-wm/FINDINGS.md"
ROOT = os.path.dirname(SRC)
OUT  = os.path.join(ROOT, "FINDINGS.pdf")
BUILD = sys.argv[1] if len(sys.argv) > 1 else "/tmp/findings_build"

# ---------- inline escaping ----------
SPECIAL = {'\\':r'\textbackslash{}','{':r'\{','}':r'\}','$':r'\$','&':r'\&',
           '#':r'\#','^':r'\textasciicircum{}','_':r'\_','%':r'\%','~':r'\textasciitilde{}'}
UNIMAP = {
 0x2014:r'---',0x2013:r'--',0x00A7:r'\S{}',0x2212:r'\textminus{}',
 0x00D7:r'\texttimes{}',0x00B1:r'\textpm{}',0x2192:r'$\rightarrow$',
 0x00B7:r'\textperiodcentered{}',0x00B2:r'\textsuperscript{2}',
 0x00B3:r'\textsuperscript{3}',0x00B9:r'\textsuperscript{1}',
 0x2265:r'$\geq$',0x2264:r'$\leq$',0x2248:r'$\approx$',0x2261:r'$\equiv$',
 0x2260:r'$\neq$',0x2272:r'$\lesssim$',0x221E:r'$\infty$',0x2026:r'\dots{}',
 0x2194:r'$\leftrightarrow$',0x2190:r'$\leftarrow$',0x2193:r'$\downarrow$',
 0x2191:r'$\uparrow$',0x21D2:r'$\Rightarrow$',0x27F7:r'$\longleftrightarrow$',
 0x2208:r'$\in$',0x2282:r'$\subset$',0x2016:r'$\|$',0x221A:r'$\surd$',
 0x2207:r'$\nabla$',0x2202:r'$\partial$',0x2299:r'$\odot$',0x00F7:r'$\div$',
 0x00B0:r'\textdegree{}',0x26A0:r'\warnsym{}',0x2713:r'\checkmark{}',0x2714:r'\checkmark{}',
 0x2717:r'$\times$',0x2718:r'$\times$',0x2020:r'\dag{}',0x2021:r'\ddag{}',
 0x2032:r"$'$",0x2502:r'|',0x1D40:r'\textsuperscript{T}',0x207B:r'\textsuperscript{-}',
 0x2074:r'\textsuperscript{4}',0x2075:r'\textsuperscript{5}',0x2076:r'\textsuperscript{6}',
 0x2078:r'\textsuperscript{8}',
 0x2080:r'$_0$',0x2081:r'$_1$',0x2082:r'$_2$',0x2083:r'$_3$',0x2085:r'$_5$',0x2089:r'$_9$',
 0x03B1:r'$\alpha$',0x03B2:r'$\beta$',0x03B4:r'$\delta$',0x03B5:r'$\varepsilon$',
 0x03BB:r'$\lambda$',0x03C1:r'$\rho$',0x03C3:r'$\sigma$',0x03C4:r'$\tau$',
 0x03C6:r'$\varphi$',0x0394:r'$\Delta$',0x03A3:r'$\Sigma$',0x03A6:r'$\Phi$',
 0x00B5:r'$\mu$',
 0x00DC:r'\"U',0x00FC:r'\"u',0x00D6:r'\"O',0x00F6:r'\"o',0x00E1:r"\'a",
 0x00E9:r"\'e",0x00ED:r"\'i",0x00F3:r"\'o",0x00C5:r'\AA{}',0x00D8:r'\O{}',
 0x00F8:r'\o{}',0x00C7:r'\c{C}',0x00E7:r'\c{c}',0x0101:r'\=a',0x016B:r'\=u',
 0x0130:r'\.I',0x017C:r'\.z',0x1E28:r'\c{H}',0x0302:'',0x0304:'',
 0x201C:r'``',0x201D:r"''",0x2018:r'`',0x2019:r"'",
}
_OLDUNI = {'−':r'\textminus{}','–':'--','—':'---','…':r'\dots{}','≈':r'\textapprox{}',
       '≤':r'\textleq{}','≥':r'\textgeq{}','×':r'\texttimes{}','±':r'\textpm{}',
       '→':r'\textrightarrow{}','←':r'\textleftarrow{}','⚠':r'\textwarning{}',
       '“':"``",'”':"''",'‘':'`','’':"'",'√':r'\textsurd{}','ρ':r'\textrho{}',
       '²':r'\textsuperscript{2}','³':r'\textsuperscript{3}','·':r'\textperiodcentered{}'}

def esc(s):
    # ASCII double quotes -> proper TeX curly quotes (paired left/right)
    def _q(m):
        return '``' + m.group(1) + "''"
    s = re.sub(r'"([^"\n]{0,400})"', _q, s)
    out=[]
    for ch in s:
        if ch in SPECIAL: out.append(SPECIAL[ch])
        elif ord(ch) in UNIMAP: out.append(UNIMAP[ord(ch)])
        elif ord(ch) > 127:     out.append('')
        else:             out.append(ch)
    return ''.join(out)

def inline(s):
    """Markdown inline -> LaTeX. Code spans first so their contents stay literal."""
    parts=[]; 
    for i,seg in enumerate(re.split(r'(`+)', s)):
        parts.append(seg)
    # handle code spans via placeholder
    codes=[]
    def stash(m):
        codes.append(m.group(2)); return f"\x00{len(codes)-1}\x00"
    s = re.sub(r'(`+)(.+?)\1', stash, s, flags=re.S)
    # links
    s = re.sub(r'!\[[^\]]*\]\([^)]*\)', '', s)
    s = re.sub(r'\[([^\]]*)\]\(([^)]*)\)', lambda m: m.group(1), s)
    s = esc(s)
    s = re.sub(r'\*\*\*(.+?)\*\*\*', r'\\textbf{\\emph{\1}}', s, flags=re.S)
    s = re.sub(r'\*\*(.+?)\*\*',     r'\\textbf{\1}',         s, flags=re.S)
    s = re.sub(r'(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)', r'\\emph{\1}', s, flags=re.S)
    def unstash(m):
        c = codes[int(m.group(1))]
        # pdflatex: \lstinline cannot take non-ASCII; escape through UNIMAP instead.
        body = esc(c).replace('-', r'\babelhyphen{nobreak}' if False else '-')
        return r'\texttt{' + body + r'}\allowbreak{}'
    return re.sub(r'\x00(\d+)\x00', unstash, s)

# ---------- table ----------
def is_sep(l):
    t=l.strip()
    return t.startswith('|') and set(t.replace('|','').replace(' ',''))<=set('-:') and '-' in t

def cells(l): return [c.strip() for c in l.strip().strip('|').split('|')]

def aligns(sep):
    out=[]
    for c in cells(sep):
        if c.startswith(':') and c.endswith(':'): out.append('c')
        elif c.endswith(':'): out.append('r')
        else: out.append('l')
    return out

def emit_table(hdr, sep, rows):
    al = aligns(sep); n = len(al)
    body = [hdr]+rows
    w = [0]*n
    for r in body:
        cs = cells(r)
        for k in range(n):
            if k < len(cs): w[k] = max(w[k], len(cs[k]))
    total = sum(w)
    prose = total > 120 or max(w) > 60
    landscape = (not prose and n >= 9) or total > 400

    if prose:
        # proportional paragraph columns summing to the text width
        frac = [max(0.06, wi/total) for wi in w]
        s = sum(frac); frac = [f/s for f in frac]
        spec = ''.join(
            f'>{{\\raggedright\\arraybackslash}}p{{{f:.3f}\\linewidth}}' if i==0 or w[i]>40
            else f'>{{\\raggedright\\arraybackslash}}p{{{f:.3f}\\linewidth}}'
            for i,f in enumerate(frac))
        # subtract inter-column padding
        spec = spec.replace('\\linewidth', '\\tblwidth')
    else:
        spec = ''.join('r' if a=='r' else ('c' if a=='c' else 'l') for a in al)

    L=[]
    env = 'longtable'
    if landscape: L.append(r'\begin{landscape}')
    L.append(r'{\tablefont')
    L.append(f'\\begin{{{env}}}{{{spec}}}')
    L.append(r'\toprule')
    L.append(' & '.join(r'\thh{'+inline(c)+'}' for c in cells(hdr)[:n]) + r' \\')
    L.append(r'\midrule\endfirsthead')
    L.append(r'\toprule')
    L.append(' & '.join(r'\thh{'+inline(c)+'}' for c in cells(hdr)[:n]) + r' \\')
    L.append(r'\midrule\endhead')
    L.append(r'\bottomrule\endfoot')
    L.append(r'\bottomrule\endlastfoot')
    for r in rows:
        cs = cells(r)
        cs += ['']*(n-len(cs))
        L.append(' & '.join(inline(c) for c in cs[:n]) + r' \\')
    L.append(f'\\end{{{env}}}')
    L.append('}')
    if landscape: L.append(r'\end{landscape}')
    return L

# ---------- main convert ----------
def convert(md):
    lines = md.split('\n'); out=[]; i=0; n=len(lines)
    while i < n:
        l = lines[i]
        # html comment
        if l.lstrip().startswith('<!--'):
            while i<n and '-->' not in lines[i]: i+=1
            i+=1; continue
        # fenced code
        m = re.match(r'^\s*```', l)
        if m:
            i+=1; buf=[]
            while i<n and not re.match(r'^\s*```', lines[i]): buf.append(lines[i]); i+=1
            i+=1
            out.append(r'\begin{lstlisting}'); out += buf; out.append(r'\end{lstlisting}')
            continue
        # table
        if l.strip().startswith('|') and i+1<n and is_sep(lines[i+1]):
            hdr, sep = l, lines[i+1]; i+=2; rows=[]
            while i<n and lines[i].strip().startswith('|'): rows.append(lines[i]); i+=1
            out += emit_table(hdr, sep, rows); continue
        # image
        mi = re.match(r'^\s*!\[([^\]]*)\]\(([^)]+)\)', l)
        if mi:
            p = mi.group(2)
            full = p if os.path.isabs(p) else os.path.join(ROOT,p)
            if os.path.isfile(full):
                out.append(r'\begin{center}\includegraphics[width=.92\linewidth,'
                           r'height=.42\textheight,keepaspectratio]{'+full+'}\end{center}')
            i+=1; continue
        # heading
        mh = re.match(r'^(#{1,6})\s+(.*)$', l)
        if mh:
            lvl=len(mh.group(1)); txt=inline(mh.group(2).rstrip('#').strip())
            cmd={1:'section',2:'section',3:'subsection',4:'subsubsection',
                 5:'paragraph',6:'paragraph'}[lvl]
            if lvl > 1:   # H1 is the doc title; we print our own banner
                out.append('\\'+cmd+'*{'+txt+'}\n\\addcontentsline{toc}{'
                           +('section' if lvl==2 else 'subsection')+'}{'+txt+'}')
            i+=1; continue
        # hr
        if re.match(r'^\s*([-*_])\s*(\1\s*){2,}$', l):
            out.append(r'\vspace{.5em}\hrule\vspace{.5em}'); i+=1; continue
        # blockquote
        if l.lstrip().startswith('>'):
            buf=[]
            while i<n and lines[i].lstrip().startswith('>'):
                buf.append(re.sub(r'^\s*>\s?','',lines[i])); i+=1
            out.append(r'\begin{quoteblock}'); out.append(inline(' '.join(buf)))
            out.append(r'\end{quoteblock}'); continue
        # lists
        ml = re.match(r'^(\s*)([-*+]|\d+[.)])\s+(.*)$', l)
        if ml:
            env = 'itemize' if ml.group(2) in '-*+' else 'enumerate'
            out.append(f'\\begin{{{env}}}')
            base = len(ml.group(1))
            while i<n:
                m2 = re.match(r'^(\s*)([-*+]|\d+[.)])\s+(.*)$', lines[i])
                if not m2: 
                    if lines[i].strip()=='' : break
                    if re.match(r'^\s*(#{1,6}\s|\||```)', lines[i]): break
                    out.append(' '+inline(lines[i].strip())); i+=1; continue
                out.append(r'\item ' + inline(m2.group(3))); i+=1
            out.append(f'\\end{{{env}}}')
            continue
        # blank
        if l.strip()=='':
            out.append(''); i+=1; continue
        # paragraph
        buf=[l]; i+=1
        while i<n and lines[i].strip()!='' and not re.match(
                r'^\s*(#{1,6}\s|\||```|>|[-*+]\s|\d+[.)]\s|!\[)', lines[i]):
            buf.append(lines[i]); i+=1
        out.append(inline(' '.join(x.strip() for x in buf)))
    return '\n'.join(out)

PREAMBLE = r"""
\documentclass[10pt]{article}
\usepackage[a4paper,margin=18mm,includefoot]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{tgpagella,tgheros,tgcursor}
\usepackage{amssymb,amsmath}
\newcommand{\warnsym}{\ensuremath{\triangle}\kern-0.62em\raisebox{0.12ex}{\scriptsize\textbf{!}}}
\usepackage{longtable,booktabs,array,ragged2e,graphicx,xcolor}
\usepackage{pdflscape}
\usepackage{listings}
\usepackage{textcomp}
\usepackage[hidelinks,bookmarksnumbered=false]{hyperref}
\usepackage{fancyhdr}
\usepackage{microtype}
\definecolor{acc}{HTML}{8A5A2B}
\definecolor{rule}{HTML}{CFC9BC}
\definecolor{codebg}{HTML}{F6F4EF}
\newlength{\tblwidth}\setlength{\tblwidth}{\linewidth}
\newcommand{\tablefont}{\sffamily\footnotesize}
\newcommand{\thh}[1]{\textbf{#1}}
\setlength{\LTpre}{.8em}\setlength{\LTpost}{1em}
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.18}
\lstset{basicstyle=\ttfamily\scriptsize,backgroundcolor=\color{codebg},
  breaklines=true,frame=single,rulecolor=\color{rule},framesep=4pt,
  columns=fullflexible,keepspaces=true,upquote=true}
\newenvironment{quoteblock}
  {\begin{list}{}{\leftmargin=1.2em\rightmargin=0pt}\item[]\itshape\color{black!70}}
  {\end{list}}
\pagestyle{fancy}\fancyhf{}
\renewcommand{\headrulewidth}{0.4pt}
\fancyhead[L]{\sffamily\scriptsize\color{black!55}Charts Without a Map}
\fancyfoot[C]{\sffamily\scriptsize\thepage}
\usepackage{titlesec}
\titleformat{\section}{\sffamily\large\bfseries\color{acc}}{}{0pt}{}
  [\vspace{-.4em}{\color{rule}\rule{\linewidth}{0.4pt}}]
\titleformat{\subsection}{\sffamily\normalsize\bfseries}{}{0pt}{}
\titleformat{\subsubsection}{\sffamily\small\bfseries\color{black!65}}{}{0pt}{}
\titlespacing*{\section}{0pt}{1.6em}{0.6em}
\setcounter{secnumdepth}{0}\setcounter{tocdepth}{1}
\hyphenpenalty=1200 \tolerance=2500 \emergencystretch=3em
\raggedbottom
\begin{document}
"""

def main():
    os.makedirs(BUILD, exist_ok=True)
    md = open(SRC, encoding='utf-8').read()
    body = convert(md)
    tex = PREAMBLE + r"""
\thispagestyle{empty}
{\sffamily\Huge\bfseries\color{acc} Charts Without a Map\par}
\vspace{.4em}
{\sffamily\small\color{black!60} spatial-wm --- canonical findings record\hfill\today\par}
\vspace{.3em}{\color{rule}\rule{\linewidth}{1pt}}
\vspace{1em}
{\sffamily\small\tableofcontents}
\thispagestyle{empty}
\clearpage
""" + body + "\n\\end{document}\n"
    texp = os.path.join(BUILD, "findings.tex")
    open(texp, "w", encoding="utf-8").write(tex)
    print(f"tex: {len(tex)/1e6:.2f} MB -> {texp}")
    env = dict(os.environ, max_print_line="1000")
    for p in (1,2,3):
        r = subprocess.run(["pdflatex","-interaction=nonstopmode","-halt-on-error",
                            "-file-line-error","findings.tex"],
                           cwd=BUILD, capture_output=True, text=True, env=env,
                           errors="replace")
        print(f"pass {p}: rc={r.returncode}")
        if r.returncode != 0:
            errs=[l for l in r.stdout.split('\n') if re.search(r'^\S+\.tex:\d+:|^! ', l)]
            print('\n'.join(errs[:25])); sys.exit(1)
    shutil.copy(os.path.join(BUILD,"findings.pdf"), OUT)
    print("PDF:", OUT, f"{os.path.getsize(OUT)/1e6:.2f} MB")

main()
