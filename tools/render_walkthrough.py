# -*- coding: utf-8 -*-
"""Render thesis_code_walkthrough_QA.md to a self-contained, mobile-friendly HTML page.

The maths is converted to MathML at build time, so the page needs no scripts and no
network to display it; the SVG figures are inlined as data URIs. The result is one
file that reads correctly in a phone browser and works offline.

    pip install markdown latex2mathml
    python tools/render_walkthrough.py                       # -> thesis_code_walkthrough_QA.html
    python tools/render_walkthrough.py out.html --frag       # page content only

--frag drops the <!doctype>/<html>/<head>/<body> skeleton, for hosts that supply it.
"""
import base64, io, os, re, sys
import markdown
import latex2mathml.converter as L2M

ROOT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC   = os.path.join(ROOT, 'thesis_code_walkthrough_QA.md')
FIGS  = os.path.join(ROOT, 'figures')
_args = [a for a in sys.argv[1:] if not a.startswith('--')]
OUT   = _args[0] if _args else os.path.join(ROOT, 'thesis_code_walkthrough_QA.html')

text = io.open(SRC, encoding='utf-8').read()

# ---------------------------------------------------------------- 1. figures
def embed_img(m):
    alt, path = m.group(1), m.group(2)
    fn = os.path.join(FIGS, os.path.basename(path))
    if not os.path.exists(fn):
        return m.group(0)
    raw = io.open(fn, 'rb').read()
    b64 = base64.b64encode(raw).decode('ascii')
    esc = alt.replace('&', '&amp;').replace('"', '&quot;').replace('<', '&lt;')
    # the alt text doubles as the caption, but it is long, so it stays folded away
    return ('<figure><img alt="%s" src="data:image/svg+xml;base64,%s">'
            '<figcaption><details><summary>figure description</summary>%s'
            '</details></figcaption></figure>' % (esc, b64, esc))

# alt text may itself contain balanced brackets, e.g. "the samples x-tilde_i[n]"
text = re.sub(r'!\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\(([^)]+\.svg)\)', embed_img, text)

# ------------------------------------------------- 2. protect math from MD
store = []
def stash(tex, block=False):
    store.append((tex, block))
    return '\x00MATH%d\x00' % (len(store) - 1)

# pull fenced code blocks out of the way, so no math rule can touch them
fences = []
def keep_fence(m):
    fences.append(m.group(0))
    return '\x02F%d\x02' % (len(fences) - 1)
text = re.sub(r'^```.*?^```', keep_fence, text, flags=re.S | re.M)

# display math first, including the form with the $$ delimiters on their own lines
text = re.sub(r'\$\$(.+?)\$\$', lambda m: stash(m.group(1), True), text, flags=re.S)

# protect inline `code` spans so no $ inside them is mistaken for math
code_spans = []
def keep_code(m):
    code_spans.append(m.group(0))
    return '\x01C%d\x01' % (len(code_spans) - 1)
text = re.sub(r'`[^`\n]*`', keep_code, text)

# inline math: may wrap onto the next source line (the doc is hard-wrapped),
# but never across a blank line
text = re.sub(r'(?<!\$)\$(?!\s)((?:[^$\n]|\n(?!\s*\n))+?)(?<!\s)\$(?!\$)',
              lambda m: stash(m.group(1)), text)

text = re.sub(r'\x01C(\d+)\x01', lambda m: code_spans[int(m.group(1))], text)
text = re.sub(r'\x02F(\d+)\x02', lambda m: fences[int(m.group(1))], text)

# ---------------------------------------------------------------- 3. markdown
md = markdown.Markdown(extensions=['tables', 'fenced_code', 'toc', 'sane_lists',
                                   'md_in_html', 'attr_list'],
                       extension_configs={'toc': {'toc_depth': '2-3'}})
body = md.convert(text)
toc  = md.toc

# restore math, converted to MathML so the page needs no scripts to render it
fails = []
def unstash(m):
    tex, block = store[int(m.group(1))]
    try:
        ml = L2M.convert(tex, display='block' if block else 'inline')
    except Exception as ex:                       # keep the source visible if it ever fails
        fails.append((tex[:60], str(ex)[:60]))
        esc = tex.replace('&', '&amp;').replace('<', '&lt;')
        return '<code class="mathfail">%s</code>' % esc
    if block:
        return '<div class="mb">%s</div>' % ml
    return ml
body = re.sub(r'\x00MATH(\d+)\x00', unstash, body)

CSS = """
/* neutrals carry a slight blue bias, toward the signal-blue accent */
:root{--bg:#f8f9fa;--fg:#1b1f24;--mut:#606b76;--line:#dde2e7;--acc:#2b6b8c;
      --cbg:#eef1f4;--tbl:#f1f4f6;--qbg:#eff3f5}
@media (prefers-color-scheme:dark){
 :root{--bg:#14171b;--fg:#dfe4e8;--mut:#94a0aa;--line:#2a3037;--acc:#79b6d4;
       --cbg:#1c2126;--tbl:#1a1f24;--qbg:#191e23}}
:root[data-theme=dark]{--bg:#14171b;--fg:#dfe4e8;--mut:#94a0aa;--line:#2a3037;
  --acc:#79b6d4;--cbg:#1c2126;--tbl:#1a1f24;--qbg:#191e23}
:root[data-theme=light]{--bg:#f8f9fa;--fg:#1b1f24;--mut:#606b76;--line:#dde2e7;
  --acc:#2b6b8c;--cbg:#eef1f4;--tbl:#f1f4f6;--qbg:#eff3f5}
*{box-sizing:border-box}
/* body is a serif, to sit with the serif of the rendered mathematics;
   headings and labels are the sans, so structure reads as a different voice */
body{margin:0;background:var(--bg);color:var(--fg);
 font:17.5px/1.7 Charter,"Bitstream Charter","Iowan Old Style","Source Serif 4",
 "Source Serif Pro",Georgia,"Times New Roman",serif;
 -webkit-text-size-adjust:100%;overflow-x:hidden}
main{max-width:40rem;margin:0 auto;padding:1.25rem 1.1rem 6rem}
h1,h2,h3,h4{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
 line-height:1.25;font-weight:640;margin:2.2em 0 .6em;scroll-margin-top:1rem;
 text-wrap:balance;letter-spacing:-.01em}
h1{font-size:1.6rem;margin-top:1rem}
h2{font-size:1.3rem;border-bottom:1px solid var(--line);padding-bottom:.3em}
h3{font-size:1.1rem}
h4{font-size:.98rem;color:var(--mut);font-weight:620}
p{margin:.95em 0}
a{color:var(--acc)}
hr{border:0;border-top:1px solid var(--line);margin:2.5em 0}
strong{font-weight:650}
code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:.86em;
 background:var(--cbg);padding:.12em .35em;border-radius:4px;word-break:break-word}
pre{background:var(--cbg);border:1px solid var(--line);border-radius:8px;
 padding:.85rem 1rem;overflow-x:auto;font-size:.82rem;line-height:1.5}
pre code{background:none;padding:0;font-size:inherit;word-break:normal}
blockquote{margin:1.2em 0;padding:.6em 1em;background:var(--qbg);
 border-left:3px solid var(--acc);border-radius:0 6px 6px 0}
blockquote p:first-child{margin-top:0}blockquote p:last-child{margin-bottom:0}
ul,ol{padding-left:1.35rem}li{margin:.35em 0}
.tw{overflow-x:auto;-webkit-overflow-scrolling:touch;margin:1.2em 0}
table{border-collapse:collapse;font-size:.9rem;min-width:100%}
th,td{border:1px solid var(--line);padding:.45em .7em;text-align:left;vertical-align:top}
th{background:var(--tbl);font-weight:650}
figure{margin:1.6em 0;text-align:center}
figure img{max-width:100%;height:auto;background:#fff;border:1px solid var(--line);
 border-radius:8px;padding:.4rem}
figcaption{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
 font-size:.76rem;color:var(--mut);text-align:left;margin-top:.5em;line-height:1.5}
figcaption summary{cursor:pointer;color:var(--acc);list-style:none;padding:.25em 0}
figcaption summary::-webkit-details-marker{display:none}
figcaption summary::before{content:"\\25B8 "}
figcaption details[open] summary::before{content:"\\25BE "}
nav.toc,#tt,th,.tw table{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
math{font-size:1.02em}
.mb{overflow-x:auto;overflow-y:hidden;-webkit-overflow-scrolling:touch;
 margin:1.1em 0;padding:.3em 0;text-align:center}
.mb math{font-size:1.06em}
.mathfail{color:#b03030}
nav.toc{background:var(--tbl);border:1px solid var(--line);border-radius:10px;
 padding:.4rem 1rem;margin:1.5em 0;font-size:.9rem}
nav.toc summary{cursor:pointer;font-weight:650;padding:.55rem 0;list-style:none}
nav.toc summary::-webkit-details-marker{display:none}
nav.toc summary::before{content:"\\25B8 ";color:var(--acc)}
nav.toc details[open] summary::before{content:"\\25BE "}
nav.toc ul{padding-left:1.1rem;margin:.4em 0}
nav.toc li{margin:.18em 0}nav.toc a{text-decoration:none}
#tt{position:fixed;right:.7rem;bottom:.7rem;z-index:9;background:var(--tbl);
 color:var(--fg);border:1px solid var(--line);border-radius:999px;
 padding:.5rem .8rem;font-size:.85rem;cursor:pointer;opacity:.92}
#tt:focus-visible,nav.toc a:focus-visible{outline:2px solid var(--acc);outline-offset:2px}
@media(max-width:600px){body{font-size:16.5px}main{padding:1rem .85rem 5rem}
 h1{font-size:1.4rem}h2{font-size:1.18rem}pre{font-size:.76rem}
 .mb math{font-size:1em}}
"""

POST = """
(function(){
 // wide tables scroll inside their own box so the page never moves sideways
 document.querySelectorAll('table').forEach(function(t){
   var w=document.createElement('div'); w.className='tw';
   t.parentNode.insertBefore(w,t); w.appendChild(t);});
 var b=document.getElementById('tt');
 if(!b) return;
 b.addEventListener('click',function(){
   var r=document.documentElement, cur=r.getAttribute('data-theme');
   if(!cur){cur=matchMedia('(prefers-color-scheme:dark)').matches?'dark':'light';}
   var next = cur==='dark'?'light':'dark';
   r.setAttribute('data-theme',next);
   b.textContent = next==='dark'?'light':'dark';});
})();
"""

# --frag emits page content only (no doctype/html/head/body), for publishing as an
# Artifact, which supplies that skeleton and its own theme toggle.
FRAG = '--frag' in sys.argv
if FRAG:
    html = u"""<title>CSI-ISAC — Code Walkthrough</title>
<style>%s</style>
<main>
<nav class="toc"><details><summary>Contents</summary>%s</details></nav>
%s
</main>
<script>%s</script>
""" % (CSS, toc, body, POST)
else:
    html = u"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CSI-ISAC — Code Walkthrough</title>
<style>%s</style>
</head>
<body>
<button id="tt" aria-label="switch colour theme">dark</button>
<main>
<nav class="toc"><details><summary>Contents</summary>%s</details></nav>
%s
</main>
<script>%s</script>
</body>
</html>
""" % (CSS, toc, body, POST)

io.open(OUT, 'w', encoding='utf-8').write(html)
print('wrote', OUT, len(html), 'chars;', len(store), 'math spans,', len(fails), 'failed')
for f in fails[:5]:
    print('  FAIL', f)
