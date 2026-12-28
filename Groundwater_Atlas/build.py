from pathlib import Path
import base64
s=Path(__file__).resolve().parent/'source'
def uri(file,mime):return "data:"+mime+";base64,"+base64.b64encode((s/file).read_bytes()).decode()
page=(s/'shell.html').read_text().replace('/*CSS*/',(s/'style.css').read_text()).replace('/*JS*/',(s/'app.js').read_text()).replace('@@DATA@@',(s/'data.json').read_text().replace('</','<\\/')).replace('@@LICENSE@@',(s/'OFL.txt').read_text())
for ext,mime in [('hero.jpg','image/jpeg'),('relief.webp','image/webp'),('font.woff2','font/woff2'),('paper.pdf','application/pdf')]:page=page.replace('@@'+ext+'@@',uri(ext,mime))
(s.parent/'dist').mkdir(exist_ok=True)
(s.parent/'dist/index.html').write_text(page)
