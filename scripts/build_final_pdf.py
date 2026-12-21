"""Create the presentation PDF from the reviewed artifact-session previews."""
from pathlib import Path
import argparse
from PIL import Image

from reportlab.lib.utils import ImageReader
from reportlab.lib.colors import HexColor
from reportlab.pdfgen import canvas

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--slides', required=True, type=Path)
parser.add_argument('--replace', action='store_true', help='Update the existing project PDF after rendering all slides.')
args = parser.parse_args()
target = root / 'output' / '期末專案' / 'TAICA_簡報靈感圖.pdf'
cache = root / '.cache' / 'final-project' / 'slides'
cache.mkdir(parents=True, exist_ok=True)
demo_url = 'https://youtu.be/HG7bKUSzLaE'
repo_url = 'https://github.com/Mikeaul/taica-slide-art'
if target.exists() and not args.replace:
    raise FileExistsError(f'Refusing to overwrite: {target}')

slides = [args.slides / f'slide-{i}.png' for i in range(1, 14)]
missing = [str(p) for p in slides if not p.is_file()]
if missing:
    raise FileNotFoundError(f'Missing reviewed slides: {missing}')

candidate = cache.parent / 'TAICA-preview.pdf'
doc = canvas.Canvas(str(candidate), pagesize=(960, 540), pageCompression=1)
doc.setTitle('簡報靈感圖｜TAICA_生成式AI：文字與圖像生成的原理與實務')
doc.setCreator("TAICA｜簡報靈感圖")
doc.setAuthor('羅健銘')
doc.setSubject('宜蘭大學期末專案｜向量圖示生成、自製擴散模型與 LoRA 風格微調')
for index, source in enumerate(slides, 1):
    with Image.open(source) as page:
        if page.width * 9 != page.height * 16:
            raise ValueError(f'Unexpected aspect ratio: {page.size}')
        page.convert('RGBA').resize((1280,720),Image.Resampling.LANCZOS).save(cache / f'slide-{index:02d}.png')
    doc.drawImage(ImageReader(str(source)), 0, 0, width=960, height=540)
    if index == 1:
        # Replace the raster links with selectable text and distinct click targets.
        x, url_x = 62.7, 198
        doc.saveState()
        doc.setFillColor(HexColor('#F7F9FC'))
        doc.rect(55, 36, 530, 86, fill=1, stroke=0)
        doc.setFont('Helvetica-Bold', 16)
        doc.setStrokeColor(HexColor('#1669A6'))
        doc.setLineWidth(0.85)
        for label, url, y in [('YouTube Demo', demo_url, 96.5), ('GitHub', repo_url, 55.25)]:
            doc.setFillColor(HexColor('#244764'))
            doc.drawString(x, y, label)
            doc.setFillColor(HexColor('#1669A6'))
            doc.drawString(url_x, y, url)
            end = url_x + doc.stringWidth(url, 'Helvetica-Bold', 16)
            doc.line(url_x, y - 2.4, end, y - 2.4)
            doc.linkURL(url, (x - 4, y - 6, end + 4, y + 18), relative=0, thickness=0)
        doc.restoreState()
    doc.showPage()
doc.save()
candidate.replace(target)
print(f'Created {target} with {len(slides)} pages')
