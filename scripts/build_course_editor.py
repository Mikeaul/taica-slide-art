"""Package a self-contained, printable copy of the course slides with two editable fields."""
from pathlib import Path
import argparse
import base64
import html

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--slides', type=Path, required=True)
parser.add_argument('--reflection', default='我發現，原本的自製擴散模型只能輸出 64 × 64 像素的圖片，放大後輪廓就會變得模糊。\n\n我改用向量模型預測圖形與座標，再依簡報或海報的尺寸繪製圖示，讓圖示在大版面上也能保持清晰。')
parser.add_argument('--url', default='https://youtu.be/HG7bKUSzLaE')
args = parser.parse_args()
dest = root/'output'/'期末專案'/'填寫心得與影片連結.html'
parts = []
for i in range(1,14):
    picture = base64.b64encode((args.slides/f'slide-{i}.png').read_bytes()).decode()
    overlay = ''
    if i == 1:
        overlay = """<div id="links">
        <a id="video" hidden target="_blank" rel="noopener"><b>YouTube Demo</b><span id="video-url"></span></a>
        <a id="repo" href="https://github.com/Mikeaul/taica-slide-art" target="_blank" rel="noopener"><b>GitHub</b><span>https://github.com/Mikeaul/taica-slide-art</span></a>
        </div>"""
    if i == 12:
        overlay = '<div id="personal" hidden><h2>設計心得</h2><div id="quote"></div></div>'
    parts.append(f'<section id="s{i}" class="slide"><img src="data:image/png;base64,{picture}" alt="簡報第 {i} 頁">{overlay}</section>')
layout = """<!doctype html>
<html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>簡報靈感圖｜TAICA 期末專案</title>
<style>
*{box-sizing:border-box} [hidden]{display:none!important}
body{margin:0;font-family:"Microsoft JhengHei",sans-serif;color:#152d45;background:#ecf2f7}
main{max-width:1520px;margin:0 auto;display:grid;grid-template-columns:minmax(300px,370px) minmax(0,1fr);padding:26px;gap:28px;align-items:start}
aside{padding:27px;background:white;border-radius:16px;box-shadow:0 4px 20px #12294309}
header{font-weight:700;color:#1a6e9d;font-size:14px}h1{margin:8px 0 24px;font-size:29px}
label{display:block;font-size:16px;font-weight:bold;margin:22px 0 6px}
p{font-size:14px;line-height:1.65;color:#476078;margin:6px 0}
textarea,input{font:inherit;width:100%;color:#162d45;border:1px solid #9eb3c6;background:#fcfdff;padding:12px;border-radius:7px;line-height:1.6}
textarea{resize:vertical;min-height:156px}
textarea:focus,input:focus{outline:2px solid #20887b}
#meter{text-align:right;font-size:13px}
#warning{color:#a43c2d;min-height:18px}
button{font:inherit;font-weight:bold;border-radius:8px;border:0;cursor:pointer;background:#0e726a;color:white;padding:12px 10px;width:100%}
button:disabled{background:#8799a6;cursor:default}
#hint{margin-top:10px}
article{display:flex;flex-direction:column;gap:20px;min-width:0}
.slide{position:relative;aspect-ratio:16/9;container-type:inline-size;overflow:hidden;background:#fafbfd;border-radius:4px;box-shadow:0 6px 18px #233f5815}
.slide img{width:100%;height:100%;display:block}
#s12{order:-1}#s1,#s12{display:block}
.slide:not(#s1):not(#s12){display:none}
#personal{position:absolute;left:62.6%;right:5.25%;top:23.5%;height:65.5%;padding:1.38cqw 1cqw 0 1.55cqw;background:#fafbfd;line-height:1.48}
#personal h2{font-size:2.05cqw;font-weight:700;color:#168b80;margin:0 0 1.8cqw}
#quote{font-size:1.81cqw;line-height:1.46;white-space:pre-wrap;overflow-wrap:anywhere}
#links{position:absolute;left:5.8%;top:78%;width:55%;height:15%;padding:.65cqw .75cqw;background:#f7f9fc;font:bold 1.667cqw/1.4 Arial,sans-serif}
#links a{display:grid;grid-template-columns:14.1cqw auto;color:#1669a6;text-decoration:none;white-space:nowrap;width:max-content}
#links b{color:#244764}
#links span{text-decoration:underline}
#repo{margin-top:1.96cqw}
@media screen and (max-width:900px){main{grid-template-columns:1fr;padding:12px;gap:14px}aside{padding:18px}article{gap:14px}}
@page{size:1280px 720px;margin:0}
@media print{
*{print-color-adjust:exact;-webkit-print-color-adjust:exact}
html,body,main,article{display:block;margin:0;padding:0;width:1280px;max-width:none}
aside{display:none}
.slide,.slide:not(#s1):not(#s12){display:block;width:1280px;height:720px;box-shadow:none;border-radius:0;break-inside:avoid;break-after:page}
.slide:last-child{break-after:auto}
}
</style></head><body><main>
<aside><header>TAICA　期末專案</header><h1>簡報靈感圖</h1>
<label for="reflection">第 12 頁　設計心得</label>
<p>已帶入你的設計心得。編輯後可直接預覽第 12 頁的排版。</p>
<textarea id="reflection" maxlength="150" rows="6" placeholder="寫下你的觀察與選擇理由">@@REFLECTION@@</textarea>
<p id="meter"></p>
<label for="yt">第 1 頁　YouTube 影片網址</label>
<input id="yt" type="url" placeholder="貼上影片的分享連結" value="@@URL@@">
<p id="warning" role="status"></p>
<button id="print" type="button">列印或另存 13 頁 PDF</button>
<p id="hint">選擇「另存為 PDF」，保留橫向版面。未填寫的欄位沿用原簡報。內容只在此頁面編輯，請在關閉前匯出。</p>
</aside><article>@@PAGES@@</article></main>
<script>
const byId=id=>document.getElementById(id);
const reflection=byId('reflection'),yt=byId('yt'),quote=byId('quote'),panel=byId('personal'),link=byId('video');
function demoURL(raw) {
  if (!raw) return '';
  try {
    const u=new URL(raw), host=u.hostname.toLowerCase().replace(/^(?:www|m|music)\\./,'');
    if(!['https:','http:'].includes(u.protocol))return '';
    let id=host==='youtu.be'?u.pathname.split('/')[1]:'';
    if(host==='youtube.com'){
      if(u.pathname==='/watch')id=u.searchParams.get('v');
      if(['/shorts','/embed','/live'].includes('/'+u.pathname.split('/')[1]))id=u.pathname.split('/')[2];
    }
    return /^[a-zA-Z0-9_-]{11}$/.test(id||'')?'https://youtu.be/'+id:'';
  }catch{return ''}
}
function refresh(){
  const txt=reflection.value.trim(),raw=yt.value.trim(),url=demoURL(raw||yt.defaultValue);
  panel.hidden=!txt||txt===reflection.defaultValue.trim();
  quote.textContent=txt;
  byId('meter').textContent=reflection.value.length+' / 150 字';
  let font=1.81;
  quote.style.fontSize=font+'cqw';
  const fits=()=>quote.getBoundingClientRect().bottom < panel.getBoundingClientRect().bottom-4;
  if(!panel.hidden)while(!fits()&&font>1.45){font-=0.04;quote.style.fontSize=font+'cqw'}
  link.hidden=!url;
  link.href=url||'#';
  byId('video-url').textContent=url;
  let warn=raw&&!url?'請使用 YouTube 影片的完整網址或分享連結。':!panel.hidden&&!fits()?'文字超出版面，請減少換行或縮短內容。':'';
  byId('warning').textContent=warn;
  byId('print').disabled=!!warn;
}
for(const el of [reflection,yt])el.addEventListener('input',refresh);
byId('print').addEventListener('click',()=>{refresh();if(!byId('print').disabled)window.print()});
window.addEventListener('resize',refresh);window.addEventListener('beforeprint',refresh);window.addEventListener('afterprint',refresh);refresh();
</script></body></html>"""
dest.write_text(layout.replace('@@PAGES@@',''.join(parts)).replace('@@REFLECTION@@',html.escape(args.reflection)).replace('@@URL@@',html.escape(args.url)),encoding='utf-8')
print(dest)

