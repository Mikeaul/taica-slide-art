"""Combine reviewed slides, an optional real UI recording and synthesized narration."""
from pathlib import Path
import argparse
import json
import re
import shutil
import subprocess

from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).resolve().parents[1]
work = root / '.cache' / 'final-project'
stage = work / 'video-stage'
stage.mkdir(parents=True, exist_ok=True)
output = root / 'output' / '期末專案'
target = output / 'Demo_簡報靈感圖.mp4'
script = output / 'Demo影片腳本.md'
ffmpeg = root / '.cache' / 'video-tools' / 'imageio_ffmpeg' / 'binaries' / 'ffmpeg-win-x86_64-v9.0.2.exe'
parser = argparse.ArgumentParser()
parser.add_argument('--recording', type=Path)
parser.add_argument('--replace', action='store_true', help='Replace this script’s previously generated deliverables.')
args = parser.parse_args()
if not args.replace and (target.exists() or script.exists()):
    raise FileExistsError('Refusing to overwrite existing video or script.')

segments = json.loads((work / 'narration' / 'timings.json').read_text(encoding='utf-8'))
if segments[-1]['end_seconds'] >= 180:
    raise ValueError('The finished narration must stay under three minutes.')

for i in range(1, 14):
    shutil.copy2(work / 'slides' / f'slide-{i:02d}.png', stage / f'slide-{i:02d}.png')
cover = Image.open(stage / 'slide-01.png').convert('RGBA')
draw = ImageDraw.Draw(cover)
font = ImageFont.truetype('C:/Windows/Fonts/msjh.ttc', 17)
disclosure = ('電腦合成旁白　｜　實際操作錄影與截圖' if args.recording
              else '電腦合成旁白　｜　實際操作截圖')
draw.text((83, 671), disclosure, fill='#4D687C', font=font)
cover.save(stage / 'slide-01.png')
shutil.copy2(work / 'narration' / 'narration.wav', stage / 'narration.wav')

lines = []
last_slide = None
for segment in segments:
    duration = (segment['end_seconds'] - segment['start_seconds']) / len(segment['slides'])
    for slide in segment['slides']:
        last_slide = slide
        lines.append(f"file 'slide-{slide:02d}.png'\nduration {duration:.6f}\n")
lines.append(f"file 'slide-{last_slide:02d}.png'\n")
(stage / 'slides.txt').write_text(''.join(lines), encoding='utf-8')

def timestamp(value):
    seconds = round(value)
    return f'{seconds // 60:02d}:{seconds % 60:02d}'

duration = segments[-1]['end_seconds']
md = ['# 簡報靈感圖｜Demo 影片腳本', '',
      'TAICA_生成式AI：文字與圖像生成的原理與實務', '',
      '宜蘭大學　羅健銘　B1243026', '',
      f'影片全長約 {int(duration // 60)} 分 {int(round(duration % 60)):02d} 秒，使用 Windows 繁體中文合成旁白。',
      ('自製向量模型的操作錄影經過剪輯與調速，其餘畫面使用投影片和實際操作截圖。' if args.recording
       else '畫面使用投影片和實際操作截圖。'), '']
for segment in segments:
    start, end = timestamp(segment['start_seconds']), timestamp(segment['end_seconds'])
    pages = '、'.join(str(x) for x in segment['slides'])
    md.extend([f"## {start}–{end}　{segment['title']}", '',
               f"簡報第 {pages} 頁" + ('，穿插實際操作錄影。' if args.recording and segment is segments[4] else '。'),
               '', segment['narration'], ''])

cmd = [str(ffmpeg), '-hide_banner', '-loglevel', 'warning', '-stats', '-y',
       '-f', 'concat', '-safe', '0', '-i', 'slides.txt']
if args.recording:
    recording = args.recording.resolve()
    if not recording.is_file():
        raise FileNotFoundError(recording)
    shutil.copy2(recording, stage / 'actual-ui.webm')
    probe = subprocess.run([str(ffmpeg), '-hide_banner', '-i', 'actual-ui.webm'], cwd=stage,
                           capture_output=True, encoding='utf-8', errors='replace').stderr
    match = re.search(r'Duration: (\d+):(\d+):(\d+\.\d+)', probe)
    if not match:
        raise RuntimeError('Cannot determine the actual UI recording duration.')
    recorded_duration = int(match[1]) * 3600 + int(match[2]) * 60 + float(match[3])
    start = segments[4]['start_seconds']
    end = segments[4]['end_seconds'] - 3.5
    trim_start = 1.7  # Skip the browser's initial blank loading frames.
    scale = (end - start) / (recorded_duration - trim_start)
    if not (0.2 < scale < 2.0):
        raise ValueError(f'Unexpected recording duration: {recorded_duration:.2f} seconds')
    cmd += ['-ss', f'{trim_start:.1f}', '-i', 'actual-ui.webm', '-i', 'narration.wav', '-filter_complex',
            f"[0:v]fps=24,format=yuv420p[base];"
            f"[1:v]setpts=(PTS-STARTPTS)*{scale:.8f}+{start:.6f}/TB,fps=24,scale=1280:720,setsar=1[ui];"
            f"[base][ui]overlay=0:0:eof_action=pass:enable='between(t,{start:.6f},{end:.6f})'[video]",
            '-map', '[video]', '-map', '2:a:0']
else:
    cmd += ['-i', 'narration.wav', '-vf', 'fps=24,format=yuv420p', '-map', '0:v:0', '-map', '1:a:0']
cmd += ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '22', '-threads', '4',
        '-c:a', 'aac', '-b:a', '80k', '-movflags', '+faststart', '-t', f'{duration:.3f}', 'demo.mp4']
print('Encoding final video...', flush=True)
subprocess.run(cmd, cwd=stage, check=True)
shutil.copy2(stage / 'demo.mp4', target)
script.write_text('\n'.join(md), encoding='utf-8')
print(f'Created {target} ({duration:.2f}s)', flush=True)
