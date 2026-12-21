"""Synthesize a Traditional-Chinese narration for the actual demo script."""
from pathlib import Path
import json
import subprocess
import wave

root = Path(__file__).resolve().parents[1]
work = root / '.cache' / 'final-project' / 'narration'
work.mkdir(parents=True, exist_ok=True)
segments = json.loads((root / 'scripts' / 'demo_segments.json').read_text(encoding='utf-8'))
ps = Path('C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe')
helper = root / 'scripts' / 'synthesize_demo_voice.ps1'

for number, segment in enumerate(segments, 1):
    text_path = work / f'{number:02d}.txt'
    wav_path = work / f'{number:02d}.wav'
    text_path.write_text(segment['narration'], encoding='utf-8')
    command = [str(ps), '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(helper),
               '-TextPath', str(text_path), '-OutputPath', str(wav_path)]
    subprocess.run(command, cwd=root, check=True, capture_output=True)
    print(f'Synthesized {number}/{len(segments)}', flush=True)

params = None
cursor = 0
all_samples = []
for number, segment in enumerate(segments, 1):
    with wave.open(str(work / f'{number:02d}.wav'), 'rb') as source:
        current = source.getparams()
        if params is None:
            params = current
        if (current.nchannels, current.sampwidth, current.framerate, current.comptype) != (
                params.nchannels, params.sampwidth, params.framerate, params.comptype):
            raise ValueError('Narration clips do not share the same audio format')
        frames = source.getnframes()
        audio = source.readframes(frames)
        if not any(audio):
            raise ValueError(f'Narration segment {number} contains only silence')
        segment['start_seconds'] = cursor / params.framerate
        all_samples.append(audio)
        cursor += frames
        gap = round(params.framerate * (0.7 if number == len(segments) else 0.4))
        all_samples.append(b'\0' * gap * params.nchannels * params.sampwidth)
        cursor += gap
        segment['end_seconds'] = cursor / params.framerate

audio_path = work / 'narration.wav'
with wave.open(str(audio_path), 'wb') as target:
    target.setnchannels(params.nchannels)
    target.setsampwidth(params.sampwidth)
    target.setframerate(params.framerate)
    for samples in all_samples:
        target.writeframes(samples)
(work / 'timings.json').write_text(json.dumps(segments, ensure_ascii=False, indent=2), encoding='utf-8')
print(f'Total duration: {cursor / params.framerate:.2f} seconds', flush=True)
