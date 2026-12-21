"""Run the local app and record real browser interactions in the same sandbox."""
from pathlib import Path
import os
import subprocess
import time
import http.client

root = Path(__file__).resolve().parents[1]
env = os.environ.copy()
# Gradio constructs an unused HTTPS client during import. The sandbox's inherited
# key-log path is not writable; the demo itself uses localhost HTTP and offline models.
env.pop('SSLKEYLOGFILE', None)
gradio_temp = root / '.cache' / 'final-project' / 'gradio-recording-temp'
gradio_temp.mkdir(parents=True, exist_ok=True)
env['GRADIO_TEMP_DIR'] = str(gradio_temp)
app_python = root / '.venv' / 'Scripts' / 'python.exe'
node = Path('C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1130-87-0_26.1130.87.0_x64__3k8sg7r9htsxt/dependencies/node/bin/node.exe')
log_path = root / '.cache' / 'final-project' / 'recording-server.log'
with log_path.open('wb') as log:
    server = subprocess.Popen([str(app_python), '-u', str(root / 'app.py'), '--port', '7869'], cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 100
        while True:
            if server.poll() is not None:
                raise RuntimeError('The local demo app exited before recording; see recording-server.log')
            try:
                connection = http.client.HTTPConnection('127.0.0.1', 7869, timeout=2)
                connection.request('GET', '/')
                result = connection.getresponse()
                ready = result.status == 200
                result.read()
                connection.close()
                if ready:
                    break
            except OSError:
                pass
            if time.monotonic() > deadline:
                raise TimeoutError('The local demo app did not become ready in time')
            time.sleep(1)
        print('Local demo app ready; starting browser recording.', flush=True)
        subprocess.run([str(node), str(root / 'scripts' / 'record_demo_flow.cjs')], cwd=root, env=env, check=True)
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
