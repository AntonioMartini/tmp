# Run from the project directory: python waypoint_app.py --host 127.0.0.1 --port 8001
# Then open http://127.0.0.1:8001/ in a browser. Stop the server with Ctrl+C.

import argparse
import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

from inference import PathPredictor


PREDICTION_LENGTH = 60 * 6
WAYPOINT_COUNT = 2 + 4
INFERENCE_STEPS = 1000
RECORDINGS_DIR = Path(__file__).resolve().parent / 'recordings'
VIDEO_NAME = 'waypoint_solving.mp4'
MAX_FRAME_BYTES = 4 * 1024 * 1024


PAGE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Path Waypoint Solver</title>
<style>
:root { color-scheme: dark; font-family: Inter, system-ui, sans-serif; background: #10141d; color: #eaf0fa; }
body { margin: 0; display: grid; min-height: 100vh; grid-template-columns: minmax(0, 1fr) 300px; }
main { padding: 24px; min-width: 0; } aside { padding: 24px; background: #181e2b; border-left: 1px solid #2c3548; }
h1 { font-size: 22px; margin: 0 0 8px; } p { color: #b5c0d5; line-height: 1.45; } canvas { width: min(100%, 900px); aspect-ratio: 1; background: #0a0d14; border: 1px solid #34405a; border-radius: 10px; touch-action: none; cursor: grab; } canvas.dragging { cursor: grabbing; }
button { width: 100%; background: #4e8cff; color: white; border: 0; border-radius: 7px; padding: 12px; font-weight: 700; font-size: 15px; cursor: pointer; } button:disabled { opacity: .55; cursor: wait; } button + button { margin-top: 10px; } #reset, #directions { background: #34405a; }
#status { min-height: 42px; font-size: 14px; color: #b5c0d5; } #videoLink { color: #7fb0ff; font-size: 14px; } .legend { display: grid; gap: 8px; font-size: 14px; } .key { display: inline-block; width: 12px; height: 12px; margin-right: 8px; border-radius: 50%; vertical-align: -1px; } .waypoint { background: #f3f6fb; } .one { background: #00e5ff; } .two { background: #ffea00; }
code { color: #87d2ff; } @media (max-width: 800px) { body { grid-template-columns: 1fr; } aside { border-left: 0; border-top: 1px solid #2c3548; } }
</style>
</head>
<body>
<main>
<h1>Interactive Waypoint Solver</h1>
<p>Drag any of the six waypoints using a mouse or Mac trackpad, then solve again. The server sends the same waypoint constraints to the diffusion model and returns one sample.</p>
<canvas id="canvas" width="900" height="900" aria-label="Interactive waypoint editor"></canvas>
</main>
<aside>
<h2>Controls</h2>
<button id="solve">Solve trajectory</button>
<button id="reset" type="button">Reset waypoints</button>
<button id="video" type="button">Make video</button>
<button id="directions" type="button">Directions: smooth</button>
<p id="status">Loading model settings…</p>
<a id="videoLink" href="#" download hidden></a>
<div class="legend">
<div><span class="key waypoint"></span>Waypoint constraint</div>
<div><span class="key one"></span>Model sample</div>
</div>
<p>Editable coordinates range from <code>-250</code> to <code>250</code> on both axes. Waypoint frame positions are equally spaced.</p>
<p id="timing"></p>
</aside>
<script>
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const solveButton = document.getElementById('solve');
const resetButton = document.getElementById('reset');
const videoButton = document.getElementById('video');
const directionsButton = document.getElementById('directions');
const videoLink = document.getElementById('videoLink');
const status = document.getElementById('status');
const timing = document.getElementById('timing');
const minX = -250;
const maxX = 250;
const minZ = -250;
const maxZ = 250;
const xSpan = maxX - minX;
const zSpan = maxZ - minZ;
const sampleInterval = 15;
let config, points, solutions = [], activePoint = null, pointMoved = false, directionMode = 'central';
const initialPoints = [[0,0],[65,95],[140,125],[150,90],[35,135],[175,30]];

function toCanvas([x, z]) { return [canvas.width * (x - minX) / xSpan, canvas.height * (z - minZ) / zSpan]; }
function fromCanvas(x, y) { return [Math.max(minX, Math.min(maxX, xSpan * x / canvas.width + minX)), Math.max(minZ, Math.min(maxZ, zSpan * y / canvas.height + minZ))]; }
function drawArrow(x, z, dx, dz, color) {
  const [sx, sy] = toCanvas([x, z]); const [ex, ey] = toCanvas([x + dx, z + dz]);
  const angle = Math.atan2(ey - sy, ex - sx); ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(ex, ey); ctx.stroke(); ctx.beginPath(); ctx.moveTo(ex, ey);
  ctx.lineTo(ex - 13.2 * Math.cos(angle - Math.PI / 6), ey - 13.2 * Math.sin(angle - Math.PI / 6));
  ctx.lineTo(ex - 13.2 * Math.cos(angle + Math.PI / 6), ey - 13.2 * Math.sin(angle + Math.PI / 6)); ctx.closePath(); ctx.fill();
}
function drawPath(path, color) {
  if (!path.length) return; ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath();
  path.forEach(([x, z], i) => { const [px, py] = toCanvas([x, z]); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }); ctx.stroke();
}
function waypointDirections() {
  return points.map(([x, z], i) => {
    const [previousX, previousZ] = points[Math.max(0, i - 1)]; const [nextX, nextZ] = points[Math.min(points.length - 1, i + 1)];
    const [dx, dz] = directionMode === 'next'
      ? (i < points.length - 1 ? [nextX - x, nextZ - z] : [x - previousX, z - previousZ])
      : (i === 0 ? [nextX - x, nextZ - z] : i === points.length - 1 ? [x - previousX, z - previousZ] : [nextX - previousX, nextZ - previousZ]);
    const length = Math.hypot(dx, dz); return length ? [dx / length, dz / length] : [0, 0];
  });
}
function drawSampleMarkers(solution, color) {
  solution.positions.forEach(([x, z], i) => {
    const isLast = i === solution.positions.length - 1;
    if (!isLast && i % sampleInterval !== 0) return;
    const [dx, dz] = solution.directions[i]; drawArrow(x, z, dx * (isLast ? 30 : 15), dz * (isLast ? 30 : 15), color);
  });
}
function draw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height); ctx.strokeStyle = '#253049'; ctx.lineWidth = 1;
  for (let value = -250; value <= 250; value += 100) { const [x] = toCanvas([value, 0]); const [, y] = toCanvas([0, value]); ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, canvas.height); ctx.stroke(); ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(canvas.width, y); ctx.stroke(); }
  drawPath(points, '#d6dce8'); waypointDirections().forEach(([dx, dz], i) => drawArrow(points[i][0], points[i][1], dx * 30, dz * 30, '#f3f6fb')); points.forEach(([x, z], i) => { const [px, py] = toCanvas([x, z]); ctx.fillStyle = i === 0 ? '#54db87' : i === points.length - 1 ? '#ff6f7d' : '#f3f6fb'; ctx.beginPath(); ctx.arc(px, py, 8, 0, 2 * Math.PI); ctx.fill(); ctx.fillStyle = '#10141d'; ctx.font = '12px system-ui'; ctx.fillText(i + 1, px - 3, py + 4); });
  const colors = ['#00e5ff']; solutions.forEach((solution, sample) => { drawPath(solution.positions, colors[sample]); drawSampleMarkers(solution, colors[sample]); });
}
function setPoint(event) { const rect = canvas.getBoundingClientRect(); const scaleX = canvas.width / rect.width; const scaleY = canvas.height / rect.height; points[activePoint] = fromCanvas((event.clientX - rect.left) * scaleX, (event.clientY - rect.top) * scaleY); draw(); }
canvas.addEventListener('pointerdown', event => { const rect = canvas.getBoundingClientRect(); const x = (event.clientX - rect.left) * canvas.width / rect.width; const y = (event.clientY - rect.top) * canvas.height / rect.height; const index = points.map(point => { const [px, py] = toCanvas(point); return Math.hypot(px - x, py - y); }).findIndex(distance => distance < 20); if (index >= 0) { activePoint = index; pointMoved = false; canvas.setPointerCapture(event.pointerId); canvas.classList.add('dragging'); } });
canvas.addEventListener('pointermove', event => { if (activePoint !== null) { setPoint(event); pointMoved = true; } });
canvas.addEventListener('pointerup', event => { if (activePoint !== null && pointMoved) captureFrame(); activePoint = null; canvas.classList.remove('dragging'); });
canvas.addEventListener('pointercancel', event => { activePoint = null; canvas.classList.remove('dragging'); });
function captureFrame() { canvas.toBlob(blob => { if (blob) fetch('/api/frame', { method: 'POST', headers: {'Content-Type': 'image/png'}, body: blob }).catch(() => {}); }, 'image/png'); }
async function solve() { solveButton.disabled = true; status.textContent = 'Sampling trajectory…'; try { const response = await fetch('/api/solve', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({waypoints: points, direction_mode: directionMode}) }); const data = await response.json(); if (!response.ok) throw new Error(data.error || 'Solve failed'); solutions = data.solutions; draw(); captureFrame(); status.textContent = 'Solved. Drag a waypoint and solve again.'; } catch (error) { status.textContent = `Error: ${error.message}`; } finally { solveButton.disabled = false; } }
function reset() { points = initialPoints.map(point => [...point]); solutions = []; activePoint = null; status.textContent = 'Waypoints reset. Ready to solve.'; draw(); }
async function makeVideo() { videoButton.disabled = true; videoLink.hidden = true; status.textContent = 'Assembling video…'; try { const response = await fetch('/api/video', { method: 'POST' }); const data = await response.json(); if (!response.ok) throw new Error(data.error || 'Video failed'); videoLink.href = data.url; videoLink.textContent = `Download waypoint_solving.mp4 (${data.frames} frames)`; videoLink.hidden = false; status.textContent = 'Video ready.'; } catch (error) { status.textContent = `Error: ${error.message}`; } finally { videoButton.disabled = false; } }
async function start() { const response = await fetch('/api/config'); config = await response.json(); points = initialPoints.map(point => [...point]); timing.textContent = `Frames: ${config.waypoint_indices.join(', ')} (gaps: ${config.gaps.join(', ')})`; status.textContent = 'Ready to solve.'; draw(); captureFrame(); }
function toggleDirections() { directionMode = directionMode === 'central' ? 'next' : 'central'; directionsButton.textContent = `Directions: ${directionMode === 'central' ? 'smooth' : 'to next waypoint'}`; draw(); captureFrame(); }
solveButton.addEventListener('click', solve); resetButton.addEventListener('click', reset); videoButton.addEventListener('click', makeVideo); directionsButton.addEventListener('click', toggleDirections); start();
</script>
</body>
</html>'''


class WaypointSolver:
    def __init__(self, checkpoint_path, norm_stats_path, device):
        self.predictor = PathPredictor(checkpoint_path, norm_stats_path, device)
        self.prediction_length = self._prediction_length()
        self.waypoint_indices = self._waypoint_indices()

    def _prediction_length(self):
        if self.predictor.model.max_seq_len < PREDICTION_LENGTH:
            raise ValueError(f'The checkpoint sequence length cannot support {PREDICTION_LENGTH} inferred frames.')
        return PREDICTION_LENGTH

    def _waypoint_indices(self):
        return np.rint(np.linspace(0, self.prediction_length - 1, WAYPOINT_COUNT)).astype(int)

    def config(self):
        return {'waypoint_indices': self.waypoint_indices.tolist(), 'gaps': np.diff(self.waypoint_indices).tolist()}

    def solve(self, raw_waypoints, direction_mode='central'):
        points = np.asarray(raw_waypoints, dtype=np.float64)
        if points.shape != (WAYPOINT_COUNT, 2) or not np.isfinite(points).all():
            raise ValueError(f'Expected {WAYPOINT_COUNT} finite [x, z] waypoint positions.')
        if (points < -250).any() or (points > 250).any():
            raise ValueError('Waypoint positions must stay within [-250, 250].')
        derivatives = np.empty_like(points)
        if direction_mode == 'central':
            derivatives[0] = points[1] - points[0]
            derivatives[1:-1] = points[2:] - points[:-2]
            derivatives[-1] = points[-1] - points[-2]
        elif direction_mode == 'next':
            derivatives[:-1] = points[1:] - points[:-1]
            derivatives[-1] = points[-1] - points[-2]
        else:
            raise ValueError(f'Unknown direction mode: {direction_mode!r}.')
        directions = derivatives / np.maximum(np.linalg.norm(derivatives, axis=1, keepdims=True), 1e-8)
        waypoints = np.column_stack((points, directions))
        mask = np.zeros(self.prediction_length, dtype=np.float32)
        values = np.zeros((self.prediction_length, 4), dtype=np.float64)
        mask[self.waypoint_indices] = 1
        values[self.waypoint_indices] = waypoints
        context = np.repeat(waypoints[:1], 60, axis=0)
        samples = self.predictor.predict(
            context=context,
            prediction_length=self.prediction_length,
            num_samples=1,
            max_prediction_length=self.prediction_length,
            enforce_final_constraints=False,
            sampling_steps=INFERENCE_STEPS,
            constraint_mask=mask,
            constraint_values=values,
        )
        return [
            {'positions': sample[:, :2].tolist(), 'directions': sample[:, 2:].tolist()}
            for sample in samples
        ]


class FrameRecorder:
    def __init__(self, directory):
        self.directory = directory
        self.lock = threading.Lock()
        self.count = 0

    def reset(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        for path in self.directory.iterdir():
            if path.is_file():
                path.unlink()
        self.count = 0

    def save(self, data):
        with self.lock:
            self.count += 1
            index = self.count
        (self.directory / f'frame_{index:05d}.png').write_bytes(data)
        return index

    def frames(self):
        return sorted(self.directory.glob('frame_*.png'))


def build_video(recorder):
    frames = recorder.frames()
    if not frames:
        raise ValueError('No screenshots recorded yet. Move a waypoint or solve first.')
    video_path = recorder.directory / VIDEO_NAME
    with imageio.get_writer(
        str(video_path),
        format='FFMPEG',
        mode='I',
        fps=1,
        codec='libx264',
        output_params=['-crf', '28', '-preset', 'medium', '-movflags', '+faststart'],
        macro_block_size=1,
    ) as writer:
        for frame in frames:
            writer.append_data(imageio.imread(frame))
    return len(frames), video_path


def make_handler(solver, recorder):
    class Handler(BaseHTTPRequestHandler):
        def send_json(self, status, payload):
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/':
                body = PAGE.encode()
                self.send_response(HTTPStatus.OK)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == '/api/config':
                self.send_json(HTTPStatus.OK, solver.config())
            elif self.path == f'/video/{VIDEO_NAME}':
                video_path = recorder.directory / VIDEO_NAME
                if not video_path.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                body = video_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header('Content-Type', 'video/mp4')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self):
            if self.path == '/api/frame':
                try:
                    length = int(self.headers.get('Content-Length', 0))
                    if not 0 < length <= MAX_FRAME_BYTES:
                        raise ValueError('Invalid frame size.')
                    index = recorder.save(self.rfile.read(length))
                    self.send_json(HTTPStatus.OK, {'frames': index})
                except ValueError as error:
                    self.send_json(HTTPStatus.BAD_REQUEST, {'error': str(error)})
                return
            if self.path == '/api/video':
                try:
                    frame_count, _ = build_video(recorder)
                    self.send_json(HTTPStatus.OK, {'url': f'/video/{VIDEO_NAME}', 'frames': frame_count})
                except ValueError as error:
                    self.send_json(HTTPStatus.BAD_REQUEST, {'error': str(error)})
                except Exception as error:
                    self.send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {'error': str(error)})
                return
            if self.path != '/api/solve':
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get('Content-Length', 0))
                if not 0 < length <= 16_384:
                    raise ValueError('Invalid request size.')
                payload = json.loads(self.rfile.read(length))
                self.send_json(HTTPStatus.OK, {'solutions': solver.solve(payload.get('waypoints'), payload.get('direction_mode', 'central'))})
            except (TypeError, ValueError, json.JSONDecodeError) as error:
                self.send_json(HTTPStatus.BAD_REQUEST, {'error': str(error)})
            except Exception as error:
                self.send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {'error': str(error)})

        def log_message(self, format, *args):
            print(format % args)

    return Handler


def main():
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description='Interactive browser-based waypoint solver')
    parser.add_argument('--checkpoint', default=project_dir / 'checkpoints' / 'latest.pt', type=Path)
    parser.add_argument('--norm-stats', default=project_dir / 'checkpoints' / 'normalization_stats.npy', type=Path)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', default=8000, type=int)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if not args.checkpoint.is_file() or not args.norm_stats.is_file():
        parser.error('Provide valid --checkpoint and --norm-stats paths.')
    recorder = FrameRecorder(RECORDINGS_DIR)
    recorder.reset()
    solver = WaypointSolver(str(args.checkpoint), str(args.norm_stats), args.device)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(solver, recorder))
    print(f'Open http://{args.host}:{args.port}')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
