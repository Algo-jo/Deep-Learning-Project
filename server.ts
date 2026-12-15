import express from 'express';
import fs from 'fs';
import os from 'os';
import path from 'path';
import { execFile } from 'child_process';
import { promisify } from 'util';

const execFileAsync = promisify(execFile);

const app = express();
const PORT = Number(process.env.PORT) || 3000;
const ROOT_DIR = process.cwd();

app.use(express.json({ limit: '25mb' }));

// Serve ONNX Runtime Web WASM and worker MJS files cleanly from /ort/
app.get('/ort/:filename', (req, res) => {
  const filename = path.basename(req.params.filename);
  if (!filename.startsWith('ort-wasm') || (!filename.endsWith('.wasm') && !filename.endsWith('.mjs'))) {
    res.status(404).send('Not found');
    return;
  }
  const distCandidate = path.join(ROOT_DIR, 'dist', 'ort', filename);
  const nodeModulesCandidate = path.join(ROOT_DIR, 'node_modules', 'onnxruntime-web', 'dist', filename);
  const target = fs.existsSync(nodeModulesCandidate) ? nodeModulesCandidate : distCandidate;

  if (!fs.existsSync(target)) {
    res.status(404).send('ONNX Runtime asset not found');
    return;
  }

  if (filename.endsWith('.wasm')) {
    res.setHeader('Content-Type', 'application/wasm');
  } else {
    res.setHeader('Content-Type', 'text/javascript; charset=utf-8');
  }
  res.setHeader('Cache-Control', 'public, max-age=86400');
  fs.createReadStream(target).pipe(res);
});

const HF_ONNX_MODEL_URL =
  'https://huggingface.co/spaces/algojo7/deep-learning-model/resolve/main/best_fixed.onnx';

// Relay endpoint to import best_fixed.onnx directly from Hugging Face when browser CORS blocks redirects
app.get('/api/model/huggingface', async (_req, res) => {
  try {
    const hfResponse = await fetch(HF_ONNX_MODEL_URL, { redirect: 'follow' });
    if (!hfResponse.ok || !hfResponse.body) {
      res.status(hfResponse.status || 502).json({
        error: `Failed to fetch Hugging Face model (HTTP ${hfResponse.status})`,
      });
      return;
    }

    const contentLength = hfResponse.headers.get('content-length');
    res.setHeader('Content-Type', 'application/octet-stream');
    res.setHeader('Cache-Control', 'public, max-age=86400');
    if (contentLength) {
      res.setHeader('Content-Length', contentLength);
    }

    const reader = hfResponse.body.getReader();
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value) {
        res.write(Buffer.from(value));
      }
    }
    res.end();
  } catch (err) {
    const message = err instanceof Error ? err.message : 'Hugging Face fetch failed';
    if (!res.headersSent) {
      res.status(502).json({ error: `Hugging Face import error: ${message}` });
    } else {
      res.end();
    }
  }
});

// Fallback endpoint to transcode AVI or unsupported browser video codecs to MP4 (H.264) via ffmpeg
app.post('/api/transcode', express.raw({ type: '*/*', limit: '250mb' }), async (req, res) => {
  const rawBody = req.body as Buffer;
  if (!rawBody || rawBody.length === 0) {
    res.status(400).json({ error: 'File video kosong.' });
    return;
  }

  const tmpDir = await fs.promises.mkdtemp(path.join(os.tmpdir(), 'roadwatch-'));
  const origName = typeof req.headers['x-filename'] === 'string' ? req.headers['x-filename'] : 'input.avi';
  const ext = path.extname(origName).replace(/[^a-zA-Z0-9.]/g, '') || '.avi';
  const inputPath = path.join(tmpDir, `input${ext}`);
  const outputPath = path.join(tmpDir, 'output.mp4');

  try {
    await fs.promises.writeFile(inputPath, rawBody);
    await execFileAsync('/usr/bin/ffmpeg', [
      '-y',
      '-i', inputPath,
      '-c:v', 'libx264',
      '-preset', 'veryfast',
      '-crf', '23',
      '-pix_fmt', 'yuv420p',
      '-movflags', '+faststart',
      '-an',
      outputPath,
    ], { timeout: 90000 });

    const mp4Buffer = await fs.promises.readFile(outputPath);
    res.setHeader('Content-Type', 'video/mp4');
    res.send(mp4Buffer);
  } catch (err) {
    const message = err instanceof Error ? err.message : 'Gagal mengonversi video';
    res.status(500).json({ error: `Transkode video gagal: ${message}` });
  } finally {
    fs.promises.rm(tmpDir, { recursive: true, force: true }).catch(() => {});
  }
});

// Optional Telegram Bot relay endpoint (keeps photo + message dispatch reliable)
app.post('/api/telegram/send', async (req, res) => {
  try {
    const { botToken, chatId, caption, imageDataUrl } = req.body as {
      botToken?: string;
      chatId?: string;
      caption?: string;
      imageDataUrl?: string;
    };

    if (!botToken || !chatId) {
      res.status(400).json({ ok: false, description: 'Bot Token dan Chat ID wajib diisi.' });
      return;
    }

    const cleanToken = botToken.trim();
    const cleanChatId = chatId.trim();

    if (imageDataUrl && imageDataUrl.startsWith('data:image/')) {
      const base64Part = imageDataUrl.split(',')[1];
      const mimeMatch = imageDataUrl.match(/^data:(image\/[a-zA-Z0-9+.-]+);base64,/);
      const mimeType = mimeMatch ? mimeMatch[1] : 'image/jpeg';
      const ext = mimeType.includes('png') ? 'png' : 'jpg';
      const imgBytes = Buffer.from(base64Part, 'base64');

      const form = new FormData();
      form.append('chat_id', cleanChatId);
      form.append('caption', caption || 'PERINGATAN DARURAT: Kecelakaan Terdeteksi');
      form.append('parse_mode', 'HTML');
      form.append('photo', new Blob([imgBytes], { type: mimeType }), `accident_snapshot.${ext}`);

      const tgResp = await fetch(`https://api.telegram.org/bot${cleanToken}/sendPhoto`, {
        method: 'POST',
        body: form,
      });
      const tgJson = await tgResp.json();
      res.status(tgResp.status).json(tgJson);
      return;
    }

    const tgResp = await fetch(`https://api.telegram.org/bot${cleanToken}/sendMessage`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        chat_id: cleanChatId,
        text: caption || 'PERINGATAN DARURAT: Kecelakaan Terdeteksi',
        parse_mode: 'HTML',
      }),
    });
    const tgJson = await tgResp.json();
    res.status(tgResp.status).json(tgJson);
  } catch (err) {
    const message = err instanceof Error ? err.message : 'Telegram dispatch error';
    res.status(500).json({ ok: false, description: message });
  }
});

async function startServer() {
  const isProd = process.env.NODE_ENV === 'production' && fs.existsSync(path.join(ROOT_DIR, 'dist', 'index.html'));

  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.join(ROOT_DIR, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`RoadWatch server running at http://0.0.0.0:${PORT}`);
  });
}

startServer();
