"""
labeling_absa.py
================
Web app untuk anotasi GOLD dataset ABSA (Aspect-Based Sentiment Analysis).

- Data mentah (RAW_FILE = data/comments.csv, 1766 baris) TIDAK PERNAH diubah.
- 1766 baris DIBAGI RATA (non-overlap) ke 5 anotator (~353 baris/orang),
  pembagian acak tapi deterministik (ASSIGN_SEED) supaya tetap sama tiap
  kali app di-restart. Beda dari labeling.py (sentimen dokumen) yang dulu
  SEMUA orang label SEMUA baris yang sama untuk hitung agreement -- di sini
  setiap baris cuma dilabel SATU orang karena datanya dibagi habis.
- Untuk tiap komentar, anotator menandai sentimen (Tidak Dibahas / Negatif /
  Netral / Positif) untuk tiap-tiap 5 kategori aspek, plus catatan opsional
  aspect/opinion term.
- Auto-save per klik "Simpan & Lanjut", file csv per orang sendiri-sendiri
  (aman kalau dikerjakan bareng-bareng lewat git, tidak akan conflict).

Cara kerja:
- Pilih nama dulu di halaman awal
- Komentar ditampilkan satu-satu, lengkap dengan 5 baris aspek
- Klik tombol sentimen untuk tiap aspek yang DIBAHAS di komentar itu
  (default semua "Tidak Dibahas" -- cukup klik yang relevan saja)
- Tombol "Simpan & Lanjut" / Enter untuk konfirmasi & pindah ke komentar berikutnya
- Tombol "Previous" untuk balik ke komentar sebelumnya (revisi)

Usage:
    python labeling_absa.py
    Buka browser: http://localhost:5001

    Ngrok otomatis ikut jalan; link publiknya dicetak di terminal.
    (butuh ngrok terpasang di PATH + authtoken sudah diset)
"""

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request

PORT = 5001


def _siapkan():
    """Pasang paket yang belum ada (flask, pandas)."""
    for mod in ("flask", "pandas"):
        try:
            __import__(mod)
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", mod])


_siapkan()

import random
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

# ============================================================================
# PATH CONFIG
# ============================================================================

BASE_DIR = Path(__file__).resolve().parent

RAW_FILE = BASE_DIR.parent / "data" / "comments.csv"   # data mentah, TIDAK disentuh
OUTPUT_DIR = BASE_DIR                                  # tiap orang punya file sendiri di sini
BACKUP_DIR = BASE_DIR / "backups"                      # cadangan berkala, folder terpisah dari file utama
BACKUP_EVERY = 10                                      # simpan 1 cadangan tiap kelipatan 10 komentar selesai

ANNOTATORS = ["Shafwa", "Hans", "Gerald", "Clay", "Baqhiz"]
ASSIGN_SEED = 42   # jangan diubah -> supaya pembagian data per orang tetap sama

ASPECTS = [
    {"key": "program_kebijakan", "label": "Program & Kebijakan (dalam & luar negeri, mis. MBG, nuklir/Iran)"},
    {"key": "dampak", "label": "Dampak bagi Masyarakat"},
    {"key": "pribadi_presiden", "label": "Pribadi Presiden (gaya bicara & pribadi)"},
    {"key": "pemerintahan_umum", "label": "Pemerintahan Umum (menteri, DPR/MPR, di luar pribadi presiden)"},
]
SENTIMENT_CHOICES = ["tidak_dibahas", "negatif", "netral", "positif"]
SENTIMENT_LABELS = {"tidak_dibahas": "Tidak Dibahas", "negatif": "Negatif",
                    "netral": "Netral", "positif": "Positif"}

# ============================================================================
# STATE
# ============================================================================

state = {
    'dfs': {},       # nama -> dataframe milik orang itu (subset yang ditugaskan)
    'sessions': {},  # nama -> {'queue': [list of df index], 'pos': int}
}

# ============================================================================
# PEMBAGIAN DATA (deterministik, non-overlap)
# ============================================================================

def build_assignment():
    """Acak urutan baris (seed tetap) lalu bagi rata ke 5 anotator. Non-overlap."""
    raw = pd.read_csv(RAW_FILE, dtype=str)
    n = len(raw)
    idx = list(range(n))
    random.Random(ASSIGN_SEED).shuffle(idx)

    k = len(ANNOTATORS)
    base, extra = divmod(n, k)
    assignment = {}
    start = 0
    for i, name in enumerate(ANNOTATORS):
        size = base + (1 if i < extra else 0)
        assignment[name] = idx[start:start + size]
        start += size
    return raw, assignment


_RAW_DF, _ASSIGNMENT = build_assignment()

# ============================================================================
# LOAD / SAVE (per orang, file terpisah)
# ============================================================================

def output_path(name):
    return OUTPUT_DIR / f"aspek_{name.lower()}.csv"


def load_person_df(name):
    """Load file csv punya 1 orang. Kalau belum ada, bikin dari subset RAW_FILE
    yang sudah ditugaskan ke orang itu (lihat build_assignment)."""
    if name in state['dfs']:
        return state['dfs'][name]

    path = output_path(name)
    if path.exists():
        df = pd.read_csv(path, dtype=str)
    else:
        rows = _RAW_DF.iloc[_ASSIGNMENT[name]].reset_index(drop=True).copy()
        for a in ASPECTS:
            rows[f"{a['key']}_sentimen"] = "tidak_dibahas"
        rows["catatan_terms"] = ""
        rows["status"] = ""
        df = rows
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False, encoding="utf-8")

    df["comment_text"] = df["comment_text"].fillna("")
    for a in ASPECTS:
        col = f"{a['key']}_sentimen"
        if col not in df.columns:
            df[col] = "tidak_dibahas"
        df[col] = df[col].fillna("tidak_dibahas")
    if "catatan_terms" not in df.columns:
        df["catatan_terms"] = ""
    df["catatan_terms"] = df["catatan_terms"].fillna("")
    if "status" not in df.columns:
        df["status"] = ""
    df["status"] = df["status"].fillna("")

    state['dfs'][name] = df
    return df


def save_person_df(name):
    """Simpan progres anotator ke CSV, tahan terhadap proses yang tiba-tiba
    ke-kill/berhenti di tengah jalan: tulis ATOMIC (file sementara lalu
    os.replace()) + cadangan berkala ke folder backups/ tiap BACKUP_EVERY
    komentar selesai. Lihat labeling_absa.py untuk penjelasan lengkap."""
    path = output_path(name)
    df = state['dfs'][name]

    fd, tmp_path = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.stem}_", suffix=".tmp")
    os.close(fd)
    try:
        df.to_csv(tmp_path, index=False, encoding='utf-8')
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise

    n_done = int((df['status'] == 'selesai').sum())
    if n_done > 0 and n_done % BACKUP_EVERY == 0:
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        shutil.copy2(path, BACKUP_DIR / f"{path.stem}_{n_done}_{ts}.csv")


def get_session(name):
    """Ambil (atau bikin) antrian & posisi buat 1 orang. Antrian = semua baris
    yang ditugaskan ke orang itu, urut sesuai file (sudah diacak saat dibuat)."""
    if name not in state['sessions']:
        df = load_person_df(name)
        queue = df.index.tolist()
        # mulai dari baris pertama yang belum 'selesai', biar lanjut dari terakhir berhenti
        pos = 0
        for i, idx in enumerate(queue):
            if df.at[idx, 'status'] != 'selesai':
                pos = i
                break
        else:
            pos = len(queue)
        state['sessions'][name] = {'queue': queue, 'pos': pos}
    return state['sessions'][name]

# ============================================================================
# ROUTES
# ============================================================================

@app.route('/')
def index():
    name = request.args.get('labeler', '')

    if name not in ANNOTATORS:
        return render_template_string(SELECT_HTML, labelers=ANNOTATORS)

    try:
        df = load_person_df(name)
        sess = get_session(name)
        queue, pos = sess['queue'], sess['pos']

        total = len(queue)
        reviewed = sum(1 for idx in queue if df.at[idx, 'status'] == 'selesai')

        if not queue or pos >= total:
            return render_template_string(DONE_HTML, name=name, total=total)

        df_idx = queue[pos]
        row = df.loc[df_idx]

        current = {a['key']: row[f"{a['key']}_sentimen"] for a in ASPECTS}

        return render_template_string(
            MAIN_HTML,
            name=name,
            progress=(reviewed / total * 100) if total else 0,
            progress_bar=f"{reviewed}/{total}",
            username=row['username'],
            comment_text=str(row['comment_text']),
            likes_count=row['likes_count'],
            post_url=row['post_url'],
            has_prev=(pos > 0),
            aspects=ASPECTS,
            sentiment_choices=SENTIMENT_CHOICES,
            sentiment_labels=SENTIMENT_LABELS,
            current=current,
            catatan=row.get('catatan_terms', ''),
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"Error: {e}", 500


@app.route('/label', methods=['POST'])
def label_comment():
    try:
        name = request.args.get('labeler', '')
        if name not in ANNOTATORS:
            return jsonify({'error': 'anotator tidak valid'}), 400

        payload = request.get_json(silent=True) or {}
        aspects = payload.get('aspects', {})
        catatan = payload.get('catatan', '')

        for a in ASPECTS:
            val = aspects.get(a['key'], 'tidak_dibahas')
            if val not in SENTIMENT_CHOICES:
                return jsonify({'error': f"Nilai tidak valid untuk {a['key']}: {val}"}), 400

        df = load_person_df(name)
        sess = get_session(name)
        queue, pos = sess['queue'], sess['pos']

        if pos >= len(queue):
            return jsonify({'error': 'Semua komentar sudah dilabel'}), 400

        df_idx = queue[pos]
        for a in ASPECTS:
            df.at[df_idx, f"{a['key']}_sentimen"] = aspects.get(a['key'], 'tidak_dibahas')
        df.at[df_idx, 'catatan_terms'] = catatan
        df.at[df_idx, 'status'] = 'selesai'
        save_person_df(name)

        sess['pos'] += 1

        if sess['pos'] >= len(queue):
            return jsonify({'done': True, 'message': f'✅ {name} sudah selesai anotasi {len(queue)} komentar!'})

        return jsonify({'success': True})
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/previous', methods=['POST'])
def previous_comment():
    try:
        name = request.args.get('labeler', '')
        if name not in ANNOTATORS:
            return jsonify({'error': 'anotator tidak valid'}), 400

        sess = get_session(name)
        if sess['pos'] <= 0:
            return jsonify({'error': 'Sudah di komentar paling awal'}), 400
        sess['pos'] -= 1
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ============================================================================
# HTML
# ============================================================================

SELECT_HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Anotasi ABSA</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, #0f766e 0%, #134e4a 100%);
            min-height: 100vh; display: flex; justify-content: center; align-items: center;
            padding: 30px 16px;
        }
        .container {
            background: white; border-radius: 14px; box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            max-width: 380px; width: 100%; padding: 32px 26px; text-align: center;
        }
        h1 { font-size: 20px; margin-bottom: 6px; }
        p { font-size: 14px; color: #666; margin-bottom: 22px; }
        a.pick {
            display: block; padding: 16px; margin-bottom: 12px; border-radius: 10px;
            background: #f0f5f4; color: #333; text-decoration: none; font-weight: 700;
            font-size: 16px;
        }
        a.pick:hover { background: #0f766e; color: white; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Anotasi Gold Dataset ABSA</h1>
        <p>Ini siapa yang anotasi?</p>
        {% for l in labelers %}
        <a class="pick" href="/?labeler={{ l }}">{{ l }}</a>
        {% endfor %}
    </div>
</body>
</html>
"""

MAIN_HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Anotasi ABSA - {{ name }}</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, #0f766e 0%, #134e4a 100%);
            min-height: 100vh; display: flex; justify-content: center; align-items: flex-start;
            padding: 30px 16px;
        }
        .container {
            background: white; border-radius: 14px; box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            max-width: 560px; width: 100%; padding: 26px 24px;
        }
        .top-bar { display: flex; align-items: center; gap: 14px; margin-bottom: 6px; }
        .progress { flex: 1; }
        .progress-bar { width: 100%; height: 8px; background: #e0e0e0; border-radius: 10px; overflow: hidden; margin-bottom: 8px; }
        .progress-fill { height: 100%; background: linear-gradient(90deg, #0f766e 0%, #134e4a 100%); width: {{ progress }}%; }
        .progress-text { font-size: 14px; color: #666; font-weight: 500; }
        .btn-prev {
            flex-shrink: 0; background: #f0f5f4; color: #555; border: none;
            border-radius: 8px; padding: 10px 16px; font-size: 14px; font-weight: 600; cursor: pointer;
        }
        .btn-prev:disabled { opacity: 0.35; cursor: not-allowed; }
        .who { font-size: 12px; color: #999; text-align: right; margin-bottom: 14px; }
        .who a { color: #0f766e; text-decoration: none; }

        .username { font-size: 17px; color: #333; margin-bottom: 10px; font-weight: 700; }
        .comment-text {
            font-size: 17px; color: #333; background: #f9f9f9; padding: 16px;
            border-radius: 10px; line-height: 1.5; margin-bottom: 14px;
            white-space: pre-wrap; word-break: break-word;
        }
        .meta { font-size: 13px; color: #999; margin-bottom: 18px; }
        .meta a { color: #0f766e; text-decoration: none; }

        .aspect-row { margin-bottom: 12px; }
        .aspect-label { font-size: 13px; font-weight: 700; color: #333; margin-bottom: 6px; }
        .sent-btns { display: flex; gap: 6px; }
        .sent-btn {
            flex: 1; padding: 9px 4px; border-radius: 8px; border: 2px solid #e2e2e2;
            background: white; font-size: 12px; font-weight: 600; cursor: pointer; color: #555;
            text-align: center;
        }
        .sent-btn[data-val="tidak_dibahas"].active { background: #868e96; border-color: #868e96; color: white; }
        .sent-btn[data-val="negatif"].active { background: #ff6b6b; border-color: #ff6b6b; color: white; }
        .sent-btn[data-val="netral"].active { background: #868e96; border-color: #868e96; color: white; }
        .sent-btn[data-val="positif"].active { background: #51cf66; border-color: #51cf66; color: white; }

        .catatan-box { margin-top: 16px; }
        .catatan-box label { font-size: 12px; color: #999; display: block; margin-bottom: 4px; }
        .catatan-box textarea {
            width: 100%; border: 1px solid #ddd; border-radius: 8px; padding: 8px;
            font-size: 13px; resize: vertical; min-height: 44px; font-family: inherit;
        }

        .submit-btn {
            width: 100%; margin-top: 18px; padding: 14px; border: none; border-radius: 10px;
            background: #0f766e; color: white; font-size: 16px; font-weight: 700; cursor: pointer;
        }
        .submit-btn:hover { background: #0c5c56; }
        .hint { margin-top: 14px; font-size: 12px; color: #999; text-align: center; }
        .loading { opacity: 0.5; pointer-events: none; }
    </style>
</head>
<body>
    <div class="container">
        <div class="top-bar">
            <button class="btn-prev" id="prevBtn" onclick="goPrevious()" {{ 'disabled' if not has_prev else '' }}>
                ↑ Previous
            </button>
            <div class="progress">
                <div class="progress-bar"><div class="progress-fill"></div></div>
                <div class="progress-text">{{ progress_bar }} selesai</div>
            </div>
        </div>
        <div class="who">{{ name }} &nbsp;·&nbsp; <a href="/">ganti orang</a></div>

        <div class="username">@{{ username }}</div>
        <div class="comment-text">{{ comment_text }}</div>
        <div class="meta">
            ❤️ {{ likes_count }} &nbsp;|&nbsp;
            <a href="{{ post_url }}" target="_blank">buka post →</a>
        </div>

        {% for a in aspects %}
        <div class="aspect-row">
            <div class="aspect-label">{{ a.label }}</div>
            <div class="sent-btns" id="row-{{ a.key }}">
                {% for c in sentiment_choices %}
                <button type="button" class="sent-btn{{ ' active' if current[a.key] == c else '' }}"
                        data-val="{{ c }}" onclick="pick('{{ a.key }}', '{{ c }}')">{{ sentiment_labels[c] }}</button>
                {% endfor %}
            </div>
        </div>
        {% endfor %}

        <div class="catatan-box">
            <label>Catatan aspect/opinion term (opsional, bebas format)</label>
            <textarea id="catatan">{{ catatan }}</textarea>
        </div>

        <button class="submit-btn" onclick="submitLabel()">Simpan & Lanjut →</button>
        <div class="hint">💡 Klik sentimen tiap aspek yang dibahas, default "Tidak Dibahas" untuk sisanya. Enter = Simpan & Lanjut.</div>
    </div>

    <script>
        const LABELER = {{ name | tojson }};
        const ASPECT_KEYS = {{ aspects | map(attribute='key') | list | tojson }};
        const current = {{ current | tojson }};

        function pick(key, val) {
            current[key] = val;
            document.querySelectorAll('#row-' + key + ' .sent-btn').forEach(b => {
                b.classList.toggle('active', b.dataset.val === val);
            });
        }

        function setLoading(state) {
            document.querySelectorAll('.submit-btn, .btn-prev, .sent-btn').forEach(b => {
                if (state) b.classList.add('loading'); else b.classList.remove('loading');
            });
        }

        function submitLabel() {
            setLoading(true);
            fetch('/label?labeler=' + encodeURIComponent(LABELER), {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ aspects: current, catatan: document.getElementById('catatan').value })
            })
            .then(r => r.json().catch(() => { throw new Error('Server error, cek terminal Flask.'); }))
            .then(data => {
                if (data.error) { alert('Error: ' + data.error); setLoading(false); return; }
                if (data.done) {
                    document.body.innerHTML = '<div class="container" style="text-align:center;margin-top:50px;max-width:480px;"><h1 style="color:#51cf66;font-size:48px;">✅</h1><h2>' + data.message + '</h2></div>';
                } else if (data.success) { location.reload(); }
            })
            .catch(e => { alert('Error: ' + e.message); setLoading(false); });
        }

        function goPrevious() {
            setLoading(true);
            fetch('/previous?labeler=' + encodeURIComponent(LABELER), { method: 'POST' })
            .then(r => r.json().catch(() => { throw new Error('Server error.'); }))
            .then(data => {
                if (data.error) { setLoading(false); return; }
                if (data.success) location.reload();
            })
            .catch(e => { alert('Error: ' + e.message); setLoading(false); });
        }

        document.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && document.activeElement.tagName !== 'TEXTAREA') submitLabel();
        });
    </script>
</body>
</html>
"""

DONE_HTML = """
<!DOCTYPE html>
<html><head><title>Done!</title>
<style>
    * { margin:0; padding:0; }
    body { font-family:-apple-system,sans-serif; background:linear-gradient(135deg,#0f766e,#134e4a);
        min-height:100vh; display:flex; justify-content:center; align-items:center; padding:20px; }
    .container { background:white; border-radius:12px; box-shadow:0 20px 60px rgba(0,0,0,0.3);
        max-width:480px; width:100%; padding:50px; text-align:center; }
    h1 { font-size:72px; margin-bottom:20px; }
    h2 { font-size:22px; color:#333; margin-bottom:15px; }
    a { color: #0f766e; }
</style></head>
<body><div class="container">
    <h1>✅</h1>
    <h2>{{ name }}, semua {{ total }} komentar udah dianotasi!</h2>
    <p><a href="/">← ganti orang</a></p>
</div></body></html>
"""

# ============================================================================
# NGROK
# ============================================================================

def _mulai_ngrok():
    """Jalankan ngrok (yang sudah terpasang di laptop) ke PORT, lalu baca link
    publiknya dari API lokal ngrok. Return (proses, url); url kosong kalau gagal."""
    exe = shutil.which("ngrok")
    if not exe:
        print("⚠️  ngrok tidak ketemu di PATH, link ngrok dilewati. "
              "Pasang dulu dari https://ngrok.com/download", flush=True)
        return None, ""
    proc = subprocess.Popen(
        [exe, "http", str(PORT)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    for _ in range(30):
        time.sleep(0.5)
        if proc.poll() is not None:
            break  # ngrok langsung mati (biasanya authtoken belum diset)
        try:
            with urllib.request.urlopen("http://127.0.0.1:4040/api/tunnels", timeout=2) as r:
                for t in json.load(r).get("tunnels", []):
                    if t.get("public_url", "").startswith("https"):
                        return proc, t["public_url"]
        except Exception:
            pass
    print("⚠️  Link ngrok belum muncul. Cek apakah authtoken sudah diset "
          "(ngrok config add-authtoken <TOKEN>) dan tidak ada ngrok lain yang jalan.", flush=True)
    return proc, ""

# ============================================================================
# RUN
# ============================================================================

if __name__ == '__main__':
    print("\n" + "=" * 70)
    print("ANOTASI GOLD DATASET ABSA (1 file csv per orang, non-overlap)")
    print("=" * 70)

    if not RAW_FILE.exists():
        print(f"❌ {RAW_FILE} not found!")
        sys.exit(1)

    print(f"\nTotal data: {len(_RAW_DF)} baris, dibagi ke {len(ANNOTATORS)} anotator:")
    for name in ANNOTATORS:
        print(f"  {name:10s}: {len(_ASSIGNMENT[name])} baris")

    ngrok_proc, ngrok_url = _mulai_ngrok()

    print(f"\n🌐 Lokal : http://localhost:{PORT}")
    if ngrok_url:
        print("\n" + "=" * 70)
        print(f"🔗 LINK NGROK (kirim ke anotator): {ngrok_url}")
        print("=" * 70)
    print("⌨️  Klik sentimen tiap aspek, Enter = Simpan & Lanjut")
    print("   Tekan Ctrl+C untuk berhenti (ngrok ikut mati).\n")

    try:
        app.run(debug=False, host='0.0.0.0', port=PORT)
    finally:
        if ngrok_proc:
            ngrok_proc.terminate()
