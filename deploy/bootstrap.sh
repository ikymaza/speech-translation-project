#!/usr/bin/env bash
# Membangun ulang server S2S di Ubuntu 24.04 (jalankan sebagai root).
# Pakai: bash bootstrap.sh NAMA.duckdns.org ID_FILE_DRIVE_MODEL
set -euo pipefail

DOMAIN="${1:?Pakai: bash bootstrap.sh DOMAIN ID_FILE_DRIVE_MODEL}"
MODEL_ID="${2:?Pakai: bash bootstrap.sh DOMAIN ID_FILE_DRIVE_MODEL}"
EXPECTED_SHA_PREFIX="4f93c612eba7"
export DEBIAN_FRONTEND=noninteractive

echo "== [1/7] Paket dasar"
apt-get update
apt-get -y -o Dpkg::Options::="--force-confold" upgrade
apt-get install -y python3-venv python3-pip ffmpeg unzip caddy

echo "== [2/7] Kode aplikasi"
test -f /root/app_code.zip || { echo "app_code.zip tidak ada di /root"; exit 1; }
mkdir -p /root/app
cd /root/app
unzip -o /root/app_code.zip
mkdir -p data static/audio_output model/whisper_finetuned

echo "== [3/7] Python venv"
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip

echo "== [4/7] Library"
TORCH_VER=$(grep -i -E '^torch==' requirements.txt | head -1 | cut -d= -f3 || true)
if [ -n "$TORCH_VER" ]; then
  pip install "torch==${TORCH_VER}" --index-url https://download.pytorch.org/whl/cpu
else
  pip install torch --index-url https://download.pytorch.org/whl/cpu
fi
grep -v -i -E '^(torch|pywin32|pypiwin32)([=<>~ ]|$)' requirements.txt > req_linux.txt
pip install -r req_linux.txt
pip install sentencepiece deep-translator gdown

echo "== [5/7] Model fine-tuned"
gdown "$MODEL_ID" -O model/whisper_finetuned/model.safetensors
ACTUAL=$(sha256sum model/whisper_finetuned/model.safetensors | cut -c1-12)
echo "hash model: $ACTUAL"
if [ "$ACTUAL" != "$EXPECTED_SHA_PREFIX" ]; then
  echo "PERINGATAN: hash model tidak sama dengan yang diharapkan ($EXPECTED_SHA_PREFIX)"
fi

echo "== [6/7] Layanan s2s"
cat > /etc/systemd/system/s2s.service <<'EOF'
[Unit]
Description=S2S Flask app
After=network-online.target
Wants=network-online.target

[Service]
WorkingDirectory=/root/app
Environment=DIAGNOSTIC_ASR=0
Environment=MT_MODE=marian
Environment=PYTHONUNBUFFERED=1
ExecStart=/root/app/venv/bin/python app.py
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable --now s2s

echo "== [7/7] HTTPS (Caddy)"
cat > /etc/caddy/Caddyfile <<EOF
$DOMAIN {
    reverse_proxy 127.0.0.1:5000
}
EOF
systemctl restart caddy

echo "Menunggu aplikasi siap (pemuatan model bisa beberapa menit)..."
for i in $(seq 1 120); do
  if [ "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:5000/ || true)" = "200" ]; then
    echo "Aplikasi siap."
    break
  fi
  sleep 5
done
systemctl is-active s2s caddy || true
curl -sI "https://$DOMAIN" | head -3 || true