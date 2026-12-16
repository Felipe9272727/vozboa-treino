#!/bin/bash
# Ambiente leve do ajuste fino: espeak-ng 1.52.0 (igual ao celular), torch CPU, código do Kokoro (Apache 2.0) e pesos.
set -e
sudo apt-get update -q
sudo apt-get install -yq ffmpeg libsndfile1 autoconf automake libtool pkg-config make gcc g++ > /dev/null
git clone -q --depth 1 --branch 1.52.0 https://github.com/espeak-ng/espeak-ng.git /tmp/espeak
(cd /tmp/espeak && ./autogen.sh > /dev/null && ./configure --prefix=/usr/local > /dev/null && make > /dev/null 2>&1 && sudo make install > /dev/null && sudo ldconfig)
espeak-ng --version
pip install -q torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -q kokoro --no-deps
pip install -q transformers loguru huggingface_hub soundfile pyarrow scipy numpy
H=https://huggingface.co/hexgrad/Kokoro-82M/resolve/main
curl -sSL -o config.json $H/config.json
curl -sSL -o kokoro-v1_0.pth $H/kokoro-v1_0.pth
curl -sSL -o pm_alex.pt $H/voices/pm_alex.pt
python -c "import kokoro.model; print('kokoro ok')"
