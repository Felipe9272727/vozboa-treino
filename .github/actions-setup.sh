#!/bin/bash
# Ambiente de treino: espeak-ng 1.52.0 (mesmo do celular), kikiri-tts + StyleTTS2 corrigido, torch CPU, pesos do Kokoro.
set -e
sudo apt-get update -q
sudo apt-get install -yq ffmpeg libsndfile1 autoconf automake libtool pkg-config make gcc g++
git clone -q --depth 1 --branch 1.52.0 https://github.com/espeak-ng/espeak-ng.git /tmp/espeak
(cd /tmp/espeak && ./autogen.sh > /dev/null && ./configure --prefix=/usr/local > /dev/null && make > /dev/null 2>&1 && sudo make install > /dev/null && sudo ldconfig)
espeak-ng --version
git clone -q --recurse-submodules https://github.com/semidark/kikiri-tts kikiri
pip install -q torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -q soundfile munch pydub pyyaml librosa nltk matplotlib accelerate transformers einops einops-exts tqdm \
  pyarrow pandas scipy Cython tensorboard huggingface_hub onnxruntime
(cd kikiri/StyleTTS2 && git clone -q https://github.com/resemble-ai/monotonic_align.git && cd monotonic_align && python setup.py build_ext --inplace > /dev/null && pip install -q .)
# CPU: o train_second.py vem com device fixo em "cuda"
for f in kikiri/StyleTTS2/*.py kikiri/StyleTTS2/Modules/*.py kikiri/StyleTTS2/Utils/*/*.py; do
  sed -i -e 's/"cuda"/"cpu"/g' -e "s/'cuda'/'cpu'/g" -e 's/\.cuda()/.cpu()/g' -e 's/torch\.cuda\.empty_cache()/None/g' "$f"
done
python - <<'PY'
import glob, re
for f in glob.glob('kikiri/StyleTTS2/**/*.py', recursive=True):
    s = open(f).read(); n = re.sub(r'([A-Za-z_][\w\.\[\]]*)\.get_device\(\)', r'\1.device', s)
    if n != s: open(f, 'w').write(n); print('get_device -> device:', f)
PY
grep -rn 'get_device\|cuda' kikiri/StyleTTS2/*.py kikiri/StyleTTS2/Modules/*.py | head -20 || true
grep -rn 'cuda' kikiri/StyleTTS2/train_first.py kikiri/StyleTTS2/train_second.py | head -20 || true
curl -sSL -o kokoro-v1_0.pth https://huggingface.co/hexgrad/Kokoro-82M/resolve/main/kokoro-v1_0.pth
python - <<'PY'
import torch
raw = torch.load('kokoro-v1_0.pth', map_location='cpu', weights_only=False)
strip = lambda sd: {k.replace('module.', ''): v for k, v in sd.items()}
torch.save({'net': {k: strip(raw[k]) for k in ['bert', 'bert_encoder', 'predictor', 'text_encoder', 'decoder']}}, 'kikiri/training/kokoro_base.pth')
print('pesos convertidos')
PY
