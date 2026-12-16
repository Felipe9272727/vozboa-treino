# vetores de voz do Kokoro (Apache 2.0) + juiz UTMOS22 em ONNX
set -e
pip install -q cma onnxruntime
mkdir -p voices
H=https://huggingface.co/hexgrad/Kokoro-82M/resolve/main/voices
for v in $(python -c "import sys; sys.path.insert(0,'kft'); import busca; print(' '.join(sorted(set(busca.TIMBRE+busca.PROSODIA))))"); do
  curl -sSL --retry 5 -o voices/$v.pt $H/$v.pt &
done; wait
curl -sSL --retry 5 -o utmos22_strong.onnx https://huggingface.co/OpenVoiceOS-Model-Exports/utmos-onnx/resolve/main/utmos22_strong.onnx
ls voices | wc -l; ls -la utmos22_strong.onnx
