"""Ouvido 2: TTSDS2 (MIT, multilíngue) — quão perto da fala humana real cada sistema está (0-100 por fator)."""
import os, sys, glob, json
import torch, torchaudio
import huggingface_hub as _hh
_orig_dl = _hh.hf_hub_download
def _dl(*a, use_auth_token=None, **k):
    if use_auth_token and 'token' not in k: k['token'] = use_auth_token
    return _orig_dl(*a, **k)
_hh.hf_hub_download = _dl
# s3prl (dependência do TTSDS) chama APIs antigas do torchaudio/torch: remendos inofensivos
if not hasattr(torchaudio, 'set_audio_backend'): torchaudio.set_audio_backend = lambda *a, **k: None
if not hasattr(torchaudio, 'get_audio_backend'): torchaudio.get_audio_backend = lambda: 'sox_io'
from ttsds import BenchmarkSuite
from ttsds.util.dataset import DirectoryDataset
sis = sorted(d for d in glob.glob("ouv/sis/*") if glob.glob(d + "/*.wav"))
print("sistemas:", [os.path.basename(s) for s in sis], flush=True)
suite = BenchmarkSuite(datasets=[DirectoryDataset(s, name=os.path.basename(s)) for s in sis],
                       reference_datasets=[DirectoryDataset("ouv/ref", name="ref_ptbr")],
                       write_to_file="ouv/ttsds.csv", skip_errors=True, include_environment=False, multilingual=True)
suite.run()
ag = suite.get_aggregated_results()
print(ag.to_string() if hasattr(ag, "to_string") else ag)
try: ag.to_csv("ouv/agregado.csv")
except Exception as e: open("ouv/agregado.txt", "w").write(str(ag))
