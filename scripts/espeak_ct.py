"""espeak-ng via ctypes: áudio + tempo de início de cada fonema (IPA). Usado como 'régua' para alinhar fala real."""
import ctypes as C
import numpy as np

_lib = C.CDLL("libespeak-ng.so")


class _Ev(C.Structure):
    class _Id(C.Union):
        _fields_ = [("number", C.c_int), ("name", C.c_char_p), ("string", C.c_char * 8)]
    _fields_ = [("type", C.c_int), ("unique_identifier", C.c_uint), ("text_position", C.c_int), ("length", C.c_int),
                ("audio_position", C.c_int), ("sample", C.c_int), ("user_data", C.c_void_p), ("id", _Id)]


_CB = C.CFUNCTYPE(C.c_int, C.POINTER(C.c_short), C.c_int, C.POINTER(_Ev))
_estado = {"audio": [], "ev": []}


def _cb(wav, n, ev):
    if n > 0:
        _estado["audio"].append(np.ctypeslib.as_array(wav, shape=(n,)).copy())
    i = 0
    while ev[i].type != 0:
        e = ev[i]
        if e.type == 7:
            _estado["ev"].append((e.audio_position, bytes(e.id.string).split(b"\0")[0].decode("utf-8", "replace")))
        elif e.type == 1:
            _estado["ev"].append((e.audio_position, "#"))          # início de palavra
        i += 1
    return 0


_cb_ref = _CB(_cb)
SR = _lib.espeak_Initialize(2, 200, None, 1 | 2)         # SYNCHRONOUS, eventos de fonema em IPA
_lib.espeak_SetSynthCallback(_cb_ref)
_voz_atual = [None]


def sintetizar(texto, voz="pt-br", rate=175):
    if _voz_atual[0] != voz:
        _lib.espeak_SetVoiceByName(voz.encode()); _voz_atual[0] = voz
    _lib.espeak_SetParameter(1, rate, 0)                  # espeakRATE
    _estado["audio"].clear(); _estado["ev"].clear()
    b = texto.encode("utf-8") + b"\0"
    _lib.espeak_Synth(b, len(b), 0, 1, 0, 1, None, None)  # POS_CHARACTER, espeakCHARS_UTF8
    audio = np.concatenate(_estado["audio"]).astype(np.float32) / 32768 if _estado["audio"] else np.zeros(1, np.float32)
    fon = [(ms / 1000.0, p) for ms, p in _estado["ev"]]
    return audio, SR, fon


if __name__ == "__main__":
    a, sr, f = sintetizar("Olá pessoal, hoje ninguém confia em ninguém.")
    print(sr, len(a) / sr, f)
