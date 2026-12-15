#!/usr/bin/env python3
"""Q4F pack-side quantiser (mirrors llama.cpp `quantize_row_q4f_ref`).

block_q4f, 256 values = 8 sub-blocks of 32:
    f16 d              outer scale of the 256 values
    u8  sc[8]          E4M3 scale   of each sub-block, divided by d
    u8  mn[8]          E4M3 minimum of each sub-block, divided by d
    u8  qs[128]        8 x 16 B, even k = low nibble (k-order nibbles)
w[k] = d * (sc[sb] * q[k] + mn[sb])

The codes are derived from the DECODED E4M3 scale/min (not the ideal ones), and the
scale is bumped one E4M3 ULP when rounding it down would clip the top code.
"""
import struct
import numpy as np

QK = 256
SUB = 32
BLOCK_BYTES = 160

# ---- E4M3 (1 sign, 4 exp, 3 mantissa) ----
_E4M3_VAL = np.zeros(256, dtype=np.float32)
for c in range(256):
    sign = -1.0 if (c & 0x80) else 1.0
    e = (c >> 3) & 0xF
    m = c & 7
    _E4M3_VAL[c] = sign * ((m / 8.0) / 64.0 if e == 0 else (1.0 + m / 8.0) * 2.0 ** (e - 7))

def e4m3_to_f32(c: int) -> float:
    return float(_E4M3_VAL[c])

def f32_to_e4m3(v: float) -> int:
    sign = 0x80 if v < 0 else 0
    a = abs(v)
    if not np.isfinite(a) or a > 448.0:
        a = 448.0
    if a < 0.0009765625:
        return sign
    if a < 0.001953125:
        m = int(round(a * 512.0))
        return sign | (7 if m > 7 else m)
    e = int(np.floor(np.log2(a))) + 1          # frexp exponent
    fr = a / (2.0 ** e) if e > 0 else a * (2.0 ** -e)
    fr = fr * 2.0                               # in [1,2)
    man = int(round((fr - 1.0) * 8.0))
    ex = e + 6
    if man == 8:
        man, ex = 0, ex + 1
    if ex >= 15:
        return sign | (15 << 3) | 6
    if ex <= 0:
        return sign
    return sign | (ex << 3) | man

# ---- block codec ----
def quant_block(x: np.ndarray) -> bytes:
    """x: 256 floats -> 160 bytes: qs[128]@0, sc[8]@128, mn[8]@136, d@144, pad 14."""
    assert x.shape == (QK,)
    amax = float(np.max(np.abs(x)))
    d = amax if amax > 0 else 1.0
    d16 = float(np.float16(d))
    out = bytearray(BLOCK_BYTES)
    sc = np.zeros(8, dtype=np.uint8)
    mn = np.zeros(8, dtype=np.uint8)
    codes = np.zeros(QK, dtype=np.uint8)
    for sb in range(QK // SUB):
        xs = x[sb*SUB:(sb+1)*SUB]
        vmin, vmax = float(xs.min()), float(xs.max())
        b = (vmax - vmin) / 15.0
        c = f32_to_e4m3(b / d)
        if e4m3_to_f32(c) < b / d:              # never round the step down
            c = (c + 1) & 0xFF
        m = f32_to_e4m3(vmin / d)
        sd = e4m3_to_f32(c)
        md = e4m3_to_f32(m)
        is_ = 1.0 / sd if sd > 0 else 0.0
        q = np.rint((xs / d - md) * is_)
        codes[sb*SUB:(sb+1)*SUB] = np.clip(q, 0, 15).astype(np.uint8)
        sc[sb], mn[sb] = c, m
    packed = (codes[0::2] | (codes[1::2] << 4)).astype(np.uint8)
    assert packed.shape == (128,)
    out[0:128] = packed.tobytes()
    out[128:136] = sc.tobytes()
    out[136:144] = mn.tobytes()
    struct.pack_into('<e', out, 144, d16)
    assert len(out) == BLOCK_BYTES
    return bytes(out)

def dequant_block(blk: bytes) -> np.ndarray:
    d = float(np.frombuffer(blk, dtype='<f2', count=1, offset=144)[0])
    sc = np.frombuffer(blk, dtype=np.uint8, count=8, offset=128)
    mn = np.frombuffer(blk, dtype=np.uint8, count=8, offset=136)
    qs = np.frombuffer(blk, dtype=np.uint8, count=128, offset=0)
    lo = (qs & 0x0F).astype(np.float32)
    hi = (qs >> 4).astype(np.float32)
    codes = np.empty(256, dtype=np.float32)
    codes[0::2] = lo
    codes[1::2] = hi
    y = np.empty(256, dtype=np.float32)
    for sb in range(8):
        s = e4m3_to_f32(int(sc[sb])) * d
        m = e4m3_to_f32(int(mn[sb])) * d
        y[sb*SUB:(sb+1)*SUB] = s * codes[sb*SUB:(sb+1)*SUB] + m
    return y

if __name__ == '__main__':
    rng = np.random.default_rng(7)
    x = (rng.random(256*64, dtype=np.float32) * 3.0 - 1.5) + 0.3*np.sin(np.arange(256*64)*0.01)
    data = b''.join(quant_block(x[i*QK:(i+1)*QK]) for i in range(64))
    y = np.concatenate([dequant_block(data[i*BLOCK_BYTES:(i+1)*BLOCK_BYTES]) for i in range(64)])
    err = np.sqrt(np.mean((y - x) ** 2))
    # bound: per sub-block step d*sc, uniform error -> step/sqrt(12)
    expe = 0.0
    for i in range(64):
        blk = data[i*BLOCK_BYTES:(i+1)*BLOCK_BYTES]
        d = float(np.frombuffer(blk, dtype='<f2', count=1, offset=144)[0])
        sc = np.frombuffer(blk, dtype=np.uint8, count=8, offset=128)
        for sb in range(8):
            st = d * e4m3_to_f32(int(sc[sb]))
            expe += st*st/12.0*SUB
    print("bytes=%d  bpw=%.4f  rel RMS=%.5f  bound=%.5f  ratio=%.3f" % (
        len(data), 8.0*len(data)/(256*64), err/np.sqrt(np.mean(x**2)),
        np.sqrt(expe/(256*64)) / np.sqrt(np.mean(x**2)), err/np.sqrt(expe/(256*64))))
