#!/usr/bin/env python3
"""Minimal GGUF reader + Q4F expert quantiser (pack prototype for strata).

Reads a BF16 GGUF, finds blk.N.ffn_gate_exps / ffn_up_exps / ffn_down_exps and prints
their geometry; with `--expert N` it quantises expert N's gate rows to Q4F and reports the
round-trip error against the source, so the pack data path can be checked before writing.
"""
import struct, sys, os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q4f_quant import quant_block, dequant_block, BLOCK_BYTES, QK

GGUF_MAGIC = 0x46554747
F16, F32, BF16 = 1, 0, 30
Q6_K, Q5_K = 14, 13

class GGUF:
    def __init__(self, path):
        self.f = open(path, 'rb', buffering=1 << 20)
        magic, ver = struct.unpack('<II', self.f.read(8))
        assert magic == GGUF_MAGIC, hex(magic)
        self.version = ver
        n_tensors, n_kv = struct.unpack('<QQ', self.f.read(16))
        self.kv = {}
        self.alignment = 32
        for _ in range(n_kv):
            k = self._str()
            t = struct.unpack('<I', self.f.read(4))[0]
            v = self._val(t)
            self.kv[k] = v
            if k == 'general.alignment' and isinstance(v, int):
                self.alignment = v
        self.tensors = {}
        for _ in range(n_tensors):
            name = self._str()
            nd = struct.unpack('<I', self.f.read(4))[0]
            dims = struct.unpack('<%dQ' % nd, self.f.read(8 * nd))
            tt = struct.unpack('<I', self.f.read(4))[0]
            off = struct.unpack('<Q', self.f.read(8))[0]
            self.tensors[name] = (dims, tt, off)
        pos = self.f.tell()
        self.data_start = (pos + self.alignment - 1) // self.alignment * self.alignment

    def _str(self):
        n = struct.unpack('<Q', self.f.read(8))[0]
        return self.f.read(n).decode('utf-8')

    def _val(self, t):
        if t == 7:  return struct.unpack('<?', self.f.read(1))[0]
        if t == 8:  return self._str()
        if t == 9:                        # array
            it = struct.unpack('<I', self.f.read(4))[0]
            n = struct.unpack('<Q', self.f.read(8))[0]
            return [self._val(it) for _ in range(n)]
        fmt = {0:'<B',1:'<b',2:'<H',3:'<h',4:'<I',5:'<i',6:'<f',10:'<Q',11:'<q',12:'<d'}.get(t)
        if fmt is None:
            raise RuntimeError('kv type %d' % t)
        return struct.unpack(fmt, self.f.read(struct.calcsize(fmt)))[0]

    def read(self, name):
        dims, tt, off = self.tensors[name]
        n = 1
        for d in dims: n *= d
        self.f.seek(self.data_start + off)
        return dims, tt, self.f.read(n * 4 if tt in (F32,) else (n * 2 if tt in (F16, BF16) else None))

    def read_n(self, name, nbytes):
        dims, tt, off = self.tensors[name]
        self.f.seek(self.data_start + off)
        return dims, tt, self.f.read(nbytes)

def bf16_to_f32(buf, n):
    u = np.frombuffer(buf, dtype='<u2', count=n).astype(np.uint32)
    return (u << 16).view(np.float32)

def main():
    path = sys.argv[1]
    g = GGUF(path)
    print('version %d, tensors %d, kv %d, data_start %d' % (g.version, len(g.tensors), len(g.kv), g.data_start))
    names = [n for n in g.tensors if 'ffn_' in n]
    for n in names[:6]:
        d, tt, off = g.tensors[n]
        print('  %-40s dims=%s type=%d' % (n, d, tt))
    if len(sys.argv) < 3:
        return
    expert = int(sys.argv[2])
    name = 'blk.0.ffn_gate_exps.weight'
    dims, tt, off = g.tensors[name]
    k, rows, nexp = dims[0], dims[1], dims[2]
    print('%s: ne0=%d ne1=%d ne2=%d type=%d' % (name, k, rows, nexp, tt))
    assert k % QK == 0 and tt == BF16
    # expert `expert`'s block: rows x k, row-major, k contiguous
    per_expert = k * rows * 2
    buf = g.read_n(name, per_expert * (expert + 1))[2]
    buf = buf[expert * per_expert:]
    x = bf16_to_f32(buf, k * rows).reshape(rows, k)
    nrows = 32                                     # a slice is enough to validate the path
    data = bytearray()
    for r in range(nrows):
        for b in range(k // QK):
            data += quant_block(np.ascontiguousarray(x[r, b*QK:(b+1)*QK]))
    y = np.empty((nrows, k), dtype=np.float32)
    p = 0
    for r in range(nrows):
        for b in range(k // QK):
            y[r, b*QK:(b+1)*QK] = dequant_block(bytes(data[p:p+BLOCK_BYTES]))
            p += BLOCK_BYTES
    ref = x[:nrows]
    err = np.sqrt(np.mean((y - ref) ** 2))
    print('rows=%d blocks=%d bytes=%d bpw=%.4f' % (nrows, nrows*k//QK, len(data), 8.0*len(data)/(nrows*k)))
    print('round-trip rel RMS = %.5f' % (err / np.sqrt(np.mean(ref ** 2))))

if __name__ == '__main__':
    main()
