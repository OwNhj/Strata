#!/usr/bin/env python3
"""Write a strata pack GGUF whose gate/up expert tensors are Q4F (type 44).

KV metadata is copied verbatim from the BF16 source GGUF; the tensor table holds, per layer,
blk.L.ffn_gate_exps.weight (Q4F), blk.L.ffn_up_exps.weight (Q4F) and blk.L.ffn_down_exps.weight
(Q6_K, copied from the Q5_K_XL pack), expert-major.  A matching native_experts.txt is written
with absolute offsets into this file.
"""
import sys, os, struct, subprocess
import numpy as np
import importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('qp', os.path.join(HERE, 'q4f_pack.py'))
qp = importlib.util.module_from_spec(spec); spec.loader.exec_module(qp)

SRC_BF16 = '/media/seirin/SSD2T_1/gguf/Qwen4-BF16/Qwen4-35B-A3B-BF16.gguf'
SRC_Q5K  = '/media/seirin/SSD2T_1/gguf/Qwen4-Q5KXL/qwen4-q5kxl-trunk40.gguf'
SRC_TXT  = '/media/seirin/SSD2T_1/gguf/Qwen4-Q5KXL/pack-trunk40/native_experts.txt'
QT = '/tmp/q4f_quant'
Q4F, Q6_K = 44, 14
GATE_B, DOWN_B = 512*8*160, 860160          # per expert (Q4F block 160 bytes)
BLOB_B = 2*GATE_B + DOWN_B
ALIGN = 32

def s16(s):
    b = s.encode(); return struct.pack('<Q', len(b)) + b

class Reader:
    def __init__(self, path):
        self.f = open(path, 'rb', buffering=1 << 20)
        magic, ver = struct.unpack('<II', self.f.read(8))
        assert magic == 0x46554747 and ver == 3, (hex(magic), ver)
        n_tensors, n_kv = struct.unpack('<QQ', self.f.read(16))
        self.kv = []
        for _ in range(n_kv):
            a = self.f.tell()
            self._skip_kv()
            self.kv.append((a, self.f.tell()))
        self.tensors = {}
        for _ in range(n_tensors):
            n = struct.unpack('<Q', self.f.read(8))[0]
            name = self.f.read(n).decode()
            nd = struct.unpack('<I', self.f.read(4))[0]
            dims = struct.unpack('<%dQ' % nd, self.f.read(8*nd))
            tt = struct.unpack('<I', self.f.read(4))[0]
            off = struct.unpack('<Q', self.f.read(8))[0]
            self.tensors[name] = (dims, tt, off)
        self.header_end = self.f.tell()
        self.data_start = (self.header_end + ALIGN - 1)//ALIGN*ALIGN
        self.raw = open(path, 'rb')

    def _skip_kv(self):
        n = struct.unpack('<Q', self.f.read(8))[0]; self.f.read(n)
        t = struct.unpack('<I', self.f.read(4))[0]
        self._skip_val(t)

    def _skip_val(self, t):
        if t == 7: self.f.read(1); return
        if t == 8:
            n = struct.unpack('<Q', self.f.read(8))[0]; self.f.read(n); return
        if t == 9:
            it = struct.unpack('<I', self.f.read(4))[0]
            n = struct.unpack('<Q', self.f.read(8))[0]
            for _ in range(n): self._skip_val(it)
            return
        fmt = {0:'<B',1:'<b',2:'<H',3:'<h',4:'<I',5:'<i',6:'<f',10:'<Q',11:'<q',12:'<d'}[t]
        self.f.read(struct.calcsize(fmt))

def main():
    out_path = sys.argv[1]; layers = [int(x) for x in sys.argv[2].split(',')]
    rd = Reader(SRC_BF16)
    kv_bytes = open(SRC_BF16, 'rb')
    kv_blob = b''
    for a, b in rd.kv:
        kv_bytes.seek(a); kv_blob += kv_bytes.read(b - a)

    down_src = {}
    for line in open(SRC_TXT):
        f = line.split()
        if not f or f[0].startswith('#'): continue
        down_src[int(f[0])] = int(f[7])

    want = []
    for L in layers:
        for suf, tt, per in (('gate_exps', Q4F, GATE_B), ('up_exps', Q4F, GATE_B), ('down_exps', Q6_K, DOWN_B)):
            nm = 'blk.%d.ffn_%s.weight' % (L, suf)
            want.append((nm, tt, per, L))

    infos = bytearray(); pos = 0; toc = {}
    for nm, tt, per, L in want:
        dims = rd.tensors[nm][0]
        infos += s16(nm) + struct.pack('<I', len(dims)) + struct.pack('<%dQ' % len(dims), *dims)
        infos += struct.pack('<I', tt) + struct.pack('<Q', pos)
        toc[nm] = (pos, per, L)
        pos += 256 * per

    head = struct.pack('<II', 0x46554747, 3) + struct.pack('<QQ', len(want), len(rd.kv)) + kv_blob + bytes(infos)
    head += b'\0' * ((-len(head)) % ALIGN)
    data_start = len(head)

    g = qp.GGUF(SRC_BF16)
    ds = open(SRC_Q5K, 'rb', buffering=1 << 24)
    out = open(out_path, 'wb', buffering=1 << 24)
    out.write(head)
    for L in layers:
        tf, qf = '/tmp/q4f_l.f32', '/tmp/q4f_l.bin'
        with open(tf, 'wb', buffering=1 << 24) as f:
            # the GGUF header declares three contiguous tensors per layer (gate, up, down): the body must be
            # written in that order too - all 256 gates, then all 256 ups (not interleaved per expert)
            for nm in ('blk.%d.ffn_gate_exps.weight' % L, 'blk.%d.ffn_up_exps.weight' % L):
                dims, tt, off = g.tensors[nm]
                for e in range(256):
                    g.f.seek(g.data_start + off + e * 2 * 512 * 2048)
                    x = qp.bf16_to_f32(g.f.read(2 * 512 * 2048), 512 * 2048)
                    f.write(x.astype(np.float32).tobytes())
        subprocess.run([QT, tf, qf], check=True)
        assert os.path.getsize(qf) == 256 * 2 * GATE_B
        with open(qf, 'rb', buffering=1 << 24) as q:
            out.write(q.read(256 * GATE_B))   # all gates
            out.write(q.read(256 * GATE_B))   # all ups
        for e in range(256):
            ds.seek(down_src[L] + e * DOWN_B)
            out.write(ds.read(DOWN_B))
        os.unlink(tf); os.unlink(qf)
        print('layer %d written, %.2f GB' % (L, out.tell()/1e9), flush=True)
    out.close()

    lines = ['# strata native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard]']
    base = os.path.basename(out_path)
    for L in layers:
        go = data_start + toc['blk.%d.ffn_gate_exps.weight' % L][0]
        uo = data_start + toc['blk.%d.ffn_up_exps.weight' % L][0]
        do = data_start + toc['blk.%d.ffn_down_exps.weight' % L][0]
        lines.append('%d 44 %d %d %d %d %d %d %s' % (L, Q6_K, L * 256 * BLOB_B, BLOB_B, go, uo, do, base))
    open(os.path.join(os.path.dirname(out_path), 'native_experts.txt'), 'w').write('\n'.join(lines) + '\n')
    print('wrote', out_path, os.path.getsize(out_path), 'data_start', data_start)

if __name__ == '__main__':
    main()
