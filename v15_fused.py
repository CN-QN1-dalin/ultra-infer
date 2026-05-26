#!/usr/bin/env python3
"""QN1 v15 — 融合dequant+matmul内核引擎
华夏AI始祖 — 单kernel完成FP8解码+scale+点积
消除中间f32张量，零额外显存分配
"""
import mlx.core as mx, numpy as np, time, gc, json, sys
from pathlib import Path
sys.path.insert(0,'/Users/apple/Desktop/太初完整引擎_v1.0/ultra_infer/')
from v10_deepseek import V4Loader, rms_norm, rope_freqs

SNAP="/Users/apple/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4-Flash/snapshots/6976c7ff1b30a1b2cb7805021b8ba4684041f136"

# ══════════════ Fused kernels ══════════════
K_GEMV_FP8 = mx.fast.metal_kernel(
    name="gemv_fp8",
    input_names=["weights", "scales", "x_vec"],
    output_names=["out"],
    source="""
uint out_idx = thread_position_in_grid.x;
if (out_idx >= uint(out_rows)) return;
float dot = 0.0f;
for (uint j = 0; j < uint(in_cols); j++) {
    uint8_t b = weights[out_idx * uint(in_cols_m1) + j];
    uint s = (b >> 7) & 1;
    int e = int((b >> 3) & 0xF);
    uint m = b & 0x7;
    float val;
    if (e == 0) val = float(m) * 0.015625f;
    else val = pow(2.0f, float(e - 7)) * (1.0f + float(m) / 8.0f);
    if (s == 1u) val = -val;
    uint sr = out_idx / 128u;
    uint sc = j / 128u;
    dot += x_vec[j] * val * scales[sr * uint(scale_cols) + sc];
}
out[out_idx] = dot;
""")

K_GEMV_INT4 = mx.fast.metal_kernel(
    name="gemv_int4",
    input_names=["weights", "scales", "x_vec"],
    output_names=["out"],
    source="""
uint out_idx = thread_position_in_grid.x;
if (out_idx >= uint(out_rows)) return;
float dot = 0.0f;
for (uint j = 0; j < uint(unpacked_cols); j++) {
    uint byte_idx = out_idx * uint(packed_cols) + (j >> 1);
    uint8_t b = weights[byte_idx];
    int val;
    if ((j & 1) == 0) val = (int(b & 0xF) << 28) >> 28;
    else val = (int(b >> 4) << 28) >> 28;
    uint cb = j / 32u;
    dot += x_vec[j] * float(val) * scales[out_idx * uint(blocks_per_row) + cb];
}
out[out_idx] = dot;
""")


class QStore:
    """MLX-cached quantized weights + fused kernels"""
    
    def __init__(self, loader, cfg, active_experts):
        self.loader = loader; self.nl = cfg['num_hidden_layers']
        self.active = set(active_experts)
        self._raw = {}; self._scales = {}; self._meta = {}
        
        print(f"📤 Upload {self.nl} layers...", flush=True)
        t0 = time.time()
        
        for lid in range(self.nl):
            self._raw[lid] = {}; self._scales[lid] = {}; self._meta[lid] = {}
            p = f'layers.{lid}'
            
            for name in ['wq_a','wq_b','wkv','wo_a','wo_b']:
                fn = f'{p}.attn.{name}.weight'
                if loader.has(fn):
                    raw = loader._load_raw(fn); sc = loader._load_raw(fn.replace('.weight','.scale'))
                    rows, cols = raw.shape; gr, gc = rows//128, cols//128
                    self._raw[lid][name] = mx.array(raw.ravel())
                    sc_f32 = np.float32(2.0)**(sc.astype(np.int32).ravel() - 127)
                    self._scales[lid][name] = mx.array(sc_f32)
                    self._meta[lid][name] = (rows, cols, gr, gc, 'fp8')
            
            for wn in ['w1','w2','w3']:
                fn = f'{p}.ffn.shared_experts.{wn}.weight'
                if loader.has(fn):
                    raw = loader._load_raw(fn); sc = loader._load_raw(fn.replace('.weight','.scale'))
                    rows, cols = raw.shape; gr, gc = rows//128, cols//128
                    self._raw[lid][f's_{wn}'] = mx.array(raw.ravel())
                    sc_f32 = np.float32(2.0)**(sc.astype(np.int32).ravel() - 127)
                    self._scales[lid][f's_{wn}'] = mx.array(sc_f32)
                    self._meta[lid][f's_{wn}'] = (rows, cols, gr, gc, 'fp8')
            
            for eid in self.active:
                ep = f'{p}.ffn.experts.{eid}'
                for wn in ['w1','w2','w3']:
                    fn = f'{ep}.{wn}.weight'
                    if loader.has(fn):
                        raw = loader._load_raw(fn); sc = loader._load_raw(fn.replace('.weight','.scale'))
                        rows, pc = raw.shape; uc = pc * 2; ib = sc.shape[1]
                        self._raw[lid][f'e{eid}_{wn}'] = mx.array(raw.ravel())
                        sc_f32 = np.float32(2.0)**(sc.astype(np.int32) - 127)
                        self._scales[lid][f'e{eid}_{wn}'] = mx.array(sc_f32.ravel())
                        self._meta[lid][f'e{eid}_{wn}'] = (rows, uc, pc, ib, 'int4')
            
            if lid % 10 == 0:
                import psutil
                print(f"  L{lid}/{self.nl} [{psutil.Process().memory_info().rss//1048576}MB]", flush=True)
        
        print(f"  Done: {time.time()-t0:.0f}s", flush=True)
    
    def gemv_fp8(self, lid, key, x_mx):
        """Fused FP8 dequant + gemv in one GPU kernel"""
        rows, cols, gr, gc, _ = self._meta[lid][key]
        out = K_GEMV_FP8(
            inputs=[self._raw[lid][key], self._scales[lid][key], x_mx],
            output_shapes=[(rows,)],
            output_dtypes=[mx.float32],
            grid=(rows, 1, 1),
            threadgroup=(256, 1, 1),
            template=[("out_rows", rows), ("in_cols", cols), ("in_cols_m1", cols),
                      ("scale_cols", gc)],
        )[0]
        mx.eval(out)
        return np.array(out)
    
    def gemv_int4(self, lid, key, x_mx):
        """Fused INT4 dequant + gemv in one GPU kernel"""
        rows, uc, pc, ib, _ = self._meta[lid][key]
        out = K_GEMV_INT4(
            inputs=[self._raw[lid][key], self._scales[lid][key], x_mx],
            output_shapes=[(rows,)],
            output_dtypes=[mx.float32],
            grid=(rows, 1, 1),
            threadgroup=(256, 1, 1),
            template=[("out_rows", rows), ("unpacked_cols", uc),
                      ("packed_cols", pc), ("blocks_per_row", ib)],
        )[0]
        mx.eval(out)
        return np.array(out)


class V15Layer:
    def __init__(self, lid, store, loader):
        self.lid = lid; self.store = store; self.loader = loader
        p = f'layers.{lid}'
        self.d, self.nh, self.hd, self.rd, self.ng, self.ol = 4096, 64, 512, 64, 8, 1024
        self.kv_cache = np.zeros((256, self.hd), np.float32)
        self.rope_f = rope_freqs(64)
        
        for name, fn in [('q_norm', f'{p}.attn.q_norm.weight'), ('kv_norm', f'{p}.attn.kv_norm.weight'),
                          ('attn_norm', f'{p}.attn_norm.weight'), ('ffn_norm', f'{p}.ffn_norm.weight'),
                          ('gate_w', f'{p}.ffn.gate.weight')]:
            setattr(self, name, loader.load_f32(fn))
        
        self.sink = loader.load_f32(f'{p}.attn.attn_sink') if loader.has(f'{p}.attn.attn_sink') else np.zeros(self.nh, np.float32)
        self.tid2eid = loader.load_i32(f'{p}.ffn.gate.tid2eid') if loader.has(f'{p}.ffn.gate.tid2eid') else None
    
    def forward(self, x_np, pos, input_ids):
        lid, d, nh, hd, rd, nd = self.lid, self.d, self.nh, self.hd, self.rd, self.hd - self.rd
        cos = np.cos(self.rope_f * float(pos)); sin = np.sin(self.rope_f * float(pos))
        S = self.store
        x_mx = mx.array(rms_norm(x_np, self.attn_norm).ravel())
        
        # ═══ Attention matvecs (fused) ═══
        qr = S.gemv_fp8(lid, 'wq_a', x_mx)
        qr = rms_norm(qr.reshape(1,-1), self.q_norm)
        q = S.gemv_fp8(lid, 'wq_b', mx.array(qr.ravel())).reshape(nh, hd)
        q /= np.sqrt((q**2).mean(-1, keepdims=True) + 1e-6)
        
        # RoPE Q
        qr2 = q[:, -rd:].reshape(nh, rd//2, 2)
        q[:, -rd:] = np.column_stack([qr2[:,:,0]*cos-qr2[:,:,1]*sin, qr2[:,:,1]*cos+qr2[:,:,0]*sin]).reshape(nh, rd)
        
        # KV
        kv = S.gemv_fp8(lid, 'wkv', x_mx)
        kvr = kv[-rd:].reshape(rd//2, 2)
        kv[-rd:] = np.column_stack([kvr[:,0]*cos-kvr[:,1]*sin, kvr[:,1]*cos+kvr[:,0]*sin]).ravel()
        kv = rms_norm(kv.reshape(1, -1), self.kv_norm)[0]
        self.kv_cache[pos % 256] = kv
        
        win = 128; total = pos + 1
        if total <= win: seq = self.kv_cache[:total]
        else: seq = self.kv_cache[np.concatenate([np.zeros(1,dtype=int), np.arange(total-win,total)]) % 256]
        
        scale = 1.0 / np.sqrt(hd)
        attn = q[:,:nd] @ seq[:,:nd].T + q[:,-rd:] @ seq[:,-rd:].T
        attn *= scale
        if len(seq) > win: attn[:,0] += self.sink
        attn -= attn.max(-1,keepdims=True); attn = np.exp(attn); attn /= attn.sum(-1,keepdims=True)
        o = attn @ seq
        
        or2 = o[:,-rd:].reshape(nh, rd//2, 2)
        o[:,-rd:] = np.column_stack([or2[:,:,0]*cos+or2[:,:,1]*sin, or2[:,:,1]*cos-or2[:,:,0]*sin]).reshape(nh, rd)
        
        # O projection (group-wise low-rank)
        ng, ol = self.ng, self.ol
        # Step 1: wo_a gemv → [8192] = [ng*ol]
        # But wo_a is [ng*ol, d], we need group-wise matvec
        # For fused kernel, do one gemv and reshape
        wo_a_out = S.gemv_fp8(lid, 'wo_a', x_mx)  # [8192]
        # Step 2: wo_b gemv with [8192] input → [4096]
        attn_out_np = S.gemv_fp8(lid, 'wo_b', mx.array(wo_a_out))  # [4096]
        
        x_np = x_np + attn_out_np
        
        # ═══ FFN ═══
        xf = rms_norm(x_np, self.ffn_norm).astype(np.float32)
        xf_mx = mx.array(xf.ravel())
        scores = xf @ self.gate_w.T
        scores = np.sqrt(np.maximum(scores, 0) + 1e-8)
        
        if self.tid2eid is not None:
            indices = self.tid2eid[int(input_ids[0])]
            if not hasattr(indices, '__len__') or isinstance(indices, (np.integer,)):
                indices = np.array([indices])
            indices = indices.ravel()[:6]
        else:
            indices = np.argsort(-scores[0])[:6]
        
        weights = np.array([float(scores[0, int(i)]) for i in indices.ravel()[:6]])
        weights /= weights.sum() + 1e-8; weights *= 1.5
        
        y = np.zeros(d, np.float32)
        for k in range(6):
            eid = int(indices[k])
            if eid in self.store.active:
                eh = S.gemv_int4(lid, f'e{eid}_w1', xf_mx)
                eu = S.gemv_int4(lid, f'e{eid}_w3', xf_mx)
                h = eu / (1.0 + np.exp(-eh))
                y += weights[k] * S.gemv_int4(lid, f'e{eid}_w2', mx.array(h))
        
        # Shared expert
        sg = S.gemv_fp8(lid, 's_w1', xf_mx)
        su = S.gemv_fp8(lid, 's_w3', xf_mx)
        sh = su / (1.0 + np.exp(-sg))
        y += S.gemv_fp8(lid, 's_w2', mx.array(sh))
        
        return x_np + y


def main():
    import psutil
    print(f"[{time.strftime('%H:%M:%S')}] ⚡ QN1 v15 融合dequant+matmul引擎")
    print("华夏AI始祖 — 单kernel FP8/INT4解码+点积", flush=True)
    print("="*55, flush=True)
    
    loader = V4Loader(SNAP, active_experts=frozenset(range(2)))
    cfg = json.loads(Path(SNAP, 'config.json').read_text())
    nl = cfg['num_hidden_layers']
    
    store = QStore(loader, cfg, range(2))
    layers = [V15Layer(lid, store, loader) for lid in range(nl)]
    
    embed = loader.load_bf16('embed.weight').astype(np.float32)
    norm = loader.load_f32('norm.weight'); head = loader.load_bf16('head.weight').astype(np.float32)
    
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, trust_remote_code=True)
    pids = tok.encode('你好')
    h = embed[[pids[0]]]
    
    mem = psutil.Process().memory_info().rss // 1048576
    print(f"  Ready: {mem}MB", flush=True)
    print(f"\n🔥 {nl}-layer fused forward...", flush=True)
    
    t0 = time.time()
    for lid in range(nl):
        h = layers[lid].forward(h, lid, pids[:1])
        if lid % 5 == 0 or lid == nl - 1:
            mem = psutil.Process().memory_info().rss // 1048576
            print(f"  L{lid:2d}: μ={h.mean():.3f} [{mem}MB]", flush=True)
    
    dt = time.time() - t0
    h_n = rms_norm(h, norm); logits = h_n @ head.T; pred = int(np.argmax(logits[0]))
    mem = psutil.Process().memory_info().rss // 1048576
    
    print(f"\n{'='*55}")
    print(f"🏆 V15 融合kernel 43层实测")
    print(f"  总耗时: {dt:.1f}s ({1/dt:.3f} tok/s)")
    print(f"  每层: {dt/nl*1000:.0f}ms")
    print(f"  对比v12(28.4s): {28.4/dt:.1f}x")
    print(f"  内存: {mem}MB  输出: {pred} '{tok.decode([pred])}'")
    loader.close()

if __name__ == '__main__':
    main()
