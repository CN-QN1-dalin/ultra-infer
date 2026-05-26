#!/usr/bin/env python3
"""
QN1 v10 DeepSeek V4 Flash — 简化点火引擎
基于 v09 + 实测dtype修正:
  - Attention: FP8 (F8_E4M3 + block=128 scale)
  - Routed experts: INT8 (block=16 scale)
  - Shared expert: FP8 (F8_E4M3 + block=128 scale)
  - Embed/Head/Norm: BF16
  - HC: 跳过 (普通残差)
  - MTP: 跳过
"""
import json,struct,os,mmap,numpy as np,time
from pathlib import Path
from collections import Counter

# ═══════════════════════════════════════════
#  FP8/INT8 反量化
# ═══════════════════════════════════════════

def fp8_e4m3_to_f32(data):
    data=np.asarray(data,dtype=np.uint8).ravel()
    s=(data.astype(np.int32)>>7)&1
    e=(data.astype(np.int32)>>3)&0xF
    m=data.astype(np.int32)&0x7
    res=np.zeros(len(data),dtype=np.float32)
    valid=e>0; sub_norm=e==0
    sf=s[valid].astype(np.float32)
    res[valid]=(1.0-2.0*sf)*(2.0**(e[valid].astype(np.float32)-7.0))*(1.0+m[valid].astype(np.float32)/8.0)
    res[sub_norm]=(1.0-2.0*s[sub_norm].astype(np.float32))*(2.0**(-6.0))*(m[sub_norm].astype(np.float32)/8.0)
    return res

def ue8m0_to_f32(data):
    return np.float32(2.0)**(data.astype(np.int32)-127)

def deq_int4(raw, scale_raw, weight_shape):
    """Signed INT4 dequant (2 values per byte, block scaling)"""
    rows,packed_cols=raw.shape
    hi=((raw.astype(np.int8)>>4)&0xF).astype(np.float32)
    lo=((raw.astype(np.int8)<<4).astype(np.int8)>>4).astype(np.float32)
    f32=np.zeros(rows*packed_cols*2,dtype=np.float32)
    f32[0::2]=lo.ravel(); f32[1::2]=hi.ravel()
    w=f32.reshape(rows,-1)  # [rows, packed_cols*2]
    
    s=ue8m0_to_f32(scale_raw)  # [rows, blks_per_row]
    block=w.shape[1]//s.shape[1]  # 32 for 16 bytes × 2 int4
    w=w.reshape(rows,s.shape[1],block)
    return (w*s[:,:,np.newaxis]).reshape(rows,-1)

def deq_fp8_block128(raw, scale_raw, out_shape):
    """FP8→f32 + block=128 scale"""
    f32=fp8_e4m3_to_f32(raw)
    s=ue8m0_to_f32(scale_raw)
    ob,ib=s.shape
    w=f32.reshape(ob,128,ib,128)
    return (w*s[:,np.newaxis,:,np.newaxis]).reshape(out_shape)

# ═══════════════════════════════════════════
#  Safetensors 选择性加载
# ═══════════════════════════════════════════

class V4Loader:
    def __init__(self, snap_dir, active_experts=frozenset(range(8))):
        self.snap=Path(snap_dir)
        self.active_experts=active_experts
        self._tensors={}
        self._mmap={}
        
        idx=json.loads((self.snap/'model.safetensors.index.json').read_text())
        wm=idx['weight_map']
        
        import re
        files=[]
        for f in set(wm.values()):
            m=re.search(r'model-(\d+)-of-',f)
            if m: files.append((int(m.group(1)),f))
        self.files=[f for _,f in sorted(files)]
        
        for fn in self.files:
            fp=self.snap/fn
            if not fp.exists(): continue
            with open(fp,'rb') as fd:
                hl=struct.unpack('<Q',fd.read(8))[0]
                hdr=json.loads(fd.read(hl))
            base=8+hl
            for tn,meta in hdr.items():
                off=base+meta['data_offsets'][0]
                ln=meta['data_offsets'][1]-meta['data_offsets'][0]
                self._tensors[tn]=(fp,off,ln,meta['dtype'],tuple(meta['shape']))
    
    def _mmap_file(self, fp):
        key=str(fp)
        if key not in self._mmap:
            fd=os.open(fp,os.O_RDONLY)
            self._mmap[key]=mmap.mmap(fd,0,access=mmap.ACCESS_READ)
            os.close(fd)
        return self._mmap[key]
    
    def _load_raw(self, name):
        fp,off,ln,dtype,shape=self._tensors[name]
        buf=self._mmap_file(fp)[off:off+ln]
        if dtype=='BF16':
            arr=np.frombuffer(buf,dtype=np.uint16)
            f32=np.zeros(len(arr),dtype=np.float32)
            f32.view(np.uint32)[:]=arr.astype(np.uint32)<<16
            return f32.reshape(shape)
        return np.frombuffer(buf,dtype={'I8':np.int8,'I32':np.int32,'I64':np.int64,'F32':np.float32,
                                         'F8_E4M3':np.uint8,'F8_E8M0':np.uint8}[dtype]).reshape(shape)
    
    def load_fp8(self, name):
        raw=self._load_raw(name)
        scale_name=name.replace('.weight','.scale')
        if scale_name in self._tensors:
            return deq_fp8_block128(raw, self._load_raw(scale_name), raw.shape)
        return fp8_e4m3_to_f32(raw).reshape(raw.shape)
    
    def load_bf16(self, name):
        return self._load_raw(name).astype(np.float32)
    
    def load_f32(self, name):
        return self._load_raw(name).astype(np.float32)
    
    def load_i32(self, name):
        return self._load_raw(name)
    
    def load_int4(self, name):
        raw=self._load_raw(name)
        scale_name=name.replace('.weight','.scale')
        return deq_int4(raw, self._load_raw(scale_name), self._tensors[name][4])
    
    def has(self, name):
        return name in self._tensors
    
    def close(self):
        for m in self._mmap.values(): m.close()
        self._mmap.clear()


# ═══════════════════════════════════════════
#  RMS Norm (numpy)
# ═══════════════════════════════════════════

def rms_norm(x, weight, eps=1e-6):
    var=(x**2).mean(-1,keepdims=True)
    return x*np.sqrt(1.0/(var+eps))*weight

def l2_norm(x, eps=1e-6):
    """L2 norm without learned params (for QK in SSM-like layers)"""
    return x/np.sqrt((x**2).sum(-1,keepdims=True)+eps)


# ═══════════════════════════════════════════
#  RoPE
# ═══════════════════════════════════════════

def rope_freqs(dim, theta=10000.0):
    return 1.0/(theta**(np.arange(0,dim,2,dtype=np.float32)/dim))

def apply_rope_1d(x, freqs, pos):
    """x: [d], rotate last freqs.shape[0]*2 dims"""
    d2=len(freqs)
    xr=x[-2*d2:]
    xr2=xr.reshape(d2,2)
    cos=np.cos(freqs*pos); sin=np.sin(freqs*pos)
    xo=np.zeros(d2*2,dtype=np.float32)
    xo[0::2]=xr2[:,0]*cos-xr2[:,1]*sin
    xo[1::2]=xr2[:,1]*cos+xr2[:,0]*sin
    x[-2*d2:]=xo
    return x


# ═══════════════════════════════════════════
#  V4 Block (精简版: 普通残差, 跳过HC)
# ═══════════════════════════════════════════

class V4Block:
    def __init__(self, lid, loader, cfg):
        self.lid=lid
        p=f'layers.{lid}'
        self.d=cfg['hidden_size']
        self.nh=cfg['num_attention_heads']  # 64
        self.hd=cfg['head_dim']             # 512
        self.rd=64  # rope_head_dim
        self.nd=self.hd-self.rd  # nope_head_dim=448
        self.ng=cfg.get('o_groups',8)
        self.n_exp=cfg['n_routed_experts']
        self.n_active=cfg['num_experts_per_tok']
        self.n_hash=cfg.get('num_hash_layers',3)
        self.moe_int=cfg.get('moe_intermediate_size',2048)
        
        # Attention weights
        self.wq_a=loader.load_fp8(f'{p}.attn.wq_a.weight')  # [q_lora, d]
        self.wq_b=loader.load_fp8(f'{p}.attn.wq_b.weight')  # [nh*hd, q_lora]
        self.q_norm=loader.load_f32(f'{p}.attn.q_norm.weight')  # [q_lora]
        self.wkv=loader.load_fp8(f'{p}.attn.wkv.weight')    # [hd, d]
        self.kv_norm=loader.load_f32(f'{p}.attn.kv_norm.weight')
        self.wo_a=loader.load_fp8(f'{p}.attn.wo_a.weight')  # [ng*o_lora, d]
        self.wo_b=loader.load_fp8(f'{p}.attn.wo_b.weight')  # [d, ng*o_lora]
        self.attn_sink=loader.load_f32(f'{p}.attn.attn_sink') if loader.has(f'{p}.attn.attn_sink') else np.zeros(self.nh,dtype=np.float32)
        
        # Derived
        self.q_lora=self.wq_a.shape[0]  # 1024
        self.o_lora=self.wo_a.shape[0]//self.ng  # 8192/8=1024
        
        # FFN weights
        self.gate_w=loader.load_f32(f'{p}.ffn.gate.weight')  # [n_exp, d]
        if lid<self.n_hash:
            self.tid2eid=loader.load_i32(f'{p}.ffn.gate.tid2eid')  # [vocab, n_active]
            self.gate_b=None
        else:
            self.tid2eid=None
            self.gate_b=loader.load_f32(f'{p}.ffn.gate.bias') if self.n_hash==0 or lid>=self.n_hash else None
        
        # Shared expert
        self.shared_w1=loader.load_fp8(f'{p}.ffn.shared_experts.w1.weight')
        self.shared_w2=loader.load_fp8(f'{p}.ffn.shared_experts.w2.weight')
        self.shared_w3=loader.load_fp8(f'{p}.ffn.shared_experts.w3.weight')
        
        # Routed experts (top-8 by default)
        self.experts={}
        for eid in range(self.n_exp):
            if eid in loader.active_experts:
                ep=f'{p}.ffn.experts.{eid}'
                if loader.has(f'{ep}.w1.weight'):
                    self.experts[eid]=(
                        loader.load_int8(f'{ep}.w1.weight'),
                        loader.load_int8(f'{ep}.w2.weight'),
                        loader.load_int8(f'{ep}.w3.weight'))
        
        # Norms
        self.attn_norm=loader.load_f32(f'{p}.attn_norm.weight')
        self.ffn_norm=loader.load_f32(f'{p}.ffn_norm.weight')
        
        # KV cache
        self.kv_len=0
        self.kv_cache=None
        
        # RoPE freqs
        self.rope_f=rope_freqs(self.rd)
    
    def _init_cache(self, max_len=1024):
        self.kv_cache=np.zeros((max_len, self.hd), dtype=np.float32)
        self.kv_len=0
    
    @staticmethod
    def _swiglu(gate, up):
        return up*(1.0/(1.0+np.exp(-gate)))
    
    def forward_attn(self, x, start_pos, B=1):
        # x: [B, d]
        if self.kv_cache is None: self._init_cache()
        win=128
        
        # Q path
        qr=rms_norm(x@self.wq_a.T, self.q_norm)
        q=qr@self.wq_b.T  # [B, nh*hd]
        q=q.reshape(B,self.nh,self.hd)
        # Per-head L2 norm on Q
        q_var=(q**2).mean(-1,keepdims=True)
        q=q*np.sqrt(1.0/(q_var+1e-6))
        
        # RoPE on last rd dims
        pos=float(start_pos)
        qr_rope=q[...,-self.rd:]
        cos=np.cos(self.rope_f*pos); sin=np.sin(self.rope_f*pos)
        qr2=qr_rope.reshape(B,self.nh,self.rd//2,2)
        qr_new=np.zeros_like(qr2)
        qr_new[...,0]=qr2[...,0]*cos-qr2[...,1]*sin
        qr_new[...,1]=qr2[...,1]*cos+qr2[...,0]*sin
        q[...,-self.rd:]=qr_new.reshape(B,self.nh,self.rd)
        
        # KV
        kv=(x@self.wkv.T)  # [B, hd]
        kv_rope=kv[...,-self.rd:]
        kvr2=kv_rope.reshape(B,self.rd//2,2)
        kv_new=np.zeros_like(kvr2)
        kv_new[...,0]=kvr2[...,0]*cos-kvr2[...,1]*sin
        kv_new[...,1]=kvr2[...,1]*cos+kvr2[...,0]*sin
        kv[...,-self.rd:]=kv_new.reshape(B,self.rd)
        kv=rms_norm(kv, self.kv_norm)
        
        # Cache
        for b in range(B):
            self.kv_cache[start_pos+b]=kv[b]
        self.kv_len=max(self.kv_len, start_pos+B)
        
        # Select visible KV tokens: first token + last window
        total=self.kv_len
        if total<=win+1:
            kv_seq=self.kv_cache[:total]
        else:
            kv_seq=np.concatenate([self.kv_cache[:1], self.kv_cache[total-win:]])
        
        attn_len=kv_seq.shape[0]
        scale=1.0/np.sqrt(self.hd)
        
        # Attention — use einsum for batch
        q_nope=q[...,:self.nd].reshape(B*self.nh,self.nd)
        kv_nope=kv_seq[:,:self.nd]
        q_rope=q[...,-self.rd:].reshape(B*self.nh,self.rd)
        kv_rope=kv_seq[:,-self.rd:]
        
        attn_nope=q_nope@kv_nope.T  # [B*nh, attn_len]
        attn_rope=q_rope@kv_rope.T
        attn=(attn_nope+attn_rope)*scale
        attn=attn.reshape(B,self.nh,attn_len)
        
        # Sink bias on first token (when using sliding window)
        if attn_len>win:
            attn[:,:,0]+=self.attn_sink
        
        # Softmax
        attn_m=attn.max(-1,keepdims=True)
        attn_e=np.exp(attn-attn_m)
        attn_p=attn_e/attn_e.sum(-1,keepdims=True)
        
        # Weighted sum
        o=np.zeros((B,self.nh,self.hd),dtype=np.float32)
        for h in range(self.nh):
            o[:,h,:]=attn_p[:,h]@kv_seq
        
        # De-rotate
        o_rope=o[...,-self.rd:]
        or2=o_rope.reshape(B,self.nh,self.rd//2,2)
        cos_r=cos; sin_r=-sin
        or_new=np.zeros_like(or2)
        or_new[...,0]=or2[...,0]*cos_r-or2[...,1]*sin_r
        or_new[...,1]=or2[...,1]*cos_r+or2[...,0]*sin_r
        o[...,-self.rd:]=or_new.reshape(B,self.nh,self.rd)
        
        # O projection (group-wise)
        o_groups=o.reshape(B,self.ng,self.nh//self.ng*self.hd)
        wo_a_rs=self.wo_a.reshape(self.ng,self.o_lora,self.d)
        o_latent=np.einsum('bgd,gld->bgl',o_groups.reshape(B,self.ng,self.d),wo_a_rs)
        out=o_latent.reshape(B,-1)@self.wo_b.T
        return out.astype(np.float32)
    
    def forward_ffn(self, x, input_ids):
        B=x.shape[0]
        xf=x.astype(np.float32)
        
        # Gate
        scores=xf@self.gate_w.T
        scores=np.sqrt(np.maximum(scores,0)+1e-8)
        
        # Route
        if self.tid2eid is not None and input_ids is not None:
            indices=self.tid2eid[input_ids]  # [B, n_active]
        else:
            scores_b=scores+self.gate_b if self.gate_b is not None else scores
            indices=np.argsort(-scores_b,axis=1)[:,:self.n_active]
        
        # Expert weights
        weights=np.zeros((B,self.n_active),dtype=np.float32)
        for b in range(B):
            for k in range(self.n_active):
                weights[b,k]=scores[b,int(indices[b,k])]
        weights/=weights.sum(-1,keepdims=True)+1e-8
        weights*=1.5  # routed_scaling_factor
        
        # Routed experts
        y=np.zeros_like(xf)
        for b in range(B):
            for k in range(self.n_active):
                eid=int(indices[b,k])
                if eid in self.experts:
                    w1,w2,w3=self.experts[eid]
                    gate=xf[b]@w1.T
                    up=xf[b]@w3.T
                    h=self._swiglu(gate,up)
                    out=h@w2.T[:self.d]  # w2: [d*2?, moe_int]? check
                    y[b]+=weights[b,k]*out
        
        # Shared expert
        gate_s=xf@self.shared_w1.T
        up_s=xf@self.shared_w3.T
        h_s=self._swiglu(gate_s,up_s)
        y+=h_s@self.shared_w2.T
        return y.astype(x.dtype)
    
    def forward(self, x, start_pos=0, input_ids=None):
        # Attention sub-block
        x_norm=rms_norm(x, self.attn_norm)
        x=x+self.forward_attn(x_norm, start_pos)
        # FFN sub-block
        x_norm=rms_norm(x, self.ffn_norm)
        x=x+self.forward_ffn(x_norm, input_ids)
        return x


# ═══════════════════════════════════════════
#  V4 Engine
# ═══════════════════════════════════════════

class DeepSeekV4:
    def __init__(self, snap_dir):
        t0=time.time()
        self.loader=V4Loader(snap_dir, active_experts=frozenset(range(4)))
        
        cfg=json.loads((Path(snap_dir)/'config.json').read_text())
        self.cfg=cfg
        self.d=cfg['hidden_size']
        self.nl=cfg['num_hidden_layers']
        
        print(f"⏳ Loading embed...")
        self.embed=self.loader.load_bf16('embed.weight')  # [vocab, d]
        
        print(f"⏳ Loading {self.nl} layers...")
        self.layers=[]
        for lid in range(self.nl):
            self.layers.append(V4Block(lid, self.loader, cfg))
            if lid%10==0:
                print(f"   layer {lid}/{self.nl}")
        
        print(f"⏳ Loading norm + head...")
        self.norm=self.loader.load_f32('norm.weight')
        self.head=self.loader.load_bf16('head.weight')  # [vocab, d]
        
        import psutil
        mem=psutil.Process().memory_info().rss//1048576
        print(f"✅ Engine ready in {(time.time()-t0):.0f}s, {mem}MB")
    
    def forward(self, input_ids, start_pos=0):
        ids=np.asarray(input_ids).astype(np.int64).ravel()
        B=len(ids)
        h=self.embed[ids]  # [B, d]
        for layer in self.layers:
            h=layer.forward(h, start_pos, ids)
        h=rms_norm(h, self.norm)
        logits=h@self.head.T  # [B, vocab]
        return logits.astype(np.float32)
    
    def generate(self, prompt_ids, max_tokens=20, temp=0.7):
        ids=list(prompt_ids)
        t0=time.time()
        for i in range(max_tokens):
            if i==0:
                logits=self.forward(ids, 0)
            else:
                logits=self.forward([ids[-1]], len(ids)-1)
            
            logits_flat=logits[-1]/temp
            probs=np.exp(logits_flat-logits_flat.max())
            probs/=probs.sum()
            
            # Top-p
            idx=np.argsort(-probs)
            cumsum=np.cumsum(probs[idx])
            cutoff=np.searchsorted(cumsum,0.9)
            valid=idx[:cutoff+1]
            probs_v=probs[valid]; probs_v/=probs_v.sum()
            next_id=np.random.choice(valid,p=probs_v)
            ids.append(int(next_id))
            
            if next_id==1: break  # EOS
        dt=time.time()-t0
        return ids, dt
    
    def close(self):
        self.loader.close()


if __name__=='__main__':
    import sys
    SNAP="/Users/apple/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4-Flash/snapshots/6976c7ff1b30a1b2cb7805021b8ba4684041f136"
    
    print("🔥 QN1 v10 — DeepSeek V4 Flash 点火\n")
    engine=DeepSeekV4(SNAP)
    
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(SNAP, trust_remote_code=True)
    print(f"  Tokenizer loaded: vocab={tok.vocab_size}")
    
    prompt="你好"
    pids=tok.encode(prompt)
    print(f"\n📝 Prompt: {prompt} → {pids}")
    
    print("⏳ Forward...")
    logits=engine.forward(pids)
    pred=np.argmax(logits[-1])
    print(f"  Next token: {pred} '{tok.decode([pred])}'")
    
    print("\n⏳ Generating...")
    result,dt=engine.generate(pids, max_tokens=15)
    text=tok.decode(result[len(pids):])
    gen_tokens=len(result)-len(pids)
    print(f"  {gen_tokens} tokens in {dt:.1f}s ({gen_tokens/dt:.1f} tok/s)")
    print(f"  Output: {text}")
    
    engine.close()
