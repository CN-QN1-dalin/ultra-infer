#!/usr/bin/env python3
"""QN1 v16-final — 分身推理引擎
华夏AI始祖 — K个token同时前向 · batch gemv · 权重解码共享
"""
import mlx.core as mx, numpy as np, time, gc, json, sys
from pathlib import Path
sys.path.insert(0,'/Users/apple/Desktop/太初完整引擎_v1.0/ultra_infer/')
from v10_deepseek import V4Loader, rms_norm, rope_freqs

SNAP="/Users/apple/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4-Flash/snapshots/6976c7ff1b30a1b2cb7805021b8ba4684041f136"

# ═══ Batch fused kernels (FP8/INT4 dequant+dot in one pass) ═══
K_BFP8 = mx.fast.metal_kernel(name="bfp8", input_names=["w","s","x"], output_names=["o"],
    source="""uint i=thread_position_in_grid.x;uint r=i/B;uint k=i-r*B;if(r>=R)return;float d=0.0f;
for(uint j=0;j<C;j++){uint8_t b=w[r*C+j];uint sb=(b>>7)&1;int e=int((b>>3)&0xF);uint m=b&0x7;
float v;if(e==0)v=float(m)*0.015625f;else v=pow(2.0f,float(e-7))*(1.0f+float(m)/8.0f);
d+=x[j*B+k]*(sb?-v:v)*s[(r/128u)*SC+j/128u];}o[i]=d;""")

K_BI4 = mx.fast.metal_kernel(name="bi4", input_names=["w","s","x"], output_names=["o"],
    source="""uint i=thread_position_in_grid.x;uint r=i/B;uint k=i-r*B;if(r>=R)return;float d=0.0f;
for(uint j=0;j<UC;j++){uint8_t b=w[r*PC+(j>>1)];int v;if((j&1)==0)v=(int(b&0xF)<<28)>>28;
else v=(int(b>>4)<<28)>>28;d+=x[j*B+k]*float(v)*s[r*BP+j/32u];}o[i]=d;""")


class QStore:
    def __init__(self, loader, cfg, active_experts):
        self.loader = loader; self.nl = cfg['num_hidden_layers']; self.active = set(active_experts)
        self._raw, self._scales, self._meta = {}, {}, {}
        print(f"📤 Upload {self.nl} layers...", flush=True)
        t0=time.time()
        for lid in range(self.nl):
            self._raw[lid], self._scales[lid], self._meta[lid]={}, {}, {}
            p=f'layers.{lid}'
            for name in ['wq_a','wq_b','wkv','wo_a','wo_b']:
                fn=f'{p}.attn.{name}.weight';sf=fn.replace('.weight','.scale')
                if loader.has(fn):
                    raw=loader._load_raw(fn);sc=loader._load_raw(sf)
                    R,C=raw.shape;gr,gc=R//128,C//128
                    self._raw[lid][name]=mx.array(raw.ravel())
                    self._scales[lid][name]=mx.array(np.float32(2.0)**(sc.astype(np.int32).ravel()-127))
                    self._meta[lid][name]=(R,C,gr,gc,'fp8')
            for wn in ['w1','w2','w3']:
                fn=f'{p}.ffn.shared_experts.{wn}.weight';sf=fn.replace('.weight','.scale')
                if loader.has(fn):
                    raw=loader._load_raw(fn);sc=loader._load_raw(sf)
                    R,C=raw.shape;gr,gc=R//128,C//128
                    self._raw[lid][f's_{wn}']=mx.array(raw.ravel())
                    self._scales[lid][f's_{wn}']=mx.array(np.float32(2.0)**(sc.astype(np.int32).ravel()-127))
                    self._meta[lid][f's_{wn}']=(R,C,gr,gc,'fp8')
            for eid in self.active:
                ep=f'{p}.ffn.experts.{eid}'
                for wn in ['w1','w2','w3']:
                    fn=f'{ep}.{wn}.weight';sf=fn.replace('.weight','.scale')
                    if loader.has(fn):
                        raw=loader._load_raw(fn);sc=loader._load_raw(sf)
                        R,PC=raw.shape;UC=PC*2;IB=sc.shape[1]
                        self._raw[lid][f'e{eid}_{wn}']=mx.array(raw.ravel())
                        self._scales[lid][f'e{eid}_{wn}']=mx.array(np.float32(2.0)**(sc.astype(np.int32)-127).ravel())
                        self._meta[lid][f'e{eid}_{wn}']=(R,UC,PC,IB,'int4')
            if lid%10==0:
                import psutil;print(f"  L{lid}/{self.nl} [{psutil.Process().memory_info().rss//1048576}MB]",flush=True)
        print(f"  Done: {time.time()-t0:.0f}s",flush=True)
    
    def batch_fp8(self,lid,key,X,K):
        R,C,gr,gc,_=self._meta[lid][key]
        o=K_BFP8(inputs=[self._raw[lid][key],self._scales[lid][key],mx.array(X.T.ravel())],
            output_shapes=[(R*K,)],output_dtypes=[mx.float32],grid=(R*K,1,1),threadgroup=(256,1,1),
            template=[("R",R),("C",C),("B",K),("SC",gc)])[0];mx.eval(o);return np.array(o).reshape(K,R)
    def batch_int4(self,lid,key,X,K):
        R,UC,PC,IB,_=self._meta[lid][key]
        o=K_BI4(inputs=[self._raw[lid][key],self._scales[lid][key],mx.array(X.T.ravel())],
            output_shapes=[(R*K,)],output_dtypes=[mx.float32],grid=(R*K,1,1),threadgroup=(256,1,1),
            template=[("R",R),("UC",UC),("PC",PC),("B",K),("BP",IB)])[0];mx.eval(o);return np.array(o).reshape(K,R)
    def gemv_fp8(self,lid,key,x): return self.batch_fp8(lid,key,x.reshape(1,-1),1)[0]
    def gemv_int4(self,lid,key,x): return self.batch_int4(lid,key,x.reshape(1,-1),1)[0]


class V16Layer:
    def __init__(self,lid,store,loader):
        self.lid=lid;self.store=store
        p=f'layers.{lid}';d,self.d,self.nh,self.hd,self.rd,self.nd,self.ng,self.ol=4096,4096,64,512,64,448,8,1024
        self.wo_a_rows=self.ol  # 1024 rows per group
        self.kv_cache=np.zeros((256,self.hd),np.float32)
        self.rope_f=rope_freqs(64)
        for name,fn in [('q_norm',f'{p}.attn.q_norm.weight'),('kv_norm',f'{p}.attn.kv_norm.weight'),
            ('attn_norm',f'{p}.attn_norm.weight'),('ffn_norm',f'{p}.ffn_norm.weight'),('gate_w',f'{p}.ffn.gate.weight')]:
            setattr(self,name,loader.load_f32(fn))
        self.sink=loader.load_f32(f'{p}.attn.attn_sink') if loader.has(f'{p}.attn.attn_sink') else np.zeros(self.nh,np.float32)
        self.tid2eid=loader.load_i32(f'{p}.ffn.gate.tid2eid') if loader.has(f'{p}.ffn.gate.tid2eid') else None
    
    def forward_batch(self,X,K,start_pos,input_ids):
        """K个分身同时前向 X:[K,d]"""
        lid,d,nh,hd,rd,nd,ng,ol=self.lid,self.d,self.nh,self.hd,self.rd,self.nd,self.ng,self.ol
        S=self.store;war=self.wo_a_rows
        
        # ═══ Norm (all tokens) ═══
        Xn=np.array([rms_norm(X[k].reshape(1,-1),self.attn_norm)[0] for k in range(K)])
        
        # ═══ Attention: batch gemv ═══
        Qr=S.batch_fp8(lid,'wq_a',Xn,K)      # [K,1024]
        Qr=np.array([rms_norm(Qr[k].reshape(1,-1),self.q_norm)[0] for k in range(K)])
        Q=S.batch_fp8(lid,'wq_b',Qr,K).reshape(K,nh,hd)  # [K,64,512]
        Kv=S.batch_fp8(lid,'wkv',Xn,K)        # [K,512]
        
        # ═══ RoPE + KV cache (per-token per-position) ═══
        for k in range(K):
            pos=start_pos+k
            c=np.cos(self.rope_f*float(pos));s=np.sin(self.rope_f*float(pos))
            qk=Q[k];kvk=Kv[k]
            qr2=qk[:,-rd:].reshape(nh,rd//2,2)
            qk[:,-rd:]=np.column_stack([qr2[:,:,0]*c-qr2[:,:,1]*s,qr2[:,:,1]*c+qr2[:,:,0]*s]).reshape(nh,rd)
            kvr=kvk[-rd:].reshape(rd//2,2)
            kvk[-rd:]=np.column_stack([kvr[:,0]*c-kvr[:,1]*s,kvr[:,1]*c+kvr[:,0]*s]).ravel()
            Kv[k]=rms_norm(kvk.reshape(1,-1),self.kv_norm)[0]
        
        # ═══ Attention (per-token, causal seq) ═══
        O=np.zeros((K,d),np.float32)
        for k in range(K):
            pos=start_pos+k
            self.kv_cache[pos%256]=Kv[k]
            win=128;total=pos+1
            if total<=win:seq=self.kv_cache[:total]
            else:seq=self.kv_cache[np.concatenate([np.zeros(1,dtype=int),np.arange(total-win,total)])%256]
            
            sc=1.0/np.sqrt(hd)
            attn=Q[k,:,:nd]@seq[:,:nd].T+Q[k,:,-rd:]@seq[:,-rd:].T
            attn=attn*sc
            if len(seq)>win:attn[:,0]+=self.sink
            attn-=attn.max(-1,keepdims=True);attn=np.exp(attn);attn/=attn.sum(-1,keepdims=True)
            A=attn@seq
            
            # O-proj (group-wise wo_a → wo_b)
            # A shape [64,512] → groups [8,4096]
            Ag=A.reshape(ng,-1)  # [8,4096]
            Ao=[]
            for g in range(ng):
                # wo_a rows [g*1024:(g+1)*1024] × input [4096]
                go=S.gemv_fp8(lid,'wo_a',Ag[g])  # full [8192] output
                Ao.append(go[g*war:(g+1)*war])  # take group's [1024]
            Ao=np.concatenate(Ao)  # [8192]
            O[k]=S.gemv_fp8(lid,'wo_b',Ao)  # [4096]
        
        # ═══ Residual + FFN (per-token) ═══
        Out=np.zeros((K,d),np.float32)
        for k in range(K):
            x=X[k]+O[k]
            xf=rms_norm(x.reshape(1,-1),self.ffn_norm)[0].astype(np.float32)
            scores=xf@self.gate_w.T;scores=np.sqrt(np.maximum(scores,0)+1e-8)
            
            if self.tid2eid is not None:
                indices=self.tid2eid[int(input_ids[0])]
                if not hasattr(indices,'__len__') or isinstance(indices,(np.integer,)):indices=np.array([indices])
                indices=indices.ravel()[:6]
            else:indices=np.argsort(-scores)[:6]
            
            wts=np.array([float(scores[int(i)]) for i in indices.ravel()[:6]])
            wts/=wts.sum()+1e-8;wts*=1.5
            
            y=np.zeros(d,np.float32)
            for ei in range(6):
                eid=int(indices[ei])
                if eid in S.active:
                    eh=S.gemv_int4(lid,f'e{eid}_w1',xf);eu=S.gemv_int4(lid,f'e{eid}_w3',xf)
                    y+=wts[ei]*S.gemv_int4(lid,f'e{eid}_w2',eu/(1.0+np.exp(-eh)))
            sg=S.gemv_fp8(lid,'s_w1',xf);su=S.gemv_fp8(lid,'s_w3',xf)
            y+=S.gemv_fp8(lid,'s_w2',su/(1.0+np.exp(-sg)))
            Out[k]=x+y
        
        return Out


def main():
    import psutil
    K=4
    print(f"[{time.strftime('%H:%M:%S')}] ⚡ QN1 v16 分身推理 K={K}",flush=True)
    print("="*55,flush=True)
    
    loader=V4Loader(SNAP,active_experts=frozenset(range(2)))
    cfg=json.loads(Path(SNAP,'config.json').read_text());nl=cfg['num_hidden_layers']
    
    store=QStore(loader,cfg,range(2))
    layers=[V16Layer(lid,store,loader) for lid in range(nl)]
    
    embed=loader.load_bf16('embed.weight').astype(np.float32)
    norm_w=loader.load_f32('norm.weight');head_w=loader.load_bf16('head.weight').astype(np.float32)
    
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(SNAP,trust_remote_code=True)
    pids=tok.encode('你好')
    X=np.tile(embed[[pids[0]]],(K,1))
    
    mem=psutil.Process().memory_info().rss//1048576
    print(f"  Ready: {mem}MB",flush=True)
    
    t0=time.time()
    for lid in range(nl):
        X=layers[lid].forward_batch(X,K,lid,[pids[0]])
        if lid%10==0 or lid==nl-1:
            mem=psutil.Process().memory_info().rss//1048576
            print(f"  L{lid:2d}: μ={X.mean():.3f} [{mem}MB]",flush=True)
    dt=time.time()-t0
    
    hn=rms_norm(X[-1].reshape(1,-1),norm_w)
    logits=hn@head_w.T;pred=int(np.argmax(logits[0]))
    mem=psutil.Process().memory_info().rss//1048576
    
    print(f"\n{'='*55}")
    print(f"🏆 V16 K={K}分身实测")
    print(f"  总耗时: {dt:.1f}s ({K/dt:.3f} tok/s有效)")
    print(f"  每token: {dt/K:.1f}s")
    print(f"  vs V15: {17.0/(dt/K):.1f}x")
    print(f"  内存: {mem}MB 输出: {pred} '{tok.decode([pred])}'")
    loader.close()

if __name__=='__main__':main()
