#!/usr/bin/env python3
"""QN1 v25 — 总攻版: 12专家 + 共享专家 + 河流生态
"""
import mlx.core as mx, numpy as np, time, sys, os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from v10_deepseek import V4Loader, rms_norm, rope_freqs

SNAP=os.path.expanduser("~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4-Flash/snapshots/6976c7ff1b30a1b2cb7805021b8ba4684041f136")
N_ITERS,N_E=20,32;eps=1e-6;hc,hd,rd,nh,nd,ng=4,512,64,64,448,8;d,war=4096,1024

K_FP8=mx.fast.metal_kernel(name="v25fp",input_names=["w","s","x"],output_names=["o"],
 source="""uint i=thread_position_in_grid.x;uint r=i/B;uint k=i-r*B;if(r>=R)return;float d=0.0f;
for(uint j=0;j<C;j++){uint8_t b=w[r*C+j];int e=int((b>>3)&0xF);uint m=b&0x7;
if(e==0)d+=x[j*B+k]*((b>>7)?-float(m)/512.0f:float(m)/512.0f)*s[(r/128u)*SC+j/128u];
else{d+=x[j*B+k]*((b>>7)?-pow(2.0f,float(e-7))*(1.0f+float(m)/8.0f):pow(2.0f,float(e-7))*(1.0f+float(m)/8.0f))*s[(r/128u)*SC+j/128u];}}o[i]=d;""")

K_I4=mx.fast.metal_kernel(name="v25i4",input_names=["w","s","x"],output_names=["o"],
 source="""uint i=thread_position_in_grid.x;uint r=i/B;uint k=i-r*B;if(r>=R)return;float d=0.0f;
for(uint j=0;j<UC;j++){uint8_t b=w[r*PC+(j>>1)];int v;if((j&1)==0)v=(int(b&0xF)<<28)>>28;
else v=(int(b>>4)<<28)>>28;d+=x[j*B+k]*float(v)*s[r*BP+j/32u];}o[i]=d;""")

def gmv(lid,k,x,S):
    if x.ndim==2:x=x[0]
    R,C,gr,gc=S.m[lid][k];Kd=K_I4 if S.fmt[lid][k]=='i4'else K_FP8
    kw={'R':R,'C':C,'B':1,'SC':gc}
    if S.fmt[lid][k]=='i4':kw['UC']=C;kw['PC']=S.pc[lid][k];kw['BP']=gc
    o=Kd(inputs=[S.w[lid][k],S.s[lid][k],mx.array(x.ravel())],output_shapes=[(R,)],output_dtypes=[mx.float32],grid=(R,1,1),threadgroup=(256,1,1),template=list(kw.items()))[0];mx.eval(o);return np.array(o)

class Store:
    def __init__(s,ld,cfg):
        s.nl=cfg['num_hidden_layers'];s.w={};s.s={};s.m={};s.fmt={};s.pc={};s.cr=cfg['compress_ratios']
        t0=time.time();n_loaded=0
        for li in range(s.nl):
            s.w[li]={};s.s[li]={};s.m[li]={};s.fmt[li]={};s.pc[li]={};pf=f'layers.{li}'
            # Attention weights (FP8)
            for n in['wq_a','wq_b','wkv','wo_a','wo_b']:
                fn=f'{pf}.attn.{n}.weight';sf=fn.replace('.weight','.scale')
                if not ld.has(fn):continue
                raw=ld._load_raw(fn);sc=ld._load_raw(sf);R,C=raw.shape
                s.w[li][n]=mx.array(raw.ravel());s.fmt[li][n]='fp8'
                s.s[li][n]=mx.array(np.float32(2.0)**(sc.astype(np.int32).ravel()-127));s.m[li][n]=(R,C,R//128,C//128);n_loaded+=1
            # Shared expert (FP8) — applies to ALL tokens
            for wn in['w1','w2','w3']:
                fn=f'{pf}.ffn.shared_experts.{wn}.weight';sf=fn.replace('.weight','.scale')
                if not ld.has(fn):continue
                raw=ld._load_raw(fn);sc=ld._load_raw(sf);R,C=raw.shape
                s.w[li][f'sh_{wn}']=mx.array(raw.ravel());s.fmt[li][f'sh_{wn}']='fp8'
                s.s[li][f'sh_{wn}']=mx.array(np.float32(2.0)**(sc.astype(np.int32).ravel()-127));s.m[li][f'sh_{wn}']=(R,C,R//128,C//128);n_loaded+=1
            # Routed experts (INT4)
            for eid in range(N_E):
                ep=f'{pf}.ffn.experts.{eid}'
                for wn in['w1','w2','w3']:
                    fn=f'{ep}.{wn}.weight';sf=fn.replace('.weight','.scale')
                    if not ld.has(fn):continue
                    raw=ld._load_raw(fn);sc=ld._load_raw(sf);R,PC=raw.shape;UC=PC*2
                    s.w[li][f'e{eid}_{wn}']=mx.array(raw.ravel());s.fmt[li][f'e{eid}_{wn}']='i4'
                    s.s[li][f'e{eid}_{wn}']=mx.array(np.float32(2.0)**(sc.astype(np.int32)-127).ravel())
                    s.pc[li][f'e{eid}_{wn}']=PC;s.m[li][f'e{eid}_{wn}']=(R,UC,R//128,sc.shape[1]);n_loaded+=1
        print(f"  {n_loaded} tensors, {time.time()-t0:.0f}s",flush=True)

class Layer:
    def __init__(s,li,S,ld):
        s.li=li;s.S=S;ratio=s.cr=S.cr[li];pf=f'layers.{li}'
        s.n={'a':ld.load_f32(f'{pf}.attn_norm.weight'),'f':ld.load_f32(f'{pf}.ffn_norm.weight'),'q':ld.load_f32(f'{pf}.attn.q_norm.weight'),'k':ld.load_f32(f'{pf}.attn.kv_norm.weight')}
        s.rf=rope_freqs(rd)
        s.sk=ld.load_f32(f'{pf}.attn.attn_sink')if ld.has(f'{pf}.attn.attn_sink')else np.zeros(nh)
        s.gw=ld.load_f32(f'{pf}.ffn.gate.weight')
        s.t2e=ld.load_i32(f'{pf}.ffn.gate.tid2eid')if ld.has(f'{pf}.ffn.gate.tid2eid')else None
        s.af=ld.load_f32(f'{pf}.hc_attn_fn');s.ab=ld.load_f32(f'{pf}.hc_attn_base');s.as_=ld.load_f32(f'{pf}.hc_attn_scale')
        s.ff=ld.load_f32(f'{pf}.hc_ffn_fn');s.fb=ld.load_f32(f'{pf}.hc_ffn_base');s.fs=ld.load_f32(f'{pf}.hc_ffn_scale')
        s.has_comp=ratio==4
        if s.has_comp:
            s.cwkv=ld.load_f32(f'{pf}.attn.compressor.wkv.weight');s.cwgate=ld.load_f32(f'{pf}.attn.compressor.wgate.weight')
            s.cnw=ld.load_f32(f'{pf}.attn.compressor.norm.weight');s.cape=ld.load_f32(f'{pf}.attn.compressor.ape')
            s.cs=np.zeros((1,8,1024),np.float32);s.css=np.full((1,8,1024),-1e9,np.float32)
            s.ckvc=np.zeros((1,128,hd),np.float32);s.nc=0
        s.kvc=np.zeros((256,hd),np.float32)

def compressor_prefill(l,x,seq):
    r=4;n=seq//r
    if n==0:return 0
    kv=l.cwkv@x.T;sc=l.cwgate@x.T;np.clip(sc,-30,30,out=sc);gate=1/(1+np.exp(-sc))
    cutoff=n*r
    kv_g=kv[:,:cutoff].reshape(1024,n,r).transpose(1,2,0)
    gate_g=gate[:,:cutoff].reshape(1024,n,r).transpose(1,2,0)+l.cape[np.newaxis,:,:]
    okt=np.zeros((n,8,hd),np.float32)
    okt[:,4:,:]=kv_g[:,:,hd:];okt[:,:4,:]=kv_g[:,:,:hd]
    if n>1:okt[1:,:4,:]=kv_g[:-1,:,:hd]
    ogt=np.full((n,8,hd),-1e9,np.float32)
    ogt[:,4:,:]=gate_g[:,:,hd:];ogt[:,:4,:]=gate_g[:,:,:hd]
    if n>1:ogt[1:,:4,:]=gate_g[:-1,:,:,:hd]
    sc=ogt-ogt.max(1,keepdims=True);sc=np.exp(np.clip(sc,-30,30));sc/=sc.sum(1,keepdims=True)+1e-20
    kv_c=(okt*sc).sum(1)
    kv_c=rms_norm(kv_c.reshape(n,hd),l.cnw).reshape(n,hd)
    rf=l.rf[:rd//2];pos=np.arange(0,cutoff,r)[:n];c=np.cos(rf*pos[:,None]);s=np.sin(rf*pos[:,None])
    kvr=kv_c[:,-rd:].reshape(n,rd//2,2)
    kv_c[:,-rd:]=np.dstack([kvr[:,:,0]*c-kvr[:,:,1]*s,kvr[:,:,1]*c+kvr[:,:,0]*s]).reshape(n,rd)
    l.ckvc[0,:n]=kv_c;l.nc=n;return n

def compressor_incr(l,xn,sp):
    r=4;kv=l.cwkv@xn.reshape(-1,1)
    sc=l.cwgate@xn.reshape(-1,1);np.clip(sc,-30,30,out=sc)
    gate=1/(1+np.exp(-sc))+l.cape[sp%r:sp%r+1].T
    slot=sp%r;l.cs[0,r+slot]=kv.ravel();l.css[0,r+slot]=gate.ravel()
    if(sp+1)%r!=0:return
    okt=np.zeros((8,hd),np.float32)
    okt[:4,:]=l.cs[0,:4,:hd];okt[4:,:]=l.cs[0,4:,hd:]
    ogt=np.full((8,hd),-1e9,np.float32)
    ogt[:4,:]=l.css[0,:4,:hd];ogt[4:,:]=l.css[0,4:,hd:]
    sc=ogt-ogt.max(0,keepdims=True);sc=np.exp(np.clip(sc,-30,30));sc/=sc.sum(0,keepdims=True)+1e-20
    kv_c=(okt*sc).sum(0)
    kv_c=rms_norm(kv_c.reshape(1,-1),l.cnw)[0]
    rf=l.rf[:rd//2];pos=sp+1-r;c=np.cos(rf*float(pos));s=np.sin(rf*float(pos))
    kvr=kv_c[-rd:].reshape(rd//2,2);kv_c[-rd:]=np.column_stack([kvr[:,0]*c-kvr[:,1]*s,kvr[:,1]*c+kvr[:,0]*s]).ravel()
    idx=sp//r;l.ckvc[0,idx]=kv_c;l.nc=max(l.nc,idx+1)
    l.cs[0,:r]=l.cs[0,r:];l.cs[0,r:]=0;l.css[0,:r]=-1e9;l.css[0,r:]=-1e9

def hc_sinkhorn(mixes,scale,base):
    pr=mixes[0,:hc]*scale[0]+base[:hc];pre=1/(1+np.exp(-pr))+eps
    por=mixes[0,hc:2*hc]*scale[1]+base[hc:2*hc];post=2/(1+np.exp(-por))
    cr=mixes[0,2*hc:].reshape(hc,hc)*scale[2]+base[2*hc:].reshape(hc,hc)
    rm=cr.max(-1,keepdims=True);cr-=rm;comb=np.exp(cr);comb/=comb.sum(-1,keepdims=True)+1e-6;comb+=eps
    cs=comb.sum(0,keepdims=True);comb/=cs+eps
    for _ in range(N_ITERS-1):comb/=comb.sum(-1,keepdims=True)+eps;comb/=comb.sum(0,keepdims=True)+eps
    return pre,post,comb

def hc_pre(X,fn,base,scale):
    xf=X.reshape(1,-1);xf/=(np.sqrt((xf**2).mean(-1,keepdims=True))+1e-8)
    pre,post,comb=hc_sinkhorn(xf@fn.T+base,scale,base)
    return np.sum(pre.reshape(1,hc,1)*X.reshape(1,hc,d),axis=1).ravel(),post.ravel(),comb

def hc_post(x,res,post,comb):return post[:,None]*x[None,:]+comb@res
def hc_head_mix(H,fn,b):
    xf=H.ravel().reshape(1,-1);xf/=(np.sqrt((xf**2).mean(-1,keepdims=True))+1e-8)
    pre=1/(1+np.exp(-(xf@fn.T+b)))+eps;pre/=pre.sum()
    return np.sum(pre.reshape(1,hc,1)*H.reshape(1,hc,d),axis=1).ravel()

def attn(xn,l,pos):
    qr=gmv(l.li,'wq_a',xn,l.S);qr=rms_norm(qr.reshape(1,-1),l.n['q'])[0]
    q=gmv(l.li,'wq_b',qr,l.S).reshape(nh,hd)
    kv=gmv(l.li,'wkv',xn,l.S)
    pf=float(pos);c=np.cos(l.rf*pf);s=np.sin(l.rf*pf)
    qr2=q[:,-rd:].reshape(nh,rd//2,2);q[:,-rd:]=np.column_stack([qr2[:,:,0]*c-qr2[:,:,1]*s,qr2[:,:,1]*c+qr2[:,:,0]*s]).reshape(nh,rd)
    kvr=kv[-rd:].reshape(rd//2,2);kv[-rd:]=np.column_stack([kvr[:,0]*c-kvr[:,1]*s,kvr[:,1]*c+kvr[:,0]*s]).ravel()
    kv=rms_norm(kv.reshape(1,-1),l.n['k'])[0];l.kvc[pos%256]=kv
    win=128;tot=pos+1
    swkv=l.kvc[:tot]if tot<=win else l.kvc[np.concatenate([np.zeros(1,int),np.arange(tot-win,tot)])%256]
    allkv=swkv
    if l.has_comp and l.nc>0:allkv=np.concatenate([l.ckvc[0,:l.nc],swkv],axis=0)
    scale=1/np.sqrt(hd);attn=q[:,:nd]@allkv[:,:nd].T+q[:,-rd:]@allkv[:,-rd:].T;attn*=scale
    if l.has_comp and l.nc>0:attn[:,:l.nc]+=l.sk[:l.nc]if hasattr(l.sk,'__len__')else l.sk
    attn-=attn.max(-1,keepdims=True);attn=np.exp(np.clip(attn,-30,30));attn/=attn.sum(-1,keepdims=True)+1e-20
    oa=attn@allkv;og=oa.reshape(ng,d);Ao=[]
    for g in range(ng):go=gmv(l.li,'wo_a',og[g],l.S);Ao.append(go[g*war:(g+1)*war])
    return gmv(l.li,'wo_b',np.concatenate(Ao),l.S)

def forward(Ho,l,pos,pid):
    X,pa,ca=hc_pre(Ho,l.af,l.ab,l.as_)
    xn=rms_norm(X.reshape(1,-1),l.n['a'])[0].astype(np.float32)
    ao=attn(xn,l,pos)
    Hn=hc_post(X.ravel()+ao,Ho,pa,ca)
    Xf,_,_=hc_pre(Hn,l.ff,l.fb,l.fs)
    xf=rms_norm(Xf.reshape(1,-1),l.n['f'])[0].astype(np.float32)
    scores=xf@l.gw.T;scores=np.sqrt(np.maximum(scores,0)+1e-8)
    indices=l.t2e[int(pid)].ravel()[:6]if l.t2e is not None else np.argsort(-scores)[:6]
    wts=np.array([float(scores[int(i)])for i in indices[:6]]);wts/=wts.sum()+1e-8;wts*=1.5
    # Shared expert (FP8, applies to all tokens)
    y=np.zeros(d,np.float32)
    eh=gmv(l.li,'sh_w1',xf,l.S);eu=gmv(l.li,'sh_w3',xf,l.S)
    y=gmv(l.li,'sh_w2',eu/(1+np.exp(-eh)),l.S)
    # Routed experts
    for ei in range(6):
        eid=int(indices[ei])
        if eid<N_E:
            eh=gmv(l.li,f'e{eid}_w1',xf,l.S);eu=gmv(l.li,f'e{eid}_w3',xf,l.S)
            y+=wts[ei]*gmv(l.li,f'e{eid}_w2',eu/(1+np.exp(-eh)),l.S)
    Hn[0]+=y;return Hn,X.ravel()

def sample(logits,prev_tokens,t=0.8,top_k=50,rp=1.3):
    lp=logits[0].copy()
    for tid in set(prev_tokens[-4:]):lp[tid]/=rp
    lp-=lp.max();lp/=t;lp=np.exp(lp)
    idx=np.argsort(-lp)[:top_k];mask=np.zeros(len(lp),bool);mask[idx]=True;lp*=mask
    s=lp.sum();lp/=s if s>0 else 1
    return int(np.random.choice(len(lp),p=lp))

def run_test(layers,embed,nw,hw,hcfn,hcb,tok,text,gen_steps):
    pids=tok.encode(text)
    # Fresh ecosystem per test (NO cross-test leak)
    for l in layers:
        l.kvc[:]=0.0;l._xb=[]
        if l.has_comp:l.cs[:]=0;l.css[:]=-1e9;l.ckvc[:]=0;l.nc=0
    t0=time.time()
    for st,pid in enumerate(pids):
        h0=embed[[pid]].ravel();H=np.tile(h0,(4,1))if st==0 else H
        for li in range(len(layers)):
            H,xn_u=forward(H,layers[li],st,pid)
            layers[li]._xb.append(np.array([xn_u]))
    # (compressor prefill done inline)
    gen_tokens=list(pids)
    hf=hc_head_mix(H,hcfn,hcb);hn=rms_norm(hf.reshape(1,-1),nw);logits=hn@hw.T
    for gi in range(gen_steps):
        nt=sample(logits,gen_tokens)
        if nt in[tok.eos_token_id,tok.pad_token_id]:break
        gen_tokens.append(nt);pos=len(pids)+gi
        h0=embed[[nt]].ravel();H=np.tile(h0,(4,1))
        for li in range(len(layers)):
            H,xn_u=forward(H,layers[li],pos,nt)
            if layers[li].has_comp:compressor_incr(layers[li],xn_u,pos)
    dt=time.time()-t0
    return dt,tok.decode(gen_tokens)

def main():
    print(f"╔══════════════════════════════╗")
    print(f"║  QN1 v25 总攻 {N_E}专家+共享 ║")
    print(f"╚══════════════════════════════╝")
    loader=V4Loader(SNAP,active_experts=frozenset(range(N_E)))
    cfg=__import__('json').loads(open(SNAP+'/config.json').read())
    S=Store(loader,cfg);nl=cfg['num_hidden_layers'];print(f"  Layers: {nl}",flush=True)
    layers=[Layer(li,S,loader)for li in range(nl)]
    embed=loader.load_bf16('embed.weight').astype(np.float32)
    nw=loader.load_f32('norm.weight');hw=loader.load_bf16('head.weight').astype(np.float32)
    hcfn=loader.load_f32('hc_head_fn');hcb=loader.load_f32('hc_head_base')
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(SNAP,trust_remote_code=True)
    
    for text,steps in[('Once upon a time',6),('The meaning of life is',6)]:
        dt,out=run_test(layers,embed,nw,hw,hcfn,hcb,tok,text,steps)
        print(f"\n  {repr(text)}")
        print(f"  {dt:.0f}s → {repr(out)}")
    loader.close()
    print(f"\n✅ 总攻完成")

if __name__=='__main__':main()
