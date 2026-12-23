"""What did lighter.py take away that one can see? Rays from every place where a camera of the ride can be (looking back as well, for the mirror) to every part of a model: how many of 10 000 end
more than 12 cm behind the wall that the full model shows there, and where most of them do.
  python tools/bake/gaps.py full.glb light.glb[,light2.glb …] [models=a,b] [n=300000]"""
import sys; sys.path.insert(0,__file__.rsplit('/',1)[0])
import json, struct, numpy as np, through as T, embreex.mesh_construction as mc, embreex.rtcore_scene as rs
a=[v for v in sys.argv[1:] if '=' not in v]; o=dict(v.split('=',1) for v in sys.argv[1:] if '=' in v); only=o.get('models','').split(',') if o.get('models') else None; N=int(o.get('n',300000))
def top(p): b=open(p,'rb').read(); J=json.loads(b[20:20+struct.unpack('<I',b[12:16])[0]]); return {d['name']:'top' in d.get('extras',{}) for d in J['nodes'] if 'mesh' in d}
def scene(A): s=rs.EmbreeScene(); mc.TriangleMesh(s,A.reshape(-1,3).astype(np.float32),np.arange(len(A)*3).reshape(-1,3)); return s
full=T.read(a[0]); tops=top(a[0]); L=[(k,T.read(k)) for k in a[1].split(',')]
for name in full:
    if only and name not in only: continue
    A=np.concatenate([p for p,c in full[name]]); r=np.random.default_rng(5); lo,hi=A.reshape(-1,3).min(0),A.reshape(-1,3).max(0); roof=tops.get(name); n=np.cross(A[:,1]-A[:,0],A[:,2]-A[:,0]); ar=np.linalg.norm(n,axis=1); t=r.choice(len(A),N,p=(ar**.5)/(ar**.5).sum()); u=r.random((N,2)); f=u.sum(1)>1; u[f]=1-u[f]
    Q=A[t,0]+(A[t,1]-A[t,0])*u[:,:1]+(A[t,2]-A[t,0])*u[:,1:]; x=r.uniform(lo[0]-17,hi[0]+17,N); E=np.stack([x,r.uniform(-1.2,1.4,N),r.uniform(1.4,7.5,N)],1) if roof else np.stack([x,r.uniform(-8.4,-2.6,N),r.uniform(1.2,8.0,N)],1)
    d=Q-E; l=np.linalg.norm(d,axis=1); d/=l[:,None]; ok=np.abs(d[:,0])>np.cos(np.radians(52)); E,d=E[ok],d[ok]; h=scene(A).run(E.astype(np.float32),d.astype(np.float32),output=1); i=h['primID']; seen=(i>=0)&((n[i]*d).sum(1)<0); E,d,D=E[seen],d[seen],h['tfar'][seen]; row=[]
    for k,M in L:
        if name not in M: row.append('-'); continue
        B=np.concatenate([p for p,c in M[name]]); m=np.cross(B[:,1]-B[:,0],B[:,2]-B[:,0]); s=scene(B); e=E.copy(); t0=np.zeros(len(E)); first=np.full(len(E),1e9); go=np.ones(len(E),bool)
        for _ in range(6):      # through backs, as the chip does
            q=np.nonzero(go)[0]
            if not len(q): break
            g=s.run((E[q]+d[q]*t0[q,None]).astype(np.float32),d[q].astype(np.float32),output=1); j=g['primID']; hit=j>=0; fr=hit&((m[j]*d[q]).sum(1)<0); first[q[fr]]=t0[q[fr]]+g['tfar'][fr]; go[q]=hit&~fr; t0[q[hit&~fr]]+=g['tfar'][hit&~fr]+1e-3
        bad=first>D+0.12; w=E[bad]+d[bad]*D[bad,None]; size=0.0
        txt=f'{len(B)}: {1e4*bad.mean():.1f}'
        if bad.any(): c=np.round(w/0.25).astype(int); v,z=np.unique(c,axis=0,return_counts=True); b=v[z.argmax()]*0.25; txt+=f' most at {b.tolist()} {z.max()}'
        row.append(txt)
    print(f'{name:16s} rays {len(E):6d} | '+' | '.join(row),flush=True)
