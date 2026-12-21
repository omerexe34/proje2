"""rider_b: small C kernel (compiled with gcc on first use) for the parts numpy is too slow for:
a triangle BVH (closest point, ray casts for AO), an XPBD cloth solver with body and self collision, and a UV rasteriser.
Everything is single- or two-threaded and deterministic.
"""
import os, ctypes, hashlib, subprocess
import numpy as np

THREADS = int(os.environ.get('BKIT_THREADS', '2'))
CACHE = os.environ.get('RIDER_B_CACHE', '/tmp/claude-0/s/937855865124/scratchpad/rider_b/cache')

SRC = r'''
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include <time.h>
typedef double D;
typedef struct { D lo[3], hi[3]; int left, right, start, count; } Node;
typedef struct { int nv, nt, nn; D *V; int *T; D *N; int *order; Node *nodes; D *cen; } Bvh;
#define DOT(a,b) ((a)[0]*(b)[0]+(a)[1]*(b)[1]+(a)[2]*(b)[2])
static inline void sub(const D*a,const D*b,D*c){c[0]=a[0]-b[0];c[1]=a[1]-b[1];c[2]=a[2]-b[2];}
static inline void cross(const D*a,const D*b,D*c){c[0]=a[1]*b[2]-a[2]*b[1];c[1]=a[2]*b[0]-a[0]*b[2];c[2]=a[0]*b[1]-a[1]*b[0];}

static void bounds(Bvh*b,Node*n){ for(int k=0;k<3;k++){n->lo[k]=1e30;n->hi[k]=-1e30;}
  for(int i=n->start;i<n->start+n->count;i++){int*t=b->T+3*b->order[i];for(int c=0;c<3;c++)for(int k=0;k<3;k++){D v=b->V[3*t[c]+k];if(v<n->lo[k])n->lo[k]=v;if(v>n->hi[k])n->hi[k]=v;}}}
static D *g_c; static int g_ax;
static void nth(int*o,int lo,int hi,int k,const D*c,int ax){ while(lo<hi){ D p=c[3*o[(lo+hi)/2]+ax]; int i=lo,j=hi; while(i<=j){ while(c[3*o[i]+ax]<p)i++; while(c[3*o[j]+ax]>p)j--; if(i<=j){int t=o[i];o[i]=o[j];o[j]=t;i++;j--;} } if(k<=j)hi=j; else if(k>=i)lo=i; else return; } }
static int build(Bvh*b,int start,int count){ int id=b->nn++; Node*n=b->nodes+id; n->start=start;n->count=count;n->left=n->right=-1; bounds(b,n); if(count<=4) return id;
  D clo[3]={1e30,1e30,1e30},chi[3]={-1e30,-1e30,-1e30}; for(int i=start;i<start+count;i++)for(int k=0;k<3;k++){D v=b->cen[3*b->order[i]+k];if(v<clo[k])clo[k]=v;if(v>chi[k])chi[k]=v;}
  int ax=0; for(int k=1;k<3;k++) if(chi[k]-clo[k]>chi[ax]-clo[ax]) ax=k; int m=count/2; nth(b->order,start,start+count-1,start+m,b->cen,ax);
  int l=build(b,start,m); int r=build(b,start+m,count-m); b->nodes[id].left=l; b->nodes[id].right=r; return id; }
static void vnormals(Bvh*b){ memset(b->N,0,sizeof(D)*3*b->nv); for(int t=0;t<b->nt;t++){int*T=b->T+3*t; D e1[3],e2[3],n[3]; for(int c=0;c<3;c++){ D*p=b->V+3*T[c],*q=b->V+3*T[(c+1)%3],*r=b->V+3*T[(c+2)%3]; sub(q,p,e1);sub(r,p,e2);cross(e1,e2,n); D l=sqrt(DOT(n,n))+1e-300,ca=DOT(e1,e2); D a=atan2(l,ca); for(int k=0;k<3;k++) b->N[3*T[c]+k]+=n[k]/l*a; } }
  for(int i=0;i<b->nv;i++){D l=sqrt(DOT(b->N+3*i,b->N+3*i))+1e-300;for(int k=0;k<3;k++)b->N[3*i+k]/=l;} }
void* bvh_new(int nv,const D*V,int nt,const int*T){ Bvh*b=calloc(1,sizeof(Bvh)); b->nv=nv;b->nt=nt; b->V=malloc(sizeof(D)*3*nv);memcpy(b->V,V,sizeof(D)*3*nv); b->T=malloc(sizeof(int)*3*nt);memcpy(b->T,T,sizeof(int)*3*nt);
  b->N=malloc(sizeof(D)*3*nv); b->order=malloc(sizeof(int)*nt); b->cen=malloc(sizeof(D)*3*nt); b->nodes=malloc(sizeof(Node)*(2*nt+4)); for(int t=0;t<nt;t++){b->order[t]=t;for(int k=0;k<3;k++)b->cen[3*t+k]=(V[3*T[3*t]+k]+V[3*T[3*t+1]+k]+V[3*T[3*t+2]+k])/3;} b->nn=0; if(nt) build(b,0,nt); vnormals(b); return b; }
void bvh_free(void*h){Bvh*b=h;free(b->V);free(b->T);free(b->N);free(b->order);free(b->cen);free(b->nodes);free(b);}
static void refit(Bvh*b,int i){Node*n=b->nodes+i; if(n->left<0){bounds(b,n);return;} refit(b,n->left);refit(b,n->right); Node*l=b->nodes+n->left,*r=b->nodes+n->right; for(int k=0;k<3;k++){n->lo[k]=l->lo[k]<r->lo[k]?l->lo[k]:r->lo[k];n->hi[k]=l->hi[k]>r->hi[k]?l->hi[k]:r->hi[k];}}
void bvh_move(void*h,const D*V){Bvh*b=h;memcpy(b->V,V,sizeof(D)*3*b->nv);if(b->nt)refit(b,0);vnormals(b);}
static D closest_tri(const D*p,const D*a,const D*b,const D*c,D*uvw){ // Ericson
  D ab[3],ac[3],ap[3];sub(b,a,ab);sub(c,a,ac);sub(p,a,ap);D d1=DOT(ab,ap),d2=DOT(ac,ap);
  #define OUT(u,v,w) {uvw[0]=u;uvw[1]=v;uvw[2]=w;D q=0;for(int k=0;k<3;k++){D x=p[k]-(a[k]*uvw[0]+b[k]*uvw[1]+c[k]*uvw[2]);q+=x*x;}return q;}
  if(d1<=0&&d2<=0)OUT(1,0,0) D bp[3];sub(p,b,bp);D d3=DOT(ab,bp),d4=DOT(ac,bp);if(d3>=0&&d4<=d3)OUT(0,1,0)
  D vc=d1*d4-d3*d2;if(vc<=0&&d1>=0&&d3<=0){D v=d1/(d1-d3);OUT(1-v,v,0)} D cp[3];sub(p,c,cp);D d5=DOT(ab,cp),d6=DOT(ac,cp);if(d6>=0&&d5<=d6)OUT(0,0,1)
  D vb=d5*d2-d1*d6;if(vb<=0&&d2>=0&&d6<=0){D w=d2/(d2-d6);OUT(1-w,0,w)} D va=d3*d6-d5*d4;if(va<=0&&(d4-d3)>=0&&(d5-d6)>=0){D w=(d4-d3)/((d4-d3)+(d5-d6));OUT(0,1-w,w)}
  D den=1/(va+vb+vc);D v=vb*den,w=vc*den;OUT(1-v-w,v,w) }
static inline D boxd(const Node*n,const D*p){D s=0;for(int k=0;k<3;k++){D v=p[k]<n->lo[k]?n->lo[k]-p[k]:p[k]>n->hi[k]?p[k]-n->hi[k]:0;s+=v*v;}return s;}
static int nearest(const Bvh*b,const D*p,D best,D*uvw){ int st[128],sp=0,bt=-1; st[sp++]=0; while(sp){const Node*n=b->nodes+st[--sp]; if(boxd(n,p)>=best)continue; if(n->left<0){for(int i=n->start;i<n->start+n->count;i++){int t=b->order[i];const int*T=b->T+3*t;D u[3];D d=closest_tri(p,b->V+3*T[0],b->V+3*T[1],b->V+3*T[2],u);if(d<best){best=d;bt=t;uvw[0]=u[0];uvw[1]=u[1];uvw[2]=u[2];}}}
    else{D dl=boxd(b->nodes+n->left,p),dr=boxd(b->nodes+n->right,p);if(dl<dr){if(dr<best)st[sp++]=n->right;if(dl<best)st[sp++]=n->left;}else{if(dl<best)st[sp++]=n->left;if(dr<best)st[sp++]=n->right;}}}
  return bt; }
void bvh_closest(void*h,int n,const D*P,D maxd,int*tri,D*bary,D*pos,D*nor,D*sd,int nth_){Bvh*b=h;
  #pragma omp parallel for num_threads(nth_) schedule(dynamic,512)
  for(int i=0;i<n;i++){D u[3]={1,0,0};int t=nearest(b,P+3*i,maxd*maxd,u);tri[i]=t;if(t<0){sd[i]=maxd;for(int k=0;k<3;k++){bary[3*i+k]=0;pos[3*i+k]=P[3*i+k];nor[3*i+k]=0;}continue;}
    int*T=b->T+3*t;D q[3],m[3];for(int k=0;k<3;k++){q[k]=u[0]*b->V[3*T[0]+k]+u[1]*b->V[3*T[1]+k]+u[2]*b->V[3*T[2]+k];m[k]=u[0]*b->N[3*T[0]+k]+u[1]*b->N[3*T[1]+k]+u[2]*b->N[3*T[2]+k];}
    D l=sqrt(DOT(m,m))+1e-300,d[3];sub(P+3*i,q,d);D dist=sqrt(DOT(d,d));D s=DOT(d,m)>=0?1:-1;sd[i]=s*dist;for(int k=0;k<3;k++){bary[3*i+k]=u[k];pos[3*i+k]=q[k];nor[3*i+k]=m[k]/l;}}}
static int rayhit(const Bvh*b,const D*o,const D*d,D tmax,int any,D*tout,int*tri,D*bu,D*bv){ D inv[3];for(int k=0;k<3;k++)inv[k]=1/(fabs(d[k])<1e-12?(d[k]<0?-1e-12:1e-12):d[k]); int st[128],sp=0,hit=0;st[sp++]=0;
  while(sp){const Node*n=b->nodes+st[--sp];D t0=0,t1=tmax;for(int k=0;k<3;k++){D a=(n->lo[k]-o[k])*inv[k],c=(n->hi[k]-o[k])*inv[k];if(a>c){D x=a;a=c;c=x;}if(a>t0)t0=a;if(c<t1)t1=c;}if(t0>t1)continue;
    if(n->left<0){for(int i=n->start;i<n->start+n->count;i++){int t=b->order[i];const int*T=b->T+3*t;D e1[3],e2[3],p[3],s[3],q[3];sub(b->V+3*T[1],b->V+3*T[0],e1);sub(b->V+3*T[2],b->V+3*T[0],e2);cross(d,e2,p);D det=DOT(e1,p);if(fabs(det)<1e-18)continue;D id=1/det;sub(o,b->V+3*T[0],s);D u=DOT(s,p)*id;if(u<0||u>1)continue;cross(s,e1,q);D v=DOT(d,q)*id;if(v<0||u+v>1)continue;D tt=DOT(e2,q)*id;if(tt>1e-9&&tt<tmax){tmax=tt;hit=1;if(tri)*tri=t;if(bu){*bu=u;*bv=v;}if(any){*tout=tt;return 1;}}}}
    else{st[sp++]=n->left;st[sp++]=n->right;}} *tout=tmax;return hit;}
void bvh_rays(void*h,int n,const D*O,const D*Dr,D tmax,D*t,int*tri,D*bu,D*bv,int nth_){Bvh*b=h;
  #pragma omp parallel for num_threads(nth_) schedule(dynamic,512)
  for(int i=0;i<n;i++){int k=-1;D u=0,v=0,tt;int r=rayhit(b,O+3*i,Dr+3*i,tmax,0,&tt,&k,&u,&v);t[i]=r?tt:tmax;tri[i]=r?k:-1;bu[i]=u;bv[i]=v;}}
// cosine-weighted AO; dirs: ns unit vectors on the hemisphere z>0 (cosine distributed); hits fade with distance
void bvh_ao(void*h,int n,const D*P,const D*N,int ns,const D*dirs,D dist,D bias,D power,D*out,int nth_){Bvh*b=h;
  #pragma omp parallel for num_threads(nth_) schedule(dynamic,256)
  for(int i=0;i<n;i++){const D*m=N+3*i;D a[3]={fabs(m[0])>0.8?0:1,fabs(m[0])>0.8?1:0,0},t[3],s[3];cross(a,m,t);D l=sqrt(DOT(t,t))+1e-300;for(int k=0;k<3;k++)t[k]/=l;cross(m,t,s);
    unsigned r=(unsigned)i*2654435761u;D ang=(r&0xffff)/65536.0*6.283185307,ca=cos(ang),sa=sin(ang);D o[3];for(int k=0;k<3;k++)o[k]=P[3*i+k]+m[k]*bias;D acc=0;
    for(int j=0;j<ns;j++){D x=dirs[3*j]*ca-dirs[3*j+1]*sa,y=dirs[3*j]*sa+dirs[3*j+1]*ca,z=dirs[3*j+2],d[3];for(int k=0;k<3;k++)d[k]=t[k]*x+s[k]*y+m[k]*z;D tt;if(rayhit(b,o,d,dist,0,&tt,0,0,0))acc+=pow(1-tt/dist,power);}out[i]=1-acc/ns;}}

// ---- cloth -------------------------------------------------------------------------------------------------------
// XPBD with small steps. Constraints: nc distance constraints (i, j, rest, compliance when stretched / compressed; negative = inactive).
// Body: a moving triangle mesh (Bvh h, vertices interpolated from B0 to B1 during the call). Pins: target interpolated from pin0 to pin1.
typedef struct {int a,b;} Pair;
static int cmpi(const void*a,const void*b){long long x=*(const long long*)a,y=*(const long long*)b;return x<y?-1:x>y;}
static D now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+1e-9*t.tv_nsec;}
D prof[8];
void get_prof(D*o){for(int i=0;i<8;i++){o[i]=prof[i];prof[i]=0;}}
int cloth_run(void*h,const D*B0,const D*B1,int n,D*X,D*Vel,const D*W,int nc,const int*C,const D*rest,const D*cs,const D*cc,int nbd,const int*Bt,const D*bh,const D*bc,
  int nsub,D dt,D damp,const D*grav,const D*thick,D friction,int recol,const D*pin0,const D*pin1,const D*pinw,D selfr,const D*X0,D selfk,const D*force,int nth_){
  Bvh*b=h; int nbv=b?b->nv:0; int*ct=malloc(sizeof(int)*n); D*prev=malloc(sizeof(D)*3*n); int np=0,cap=n*8+1024; Pair*pairs=selfr>0?malloc(sizeof(Pair)*cap):0; int maxpairs=0;
  if(b && memcmp(b->V,B1,sizeof(D)*3*nbv)) bvh_move(b,B1);     // the tree follows once per call; contacts below use the exact in-between triangles
  for(int s=0;s<nsub;s++){ D f0=(D)s/nsub,f1=(D)(s+1)/nsub; memcpy(prev,X,sizeof(D)*3*n);
    D t0=now();
    if(b && s%recol==0){
      #pragma omp parallel for num_threads(nth_) schedule(dynamic,256)
      for(int i=0;i<n;i++){ if(W[i]<=0){ct[i]=-1;continue;} D u[3],lim=0.05*0.05; int old=s?ct[i]:-1; if(old>=0){const int*T=b->T+3*old;D d0=closest_tri(X+3*i,b->V+3*T[0],b->V+3*T[1],b->V+3*T[2],u)*1.000001+1e-14;if(d0<lim)lim=d0;} int t=nearest(b,X+3*i,lim,u); ct[i]=t>=0?t:old; } }
    D t1=now(); prof[0]+=t1-t0;
    if(selfr>0 && s%recol==0){ // spatial hash → pair list
      D cell=selfr*1.5; long long*key=malloc(sizeof(long long)*2*n); for(int i=0;i<n;i++){long long a=(long long)floor(X[3*i]/cell)+100000,c=(long long)floor(X[3*i+1]/cell)+100000,d=(long long)floor(X[3*i+2]/cell)+100000;key[2*i]=a*4000000000000LL+c*2000000LL+d;key[2*i+1]=i;}
      qsort(key,n,sizeof(long long)*2,cmpi); np=0;
      #define FIND(k) ({int lo=0,hi=n;while(lo<hi){int m=(lo+hi)/2;if(key[2*m]<(k))lo=m+1;else hi=m;}lo;})
      for(int q=0;q<n;q++){int i=(int)key[2*q+1];long long k0=key[2*q];for(int dx=-1;dx<=1;dx++)for(int dy=-1;dy<=1;dy++)for(int dz=-1;dz<=1;dz++){long long k=k0+dx*4000000000000LL+dy*2000000LL+dz;if(k<k0)continue;for(int m=(k==k0)?q+1:FIND(k);m<n&&key[2*m]==k;m++){int j=(int)key[2*m+1];D d[3];sub(X+3*i,X+3*j,d);if(DOT(d,d)>cell*cell)continue;D e[3];sub(X0+3*i,X0+3*j,e);D r0=DOT(e,e);if(r0<selfr*selfr*2.2)continue;if(np<cap){pairs[np].a=i;pairs[np].b=j;np++;}}}}
      free(key); if(np>maxpairs)maxpairs=np; }
    t0=now(); prof[1]+=t0-t1;
    for(int i=0;i<n;i++) if(W[i]>0){ for(int k=0;k<3;k++){ D a=grav[k]*(force?force[4*i+3]:1)+(force?force[4*i+k]:0); Vel[3*i+k]+=dt*a; X[3*i+k]+=dt*Vel[3*i+k]; } }
    for(int c=0;c<nc;c++){ int i=C[2*c],j=C[2*c+1]; D wi=W[i],wj=W[j],w=wi+wj; if(w<=0)continue; D d[3];sub(X+3*i,X+3*j,d); D l=sqrt(DOT(d,d))+1e-12,e=l-rest[c]; D a=e>0?cs[c]:cc[c]; if(a<0)continue; D g=e/(l*(w+a/(dt*dt))); D gi=g*wi,gj=g*wj; for(int k=0;k<3;k++){X[3*i+k]-=gi*d[k];X[3*j+k]+=gj*d[k];} }
    // bending: (a, v, b) keeps v near the centroid of the three; only bends sharper than the rest shape are resisted
    for(int c=0;c<nbd;c++){ int a=Bt[3*c],v=Bt[3*c+1],e=Bt[3*c+2]; D wa=W[a],wv=W[v],we=W[e],w=wa+2*wv+we; if(w<=0)continue; D d[3]; for(int k=0;k<3;k++)d[k]=X[3*v+k]-(X[3*a+k]+X[3*v+k]+X[3*e+k])/3; D l=sqrt(DOT(d,d))+1e-12; if(l<=bh[c])continue;
      D g=(1-bh[c]/l)/(1+bc[c]/(dt*dt)); for(int k=0;k<3;k++){D m=g*d[k];X[3*a+k]+=2*wa/w*m;X[3*e+k]+=2*we/w*m;X[3*v+k]-=4*wv/w*m;} }
    t1=now(); prof[2]+=t1-t0;
    for(int q=0;q<np;q++){ int i=pairs[q].a,j=pairs[q].b; D d[3];sub(X+3*i,X+3*j,d);D l2=DOT(d,d);if(l2>=selfr*selfr)continue;D wi=W[i],wj=W[j],w=wi+wj;if(w<=0)continue;D l=sqrt(l2)+1e-9,g=selfk*(selfr-l)/(l*w);for(int k=0;k<3;k++){X[3*i+k]+=g*wi*d[k];X[3*j+k]-=g*wj*d[k];} }
    if(pinw) for(int i=0;i<n;i++) if(pinw[i]>0) for(int k=0;k<3;k++){ D t=pin0[3*i+k]+(pin1[3*i+k]-pin0[3*i+k])*f1; X[3*i+k]+=(t-X[3*i+k])*pinw[i]; }
    if(b) for(int i=0;i<n;i++){ int t=ct[i]; if(t<0||W[i]<=0)continue; const int*T=b->T+3*t; D P[9],Q[9]; for(int c=0;c<3;c++)for(int k=0;k<3;k++){D a=B0[3*T[c]+k],e=B1[3*T[c]+k]-a;P[3*c+k]=a+e*f1;Q[3*c+k]=a+e*f0;}
        D u[3];closest_tri(X+3*i,P,P+3,P+6,u); D q[3],m[3],q0[3]; for(int k=0;k<3;k++){q[k]=u[0]*P[k]+u[1]*P[3+k]+u[2]*P[6+k];q0[k]=u[0]*Q[k]+u[1]*Q[3+k]+u[2]*Q[6+k];m[k]=u[0]*b->N[3*T[0]+k]+u[1]*b->N[3*T[1]+k]+u[2]*b->N[3*T[2]+k];}
        D l=sqrt(DOT(m,m))+1e-300; for(int k=0;k<3;k++)m[k]/=l; D d[3];sub(X+3*i,q,d);D pen=thick[i]-DOT(d,m); if(pen<=0)continue;
        for(int k=0;k<3;k++)X[3*i+k]+=m[k]*pen; D mv[3];for(int k=0;k<3;k++)mv[k]=(X[3*i+k]-prev[3*i+k])-(q[k]-q0[k]);D vn=DOT(mv,m);D tl=0;for(int k=0;k<3;k++){mv[k]-=vn*m[k];tl+=mv[k]*mv[k];}tl=sqrt(tl)+1e-300;D fr=friction*pen/tl;if(fr>1)fr=1;for(int k=0;k<3;k++)X[3*i+k]-=mv[k]*fr; }
    t0=now(); prof[3]+=t0-t1;
    D kd=exp(-damp*dt); for(int i=0;i<3*n;i++) Vel[i]=(X[i]-prev[i])/dt*kd; }
  free(ct);free(prev);free(pairs); return maxpairs; }

// ---- raster ------------------------------------------------------------------------------------------------------
// UV triangles (pixel units, y up) → per-texel triangle id and barycentrics. Texel centres at +0.5; border texels within `grow` px are included.
void raster(int nt,const D*uv,int w,int h,D grow,int*id,float*ba){ for(long i=0;i<(long)w*h;i++)id[i]=-1; float*best=malloc(sizeof(float)*w*h); for(long i=0;i<(long)w*h;i++)best[i]=1e9f;
  for(int t=0;t<nt;t++){const D*p=uv+6*t;D x0=p[0],y0=p[1],x1=p[2],y1=p[3],x2=p[4],y2=p[5];D det=(x1-x0)*(y2-y0)-(x2-x0)*(y1-y0);if(fabs(det)<1e-14)continue;
    int xa=(int)floor(fmin(x0,fmin(x1,x2))-grow-0.5),xb=(int)ceil(fmax(x0,fmax(x1,x2))+grow),ya=(int)floor(fmin(y0,fmin(y1,y2))-grow-0.5),yb=(int)ceil(fmax(y0,fmax(y1,y2))+grow);if(xa<0)xa=0;if(ya<0)ya=0;if(xb>w-1)xb=w-1;if(yb>h-1)yb=h-1;
    for(int y=ya;y<=yb;y++)for(int x=xa;x<=xb;x++){D px=x+0.5,py=y+0.5;D b1=((px-x0)*(y2-y0)-(x2-x0)*(py-y0))/det,b2=((x1-x0)*(py-y0)-(px-x0)*(y1-y0))/det,b0=1-b1-b2;D d=0;
      if(b0<0||b1<0||b2<0){ if(grow<=0)continue; D q[3]={px,py,0},a[3]={x0,y0,0},b[3]={x1,y1,0},c[3]={x2,y2,0},u[3];D dd=closest_tri(q,a,b,c,u);d=sqrt(dd);if(d>grow)continue;b0=u[0];b1=u[1];b2=u[2]; }
      long k=(long)y*w+x;if(d<best[k]){best[k]=(float)d;id[k]=t;ba[3*k]=(float)b0;ba[3*k+1]=(float)b1;ba[3*k+2]=(float)b2;}}}
  free(best); }
'''


def _load():
    os.makedirs(CACHE, exist_ok=True)
    key = hashlib.md5(SRC.encode()).hexdigest()[:12]
    so, c = os.path.join(CACHE, f'native_{key}.so'), os.path.join(CACHE, f'native_{key}.c')
    if not os.path.exists(so):
        open(c, 'w').write(SRC)
        subprocess.run(['gcc', '-O3', '-march=native', '-ffp-contract=off', '-fopenmp', '-shared', '-fPIC', '-w', c, '-o', so + '.tmp', '-lm'], check=True)
        os.replace(so + '.tmp', so)
    L = ctypes.CDLL(so)
    L.bvh_new.restype = ctypes.c_void_p
    return L


LIB = _load()
_d = lambda a: a.ctypes.data_as(ctypes.c_void_p)
F64 = lambda a: np.ascontiguousarray(a, np.float64)
I32 = lambda a: np.ascontiguousarray(a, np.int32)


def tris_of(F):
    """Triangulates a quad array (or passes triangles through)."""
    F = np.asarray(F)
    return F if F.shape[1] == 3 else np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]])


class BVH:
    def __init__(self, V, F):
        self.V, self.T = F64(V), I32(tris_of(F))
        self.h = ctypes.c_void_p(LIB.bvh_new(len(self.V), _d(self.V), len(self.T), _d(self.T)))

    def __del__(self):
        if getattr(self, 'h', None): LIB.bvh_free(self.h); self.h = None

    def move(self, V):
        self.V = F64(V); LIB.bvh_move(self.h, _d(self.V))

    def closest(self, P, maxd=10.0):
        """→ tri index, barycentrics, closest point, smooth normal there, signed distance."""
        P = F64(P); n = len(P)
        tri, ba, pos, nor, sd = np.zeros(n, np.int32), np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n)
        LIB.bvh_closest(self.h, n, _d(P), ctypes.c_double(maxd), _d(tri), _d(ba), _d(pos), _d(nor), _d(sd), THREADS)
        return tri, ba, pos, nor, sd

    def rays(self, O, Dr, tmax=10.0):
        O, Dr = F64(O), F64(np.broadcast_to(Dr, np.shape(O))); n = len(O)
        t, tri, u, v = np.zeros(n), np.zeros(n, np.int32), np.zeros(n), np.zeros(n)
        LIB.bvh_rays(self.h, n, _d(O), _d(Dr), ctypes.c_double(tmax), _d(t), _d(tri), _d(u), _d(v), THREADS)
        return t, tri, np.stack([1 - u - v, u, v], 1)

    def ao(self, P, N, samples=96, dist=0.35, bias=0.002, power=1.0):
        i = np.arange(samples) + 0.5; r = np.sqrt(i / samples); a = i * 2.399963229728653
        dirs = F64(np.stack([r * np.cos(a), r * np.sin(a), np.sqrt(np.maximum(0, 1 - r * r))], 1))
        P, N = F64(P), F64(N); out = np.zeros(len(P))
        LIB.bvh_ao(self.h, len(P), _d(P), _d(N), samples, _d(dirs), ctypes.c_double(dist), ctypes.c_double(bias), ctypes.c_double(power), _d(out), THREADS)
        return out


def cloth_run(body, B0, B1, X, Vel, W, C, rest, cs, cc, nsub, dt, bend=None, damp=2.0, gravity=(0, 0, -9.8), thick=0.003, friction=0.4, recol=4,
              pin0=None, pin1=None, pinw=None, selfr=0.0, X0=None, selfk=0.5, force=None):
    """Advances the cloth in place (X, Vel) by nsub small steps while the body moves from B0 to B1."""
    n = len(X)
    th = F64(np.broadcast_to(thick, n)); g = F64(gravity)
    nul = ctypes.c_void_p(0)
    B0, B1 = F64(B0) if B0 is not None else None, F64(B1) if B1 is not None else None
    p0 = F64(pin0) if pin0 is not None else None; p1 = F64(pin1) if pin1 is not None else None; pw = F64(pinw) if pinw is not None else None
    x0 = F64(X0) if X0 is not None else None; fo = F64(force) if force is not None else None
    W, C, rest, cs, cc = F64(W), I32(C), F64(rest), F64(cs), F64(cc)
    c = ctypes.c_double
    bt, bh, bc = bend if bend is not None else (np.zeros((0, 3), np.int32), np.zeros(0), np.zeros(0))
    bt, bh, bc = I32(bt), F64(bh), F64(bc)
    return LIB.cloth_run(body.h if body is not None else nul, _d(B0) if B0 is not None else nul, _d(B1) if B1 is not None else nul, n, _d(X), _d(Vel), _d(W), len(C), _d(C), _d(rest), _d(cs), _d(cc), len(bt), _d(bt), _d(bh), _d(bc),
                         int(nsub), c(dt), c(damp), _d(g), _d(th), c(friction), int(recol), _d(p0) if p0 is not None else nul, _d(p1) if p1 is not None else nul,
                         _d(pw) if pw is not None else nul, c(selfr), _d(x0) if x0 is not None else nul, c(selfk), _d(fo) if fo is not None else nul, THREADS)


def raster(uv_tris, w, h, grow=0.0):
    """uv_tris: (nt, 3, 2) in 0..1. → triangle id (h, w) (-1 = empty; row 0 = v 0) and barycentrics (h, w, 3)."""
    p = F64(np.asarray(uv_tris, float) * [w, h]).copy()
    idx, ba = np.empty((h, w), np.int32), np.zeros((h, w, 3), np.float32)
    LIB.raster(len(p), _d(p), int(w), int(h), ctypes.c_double(grow), _d(idx), _d(ba))
    return idx, ba
