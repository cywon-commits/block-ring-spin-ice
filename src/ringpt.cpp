// Parallel tempering for a block ring. E = sum_{i<j} J_ij x_i x_j, x_i = +-1 relative to the reference pattern (a block is uniform).
// Moves: single flips; whole blocks; slices (the islands between neighbouring wall positions); listed small clusters; arcs of the surrounding lattice.
// usage: ringpt in.bin out.bin     (written and read by ringlib.py)
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cstdint>
#include <algorithm>
using namespace std;
static uint64_t S_[4];
static inline uint64_t rl(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
static inline uint64_t nx(){uint64_t r=rl(S_[1]*5,7)*9,t=S_[1]<<17;S_[2]^=S_[0];S_[3]^=S_[1];S_[1]^=S_[2];S_[0]^=S_[3];S_[2]^=t;S_[3]=rl(S_[3],45);return r;}
static inline double u(){return ((nx()>>11)+0.5)*(1.0/9007199254740992.0);}
static void seed(uint64_t z){for(int i=0;i<4;i++){z+=0x9e3779b97f4a7c15ULL;uint64_t q=z;q=(q^(q>>30))*0xbf58476d1ce4e5b9ULL;q=(q^(q>>27))*0x94d049bb133111ebULL;S_[i]=q^(q>>31);}}
template<class T> static vector<T> rd(FILE*f,size_t n){vector<T> v(n);if(n&&fread(v.data(),sizeof(T),n,f)!=n){fprintf(stderr,"short input\n");exit(2);}return v;}
int main(int,char**v){
 FILE*f=fopen(v[1],"rb"); if(!f) return 1;
 auto H=rd<int32_t>(f,13); int n=H[0],nt=H[1],ns=H[2],nburn=H[3],every=H[4],nbin=H[5],start=H[7],S=H[8],k=H[9],nc=H[10],nkeep=H[11]; seed(H[6]);
 auto T=rd<double>(f,nt); auto Jd=rd<double>(f,(size_t)n*n);
 auto sl=rd<int32_t>(f,S+1);      // slice s holds the islands sl[s]..sl[s+1]-1
 auto cb=rd<int32_t>(f,k+1);      // block b holds the slices cb[b]..cb[b+1]-1
 auto ends=rd<int32_t>(f,4*k);    // islands beside cut b (which starts block b): inner before, inner after, outer before, outer after (-1: none)
 auto co=rd<int32_t>(f,nc+1); auto cm=rd<int32_t>(f,co[nc]);
 auto hs=rd<int32_t>(f,H[12]); fclose(f);   // host slice q holds the islands hs[q]..hs[q+1]-1
 for(double&q:Jd)q=ldexp(rint(ldexp(q,18)),-18);   // multiples of 2^-18: sums below 64 are exact in single precision, so nothing drifts
 vector<float> J(Jd.begin(),Jd.end());
 size_t nz=0; for(double q:Jd) nz+=fabs(q)>1e-12; bool sp=nz<0.1*n*n;
 vector<vector<pair<int,float>>> L(n); if(sp)for(int i=0;i<n;i++)for(int j=0;j<n;j++)if(fabs(Jd[(size_t)i*n+j])>1e-12)L[i].push_back({j,J[(size_t)i*n+j]});
 vector<vector<float>> X(nt,vector<float>(n)),h(nt,vector<float>(n)); vector<double> E(nt); vector<int> id(nt),dir(nt,0); vector<int64_t> trips(nt,0);
 int nr=sl[S]; bool host=nr<n; vector<int> bl(n,-1);  // islands nr..n-1: the host lattice
 for(int b=0;b<k;b++)for(int i=sl[cb[b]];i<sl[cb[b+1]];i++)bl[i]=b;
 auto init=[&](int r){double e=0;for(int i=0;i<n;i++){double a=0;const double*q=&Jd[(size_t)i*n];for(int j=0;j<n;j++)a+=q[j]*X[r][j];h[r][i]=a;e+=0.5*a*X[r][i];}E[r]=e;};
 for(int r=0;r<nt;r++){ int w=nx()%k, g=nx()>>63?1:-1; int gh=nx()>>63?1:-1; for(int i=0;i<n;i++) X[r][i]= start==0 ? (nx()>>63?1:-1) : i>=nr ? gh : (float)(g*(bl[i]&1?-1:1)*(bl[i]<w?-1:1)); init(r); id[r]=r; }   // ordered start: wall on a random cut
 auto flip=[&](int r,int i){float d=-2*X[r][i];float*__restrict hh=h[r].data();if(sp){for(auto&q:L[i])hh[q.first]+=d*q.second;}else{const float*__restrict jj=&J[(size_t)i*n];for(int m=0;m<n;m++)hh[m]+=d*jj[m];}X[r][i]=-X[r][i];};
 auto range=[&](int r,int lo,int hi,double b){ float*x=X[r].data(),*hh=h[r].data(); double d=0;
  for(int i=lo;i<hi;i++){const float*jj=&J[(size_t)i*n];float g=0;for(int j=lo;j<hi;j++)g+=jj[j]*x[j];d-=2*x[i]*(double)(hh[i]-g);}
  if(d<=0||(b*d<32&&u()<exp(-b*d))){for(int i=lo;i<hi;i++)flip(r,i);E[r]+=d;return true;} return false;};
 // accumulators: per temperature and bin: E, E^2, |m| of every block, weakest |m|, none, 16 end states, wall position (S), |m| of the host, wall position when the host agrees with the block before the wall (S)
 int W=2+k+1+1+16+S+1+S; vector<double> A((size_t)nt*nbin*W,0),cnt(nbin,0); vector<double> acc(nt,0); vector<int8_t> keep; int64_t meas=(ns-nburn)/every, kstep=max<int64_t>(1,meas/max(1,nkeep)), im=0; double best=1e99; vector<int8_t> bx(n);
 vector<double> P(S+1),m(k); vector<int16_t> hist; // wall position time series at every temperature
 for(int64_t t=0;t<ns;t++){
  for(int q=0;q<nt;q++){int r=id[q];double b=1/T[q];float*x=X[r].data(),*hh=h[r].data();
   for(int i=0;i<n;i++){double d=-2*x[i]*hh[i];if(d<=0||(b*d<32&&u()<exp(-b*d))){flip(r,i);E[r]+=d;}}
   if(t%3==0) for(int a=0;a<k;a++){int c=nx()%k;range(r,sl[cb[c]],sl[cb[c+1]],b);}
   if(host&&t%3==1) range(r,nr,n,b);
   if(host) for(int a=0;a<4;a++){int m=H[12]-1,p=nx()%(m+1),q=nx()%(m+1);if(p!=q)range(r,hs[min(p,q)],hs[max(p,q)],b);}   // an arc of the host
   for(int a=0;a<S/8+1;a++){int c=nx()%S;range(r,sl[c],sl[c+1],b);}
   if(nc) for(int a=0;a<n/6+1;a++){int c=nx()%nc;double d=0;for(int p=co[c];p<co[c+1];p++){int i=cm[p];double g=hh[i];const float*jj=&J[(size_t)i*n];for(int o=co[c];o<co[c+1];o++)g-=jj[cm[o]]*x[cm[o]];d-=2*x[i]*g;}
    if(d<=0||(b*d<32&&u()<exp(-b*d))){for(int p=co[c];p<co[c+1];p++)flip(r,cm[p]);E[r]+=d;}}
   if(E[r]<best-1e-6){best=E[r];for(int i=0;i<n;i++)bx[i]=(int8_t)x[i];}}
  for(int q=t&1;q+1<nt;q+=2){double d=(1/T[q+1]-1/T[q])*(E[id[q+1]]-E[id[q]]);if(d>=0||u()<exp(d)){swap(id[q],id[q+1]);if(t>=nburn)acc[q]++;}}
  if(dir[id[nt-1]]==1&&t>=nburn)trips[id[nt-1]]++; dir[id[nt-1]]=-1; if(dir[id[0]]==-1)dir[id[0]]=1;    // hot -> cold -> hot counts once
  if(t%300==0)for(int r=0;r<nt;r++)init(r);
  if(t>=nburn&&(t-nburn)%every==0&&im<meas){int B=im*nbin/meas;cnt[B]++;
   for(int q=0;q<nt;q++){int r=id[q];float*x=X[r].data();double*a=&A[((size_t)q*nbin+B)*W];a[0]+=E[r];a[1]+=E[r]*E[r];
    double tot=0;double weak=1;P[0]=0;for(int b=0;b<k;b++){m[b]=0;for(int s=cb[b];s<cb[b+1];s++){double z=0;for(int i=sl[s];i<sl[s+1];i++)z+=x[i];m[b]+=z;tot+=(b&1)?-z:z;P[s+1]=tot;}
     m[b]=fabs(m[b])/(sl[cb[b+1]]-sl[cb[b]]);a[2+b]+=m[b];weak=min(weak,m[b]);}
    a[2+k]+=weak; int bs=0;double bq=-1;for(int s=0;s<S;s++){double z=fabs(tot-2*P[s]);if(z>bq){bq=z;bs=s;}}
    double mh=0;for(int i=nr;i<n;i++)mh+=x[i]; if(host)a[20+k+S]+=fabs(mh)/(n-nr);
    if(bq<0.8*nr){a[3+k]++;hist.push_back(-1);}
    else{a[20+k+bs]++;bool ag=false;if(host){int b0=0;while(cb[b0+1]<=bs)b0++;double g=(tot-2*P[bs])*((b0&1)?-1:1);ag=g*mh>0;if(ag)a[21+k+S+bs]++;}hist.push_back(bs+(ag?S:0));for(int b=0;b<k;b++)if(cb[b]==bs&&ends[4*b]>=0){double g=(tot-2*P[bs])*((b&1)?-1:1);int c=0;for(int e=0;e<4;e++)c|=(x[ends[4*b+e]]*g<0)<<e;a[4+k+c]++;}}
    if(q==0&&im%kstep==0&&(int64_t)keep.size()<(int64_t)nkeep*n)for(int i=0;i<n;i++)keep.push_back((int8_t)x[i]);}
   im++;}}
 f=fopen(v[2],"wb"); int32_t o[4]={W,(int32_t)im,(int32_t)(keep.size()/n),0}; fwrite(o,4,4,f); fwrite(A.data(),8,A.size(),f); fwrite(cnt.data(),8,nbin,f); for(auto&q:acc)q*=2.0/(ns-nburn); fwrite(acc.data(),8,nt,f); fwrite(trips.data(),8,nt,f);
 fwrite(&best,8,1,f); fwrite(bx.data(),1,n,f); fwrite(keep.data(),1,keep.size(),f); fwrite(hist.data(),2,hist.size(),f); fclose(f);}
