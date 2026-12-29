// Rejection-free single-flip dynamics. Rate of island i: exp(-dE_i/2T) in units of nu0*exp(-Eb/kT); E as in ringpt.cpp.
// Records every time the wall comes to rest on another cut. usage: ringkmc in.bin out.bin
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cstdint>
#include <chrono>
using namespace std;
static uint64_t S_[4];
static inline uint64_t rl(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
static inline uint64_t nx(){uint64_t r=rl(S_[1]*5,7)*9,t=S_[1]<<17;S_[2]^=S_[0];S_[3]^=S_[1];S_[1]^=S_[2];S_[0]^=S_[3];S_[2]^=t;S_[3]=rl(S_[3],45);return r;}
static inline double u(){return ((nx()>>11)+0.5)*(1.0/9007199254740992.0);}
static void seed(uint64_t z){for(int i=0;i<4;i++){z+=0x9e3779b97f4a7c15ULL;uint64_t q=z;q=(q^(q>>30))*0xbf58476d1ce4e5b9ULL;q=(q^(q>>27))*0x94d049bb133111ebULL;S_[i]=q^(q>>31);}}
template<class T> static vector<T> rd(FILE*f,size_t n){vector<T> v(n);if(n&&fread(v.data(),sizeof(T),n,f)!=n)exit(2);return v;}
int main(int,char**v){
 FILE*f=fopen(v[1],"rb"); if(!f) return 1; auto H=rd<int32_t>(f,6); int n=H[0],S=H[2],k=H[3],maxhop=H[4]; seed(H[1]);
 auto R=rd<double>(f,3); double T=R[0],maxev=R[1],maxsec=R[2]; auto Jd=rd<double>(f,(size_t)n*n); auto sl=rd<int32_t>(f,S+1); auto cb=rd<int32_t>(f,k+1); fclose(f);
 for(double&q:Jd)q=ldexp(rint(ldexp(q,18)),-18);   // multiples of 2^-18: sums below 64 are exact in single precision, so nothing drifts
 vector<float> J(Jd.begin(),Jd.end()),x(n),h(n),r(n),c(n); vector<int> bl(n),sb(S); for(int b=0;b<k;b++)for(int s=cb[b];s<cb[b+1];s++){sb[s]=b;for(int i=sl[s];i<sl[s+1];i++)bl[i]=b;}
 vector<int> si(n); for(int s=0;s<S;s++)for(int i=sl[s];i<sl[s+1];i++)si[i]=s;
 int w=nx()%k; for(int i=0;i<n;i++)x[i]=(bl[i]&1?-1:1)*(bl[i]<w?-1:1);
 vector<double> a(S,0);                                  // signed slice sums
 auto init=[&](){for(int i=0;i<n;i++){double z=0;for(int j=0;j<n;j++)z+=Jd[(size_t)i*n+j]*x[j];h[i]=z;}for(auto&q:a)q=0;for(int i=0;i<n;i++)a[si[i]]+=(bl[i]&1)?-x[i]:x[i];}; init();
 double t=0,none=0,inb=0,Esum=0; int cur=w; vector<double> hopt; vector<int32_t> hopc; vector<double> occ(S,0); double last=0; int64_t ev=0; auto t0=chrono::steady_clock::now(); float iT=1/T; double E=0; for(int i=0;i<n;i++)E+=0.5*h[i]*x[i]; double Eint=0;
 for(;;){
  float*__restrict rr=r.data(); const float*__restrict xx=x.data(); const float*__restrict hh=h.data();
  for(int i=0;i<n;i++){float z=xx[i]*hh[i]*iT;rr[i]=expf(z);}                          // dE=-2xh, rate exp(xh/T)
  double tot=0; for(int i=0;i<n;i++)tot+=rr[i];
  double dt=-log(u())/tot; 
  double g=0,p=0,bq=-1;int bs=0;for(int s=0;s<S;s++)g+=a[s];for(int s=0;s<S;s++){double z=fabs(g-2*p);if(z>bq){bq=z;bs=s;}p+=a[s];}
  Eint+=E*dt; if(bq<0.8*n)none+=dt;else{occ[bs]+=dt;if(cb[sb[bs]]==bs&&bq>0.95*n&&sb[bs]!=cur){hopt.push_back(t-last);hopc.push_back(sb[bs]);last=t;cur=sb[bs];}}
  t+=dt; double z=u()*tot;int i=0;for(;i<n-1;i++){z-=rr[i];if(z<0)break;}
  E-=2*x[i]*(double)h[i]; a[si[i]]-=2*((bl[i]&1)?-x[i]:x[i]); float d=-2*x[i];const float*__restrict jj=&J[(size_t)i*n];float*__restrict h2=h.data();for(int m=0;m<n;m++)h2[m]+=d*jj[m];x[i]=-x[i];
  ev++; if(ev%200000==0){init();E=0;for(int q=0;q<n;q++)E+=0.5*h[q]*x[q];}
  if((int)hopt.size()>=maxhop||ev>=maxev)break; if(ev%4096==0&&chrono::duration<double>(chrono::steady_clock::now()-t0).count()>maxsec)break;}
 f=fopen(v[2],"wb"); double o[6]={t,t-last,none,(double)ev,Eint/t,(double)hopt.size()}; fwrite(o,8,6,f); fwrite(occ.data(),8,S,f); fwrite(hopt.data(),8,hopt.size(),f); fwrite(hopc.data(),4,hopc.size(),f); fclose(f);}
