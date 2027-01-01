// V141 自身の文章を言い回しの表に足したときの、速さの見積もり。1回の費用は 58.6+8.6k ms
#include <cstdio>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
using namespace std;typedef vector<int> V;
V rd(const char*f){FILE*p=fopen(f,"rb");fseek(p,0,2);long n=ftell(p)/4;rewind(p);V v(n);(void)!fread(v.data(),4,n,p);fclose(p);return v;}
uint64_t H(const int*p,int n){uint64_t h=n*1234567ull+99;for(int i=0;i<n;i++){h^=(uint64_t)p[i]+0x9e3779b97f4a7c15ull+(h<<6)+(h>>2);h*=0xff51afd7ed558ccdull;h^=h>>32;}return h;}
typedef unordered_map<uint64_t,int> M;
int main(int c,char**v){V ph=rd(v[1]),t=rd("o.bin"),ti=rd("o.idx"),h=rd("h.bin"),hi=rd("h.idx");double frac=c>2?atof(v[2]):1;
 M B;for(size_t i=0;i+7<=ph.size();i+=7){int n=0;while(n<4&&ph[i+n]>=0)n++;B[H(&ph[i],n)]=ph[i+5];}
 struct C{int s=0;unordered_map<int,int> m;};unordered_map<uint64_t,C> K;size_t p=0;size_t nd=ti.size()/3*frac;
 for(size_t d=0;d<nd;d++){int L=ti[3*d],a=ti[3*d+1];for(int i=max(a,4);i<L;i++)for(int n=2;n<=4;n++){auto&x=K[H(&t[p+i-n],n)];x.s++;x.m[t[p+i]]++;}p+=L;}
 printf("own の並び %zu, 表 %zu\n",K.size(),B.size());const char*nm[]={"英","日","コ"};
 auto sim=[&](const M&P,int mx,const char*lab){double TM=0;long TT=0;printf("%-26s 最大%d:",lab,mx);for(int cl=0;cl<3;cl++){long tok=0,pass=0,dr=0,ac=0;double ms=0;size_t p=0;for(size_t d=0;d<hi.size()/3;d++){int L=hi[3*d],i=hi[3*d+1];const int*a=&h[p];if(hi[3*d+2]==cl)while(i<L){int k=0,got=0;bool al=true;int q[24];for(int z=0;z<4;z++)q[z]=a[i-4+z];while(k<mx&&i+k<L){int b=-1;for(int n=4;n>=2&&b<0;n--){auto it=P.find(H(q+4+k-n,n));if(it!=P.end())b=it->second;}if(b<0)break;q[4+k]=b;if(al&&b==a[i+k])got++;else al=false;k++;}pass++;ms+=58.6+8.6*k;dr+=k;ac+=got;tok+=got+1;i+=got+1;}p+=L;}
   TM+=ms;TT+=tok;printf(" %s 当%.2f ×%.3f |",nm[cl],dr?(double)ac/dr:0,tok*58.6/ms);}printf(" 全部 %.2f tok/s\n",1000*TT/TM);fflush(stdout);};
 for(int mx:{2,8})sim(B,mx,"今の表");
 for(int ms:{2,3,5})for(double pm:{.3,.4,.5,.6}){M P=B;for(auto&x:K){if(x.second.s<ms)continue;int bc=0,bt=0;for(auto&y:x.second.m)if(y.second>bc)bc=y.second,bt=y.first;if((bc-.5)/x.second.s>=pm)P[x.first]=bt;else if(x.second.s>=4)P.erase(x.first);}
  char s[64];sprintf(s,"足す 件%d p%.1f 計%zu",ms,pm,P.size());for(int mx:{1,2,3,8})sim(P,mx,s);}
}
