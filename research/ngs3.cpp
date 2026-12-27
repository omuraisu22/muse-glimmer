// 言い回し表の「当たる確率のしきい値」「表の大きさ」「最大で何語先読みするか」を変えると、会話がどれだけ速くなるかの見積もり
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <cstdint>
#include <cstring>
using namespace std;typedef vector<int> V;
V rd(const char*f){FILE*p=fopen(f,"rb");fseek(p,0,2);long n=ftell(p)/4;rewind(p);V v(n);(void)!fread(v.data(),4,n,p);fclose(p);return v;}
uint64_t H(const int*p,int n){uint64_t h=n*1234567ull+99;for(int i=0;i<n;i++){h^=(uint64_t)p[i]+0x9e3779b97f4a7c15ull+(h<<6)+(h>>2);h*=0xff51afd7ed558ccdull;h^=h>>32;}return h;}
struct R{uint64_t h;uint32_t p;};struct G{uint64_t h;int nx,s;float p;};
int main(){V keep=rd("keep.bin");V mp(202048,-1);for(size_t i=0;i<keep.size();i++)mp[keep[i]]=i;
 V t=rd("train.bin"),tl=rd("train.len");for(int&x:t)x=x<202048&&x>=0?mp[x]:-1;
 vector<uint8_t> dist(t.size());{size_t p=0;for(int L:tl){for(int i=0;i<L;i++)dist[p+i]=min(i,200);p+=L;}}
 vector<G> g;const int PT=32;
 for(int n:{1,2,3,4})for(int k=0;k<PT;k++){vector<R> r;r.reserve(t.size()/PT*12/10);
  for(size_t i=0;i<t.size();i++){if(dist[i]<n||t[i]<0)continue;bool ok=true;for(int j=1;j<=n;j++)ok&=t[i-j]>=0;if(!ok)continue;uint64_t h=H(&t[i-n],n);if((h>>33)%PT!=(uint64_t)k)continue;r.push_back({h,(uint32_t)i});}
  sort(r.begin(),r.end(),[&](const R&a,const R&b){return a.h!=b.h?a.h<b.h:t[a.p]<t[b.p];});
  for(size_t i=0;i<r.size();){size_t j=i;int bc=0,bt=-1;while(j<r.size()&&r[j].h==r[i].h){size_t q=j;while(q<r.size()&&r[q].h==r[i].h&&t[r[q].p]==t[r[j].p])q++;if((int)(q-j)>bc)bc=q-j,bt=t[r[j].p];j=q;}
   int s=j-i;double p=(bc-.5)/(s+.5);if(s>=(n==1?20:4)&&p>=.08)g.push_back({r[i].h,bt,s,(float)p});i=j;}}
 sort(g.begin(),g.end(),[](const G&a,const G&b){return a.s>b.s;});printf("候補 %zu\n",g.size());
 V h=rd("held.bin"),hl=rd("held.len"),hc=rd("held.cls");for(int&x:h)x=x<202048&&x>=0?mp[x]:-1;const char*nm[]={"英語・他","日本語","コード多め"};
 // T(k): 今の実測 (59.1+8.6k) と、短い先読みならGPUの追加がほぼないと見た場合 (3語まで1語5.2ms)
 auto T1=[](int k){return 59.1+8.6*k;};auto T2=[](int k){return 59.1+5.2*min(k,3)+8.6*max(0,k-3);};
 for(size_t top:{(size_t)658465,(size_t)2000000,(size_t)6000000}){unordered_map<uint64_t,pair<int,float>> P;P.reserve(min(top,g.size())*2);for(size_t i=0;i<g.size()&&i<top;i++)P[g[i].h]={g[i].nx,g[i].p};
  for(double pm:{.55,.4,.3,.2,.15})for(int mx:{1,2,4,8}){printf("表%4.1f百万 しきい値%.2f 最大%d語:",min(top,g.size())/1e6,pm,mx);double a1=0,a2=0;for(int cl=0;cl<3;cl++){long tok=0,pass=0,dr=0,ac=0;double m1=0,m2=0;long p=0;int nd=0;for(size_t d=0;d<hl.size();d++){if(hc[d]==cl&&nd<300){nd++;const int*a=&h[p];int L=min(hl[d],800),i=0;while(i<L){int k=0;bool al=true;int got=0;int q[20];double cum=1;for(int z=0;z<4;z++)q[z]=i-4+z>=0?a[i-4+z]:-2;while(k<mx&&i+k<L){int b=-1;float bp=0;for(int n=4;n>=1&&b<0;n--){if(i+k<n)continue;auto it=P.find(H(q+4+k-n,n));if(it!=P.end()){b=it->second.first;bp=it->second.second;}}
        if(b<0||(cum*=bp)<pm)break;q[4+k]=b;if(al&&b==a[i+k])got++;else al=false;k++;}pass++;m1+=T1(k);m2+=T2(k);dr+=k;ac+=got;tok+=got+1;i+=got+1;}}p+=hl[d];}
    printf(" %s 当%.2f 進%.2f ×%.3f〜%.3f |",nm[cl],dr?(double)ac/dr:0,(double)tok/pass,tok*59.1/m1,tok*59.1/m2);}puts("");fflush(stdout);}}
}
