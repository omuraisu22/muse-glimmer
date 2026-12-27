// 過去のGlimmerの文章から「ほぼ決まった続き」だけを集め、llama.cpp の dynamic lookup cache 形式で書く。held で効果も見積もる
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
struct R{uint64_t h;uint32_t p;};struct G{int n;int t[4];int nx,c,s;};
int main(int c,char**v){double pmin=atof(v[1]);int smin=atoi(v[2]);size_t top=atol(v[3]);
 V keep=rd("keep.bin");V mp(202048,-1);for(size_t i=0;i<keep.size();i++)mp[keep[i]]=i;
 V t=rd("train.bin"),tl=rd("train.len");for(int&x:t)x=x<202048&&x>=0?mp[x]:-1;
 vector<uint8_t> dist(t.size());{size_t p=0;for(int L:tl){for(int i=0;i<L;i++)dist[p+i]=min(i,200);p+=L;}}
 vector<G> g;const int PT=24;
 for(int n:{2,3,4})for(int k=0;k<PT;k++){vector<R> r;r.reserve(t.size()/PT*12/10);
  for(size_t i=0;i<t.size();i++){if(dist[i]<n||t[i]<0)continue;bool ok=true;for(int j=1;j<=n;j++)ok&=t[i-j]>=0;if(!ok)continue;uint64_t h=H(&t[i-n],n);if((h>>33)%PT!=(uint64_t)k)continue;r.push_back({h,(uint32_t)i});}
  sort(r.begin(),r.end(),[&](const R&a,const R&b){return a.h!=b.h?a.h<b.h:t[a.p]<t[b.p];});
  for(size_t i=0;i<r.size();){size_t j=i;int bc=0,bt=-1;while(j<r.size()&&r[j].h==r[i].h){size_t q=j;while(q<r.size()&&r[q].h==r[i].h&&t[r[q].p]==t[r[j].p])q++;if((int)(q-j)>bc)bc=q-j,bt=t[r[j].p];j=q;}
   int s=j-i;if(s>=smin&&(bc-.5)/s>=pmin){G x;x.n=n;for(int z=0;z<4;z++)x.t[z]=z<n?t[r[i].p-n+z]:-1;x.nx=bt;x.c=bc;x.s=s;g.push_back(x);}i=j;}}
 printf("候補 %zu\n",g.size());
 // 短い文脈で同じ予想ができるなら長いほうは不要
 unordered_map<uint64_t,int> sh;sh.reserve(g.size());for(auto&x:g)if(x.n<4)sh[H(x.t,x.n)]=x.nx;
 vector<G> f;for(auto&x:g){bool dup=false;for(int m=2;m<x.n;m++){auto it=sh.find(H(x.t+x.n-m,m));if(it!=sh.end()&&it->second==x.nx)dup=true;}if(!dup)f.push_back(x);}
 sort(f.begin(),f.end(),[](const G&a,const G&b){return a.s>b.s;});if(f.size()>top)f.resize(top);printf("採用 %zu (最少の出現 %d回)\n",f.size(),f.empty()?0:f.back().s);
 if(c>4){FILE*o=fopen(v[4],"wb");for(auto&x:f){int one=1,cn=max(4,min(x.c,1000));fwrite(x.t,4,4,o);fwrite(&one,4,1,o);fwrite(&x.nx,4,1,o);fwrite(&cn,4,1,o);}fclose(o);}
 unordered_map<uint64_t,int> P;P.reserve(f.size()*2);for(auto&x:f)P[H(x.t,x.n)]=x.nx;
 V h=rd("held.bin"),hl=rd("held.len"),hc=rd("held.cls");for(int&x:h)x=x<202048&&x>=0?mp[x]:-1;const char*nm[]={"英語・他","日本語","コード多め"};
 double cost[9]={55,74,90,100,105,108,110,112,114};
 for(int mx:{1,2,3,4}){printf("最大%d語:",mx);for(int cl=0;cl<3;cl++){long tok=0,pass=0,dr=0,ac=0;double ms=0;long p=0;int nd=0;for(size_t d=0;d<hl.size();d++){if(hc[d]==cl&&nd<400){nd++;const int*a=&h[p];int L=min(hl[d],800),i=0;while(i<L){int k=0;bool al=true;int got=0;int q[12];for(int z=0;z<4;z++)q[z]=i-4+z>=0?a[i-4+z]:-2;while(k<mx&&i+k<L){int b=-1;for(int n=4;n>=2&&b<0;n--){if(i+k<n)continue;auto it=P.find(H(q+4+k-n,n));if(it!=P.end())b=it->second;}if(b<0)break;q[4+k]=b;if(al&&b==a[i+k])got++;else al=false;k++;}pass++;ms+=cost[k];dr+=k;ac+=got;tok+=got+1;i+=got+1;}}p+=hl[d];}
  printf(" %s 当たり%.2f 進み%.3f 速さ×%.3f |",nm[cl],dr?(double)ac/dr:0,(double)tok/pass,tok*cost[0]/ms);}puts("");}
}
