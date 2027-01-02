#include "enc8.cu"
#include <thread>
#include <vector>
extern "C" void enc8_rows(const float*W,const float*F,int R,const float*M,const float*D,const float*L,float*s1,float*s2,uint8_t*o1,uint8_t*o2,float*E,const float*wt,float r1,float r2,int iters){
  size_t n=(size_t)R*256;std::vector<float> a(n),b(n),y(n);std::vector<uint8_t> t1(n),t2(n);std::vector<std::thread> v;int N=2,G=R/256;
  for(int i=0;i<N;i++)v.emplace_back([&,i]{for(int g=G*i/N;g<G*(i+1)/N;g++)enc8(W,F,M,D,L,s1,s2,o1,o2,E,a.data(),b.data(),y.data(),t1.data(),t2.data(),wt,r1,r2,iters,g);});for(auto&t:v)t.join();}
