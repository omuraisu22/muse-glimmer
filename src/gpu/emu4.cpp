#include "enc4.cu"
#include <thread>
#include <vector>
extern "C" void enc4_rows(const float*W,const float*F,int R,const float*M,const float*D,const float*L,float*sc,uint8_t*own,float*E,const float*wt,int iters){
  std::vector<float> tmp((size_t)R*256),tmy((size_t)R*256);std::vector<uint8_t> to((size_t)R*256);std::vector<std::thread> v;int n=2,G=R/256;for(int i=0;i<n;i++)v.emplace_back([&,i]{for(int g=G*i/n;g<G*(i+1)/n;g++)enc4(W,F,M,D,L,sc,own,E,tmp.data(),tmy.data(),to.data(),wt,iters,g);});for(auto&t:v)t.join();}
