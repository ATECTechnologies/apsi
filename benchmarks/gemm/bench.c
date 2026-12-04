#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
#include <math.h>
void a_gemm_d(const double*,const double*,double*,int64_t,int64_t,int64_t,int,int);
void a_gemm_f(const float*,const float*,float*,int64_t,int64_t,int64_t,int,int);
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(int argc,char**argv){
  int shapes[][3]={{1024,1024,1024},{2048,2048,2048},{512,512,512},{128,128,128},{1,4096,4096},{4096,1,4096},{4096,4096,8},{7,1000,513},{1000,7,513},{1000,513,7},{3000,64,3000},{64,3000,3000},{257,259,263},{4097,129,1025}};
  int ns=sizeof shapes/sizeof*shapes;
  for(int f=0;f<2;f++) for(int s=0;s<ns;s++){
    int64_t M=shapes[s][0],N=shapes[s][1],K=shapes[s][2];
    size_t sa=M*K,sb=K*N,sc=M*N;
    if(f==0){double*A=malloc(8*sa),*B=malloc(8*sb),*C=malloc(8*sc);
      for(size_t i=0;i<sa;i++)A[i]=sin(i*0.37);for(size_t i=0;i<sb;i++)B[i]=cos(i*0.11);
      a_gemm_d(A,B,C,M,N,K,1,0); int reps=1; double t0=now(),t; do{a_gemm_d(A,B,C,M,N,K,1,0);reps++;t=now()-t0;}while(t<0.5);
      double best=1e9; for(int r=0;r<3;r++){double t1=now();a_gemm_d(A,B,C,M,N,K,1,0);double d=now()-t1;if(d<best)best=d;}
      printf("f64 %5lld %5lld %5lld  %8.2f GFLOP/s\n",(long long)M,(long long)N,(long long)K,2.0*M*N*K/best/1e9);
      free(A);free(B);free(C);}
    else{float*A=malloc(4*sa),*B=malloc(4*sb),*C=malloc(4*sc);
      for(size_t i=0;i<sa;i++)A[i]=sinf(i*0.37f);for(size_t i=0;i<sb;i++)B[i]=cosf(i*0.11f);
      a_gemm_f(A,B,C,M,N,K,1,0); double best=1e9; for(int r=0;r<4;r++){double t1=now();a_gemm_f(A,B,C,M,N,K,1,0);double d=now()-t1;if(d<best)best=d;}
      printf("f32 %5lld %5lld %5lld  %8.2f GFLOP/s\n",(long long)M,(long long)N,(long long)K,2.0*M*N*K/best/1e9);
      free(A);free(B);free(C);}
  }
}
