#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
void a_gemm_ex_d(int,int,int64_t,int64_t,int64_t,const double*,int64_t,const double*,int64_t,double*,int64_t,int,int);
void a_gemm_ex_f(int,int,int64_t,int64_t,int64_t,const float*,int64_t,const float*,int64_t,float*,int64_t,int,int);
void a_gemm_batch_d(int64_t,const int*,const int*,const int64_t*,const int64_t*,const int64_t*,const double*const*,const int64_t*,const double*const*,const int64_t*,double*const*,const int64_t*,int);
static unsigned s=1; static int rnd(int n){s=s*1103515245+12345;return (s>>8)%n;}
int main(){ int bad=0, cases=0;
 int dims[]={1,2,3,5,7,8,9,15,16,17,31,33,64,95,97,129,255,257,300,513,1100,2100};
 int nd=sizeof dims/sizeof*dims;
 for(int it=0;it<600;it++){
  int64_t M=dims[rnd(nd)],N=dims[rnd(nd)],K=dims[rnd(nd)]; if(M*N*K>3e8) continue;
  int ta=rnd(2),tb=rnd(2),add=rnd(2),par=rnd(2),f=rnd(2);
  int64_t lda=(ta?M:K)+rnd(3), ldb=(tb?K:N)+rnd(3), ldc=N+rnd(3);
  int64_t na=(ta?K:M)*lda, nb=(tb?N:K)*ldb, nc=M*ldc;
  double *A=malloc(8*na),*B=malloc(8*nb),*C=malloc(8*nc),*R=malloc(8*nc);
  for(int64_t i=0;i<na;i++)A[i]=(rnd(2001)-1000)/1000.0; for(int64_t i=0;i<nb;i++)B[i]=(rnd(2001)-1000)/1000.0;
  for(int64_t i=0;i<nc;i++)C[i]=R[i]=(rnd(2001)-1000)/1000.0;
  for(int64_t i=0;i<M;i++)for(int64_t j=0;j<N;j++){double v=0;for(int64_t k=0;k<K;k++)v+=(ta?A[k*lda+i]:A[i*lda+k])*(tb?B[j*ldb+k]:B[k*ldb+j]);R[i*ldc+j]=add?R[i*ldc+j]+v:v;}
  double err=0;
  if(!f){a_gemm_ex_d(ta,tb,M,N,K,A,lda,B,ldb,C,ldc,add,par);for(int64_t i=0;i<M;i++)for(int64_t j=0;j<N;j++){double e=fabs(C[i*ldc+j]-R[i*ldc+j]);if(e>err)err=e;}
   for(int64_t i=0;i<M;i++)for(int64_t j=N;j<ldc;j++) if(C[i*ldc+j]!=R[i*ldc+j]) err=1e9;}
  else{float*Af=malloc(4*na),*Bf=malloc(4*nb),*Cf=malloc(4*nc);for(int64_t i=0;i<na;i++)Af[i]=A[i];for(int64_t i=0;i<nb;i++)Bf[i]=B[i];for(int64_t i=0;i<nc;i++)Cf[i]=(float)(add? C[i]:0);
   for(int64_t i=0;i<M;i++)for(int64_t j=0;j<N;j++){double v=0;for(int64_t k=0;k<K;k++)v+=(double)(ta?Af[k*lda+i]:Af[i*lda+k])*(tb?Bf[j*ldb+k]:Bf[k*ldb+j]);R[i*ldc+j]=add?(double)Cf[i*ldc+j]+v:v;}
   a_gemm_ex_f(ta,tb,M,N,K,Af,lda,Bf,ldb,Cf,ldc,add,par);for(int64_t i=0;i<M;i++)for(int64_t j=0;j<N;j++){double e=fabs(Cf[i*ldc+j]-R[i*ldc+j])/(1+sqrt((double)K));if(e>err)err=e;}
   free(Af);free(Bf);free(Cf);}
  cases++; if(err>(f?1e-4:1e-9)){bad++;printf("BAD f%d M%lld N%lld K%lld ta%d tb%d add%d par%d err %g\n",f,(long long)M,(long long)N,(long long)K,ta,tb,add,par,err);}
  free(A);free(B);free(C);free(R);}
 /* batch of mixed sizes */
 enum{NB=40}; int64_t Ms[NB],Ns[NB],Ks[NB]; const double *As[NB],*Bs[NB]; double *Cs[NB]; double*Rs[NB];
 for(int b=0;b<NB;b++){Ms[b]=dims[rnd(14)];Ns[b]=dims[rnd(nd)];Ks[b]=dims[rnd(14)];double*A=malloc(8*Ms[b]*Ks[b]),*B=malloc(8*Ks[b]*Ns[b]);Cs[b]=malloc(8*Ms[b]*Ns[b]);Rs[b]=malloc(8*Ms[b]*Ns[b]);
  for(int64_t i=0;i<Ms[b]*Ks[b];i++)A[i]=rnd(100)/50.0;for(int64_t i=0;i<Ks[b]*Ns[b];i++)B[i]=rnd(100)/50.0;As[b]=A;Bs[b]=B;
  for(int64_t i=0;i<Ms[b];i++)for(int64_t j=0;j<Ns[b];j++){double v=0;for(int64_t k=0;k<Ks[b];k++)v+=A[i*Ks[b]+k]*B[k*Ns[b]+j];Rs[b][i*Ns[b]+j]=v;}}
 a_gemm_batch_d(NB,NULL,NULL,Ms,Ns,Ks,As,NULL,Bs,NULL,Cs,NULL,0);
 for(int b=0;b<NB;b++)for(int64_t i=0;i<Ms[b]*Ns[b];i++)if(fabs(Cs[b][i]-Rs[b][i])>1e-9){bad++;printf("BAD batch %d\n",b);break;}
 printf("%d cases, %d bad\n",cases,bad); return bad!=0;}
