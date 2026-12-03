#define TOLERENCE 1.0e-06

__global__ void Compute_Ctotal(cuDoubleComplex *dfdphi_d, int ny_d,
                              double *Ctotal, double Chom11_d,
                              double Chet11_d)
{

   int i = threadIdx.x + blockDim.x*blockIdx.x;
   int j = threadIdx.y + blockDim.y*blockIdx.y;

   int idx = (j + i*ny_d);

   double hphi, e_temp;

   e_temp = Re(dfdphi_d[idx]);
   hphi = e_temp*e_temp*e_temp*(6.0*e_temp*e_temp - 15.0*e_temp  + 10.0);

   Ctotal[idx]  =  (Chom11_d) + (Chet11_d*(2.0*hphi - 1.0));

}

__global__ void Compute_Sij(double *Cavg11, double *Cavg12, double *Cavg44,
                            double *S11_d, double *S12_d, double *S44_d)
{
  *S11_d = ((*Cavg11) + (*Cavg12))/((*Cavg11)*(*Cavg11) + (*Cavg11)*(*Cavg12)-
           2.0*(*Cavg12)*(*Cavg12));
  *S12_d = (-1.0*(*Cavg12))/((*Cavg11)*(*Cavg11) + (*Cavg11)*(*Cavg12) -
           2.0*(*Cavg12)*(*Cavg12));
  *S44_d = 1.0/(*Cavg44);

}

__global__ void Compute_perstr(int nx_d, int ny_d,
                   double* kx_d, double* ky_d,
                   cuDoubleComplex *unewx_d, cuDoubleComplex *unewy_d,
                   cuDoubleComplex *str_v0_d,cuDoubleComplex *str_v1_d,
                   cuDoubleComplex *str_v5_d)
{

  int i = threadIdx.x + blockDim.x*blockIdx.x;
  int j = threadIdx.y + blockDim.y*blockIdx.y;

  int idx = (j + i*ny_d);
  double  nk[2];

  nk[0] = kx_d[i];
  nk[1] = ky_d[j];

  str_v0_d[idx].x = -1.0*unewx_d[idx].y*nk[0];
  str_v1_d[idx].x = -1.0*unewy_d[idx].y*nk[1];
  str_v5_d[idx].x = -1.0*(unewx_d[idx].y*nk[1] + unewy_d[idx].y*nk[0]);

  str_v0_d[idx].y =  unewx_d[idx].x*nk[0];
  str_v1_d[idx].y =  unewy_d[idx].x*nk[1];
  str_v5_d[idx].y =  unewx_d[idx].x*nk[1] + unewy_d[idx].x*nk[0];

}

__global__ void Compute_eigsts0(double Chom11_d, double Chom12_d,
                             double Chet11_d, double Chet12_d,
                             cuDoubleComplex *dfdphi_d, double *eigsts,
                             double epszero_d, double misfit_aniso, int ny_d)
{
  int i = threadIdx.x + blockDim.x*blockIdx.x;
  int j = threadIdx.y + blockDim.y*blockIdx.y;

  int idx = (j + i*ny_d);
  double e_temp, hphi, Ct11, Ct12, eig11, eig22;

  e_temp = Re(dfdphi_d[idx]);
  hphi = e_temp*e_temp*e_temp*(6.0*e_temp*e_temp - 15.0*e_temp  + 10.0);

  Ct11 = (Chom11_d) + (Chet11_d)*(2.0*hphi - 1.0);
  Ct12 = (Chom12_d) + (Chet12_d)*(2.0*hphi - 1.0);

  eig11 = (epszero_d)*hphi;
  eig22 = (epszero_d*misfit_aniso)*hphi;

  eigsts[idx] = Ct11*eig11 +
                Ct12*eig22;
  __syncthreads();
}
__global__ void Compute_eigsts1(double Chom11_d, double Chom12_d,
                                double Chet11_d, double Chet12_d,
                             cuDoubleComplex *dfdphi_d, double *eigsts,
                             double epszero_d, double misfit_aniso, int ny_d)
{
  int i = threadIdx.x + blockDim.x*blockIdx.x;
  int j = threadIdx.y + blockDim.y*blockIdx.y;

  int idx = (j + i*ny_d);
  double e_temp, hphi, Ct11, Ct12, eig11, eig22;

  e_temp = dfdphi_d[idx].x;
  hphi = e_temp*e_temp*e_temp*(6.0*e_temp*e_temp - 15.0*e_temp  + 10.0);

  Ct11 = (Chom11_d) + (Chet11_d)*(2.0*hphi - 1.0);
  Ct12 = (Chom12_d) + (Chet12_d)*(2.0*hphi - 1.0);

  eig11 = (epszero_d)*hphi;
  eig22 = (epszero_d*misfit_aniso)*hphi;

  eigsts[idx] = Ct12*eig11 +
                Ct11*eig22;
  __syncthreads();
}
__global__ void Compute_eigsts2(double Chom11_d, double Chom12_d,
                                double Chet11_d, double Chet12_d,
                              cuDoubleComplex *dfdphi_d, double *eigsts,
                                double epszero_d, double misfit_aniso, int ny_d)
{
  int i = threadIdx.x + blockDim.x*blockIdx.x;
  int j = threadIdx.y + blockDim.y*blockIdx.y;

  int idx = (j + i*ny_d);
  double e_temp, hphi, Ct12, eig11, eig22;

  e_temp = Re(dfdphi_d[idx]);
  hphi = e_temp*e_temp*e_temp*(6.0*e_temp*e_temp - 15.0*e_temp  + 10.0);

  Ct12 = (Chom12_d) + (Chet12_d)*(2.0*hphi - 1.0);

  eig11 = (epszero_d)*hphi;
  eig22 = (epszero_d*misfit_aniso)*hphi;

  eigsts[idx] = Ct12*eig11 +
                Ct12*eig22;
  __syncthreads();
}

__global__ void Compute_persts0(double Chom11_d, double Chom12_d,
                     double Chom44_d, double Chet11_d, double Chet12_d,
                     double Chet44_d, cuDoubleComplex *dfdphi_d,
                   cuDoubleComplex *str_v0_d, cuDoubleComplex *str_v1_d,
                   double *persts, int ny_d)
{

  int i = threadIdx.x + blockDim.x*blockIdx.x;
  int j = threadIdx.y + blockDim.y*blockIdx.y;

  int idx = (j + i*ny_d);

  double e_temp, hphi, Ct11, Ct12;
  double str_v[2];

  e_temp = Re(dfdphi_d[idx]);
  hphi = e_temp*e_temp*e_temp*(6.0*e_temp*e_temp - 15.0*e_temp  + 10.0);

  Ct11 = (Chom11_d) + (Chet11_d)*(2.0*hphi - 1.0);
  Ct12 = (Chom12_d) + (Chet12_d)*(2.0*hphi - 1.0);

  str_v[0] = str_v0_d[idx].x;
  str_v[1] = str_v1_d[idx].x;

  persts[idx] = Ct11*str_v[0] +
                Ct12*str_v[1];

  __syncthreads();
}
__global__ void Compute_persts1(double Chom11_d, double Chom12_d,
                     double Chom44_d, double Chet11_d, double Chet12_d,
                     double Chet44_d, cuDoubleComplex *dfdphi_d,
                  cuDoubleComplex *str_v0_d, cuDoubleComplex *str_v1_d,
                  double *persts, int ny_d)
{

  int i = threadIdx.x + blockDim.x*blockIdx.x;
  int j = threadIdx.y + blockDim.y*blockIdx.y;

  int idx = (j + i*ny_d);

  double e_temp, hphi, Ct11, Ct12;
  double str_v[2];

  e_temp = Re(dfdphi_d[idx]);
  hphi = e_temp*e_temp*e_temp*(6.0*e_temp*e_temp - 15.0*e_temp  + 10.0);

  Ct11 = (Chom11_d) + (Chet11_d)*(2.0*hphi - 1.0);
  Ct12 = (Chom12_d) + (Chet12_d)*(2.0*hphi - 1.0);

  str_v[0] = str_v0_d[idx].x;
  str_v[1] = str_v1_d[idx].x;

  persts[idx] = Ct12*str_v[0] +
                Ct11*str_v[1];

  __syncthreads();
}
__global__ void Compute_persts2(double Chom11_d, double Chom12_d,
                     double Chom44_d, double Chet11_d, double Chet12_d,
                     double Chet44_d, cuDoubleComplex *dfdphi_d,
                  cuDoubleComplex *str_v0_d, cuDoubleComplex *str_v1_d,
                  double *persts, int ny_d)
{

  int i = threadIdx.x + blockDim.x*blockIdx.x;
  int j = threadIdx.y + blockDim.y*blockIdx.y;

  int idx = (j + i*ny_d);

  double e_temp, hphi, Ct12;
  double str_v[2];

  e_temp = Re(dfdphi_d[idx]);
  hphi = e_temp*e_temp*e_temp*(6.0*e_temp*e_temp - 15.0*e_temp  + 10.0);

  Ct12 = (Chom12_d) + (Chet12_d)*(2.0*hphi - 1.0);

  str_v[0] = str_v0_d[idx].x;
  str_v[1] = str_v1_d[idx].x;

  persts[idx] = Ct12*str_v[0] +
                Ct12*str_v[1];

  __syncthreads();
}
__global__ void Compute_persts5(double Chom11_d, double Chom12_d,
                     double Chom44_d, double Chet11_d, double Chet12_d,
                     double Chet44_d, cuDoubleComplex *dfdphi_d,
                     cuDoubleComplex *str_v5_d,
                     double *persts, int ny_d)
{

  int i = threadIdx.x + blockDim.x*blockIdx.x;
  int j = threadIdx.y + blockDim.y*blockIdx.y;

  int idx = (j + i*ny_d);

  double e_temp, hphi, Ct44;

  e_temp = Re(dfdphi_d[idx]);
  hphi = e_temp*e_temp*e_temp*(6.0*e_temp*e_temp - 15.0*e_temp  + 10.0);

  Ct44 = (Chom44_d) + (Chet44_d)*(2.0*hphi - 1.0);

  persts[idx] = Ct44*str_v5_d[idx].x;

  __syncthreads();
}

__global__ void Compute_homstr(double *hom_strain_v, double *S11_d,
                               double *S12_d, double *S44_d,
                               double *sigappl_v_d, double *avgeigsts0,
                               double *avgeigsts1, double *avgeigsts2,
                               double *avgpersts0, double *avgpersts1,
                               double *avgpersts2, double *avgpersts5)
{
 hom_strain_v[0] =(*S11_d)*(sigappl_v_d[0] + *avgeigsts0 - *avgpersts0) +
                  (*S12_d)*(sigappl_v_d[1] + *avgeigsts1 - *avgpersts1) +
                  (*S12_d)*(sigappl_v_d[2] + *avgeigsts2 - *avgpersts2);

 hom_strain_v[1] =(*S12_d)*(sigappl_v_d[0] + *avgeigsts0 - *avgpersts0) +
                  (*S11_d)*(sigappl_v_d[1] + *avgeigsts1 - *avgpersts1) +
                  (*S12_d)*(sigappl_v_d[2] + *avgeigsts2 - *avgpersts2);

 hom_strain_v[2] =(*S12_d)*(sigappl_v_d[0] + *avgeigsts0 - *avgpersts0) +
                  (*S12_d)*(sigappl_v_d[1] + *avgeigsts1 - *avgpersts1) +
                  (*S11_d)*(sigappl_v_d[2] + *avgeigsts2 - *avgpersts2);

 hom_strain_v[3] = (*S44_d)*(sigappl_v_d[3]);

 hom_strain_v[4] = (*S44_d)*(sigappl_v_d[4]);

 hom_strain_v[5] = (*S44_d)*(sigappl_v_d[5] - *avgpersts5);
}

__global__ void Compute_ts(double Chom11_d, double Chom12_d,
                           double Chom44_d, double Chet11_d,
                           double Chet12_d, double Chet44_d,
                         cuDoubleComplex *ts0_d, cuDoubleComplex *ts1_d,
                         cuDoubleComplex *ts2_d, cuDoubleComplex *ts3_d,
                         cuDoubleComplex *ts4_d, cuDoubleComplex *ts5_d,
                  cuDoubleComplex *str_v0_d, cuDoubleComplex *str_v1_d,
                  cuDoubleComplex *str_v5_d, cuDoubleComplex *dfdphi_d,
                  double epszero_d, double misfit_aniso,
                  double *hom_strain_v , int ny_d)
{

  int i = threadIdx.x + blockDim.x*blockIdx.x;
  int j = threadIdx.y + blockDim.y*blockIdx.y;

  int idx = (j + i*ny_d);

  double e_temp, hphi, Ct11, Ct12, Ct44, Cin11, Cin12, Cin44,
         eig11, eig22;
  double temp_v[3];

  e_temp = Re(dfdphi_d[idx]);
  hphi = e_temp*e_temp*e_temp*(6.0*e_temp*e_temp - 15.0*e_temp  + 10.0);

  Ct11 = (Chom11_d) + (Chet11_d)*(2.0*hphi - 1.0);
  Ct12 = (Chom12_d) + (Chet12_d)*(2.0*hphi - 1.0);
  Ct44 = (Chom44_d) + (Chet44_d)*(2.0*hphi - 1.0);

  Cin11 = Ct11 - (Chom11_d);
  Cin12 = Ct12 - (Chom12_d);
  Cin44 = Ct44 - (Chom44_d);

  eig11 = (epszero_d)*hphi;
  eig22 = (epszero_d*misfit_aniso)*hphi;

  temp_v[0] = str_v0_d[idx].x;
  temp_v[1] = str_v1_d[idx].x;
  temp_v[2] = str_v5_d[idx].x;

  ts0_d[idx].x = Ct11*(eig11-(hom_strain_v[0]))-
                 Cin11*temp_v[0]+
                 Ct12*(eig22-(hom_strain_v[1]))-
                 Cin12*temp_v[1]+
                 Ct12*(-1.0*(hom_strain_v[2]));

  ts1_d[idx].x = Ct12*(eig11-(hom_strain_v[0]))-
                 Cin12*temp_v[0]+
                 Ct11*(eig22-(hom_strain_v[1]))-
                 Cin11*temp_v[1]+
                 Ct12*(-1.0*(hom_strain_v[2]));

  ts2_d[idx].x = Ct12*(eig11-(hom_strain_v[0]))-
                 Cin12*temp_v[0]+
                 Ct12*(eig22-(hom_strain_v[1]))-
                 Cin12*temp_v[1]+
                 Ct11*(-1.0*(hom_strain_v[2]));

  ts3_d[idx].x = Ct44*(-1.0*(hom_strain_v[3]));

  ts4_d[idx].x = Ct44*(-1.0*(hom_strain_v[4]));

  ts5_d[idx].x = Ct44*(-1.0*(hom_strain_v[5]))-
                 Cin44*temp_v[2];

  ts0_d[idx].y = 0.0;
  ts1_d[idx].y = 0.0;
  ts2_d[idx].y = 0.0;
  ts3_d[idx].y = 0.0;
  ts4_d[idx].y = 0.0;
  ts5_d[idx].y = 0.0;
}

__global__ void Update_disp(int nx_d, int ny_d,
                            double* kx_d, double* ky_d,
                            double Chom11_d, double Chom12_d,
                            double Chom44_d, cuDoubleComplex *ts0_d,
                      cuDoubleComplex *ts1_d, cuDoubleComplex *ts2_d,
                      cuDoubleComplex *ts3_d, cuDoubleComplex *ts4_d,
                      cuDoubleComplex *ts5_d, cuDoubleComplex *unewx_d,
                      cuDoubleComplex *unewy_d)
{

  int i = threadIdx.x + blockDim.x*blockIdx.x;
  int j = threadIdx.y + blockDim.y*blockIdx.y;

  int idx = (j + i*ny_d);

  double          omega0, omega1, omega2, omega5;
  double          adjomega[6], det_omega, invomega_v[6], n[3];
  cuDoubleComplex stmp_v[6], fk10, fk20;

  n[0] = kx_d[i];
  n[1] = ky_d[j];

  invomega_v[0] = (Chom11_d)*n[0]*n[0] + (Chom44_d)*n[1]*n[1];
  invomega_v[1] = (Chom44_d)*n[0]*n[0] + (Chom11_d)*n[1]*n[1];
  invomega_v[2] = (Chom44_d)*n[0]*n[0] + (Chom44_d)*n[1]*n[1];
  invomega_v[3] = 0.0;
  invomega_v[4] = 0.0;
  invomega_v[5] = ((Chom12_d) + (Chom44_d))*n[0]*n[1];

  det_omega = invomega_v[0]*(invomega_v[1]*invomega_v[2] -
                             invomega_v[3]*invomega_v[3])-
              invomega_v[5]*(invomega_v[5]*invomega_v[2] -
                             invomega_v[4]*invomega_v[3])+
              invomega_v[4]*(invomega_v[5]*invomega_v[3] -
                             invomega_v[4]*invomega_v[1]);

  adjomega[0] = (invomega_v[1]*invomega_v[2]-
                 invomega_v[3]*invomega_v[3]);
  adjomega[1] = (invomega_v[0]*invomega_v[2]-
                 invomega_v[4]*invomega_v[4]);
  adjomega[2] = (invomega_v[0]*invomega_v[1]-
                 invomega_v[5]*invomega_v[5]);
  adjomega[3] =-(invomega_v[0]*invomega_v[3]-
                 invomega_v[4]*invomega_v[5]);
  adjomega[4] = (invomega_v[5]*invomega_v[3]-
                 invomega_v[4]*invomega_v[1]);
  adjomega[5] =-(invomega_v[5]*invomega_v[2]-
                 invomega_v[4]*invomega_v[3]);

  if (fabs(det_omega) > 1.0e-06){
     omega0 = (1.0/det_omega)*adjomega[0];
     omega1 = (1.0/det_omega)*adjomega[1];
     omega5 = (1.0/det_omega)*adjomega[5];
  }

  else{
     omega0 = 0.0;
     omega1 = 0.0;
     omega5 = 0.0;
  }

  stmp_v[0].x = ts0_d[idx].x;
  stmp_v[1].x = ts1_d[idx].x;
  stmp_v[2].x = ts2_d[idx].x;
  stmp_v[3].x = ts3_d[idx].x;
  stmp_v[4].x = ts4_d[idx].x;
  stmp_v[5].x = ts5_d[idx].x;

  stmp_v[0].y = ts0_d[idx].y;
  stmp_v[1].y = ts1_d[idx].y;
  stmp_v[2].y = ts2_d[idx].y;
  stmp_v[3].y = ts3_d[idx].y;
  stmp_v[4].y = ts4_d[idx].y;
  stmp_v[5].y = ts5_d[idx].y;

  fk10.x = stmp_v[0].x * n[0] + stmp_v[5].x * n[1];
  fk20.x = stmp_v[5].x * n[0] + stmp_v[1].x * n[1];

  fk10.y = stmp_v[0].y * n[0] + stmp_v[5].y * n[1];
  fk20.y = stmp_v[5].y * n[0] + stmp_v[1].y * n[1];

  unewx_d[idx].x = (omega0 * fk10.y +
                    omega5 * fk20.y );

  unewy_d[idx].x = (omega5 * fk10.y +
                    omega1 * fk20.y) ;

  unewx_d[idx].y = -1.0*(omega0 * fk10.x +
                         omega5 * fk20.x);

  unewy_d[idx].y = -1.0*(omega5 * fk10.x +
                         omega1 * fk20.x );

}

__global__ void Compute_sq_diff_disp(cuDoubleComplex *unewx_d,
                                     cuDoubleComplex *unewy_d,
                                     cuDoubleComplex *ux_d,
                                     cuDoubleComplex *uy_d,
                                     double *sq_diff_disp,
                                     int ny_d)
{

  int i = threadIdx.x + blockDim.x*blockIdx.x;
  int j = threadIdx.y + blockDim.y*blockIdx.y;

  int idx = (j + i*ny_d);

  sq_diff_disp[idx] = pow((unewx_d[idx].x - ux_d[idx].x),2.0) +
                      pow((unewy_d[idx].x - uy_d[idx].x),2.0);

}

__global__ void Copy_new_sol(cuDoubleComplex *unewx_d,
                             cuDoubleComplex *unewy_d,
                             cuDoubleComplex *ux_d,
                             cuDoubleComplex *uy_d,
                             int ny_d)
{

  int i = threadIdx.x + blockDim.x*blockIdx.x;
  int j = threadIdx.y + blockDim.y*blockIdx.y;

  int idx = (j + i*ny_d);

  ux_d[idx].x = unewx_d[idx].x;
  uy_d[idx].x = unewy_d[idx].x;

  ux_d[idx].y = unewx_d[idx].y;
  uy_d[idx].y = unewy_d[idx].y;
}

__global__ void Compute_dfeldphi(cuDoubleComplex *str_v0_d,
                  cuDoubleComplex *str_v1_d, cuDoubleComplex *str_v5_d,
                  cuDoubleComplex *dfdphi_d,cuDoubleComplex *dfeldphi_d,
                  double Chom11_d, double Chom12_d, double Chom44_d,
                  double Chet11_d, double Chet12_d, double Chet44_d,
                  double *hom_strain_v, double epszero_d, double misfit_aniso,
                  int ny_d)
{

   int i = threadIdx.x + blockDim.x*blockIdx.x;
   int j = threadIdx.y + blockDim.y*blockIdx.y;

   int idx = (j + i*ny_d);

   double hphi_p, e_temp, str_v[3], estr[2], hstr[6];
   double hphi, Ct11, Ct12;

   e_temp = dfdphi_d[idx].x;
   hphi = e_temp*e_temp*e_temp*(6.0*e_temp*e_temp-15.0*e_temp  + 10.0);
   hphi_p = (30.0*e_temp*e_temp*(1.0-e_temp)*(1.0-e_temp));

   Ct11 = (Chom11_d) + (Chet11_d)*(2.0*hphi - 1.0);
   Ct12 = (Chom12_d) + (Chet12_d)*(2.0*hphi - 1.0);

   str_v[0] = str_v0_d[idx].x;
   str_v[1] = str_v1_d[idx].x;
   str_v[2] = str_v5_d[idx].x;

   estr[0] = (epszero_d)*hphi;
   estr[1] = (epszero_d*misfit_aniso)*hphi;

   hstr[0] = hom_strain_v[0];
   hstr[1] = hom_strain_v[1];
   hstr[2] = hom_strain_v[2];
   hstr[3] = hom_strain_v[3];
   hstr[4] = hom_strain_v[4];
   hstr[5] = hom_strain_v[5];

   dfeldphi_d[idx].x = 0.5*
               ((Chet11_d)*2.0*hphi_p*
                (hstr[0]+str_v[0]-estr[0])
               *(hstr[0]+str_v[0]-estr[0])
               +(Chet11_d)*2.0*hphi_p*
                (hstr[1]+str_v[1]-estr[1])
               *(hstr[1]+str_v[1]-estr[1])
               +(Chet11_d)*2.0*hphi_p*
                (hstr[2])
               *(hstr[2])
               +2.0*(Chet12_d)*2.0*hphi_p*
                (hstr[0]+str_v[0]-estr[0])
               *(hstr[1]+str_v[1]-estr[1])
               +2.0*(Chet12_d)*2.0*hphi_p*
                (hstr[0]+str_v[0]-estr[0])
               *(hstr[2])
               +2.0*(Chet12_d)*2.0*hphi_p*
                (hstr[1]+str_v[1]-estr[1])
               *(hstr[2])
               +4.0*(Chet44_d)*2.0*hphi_p*
                (hstr[3])
               *(hstr[3])
               +4.0*(Chet44_d)*2.0*hphi_p*
                (hstr[4])
               *(hstr[4])
               +4.0*(Chet44_d)*2.0*hphi_p*
                (hstr[5]+str_v[2])
               *(hstr[5]+str_v[2])) -
               (
                Ct11*
                (hstr[0]+str_v[0]-estr[0])*
                (epszero_d)*hphi_p +
                Ct11*
                (hstr[1]+str_v[1]-estr[1])*
                (epszero_d*misfit_aniso)*hphi_p +
                Ct12*
                (hstr[1]+str_v[1]-estr[1])*
                (epszero_d)*hphi_p +
                Ct12*
                (hstr[0]+str_v[0]-estr[0])*
                (epszero_d*misfit_aniso)*hphi_p +
                Ct12*
                (hstr[2])*
                (epszero_d)*hphi_p +
                Ct12*
                (hstr[2])*
                (epszero_d*misfit_aniso)*hphi_p);

     dfeldphi_d[idx].y = 0.0;
}
__global__ void Average(double *x, double sizescale)
{
   *x = *x*(sizescale);
}

void InhomElast (void){

  int              converge=1,iter=1, FALSE = 0;
  int              complex_size, double_size;
  double           *Cavg11, *Cavg12, *Cavg44;
  double           *avgeigsts0, *avgeigsts1, *avgeigsts2;
  double           *avgpersts0, *avgpersts1, *avgpersts2;
  double           *avgpersts5, *dummy;
  double           *hom_strain_v;
  double           *disperr_d;
  cublasHandle_t   blas_handle;
  cublasStatus_t   blas_stat;
  void             *t_storage = NULL;
  size_t           t_storage_bytes = 0;

  cub::DeviceReduce::Sum(t_storage, t_storage_bytes, dummy,
                         Cavg11, nx*ny);

  complex_size = nx*ny*sizeof(cuDoubleComplex);
  double_size  = nx*ny*sizeof(double);

  checkCudaErrors(cudaMalloc((void**)&str_v0_d, complex_size));
  checkCudaErrors(cudaMalloc((void**)&str_v1_d, complex_size));
  checkCudaErrors(cudaMalloc((void**)&str_v5_d, complex_size));

  checkCudaErrors(cudaMalloc((void**)&unewx_d, complex_size));
  checkCudaErrors(cudaMalloc((void**)&unewy_d, complex_size));

  checkCudaErrors(cudaMalloc((void**)&ts0_d, complex_size));
  checkCudaErrors(cudaMalloc((void**)&ts1_d, complex_size));
  checkCudaErrors(cudaMalloc((void**)&ts2_d, complex_size));
  checkCudaErrors(cudaMalloc((void**)&ts3_d, complex_size));
  checkCudaErrors(cudaMalloc((void**)&ts4_d, complex_size));
  checkCudaErrors(cudaMalloc((void**)&ts5_d, complex_size));

  checkCudaErrors(cudaMalloc((void**)&dummy, double_size));

  checkCudaErrors(cudaMalloc((void**)&Cavg11, sizeof(double)));
  checkCudaErrors(cudaMalloc((void**)&Cavg12, sizeof(double)));
  checkCudaErrors(cudaMalloc((void**)&Cavg44, sizeof(double)));

  checkCudaErrors(cudaMalloc((void**)&S11_d, sizeof(double)));
  checkCudaErrors(cudaMalloc((void**)&S12_d, sizeof(double)));
  checkCudaErrors(cudaMalloc((void**)&S44_d, sizeof(double)));

  checkCudaErrors(cudaMalloc((void**)&avgeigsts0, sizeof(double)));
  checkCudaErrors(cudaMalloc((void**)&avgeigsts1, sizeof(double)));
  checkCudaErrors(cudaMalloc((void**)&avgeigsts2, sizeof(double)));

  checkCudaErrors(cudaMalloc((void**)&avgpersts0, sizeof(double)));
  checkCudaErrors(cudaMalloc((void**)&avgpersts1, sizeof(double)));
  checkCudaErrors(cudaMalloc((void**)&avgpersts2, sizeof(double)));
  checkCudaErrors(cudaMalloc((void**)&avgpersts5, sizeof(double)));

  checkCudaErrors(cudaMalloc((void**)&hom_strain_v, 6*sizeof(double)));
  checkCudaErrors(cudaMalloc(&t_storage, t_storage_bytes));

  Compute_Ctotal<<< Gridsize, Blocksize >>>(dfdphi_d, ny,
                                            dummy, Chom11, Chet11);
  cub::DeviceReduce::Sum(t_storage, t_storage_bytes, dummy,
                         Cavg11, nx*ny);
  Compute_Ctotal<<< Gridsize, Blocksize >>>(dfdphi_d, ny,
                                            dummy, Chom12, Chet12);
  cub::DeviceReduce::Sum(t_storage, t_storage_bytes, dummy,
                         Cavg12, nx*ny);
  Compute_Ctotal<<< Gridsize, Blocksize >>>(dfdphi_d, ny,
                                            dummy, Chom44, Chet44);
  cub::DeviceReduce::Sum(t_storage, t_storage_bytes, dummy,
                         Cavg44, nx*ny);

  Average<<<1,1>>>(Cavg11, sizescale);
  Average<<<1,1>>>(Cavg12, sizescale);
  Average<<<1,1>>>(Cavg44, sizescale);

  Compute_Sij<<<1,1>>>(Cavg11, Cavg12, Cavg44, S11_d, S12_d, S44_d);

  Compute_eigsts0<<<Gridsize,Blocksize>>>(Chom11, Chom12, Chet11,
                                          Chet12, dfdphi_d, dummy,
                                          epszero, misfit_aniso, ny);
  cub::DeviceReduce::Sum(t_storage, t_storage_bytes, dummy,
			 avgeigsts0, nx*ny);
  Compute_eigsts1<<<Gridsize,Blocksize>>>(Chom11, Chom12, Chet11,
                                          Chet12, dfdphi_d, dummy,
                                          epszero, misfit_aniso, ny);
  cub::DeviceReduce::Sum(t_storage, t_storage_bytes, dummy,
			 avgeigsts1, nx*ny);
  Compute_eigsts2<<<Gridsize,Blocksize>>>(Chom11, Chom12, Chet11,
                                          Chet12, dfdphi_d, dummy,
                                          epszero, misfit_aniso, ny);
  cub::DeviceReduce::Sum(t_storage, t_storage_bytes, dummy,
			 avgeigsts2, nx*ny);

  Average<<<1,1>>>(avgeigsts0, sizescale);
  Average<<<1,1>>>(avgeigsts1, sizescale);
  Average<<<1,1>>>(avgeigsts2, sizescale);

  cufftExecZ2Z(plan, ux_d, ux_d, CUFFT_FORWARD);
  cufftExecZ2Z(plan, uy_d, uy_d, CUFFT_FORWARD);

  Compute_perstr<<< Gridsize, Blocksize >>>(nx, ny, kx_d, ky_d,
                                            ux_d, uy_d,
                                            str_v0_d, str_v1_d,
                                            str_v5_d);

  cufftExecZ2Z(plan, str_v0_d, str_v0_d, CUFFT_INVERSE);
  cufftExecZ2Z(plan, str_v1_d, str_v1_d, CUFFT_INVERSE);
  cufftExecZ2Z(plan, str_v5_d, str_v5_d, CUFFT_INVERSE);

  cufftExecZ2Z(plan, ux_d, ux_d, CUFFT_INVERSE);
  cufftExecZ2Z(plan, uy_d, uy_d, CUFFT_INVERSE);

  Normalize<<< Gridsize, Blocksize >>>(str_v0_d, sizescale, ny);
  Normalize<<< Gridsize, Blocksize >>>(str_v1_d, sizescale, ny);
  Normalize<<< Gridsize, Blocksize >>>(str_v5_d, sizescale, ny);

  Normalize<<< Gridsize, Blocksize >>>(ux_d, sizescale, ny );
  Normalize<<< Gridsize, Blocksize >>>(uy_d, sizescale, ny );

  blas_stat = cublasCreate(&blas_handle);

  while (converge != FALSE){

      Compute_persts0<<<Gridsize, Blocksize>>>(Chom11, Chom12, Chom44,
                                               Chet11, Chet12, Chet44,
                                          dfdphi_d, str_v0_d, str_v1_d,
                                          dummy, ny);
      cub::DeviceReduce::Sum(t_storage, t_storage_bytes, dummy,
			 avgpersts0, nx*ny);
      Compute_persts1<<<Gridsize, Blocksize>>>(Chom11, Chom12, Chom44,
                                               Chet11, Chet12, Chet44,
                                               dfdphi_d, str_v0_d, str_v1_d,
                                               dummy, ny);
      cub::DeviceReduce::Sum(t_storage, t_storage_bytes, dummy,
			 avgpersts1, nx*ny);
      Compute_persts2<<<Gridsize,Blocksize>>>(Chom11, Chom12, Chom44,
                                              Chet11, Chet12, Chet44,
                                              dfdphi_d, str_v0_d, str_v1_d,
                                              dummy, ny);
      cub::DeviceReduce::Sum(t_storage, t_storage_bytes, dummy,
			 avgpersts2, nx*ny);
      Compute_persts5<<<Gridsize,Blocksize>>>(Chom11, Chom12, Chom44,
                                              Chet11, Chet12, Chet44,
                                              dfdphi_d, str_v5_d, dummy,
                                              ny);
      cub::DeviceReduce::Sum(t_storage, t_storage_bytes, dummy,
			 avgpersts5, nx*ny);

      Average<<<1,1>>>(avgpersts0, sizescale);
      Average<<<1,1>>>(avgpersts1, sizescale);
      Average<<<1,1>>>(avgpersts2, sizescale);
      Average<<<1,1>>>(avgpersts5, sizescale);

      Compute_homstr<<<1,1>>>(hom_strain_v, S11_d, S12_d, S44_d,
                              sigappl_v_d,
                              avgeigsts0, avgeigsts1, avgeigsts2,
                              avgpersts0, avgpersts1, avgpersts2,
                              avgpersts5);

      Compute_ts<<<Gridsize,Blocksize>>>(Chom11, Chom12, Chom44,
                                         Chet11, Chet12, Chet44,
                                         ts0_d, ts1_d, ts2_d,
                                         ts3_d, ts4_d, ts5_d,
                                         str_v0_d, str_v1_d,
                                         str_v5_d, dfdphi_d,
                                         epszero, misfit_aniso,
                                         hom_strain_v , ny);

      cufftExecZ2Z(plan, ts0_d, ts0_d, CUFFT_FORWARD);
      cufftExecZ2Z(plan, ts1_d, ts1_d, CUFFT_FORWARD);
      cufftExecZ2Z(plan, ts2_d, ts2_d, CUFFT_FORWARD);
      cufftExecZ2Z(plan, ts3_d, ts3_d, CUFFT_FORWARD);
      cufftExecZ2Z(plan, ts4_d, ts4_d, CUFFT_FORWARD);
      cufftExecZ2Z(plan, ts5_d, ts5_d, CUFFT_FORWARD);

      Update_disp<<< Gridsize,Blocksize >>>(nx, ny, kx_d, ky_d,
              Chom11, Chom12, Chom44,
              ts0_d, ts1_d, ts2_d, ts3_d, ts4_d, ts5_d,
              unewx_d, unewy_d);

      Compute_perstr<<< Gridsize, Blocksize >>>(nx, ny, kx_d, ky_d,
              unewx_d, unewy_d, str_v0_d, str_v1_d, str_v5_d);

      cufftExecZ2Z(plan, unewx_d, unewx_d, CUFFT_INVERSE);
      cufftExecZ2Z(plan, unewy_d, unewy_d, CUFFT_INVERSE);

      cufftExecZ2Z(plan, str_v0_d, str_v0_d, CUFFT_INVERSE);
      cufftExecZ2Z(plan, str_v1_d, str_v1_d, CUFFT_INVERSE);
      cufftExecZ2Z(plan, str_v5_d, str_v5_d, CUFFT_INVERSE);

      Normalize<<< Gridsize, Blocksize >>>(unewx_d, sizescale, ny );
      Normalize<<< Gridsize, Blocksize >>>(unewy_d, sizescale, ny);

      Normalize<<< Gridsize, Blocksize >>>(str_v0_d, sizescale, ny);
      Normalize<<< Gridsize, Blocksize >>>(str_v1_d, sizescale, ny);
      Normalize<<< Gridsize, Blocksize >>>(str_v5_d, sizescale, ny);

      Compute_sq_diff_disp<<<Gridsize,Blocksize>>>(unewx_d, unewy_d,
                                                   ux_d, uy_d,
                                                   dummy, ny);

      blas_stat = cublasDasum(blas_handle, nx*ny, dummy, 1, &disperror);
      if (blas_stat != CUBLAS_STATUS_SUCCESS)
      {
	printf("cublas call failed !!! \n");
      }

      disperror = sqrt(disperror);

      if (disperror < TOLERENCE){

        converge = 0;
      }

      iter = iter + 1;

      Copy_new_sol<<< Gridsize, Blocksize>>> (unewx_d, unewy_d,
                                              ux_d, uy_d,
                                              ny);
  }
  Compute_persts0<<<Gridsize, Blocksize>>>(Chom11, Chom12, Chom44,
                                           Chet11, Chet12, Chet44,
                                           dfdphi_d, str_v0_d,
                                           str_v1_d, dummy, ny);
  cub::DeviceReduce::Sum(t_storage, t_storage_bytes, dummy,
                         avgpersts0, nx*ny);
  Compute_persts1<<<Gridsize, Blocksize>>>(Chom11, Chom12, Chom44,
                                           Chet11, Chet12, Chet44,
                                           dfdphi_d, str_v0_d,
                                           str_v1_d, dummy, ny);
  cub::DeviceReduce::Sum(t_storage, t_storage_bytes, dummy,
                         avgpersts1, nx*ny);
  Compute_persts2<<<Gridsize,Blocksize>>>(Chom11, Chom12, Chom44,
                                          Chet11, Chet12, Chet44,
                                          dfdphi_d, str_v0_d,
                                          str_v1_d, dummy, ny);
  cub::DeviceReduce::Sum(t_storage, t_storage_bytes, dummy,
                         avgpersts2, nx*ny);
  Compute_persts5<<<Gridsize,Blocksize>>>(Chom11, Chom12, Chom44,
                                          Chet11, Chet12, Chet44,
                                          dfdphi_d, str_v5_d,
                                          dummy, ny);
  cub::DeviceReduce::Sum(t_storage, t_storage_bytes, dummy,
                         avgpersts5, nx*ny);

  Average<<<1,1>>>(avgpersts0, sizescale);
  Average<<<1,1>>>(avgpersts1, sizescale);
  Average<<<1,1>>>(avgpersts2, sizescale);
  Average<<<1,1>>>(avgpersts5, sizescale);

  Compute_homstr<<<1,1>>>(hom_strain_v, S11_d, S12_d, S44_d, sigappl_v_d,
                          avgeigsts0, avgeigsts1, avgeigsts2,
                          avgpersts0, avgpersts1, avgpersts2,
                          avgpersts5);

  Compute_dfeldphi<<< Gridsize, Blocksize >>>(str_v0_d, str_v1_d,
                         str_v5_d, dfdphi_d,dfeldphi_d,
                         Chom11, Chom12, Chom44,
                         Chet11, Chet12, Chet44, hom_strain_v,
                         epszero, misfit_aniso, ny);

  cudaFree(str_v0_d);
  cudaFree(str_v1_d);
  cudaFree(str_v5_d);
  cudaFree(unewx_d);
  cudaFree(unewy_d);
  cudaFree(ts0_d);
  cudaFree(ts1_d);
  cudaFree(ts2_d);
  cudaFree(ts3_d);
  cudaFree(ts4_d);
  cudaFree(ts5_d);
  cudaFree(avgeigsts0);
  cudaFree(avgeigsts1);
  cudaFree(avgeigsts2);
  cudaFree(avgpersts0);
  cudaFree(avgpersts1);
  cudaFree(avgpersts2);
  cudaFree(avgpersts5);
  cudaFree(dummy);
  cudaFree(hom_strain_v);
  cudaFree(Cavg11);
  cudaFree(Cavg12);
  cudaFree(Cavg44);
  cudaFree(S11_d);
  cudaFree(S12_d);
  cudaFree(S44_d);
  cudaFree(t_storage);
  cublasDestroy(blas_handle);
}
