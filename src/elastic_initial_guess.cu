__global__ void Compute_eigsts_hom(cuDoubleComplex *eigsts00,
                  cuDoubleComplex *eigsts10, cuDoubleComplex *eigsts20,
                  double epszero_d, double misfit_aniso,
                  cuDoubleComplex *dfdphi_d,
                  double Chom11_d, double Chom12_d, double Chom44_d,
                  int ny_d)
{

  int i = threadIdx.x + blockDim.x*blockIdx.x;
  int j = threadIdx.y + blockDim.y*blockIdx.y;

  int idx = (j + i*ny_d);
  double eig11, eig22, hphi, e_temp;

  e_temp = dfdphi_d[idx].x;

  hphi = e_temp*e_temp*e_temp*(6.0*e_temp*e_temp - 15.0*e_temp + 10.0);

  eig11 = (epszero_d)*hphi;
  eig22 = (epszero_d*misfit_aniso)*hphi;

  eigsts00[idx].x = (Chom11_d)*eig11 +
                    (Chom12_d)*eig22;

  eigsts10[idx].x = (Chom12_d)*eig11 +
                    (Chom11_d)*eig22;

  eigsts20[idx].x = (Chom12_d)*eig11 +
                    (Chom12_d)*eig22;

  eigsts00[idx].y = 0.0;
  eigsts10[idx].y = 0.0;
  eigsts20[idx].y = 0.0;

}

__global__ void Initialize_disp(cuDoubleComplex *ux_d, cuDoubleComplex *uy_d,
                                int ny_d)
{

  int i = threadIdx.x + blockDim.x*blockIdx.x;
  int j = threadIdx.y + blockDim.y*blockIdx.y;

  int idx = (j + i*ny_d);

  ux_d[idx].x = 0.0;
  uy_d[idx].x = 0.0;

  ux_d[idx].y = 0.0;
  uy_d[idx].y = 0.0;

}

__global__ void Compute_uzero(int nx_d, int ny_d,cuDoubleComplex *ux_d,
                   cuDoubleComplex *uy_d, double* kx_d, double* ky_d,
                   double Chom11_d, double Chom12_d, double Chom44_d,
                   cuDoubleComplex *eigsts00, cuDoubleComplex *eigsts10,
                   cuDoubleComplex *eigsts20)
{

  int i = threadIdx.x + blockDim.x*blockIdx.x;
  int j = threadIdx.y + blockDim.y*blockIdx.y;

  int idx = (j + i*ny_d);

  double           omega0, omega1, omega5;
  cuDoubleComplex  eig_v[3], fk10, fk20;
  double  adjomega[6], det_omega, invomega_v[6], n[3];

  n[0] = kx_d[i];
  n[1] = ky_d[j];
  n[2] = 0.0;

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

  eig_v[0].x = eigsts00[idx].x;
  eig_v[1].x = eigsts10[idx].x;
  eig_v[2].x = eigsts20[idx].x;

  eig_v[0].y = eigsts00[idx].y;
  eig_v[1].y = eigsts10[idx].y;
  eig_v[2].y = eigsts20[idx].y;

  fk10.x = eig_v[0].x*n[0];
  fk20.x = eig_v[1].x*n[1];

  fk10.y = eig_v[0].y*n[0];
  fk20.y = eig_v[1].y*n[1];

  ux_d[idx].x = omega0*fk10.y +
                omega5*fk20.y ;

  uy_d[idx].x = omega5*fk10.y +
                omega1*fk20.y ;

  ux_d[idx].y = -1.0*(omega0*fk10.x +
                      omega5*fk20.x);

  uy_d[idx].y = -1.0*(omega5*fk10.x +
                      omega1*fk20.x );

}

void Calc_uzero(void){

   int complex_size;

   complex_size = sizeof(cuDoubleComplex)*nx*ny;

   cudaMalloc((void**)&eigsts00, complex_size);
   cudaMalloc((void**)&eigsts10, complex_size);
   cudaMalloc((void**)&eigsts20, complex_size);

   Compute_eigsts_hom<<<Gridsize,Blocksize>>>(eigsts00,eigsts10,
                                              eigsts20, epszero,
                                              misfit_aniso, dfdphi_d, Chom11,
                                              Chom12, Chom44, ny);

   cufftExecZ2Z(plan, eigsts00, eigsts00, CUFFT_FORWARD);
   cufftExecZ2Z(plan, eigsts10, eigsts10, CUFFT_FORWARD);
   cufftExecZ2Z(plan, eigsts20, eigsts20, CUFFT_FORWARD);

   Initialize_disp<<< Gridsize, Blocksize>>>(ux_d, uy_d, ny);

   Compute_uzero<<<Gridsize,Blocksize>>>(nx, ny, ux_d, uy_d, kx_d, ky_d,
                                         Chom11, Chom12, Chom44,
                                         eigsts00, eigsts10, eigsts20);

   cudaFree(eigsts00);
   cudaFree(eigsts10);
   cudaFree(eigsts20);

}
