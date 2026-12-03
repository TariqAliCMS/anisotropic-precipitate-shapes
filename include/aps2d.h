#include<stdio.h>
#include<stddef.h>
#include<stdlib.h>
#include<math.h>
#include<fenv.h>
#include<cuda.h>
#include<cuComplex.h>
#include<cufft.h>
#include<cublas_v2.h>
#include<cuda_runtime.h>
#include<math_constants.h>
#define checkCudaErrors(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
    exit(EXIT_FAILURE); } } while (0)
#include <cub/cub.cuh>

#define PI acos(-1.0)
#define Tolerance 1.0e-06
#define COMPERR 1.0e-8
#define kB 1.38e-23
#define Complex(x,y) make_cuDoubleComplex(x,y)
#define Re(z) cuCreal(z)
#define Im(z) cuCimag(z)

#define NUM_THREADS_X 16
#define NUM_THREADS_Y 16

using namespace cub;

cudaError_t Err;

cuDoubleComplex *comp;
cuDoubleComplex *comp_d, *dfdc_d;

cuDoubleComplex *dfdphi;
cuDoubleComplex *phi_d, *dfdphi_d;

cuDoubleComplex *dfeldphi_d;

cuDoubleComplex *varmobx_d, *varmoby_d;
cuDoubleComplex *gradphix_d, *gradphiy_d;

int *occupancy;

cufftHandle  plan;

int        num_steps;

int        initcount, initflag, iteration, interpolation, calc_uzero;

double     alloycomp, noise_level;

double     dx, dy, dz, dt, delta;
double     *dx_d, *dy_d, *dz_d, *dt_d;
int        elast_int, t_prof1, t_prof2, numsteps_prof1, numsteps_prof2,
           time_elast;

double     sim_time, total_time;

int        nx, ny, nx_half, ny_half, nz_half;
int        *nx_d, *ny_d;

double     f0A, f0B, Vm, sigma, width, alpha, w, vf;
double     *f0A_d, *f0B_d, *Vm_d, *w_d;

double     kappa_phi, *kappa_phi_d;

double     diffusivity, relax_coeff, interface_energy, interface_width;
double     *diffusivity_d, *relax_coeff_d;

double     c0, alloy_comp, *c0_d;

int        inhom;
double     ppt_size, *ppt_size_d;
double     c_alpha_eq, *c_alpha_eq_d, c_beta_eq, *c_beta_eq_d ;
double     wn, T, Ln, En, Tn;
long       SEED;
FILE       *fpout;
double     dkx, dky ;
double     *kx, *ky;
double     *kx_d, *ky_d;
double     epszero, *epszero_d, misfit_aniso;
double     sizescale, *sizescale_d;
double     sigappl_v[6], *sigappl_v_d;
double     disperror;
double     mu_m, nu_m, Az_m;
double     mu_p, nu_p, Az_p;
double     Cp[6][6], Cm[6][6];
double     Chom11, Chom12, Chom44;
double     *Chom11_d, *Chom12_d, *Chom44_d;
double     Chet11, Chet12, Chet44;
double     *Chet11_d, *Chet12_d, *Chet44_d;
double     *S11_d, *S12_d, *S44_d;
double     S11, S12, S44;

cuDoubleComplex *ux_d,*uy_d;
cuDoubleComplex *unewx_d,*unewy_d;
cuDoubleComplex *str_v0_d, *str_v1_d, *str_v5_d;
cuDoubleComplex *eigsts00, *eigsts10, *eigsts20;
cuDoubleComplex *ts0_d, *ts1_d, *ts2_d,
                *ts3_d, *ts4_d, *ts5_d;

int calc_interface_energy, create_nuclei;

int Num_of_blocks;

dim3 Gridsize, Blocksize;
