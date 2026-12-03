#include"../include/aps2d.h"

int main (void)
{

    void    Get_Input_Parameters (char *fnin, char *fnout);
    void    Init_Conf ();
    void    Read_Restart();
    void    Evolve ();

    size_t  complex_size;
    char    finput[32] = "control.txt";
    char    fnin[30], fnout[30];
    FILE    *fp;

    if (!(fp = fopen (finput, "r"))) {
      printf ("File:%s could not be opened\n", finput);
      exit (EXIT_FAILURE);
    }
    if(fscanf (fp, "%s", fnin)==1){
      printf("Input Parameters Filename:%s\n",fnin);
    }
    if(fscanf (fp, "%s", fnout)==1){
      printf("Output Parameters Filename:%s\n",fnout);
    }
    if (!(fpout = fopen (fnout, "w"))) {
      printf ("File:%s could not be opened\n", fnout);
      exit (EXIT_FAILURE);
    }

    fclose (fp);
    fclose (fpout);

    Get_Input_Parameters (fnin, fnout);

    checkCudaErrors( cudaMalloc((void**)&sigappl_v_d, 6*sizeof(double)));
    checkCudaErrors( cudaMalloc((void**)&ppt_size_d, sizeof(double)));
    checkCudaErrors(cudaMemcpy(sigappl_v_d, sigappl_v, 6*sizeof(double),
          cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(ppt_size_d, &ppt_size, sizeof(double),
          cudaMemcpyHostToDevice));

    complex_size = nx*ny*sizeof(cuDoubleComplex);

    kx       = (double*) malloc (nx*sizeof(double));
    ky       = (double*) malloc (ny*sizeof(double));

    checkCudaErrors(cudaMalloc((void**)&comp_d, complex_size));
    checkCudaErrors(cudaMalloc((void**)&phi_d, complex_size));
    checkCudaErrors(cudaMalloc((void**)&dfdphi_d, complex_size));
    checkCudaErrors(cudaMalloc((void**)&dfdc_d, complex_size));
    checkCudaErrors(cudaMalloc((void**)&kx_d, nx*sizeof(double)));
    checkCudaErrors(cudaMalloc((void**)&ky_d, ny*sizeof(double)));

    if (elast_int == 1){

      checkCudaErrors(cudaMalloc((void**)&ux_d, complex_size));
      checkCudaErrors(cudaMalloc((void**)&uy_d, complex_size));
      checkCudaErrors(cudaMalloc((void**)&dfeldphi_d, complex_size));
    }

    Init_Conf();

    kappa_phi = 3.0/(2.0*alpha) * (interface_energy*Ln);
    printf("Kappa phi = %lf\n", kappa_phi);

    w = 6.0 * alpha * interface_energy / Ln;
    printf("Barrier potential = %lf\n", w);

    sim_time = 0.0;

    calc_uzero = 1;

    cufftPlan2d(&plan, nx, ny, CUFFT_Z2Z);

    cudaDeviceSynchronize();

    Evolve ();

    cudaFree (comp_d);
    cudaFree (phi_d);
    cudaFree (dfdc_d);
    cudaFree (dfdphi_d);
    cudaFree (ppt_size_d );
    cudaFree (sigappl_v_d );

    if (elast_int == 1){

      cudaFree (ux_d);
      cudaFree (uy_d);
      cudaFree (dfeldphi_d);

    }

    return 0;
}

#include "read_input.cu"
#include "initial_condition.cu"
#include "time_loop.cu"
