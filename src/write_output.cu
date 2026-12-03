__global__ void kernelComplexToReal(cuDoubleComplex* comp_d,cuDoubleComplex* dfdphi_d, double* realComp_d, double * realPhi_d, int ny_d)
{
  int i = threadIdx.x + blockIdx.x * blockDim.x;
  int j = threadIdx.y + blockIdx.y * blockDim.y;

  int idx = (j + i*ny_d);

  realComp_d[idx] = comp_d[idx].x;
  realPhi_d[idx]  = dfdphi_d[idx].x;
}

void Output_Conf (int steps)

{
 FILE    *fpt, *fpt2;

 char    fn[100],fn1[100];
 double  min, max;

 double *realComp, *realPhi;
 double *realComp_d, *realPhi_d;
 realComp  = (double *)malloc(sizeof (double)*nx*ny);
 realPhi    = (double *)malloc(sizeof (double)*nx*ny);

 cudaMalloc((void**)&realComp_d, sizeof(double)*nx*ny);
 cudaMalloc((void**)&realPhi_d, sizeof(double)*nx*ny);

 kernelComplexToReal<<<Gridsize,Blocksize>>>(comp_d,dfdphi_d,realComp_d,
                                             realPhi_d, ny);

 cudaMemcpy(realComp,realComp_d,sizeof(double)*nx*ny,cudaMemcpyDeviceToHost);
 cudaMemcpy(realPhi,realPhi_d,sizeof(double)*nx*ny,cudaMemcpyDeviceToHost);

 sprintf (fn, "conf.%07d", steps);

 fpt = fopen (fn, "w");
 fwrite (&realComp[0], sizeof(double), nx*ny, fpt);
 fwrite (&realPhi[0], sizeof(double), nx*ny, fpt);
 fclose (fpt);

 min = 1.0;
 for (int i = 0; i < nx; i++) {
   for (int j = 0; j < ny; j++) {
       if(realComp[(j+i*ny)] < min)
         min = realComp[(j+i*ny)];
   }
 }
 printf("Minimum in composition =%lf\n", min);
 max = 0.0;
 for (int i = 0; i < nx; i++) {
   for (int j = 0; j < ny; j++) {
       if (realComp[(j+i*ny)] > max)
       max = realComp[(j+i*ny)];
   }
 }
 printf("Maximum in composition =%lf\n", max);

 sprintf (fn, "prof_gp.%07d", steps);
 sprintf (fn1,"1Dprof.%07d",steps);

 fpt = fopen (fn, "w");
 fpt2 = fopen (fn1, "w");

 for (int i = 0; i < nx; i++) {
  for (int j = 0; j < ny; j++) {

      int l = (j+i*ny);
      fprintf(fpt,"%d\t%d\t%lf\t%lf\n",i,j,realComp[l],realPhi[l]);
  }
  fprintf(fpt,"\n");
 }
 fclose(fpt);
 for (int i = 0; i < nx; i++) {

   int l = ((ny/2)+i*ny);
   fprintf(fpt2,"%d\t%lf\t%lf\n",i,realComp[l],realPhi[l]);

 }
 fclose(fpt2);

 cudaFree(realComp_d);
 cudaFree(realPhi_d);
 free(realComp);
 free(realPhi);

}
