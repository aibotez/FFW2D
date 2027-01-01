#pragma once
#include <Kokkos_Core.hpp>
#include <cmath>
#include "FDTD_Config.hpp"
// #include <Kokkos_Half.hpp>

#include "PrecisionTypes.hpp"


// =====================================================================
// X 
// =====================================================================
void Run_X_Mode_Iteration(const FDTDConfig& cfg, 
						  const AntennaConfig& ant_cfg,       // anntena
                          int receive_ants_num,               
                          Kokkos::View<Real_big**> ne_2d, 
                          Kokkos::View<int**> is_metal,
                          Kokkos::View<float*[4]> cut,
                          Kokkos::View<int**> receive_idx,
                          Kokkos::View<int*> src_i_rece,
                          Kokkos::View<Real**> receive_ez_record, // Ez [num_ants, nsteps]
                          
						  Kokkos::View<Real_big**> ey,
						  Kokkos::View<Real_big**> omega_ce_2D,
						  
						  
						  int current_step,                         //  n 
                          Real signal,
						  Real coeff_EH,
						  
						Kokkos::View<Real**> ex,
						Kokkos::View<Real**> jx,
						Kokkos::View<Real**> jy,
						Kokkos::View<Real**> hz,
						Kokkos::View<Real_big*> gi2,
						Kokkos::View<Real_big*> gi3,
						Kokkos::View<Real_big*> gj2,
						Kokkos::View<Real_big*> gj3,
						Kokkos::View<Real_big*> fi1,
						Kokkos::View<Real_big*> fi2,
						Kokkos::View<Real_big*> fi3,
						Kokkos::View<Real_big*> fj1,
						Kokkos::View<Real_big*> fj2,
						Kokkos::View<Real_big*> fj3,
                        Kokkos::View<Real_big**> split_x,
                        Kokkos::View<Real_big**> split_y



						  
						  
						  )                     
{


    int nx = cfg.nx; int ny = cfg.ny;
    Real_big dt = cfg.dt; Real_big dx = cfg.dx; Real_big dy = cfg.dy;
    Real_big vc = cfg.vc;
    int n = current_step; const int layer = cfg.npml;
	const Real_big eps0 = 8.854e-12,me = 9.109e-31,qe = 1.602e-19;
    const Real_big mu0  = 1.2566370614e-6;


	



	
	
	
	

    // Samimi & Simpson, IEEE TAP 63 (2015), Fig. 2 and Eqs. (5)-(22).
    // With d/dz=0, the Ez site projects to node (i,j), NOT Hz.
    // Gather E on nodes and scatter J with the transpose interpolation.
    Kokkos::parallel_for("Samimi_Boris_J",
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({1,1},{nx-1,ny-1}),
        KOKKOS_LAMBDA(int i,int j) {
            const Real_big ne=ne_2d(i,j);
            if(ne<=0 || (is_metal(i,j)&8)){
                jx(i,j)=0.0; jy(i,j)=0.0; return;
            }
            const Real_big u=0.5f*(Real_big(ex(i,j))+Real_big(ex(i-1,j)));
            const Real_big v=0.5f*(ey(i,j)+ey(i,j-1));
            const Real_big x=Real_big(jx(i,j)), y=Real_big(jy(i,j));
            const Real_big drive=(ne*qe)*(qe/me)*dt;
            // omega_ce_2D holds +e*B/m. Electron charge is negative.
            const Real_big t=0.5f*dt*omega_ce_2D(i,j);
            const Real_big r=2.0f*t/(1.0f+t*t);
            const Real_big damp=vc*dt;
            Real_big px=x, py=y;
            // Eqs. (16)-(22): predictor uses old J, corrector predicted J.
            const int passes=damp==0.0f ? 1 : 2;
            for(int pass=0;pass<passes;++pass){
                const Real_big hxj=0.5f*(drive*u-damp*px);
                const Real_big hyj=0.5f*(drive*v-damp*py);
                const Real_big xm=x+hxj, ym=y+hyj;
                const Real_big xp=xm-r*(ym+t*xm)+hxj;
                const Real_big yp=ym+r*(xm-t*ym)+hyj;
                px=pass==0 ? xp : 0.5f*(px+xp);
                py=pass==0 ? yp : 0.5f*(py+yp);
            }
            jx(i,j)=static_cast<Real>(px);
            jy(i,j)=static_cast<Real>(py);
        });

    Kokkos::parallel_for("Update_Hz_Field_Pure", 
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {nx - 1, ny - 1}),
        KOKKOS_LAMBDA(const int i, const int j) {
					

            if(is_metal(i,j)&1){
                hz(i, j) = 0.0;
            } else {



                Real_big ex_ij1 = static_cast<Real_big>(ex(i, j + 1));
                Real_big ex_ij  = static_cast<Real_big>(ex(i, j));
                Real_big ey_i1j = static_cast<Real_big>(ey(i + 1, j));
                Real_big ey_ij  = static_cast<Real_big>(ey(i, j));
                
                Real_big curl_E = (ex_ij1 - ex_ij) / dy - (ey_i1j - ey_ij) / dx;
                const int k=is_metal(i,j)>>4;
                if(k)curl_E=(cut(k,1)*ex_ij1-cut(k,0)*ex_ij)/dy
                           -(cut(k,3)*ey_i1j-cut(k,2)*ey_ij)/dx;
                Real_big hz_old = static_cast<Real_big>(hz(i, j));
                
                Real_big new_hz=hz_old+(dt/mu0)*curl_E;
                if (i<layer || j<layer || i>=nx-1-layer || j>=ny-1-layer) {
                    // Hz = Hzx + Hzy. Damping acts only on the matching derivative.
                    // Use the same contour integrals inside the split PML.
                    const Real_big dex=k ? cut(k,3)*ey_i1j-cut(k,2)*ey_ij : ey_i1j-ey_ij;
                    const Real_big dey=k ? cut(k,1)*ex_ij1-cut(k,0)*ex_ij : ex_ij1-ex_ij;
                    split_x(i,j)=Real_big(fi3(i))*split_x(i,j)-Real_big(fi2(i))*(dt/mu0)*dex/dx;
                    split_y(i,j)=Real_big(fj3(j))*split_y(i,j)+Real_big(fj2(j))*(dt/mu0)*dey/dy;
                    new_hz=split_x(i,j)+split_y(i,j);
                }
                hz(i, j) = static_cast<Real>(new_hz);

				//Real curl_E = (ex(i, j + 1) - ex(i, j)) / dy - (ey(i + 1, j) - ey(i, j)) / dx;
				//hz(i, j) = fi3(i) * fj3(j) * hz(i, j) + fi2(i) * fj2(j) * (dt / 1.2566e-6) * curl_E;

            }
                    
        }
    );



        Kokkos::parallel_for("Samimi_E_Update", 
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({1, 1}, {nx - 1, ny - 1}),
        KOKKOS_LAMBDA(const int i, const int j) {
            Real_big hz_ij   = static_cast<Real_big>(hz(i, j));
            Real_big hz_ij1  = static_cast<Real_big>(hz(i, j - 1));
            Real_big hz_i1j  = static_cast<Real_big>(hz(i - 1, j));
            
            Real_big curl_hx = (hz_ij - hz_ij1) / dy;
            Real_big curl_hy = (hz_ij - hz_i1j) / dx;
            
            Real_big dt_eps  = dt / eps0;
            Real_big ex_old  = static_cast<Real_big>(ex(i, j));
            Real_big ey_old  = static_cast<Real_big>(ey(i, j));
            Real_big gj3_v   = static_cast<Real_big>(gj3(j));
            Real_big gj2_v   = static_cast<Real_big>(gj2(j));
            Real_big gi3_v   = static_cast<Real_big>(gi3(i));
            Real_big gi2_v   = static_cast<Real_big>(gi2(i));
            Real_big jx_v    = 0.5f*(Real_big(jx(i,j))+Real_big(jx(i+1,j)));
            Real_big jy_v    = 0.5f*(Real_big(jy(i,j))+Real_big(jy(i,j+1)));

            Real_big new_ex = gj3_v * ex_old + gj2_v * dt_eps * curl_hx - gj2_v * dt_eps * jx_v;
            Real_big new_ey = gi3_v * ey_old - gi2_v * dt_eps * curl_hy - gi2_v * dt_eps * jy_v;

            ex(i, j) = static_cast<Real>(new_ex);
            ey(i, j) = static_cast<Real_big>(new_ey);

        }
                
                
    );
	
	
	
	const int start_j = ant_cfg.local_src_y_down;
    const int end_j = ant_cfg.local_src_y_up;
    // Assumption: 2-D vacuum parallel-plate fundamental (normal Ey).
    // Ey(i,j) is on the edge between nodes j and j+1. A soft electric source
    // launches in both directions. The outward wave terminates in the PML.
    Kokkos::parallel_for("Inject_X_Source", Kokkos::RangePolicy<int>(start_j,end_j),
        KOKKOS_LAMBDA(const int j) {
            ey(ant_cfg.src_i_inj,j) += signal;
        });
    Kokkos::parallel_for("Apply_Antenna_PEC", 
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({1, 1}, {nx-1, ny-1}),
        KOKKOS_LAMBDA(const int i, const int j) {
            int m=is_metal(i,j);
            if(m&2)ex(i,j)=0.0;
            if(m&4)ey(i,j)=0.0;
            // Nodal J and cell-centred Hz are masked in their own kernels.
        });
    Kokkos::parallel_for("Receive", Kokkos::RangePolicy<int>(0, receive_ants_num), 
        KOKKOS_LAMBDA(const int numi) {
            int stj1 = receive_idx(numi, 0);
            int stj2 = receive_idx(numi, 1);
            Real total_E_field = 0.0;
            Real total_weight  = 0.0;
            Real weight = 1.0;
            for (int j = stj1; j < stj2; j++){
                total_E_field += ey(src_i_rece(numi), j) * weight;
                total_weight  += weight;
            }
            receive_ez_record(numi, n) = total_E_field / total_weight;
        }
    );



	

	
	
	
}