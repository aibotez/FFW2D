#pragma once
#include <Kokkos_Core.hpp>
#include <cmath>
#include "FDTD_Config.hpp"
// #include <Kokkos_Half.hpp>

#include "PrecisionTypes.hpp"




void Run_O_Mode_Iteration(const FDTDConfig& cfg, 
						const AntennaConfig& ant_cfg, 
                        int receive_ants_num,
                        const Kokkos::View<Real_big**> ne_2d,
                        const Kokkos::View<int**> is_metal,
                        const Kokkos::View<float*[4]> cut,
                        const Kokkos::View<int**> receive_idx,
                        const Kokkos::View<int*> src_i_rece,
                        const Kokkos::View<Real**> receive_ez_record, // [num_ants, nsteps]
						const Kokkos::View<Real_big**> ez,
						const Kokkos::View<Real_big**> omega_pe,
						  
						  
						int current_step, 
                        Real signal, 
						Real coeff_EH,
						const Kokkos::View<Real_big**> dz,
						const Kokkos::View<Real**> hx,
						const Kokkos::View<Real**> hy,
						const Kokkos::View<Real_big**> sx,
						const Kokkos::View<Real_big**> sx1,
						const Kokkos::View<Real_big**> sx2,
						const Kokkos::View<Real_big**> split_x,
						const Kokkos::View<Real_big**> split_y,
						const Kokkos::View<Real*> mode_profile,
						const Kokkos::View<Real_big*> gi2,
						const Kokkos::View<Real_big*> gi3,
						const Kokkos::View<Real_big*> gj2,
						const Kokkos::View<Real_big*> gj3,
						const Kokkos::View<Real_big*> fi1,
						const Kokkos::View<Real_big*> fi2,
						const Kokkos::View<Real_big*> fi3,
						const Kokkos::View<Real_big*> fj1,
						const Kokkos::View<Real_big*> fj2,
						const Kokkos::View<Real_big*> fj3

						  
						  
						  )
{

    int nx = cfg.nx; int ny = cfg.ny;
    Real_big dt = cfg.dt; 
    Real_big dx = cfg.dx; 
    Real_big dy = cfg.dy;
    Real_big vc = cfg.vc;
    int n = current_step; const int layer=cfg.npml;
    const double u = cfg.vc * cfg.dt;
    const Real_big exp_vc = static_cast<Real_big>(std::exp(-u));
    // Stable (1-exp(-u))/u, including the collisionless limit.
    const Real_big drive_ratio = static_cast<Real_big>(u == 0.0 ? 1.0 : -std::expm1(-u) / u);




    Kokkos::parallel_for("O_Mode_Update_Dz", 
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({1, 1}, {nx-1, ny-1}),
        KOKKOS_LAMBDA(const int ii, const int jj) {
            const Real_big dhy=Real_big(hy(ii,jj))-Real_big(hy(ii-1,jj));
            const Real_big dhx=Real_big(hx(ii,jj))-Real_big(hx(ii,jj-1));
            if(ii<layer || jj<layer || ii>=nx-layer || jj>=ny-layer){
                split_x(ii,jj)=Real_big(gi3(ii))*split_x(ii,jj)+Real_big(gi2(ii))*Real_big(coeff_EH)*dhy;
                split_y(ii,jj)=Real_big(gj3(jj))*split_y(ii,jj)-Real_big(gj2(jj))*Real_big(coeff_EH)*(dx/dy)*dhx;
                dz(ii,jj)=split_x(ii,jj)+split_y(ii,jj);
            }else{
                dz(ii,jj)=Real_big(dz(ii,jj))+Real_big(coeff_EH)*(dhy-(dx/dy)*dhx);
            }
        }
    );
	
	
	

	
	const int start_j = ant_cfg.local_src_y_down;
    const int end_j = ant_cfg.local_src_y_up;
    Kokkos::parallel_for("Inject_O_Source", Kokkos::RangePolicy<int>(start_j+1, end_j),
        KOKKOS_LAMBDA(const int j) {
            dz(ant_cfg.src_i_inj,j) = Real_big(dz(ant_cfg.src_i_inj,j)) + signal * mode_profile(j-start_j);
        });
    Kokkos::parallel_for("O_Mode_Apply_Antenna_PEC", 
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {nx, ny}),
        KOKKOS_LAMBDA(const int i, const int j) {
            if (is_metal(i, j) & 1) {
                split_x(i,j)=0; split_y(i,j)=0;
                dz(i, j)  = 0.0;
                ez(i, j)  = 0.0;
                sx(i, j)  = 0.0; 
                sx1(i, j) = 0.0; 
                sx2(i, j) = 0.0;
            }
        }
    );
	





    Kokkos::parallel_for("O_Mode_Update_Ez_ADE", 
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({1, 1}, {nx-1, ny-1}),
        KOKKOS_LAMBDA(const int ii, const int jj) {
			
			if (ne_2d(ii,jj)>0){


				ez(ii, jj) = dz(ii, jj) - sx(ii, jj);
				
				
				
                if (vc == 0)
                {
                    sx(ii, jj) = (1.0 + exp_vc) * sx1(ii, jj) - exp_vc * sx2(ii, jj) + omega_pe(ii, jj) * dt * dt * ez(ii, jj);
                }
                else{
                    sx(ii, jj) = (1.0 + exp_vc) * sx1(ii, jj) - exp_vc * sx2(ii, jj) + (omega_pe(ii, jj) * dt * dt * drive_ratio) * ez(ii, jj);
                }
				
				sx2(ii, jj) = sx1(ii, jj);
				sx1(ii, jj) = sx(ii, jj);

			}
			else{
				ez(ii, jj) = dz(ii, jj);
			}
        }
    );




	
	




    Kokkos::parallel_for("O_Mode_Receive", Kokkos::RangePolicy<int>(0, receive_ants_num), 
        KOKKOS_LAMBDA(const int numi) {
            int stj1 = receive_idx(numi, 0);
            int stj2 = receive_idx(numi, 1);
            Real total_E_field = 0.0;
            Real total_weight  = 0.0;
            Real weight = 1.0;

            for (int j = stj1; j < stj2; j++) {
                total_E_field += ez(src_i_rece(numi), j) * weight;
                total_weight  += weight;
            }
            
            Real E_average = total_E_field / total_weight;
            receive_ez_record(numi, n) = E_average;
        }
    );


    Kokkos::parallel_for("O_Mode_Update_H_Fields", 
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {nx - 1, ny - 1}),
        KOKKOS_LAMBDA(const int ii, const int jj) {
            // Ez=0 at the edge/PEC intersection. The inverse free length
            // converts the nodal difference into the one-sided derivative.
            const int k=is_metal(ii,jj)>>4;
            const Real_big wy=k?cut(k,1):1.f, wx=k?cut(k,0):1.f;
            const Real_big dey=Real_big(ez(ii,jj))-Real_big(ez(ii,jj+1));
            const Real_big dex=Real_big(ez(ii+1,jj))-Real_big(ez(ii,jj));
            hx(ii,jj)=Real(Real_big(fj3(jj))*Real_big(hx(ii,jj))+Real_big(fj2(jj))*Real_big(coeff_EH)*(dx/dy)*wy*dey);
            hy(ii,jj)=Real(Real_big(fi3(ii))*Real_big(hy(ii,jj))+Real_big(fi2(ii))*Real_big(coeff_EH)*wx*dex);
        }
    );
    // For two PEC endpoints the difference is zero. Do not erase Hy on
    // adjacent air rows: these are not magnetic samples on the wall.
}
