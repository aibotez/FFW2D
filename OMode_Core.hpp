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
                        const Kokkos::View<int**> receive_idx,
                        const Kokkos::View<int*> src_i_rece,
                        const Kokkos::View<Real**> receive_ez_record, // [num_ants, nsteps]
						const Kokkos::View<Real**> ez,
						const Kokkos::View<Real_big**> omega_pe,
						  
						  
						int current_step, 
                        Real signal, 
						Real coeff_EH,
						const Kokkos::View<Real**> dz,
						const Kokkos::View<Real**> hx,
						const Kokkos::View<Real**> hy,
						const Kokkos::View<Real_big**> sx,
						const Kokkos::View<Real_big**> sx1,
						const Kokkos::View<Real_big**> sx2,
						const Kokkos::View<Real**> ihx,
						const Kokkos::View<Real**> ihy,
						const Kokkos::View<Real*> mode_profile,
						const Kokkos::View<Real*> gi2,
						const Kokkos::View<Real*> gi3,
						const Kokkos::View<Real*> gj2,
						const Kokkos::View<Real*> gj3,
						const Kokkos::View<Real*> fi1,
						const Kokkos::View<Real*> fi2,
						const Kokkos::View<Real*> fi3,
						const Kokkos::View<Real*> fj1,
						const Kokkos::View<Real*> fj2,
						const Kokkos::View<Real*> fj3

						  
						  
						  )
{

    int nx = cfg.nx; int ny = cfg.ny;
    Real_big dt = cfg.dt; 
    Real_big dx = cfg.dx; 
    Real_big dy = cfg.dy;
    Real_big vc = cfg.vc;
    int n = current_step;
    Real_big exp_vc = Kokkos::exp(-vc * dt);




    Kokkos::parallel_for("O_Mode_Update_Dz", 
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({1, 1}, {nx-1, ny-1}),
        KOKKOS_LAMBDA(const int ii, const int jj) {
            Real grid_ratio = dx / dy;
            dz(ii, jj) = gi3(ii) * gj3(jj) * dz(ii, jj) + 
                         coeff_EH * gi2(ii) * gj2(jj) * (hy(ii, jj) - hy(ii - 1, jj) - grid_ratio * (hx(ii, jj) - hx(ii, jj - 1)));
        }
    );
	
	
	

	
	int start_j = ant_cfg.local_src_y_down + 2; 
    int end_j   = ant_cfg.local_src_y_up - 2; 
    Kokkos::parallel_for("Inject_Perfect_Source", Kokkos::RangePolicy<int>(start_j, end_j + 1), 
        KOKKOS_LAMBDA(const int j) {
            //int total_cells = abs(end_j - start_j);
            //int local_j = abs(j - start_j);
            //double mode_profile = Kokkos::sin(3.141592653589793 * static_cast<double>(local_j) / static_cast<double>(total_cells));
            dz(ant_cfg.src_i_inj, j) += signal * mode_profile(j - start_j);
        }
    );
    Kokkos::parallel_for("O_Mode_Apply_Antenna_PEC", 
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {nx, ny}),
        KOKKOS_LAMBDA(const int i, const int j) {
            if (is_metal(i, j) == 1) {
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
                    sx(ii, jj) = (1.0 + exp_vc) * sx1(ii, jj) - exp_vc * sx2(ii, jj) + (omega_pe(ii, jj) * dt / vc) * (1.0 - exp_vc) * ez(ii, jj);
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
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {nx - 2, ny - 2}),
        KOKKOS_LAMBDA(const int ii, const int jj) {
            Real grid_ratio = dx / dy;


            Real curl_e_x = ez(ii, jj) - ez(ii, jj + 1);
            ihx(ii, jj) += curl_e_x;
            hx(ii, jj) = fj3(jj) * grid_ratio * hx(ii, jj) + 
                         fj2(jj) *  coeff_EH *(curl_e_x + fi1(ii) * ihx(ii, jj));


            Real curl_e_y = ez(ii, jj) - ez(ii + 1, jj);
            ihy(ii, jj) += curl_e_y;
            hy(ii, jj) = fi3(ii) * hy(ii, jj) - 
                         fi2(ii) * coeff_EH *(curl_e_y + fj1(jj) * ihy(ii, jj));
        }
    );



    Kokkos::parallel_for("O_Mode_Apply_Antenna_PEC", 
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {nx, ny}),
        KOKKOS_LAMBDA(const int i, const int j) {
            if ((is_metal(i, j) == 0) & (is_metal(i, j+1) == 1)) {
                hy(i, j)  = 0.0;
            }
            if ((is_metal(i, j) == 0) & (is_metal(i, j-1) == 1)) {
                hy(i, j)  = 0.0;
            }
        }
    );


}