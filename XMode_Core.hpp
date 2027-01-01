#pragma once
#include <Kokkos_Core.hpp>
#include <cmath>
#include <utility>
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
						Kokkos::View<Real**>& jx,
						Kokkos::View<Real**>& jy,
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
                        Kokkos::View<Real**>& jx_next,
                        Kokkos::View<Real**>& jy_next,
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


	



	
	
	
	
    Kokkos::parallel_for("Update_J_Race_Free", 
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({1, 1}, {nx - 1, ny - 1}),
        KOKKOS_LAMBDA(const int i, const int j) {  

            // Material data are nodal. Jx shares Ex(i+1/2,j), Jy shares Ey(i,j+1/2).
            Real_big ne_jx = 0.5 * (ne_2d(i, j) + ne_2d(i+1, j));
            Real_big wc_jx = 0.5 * (omega_ce_2D(i, j) + omega_ce_2D(i+1, j));
            Real_big ne_jy = 0.5 * (ne_2d(i, j) + ne_2d(i, j+1));
            Real_big wc_jy = 0.5 * (omega_ce_2D(i, j) + omega_ce_2D(i, j+1));



			

			


            Real_big nu = vc;
            Real_big alpha = 1.0 - 0.5 * nu * dt;
            Real_big beta  = 1.0 + 0.5 * nu * dt;
            Real_big damp;
            damp = 1.0;


            // Plasma currents share the Yee edges of their electric fields.
            const int pec=is_metal(i,j);
            if (ne_jx > 0 && !(pec&2)) {
                Real_big wp_sq_x = (ne_jx * qe * qe) / (eps0 * me);
                Real_big wc_dt_x = wc_jx * dt;
                Real_big denom_x = beta * beta + 0.25 * wc_dt_x * wc_dt_x; 
                Real_big coeff_J_self_x  = (alpha * beta - 0.25 * wc_dt_x * wc_dt_x) / denom_x;
                Real_big coeff_J_cross_x = wc_dt_x / denom_x;
                Real_big coeff_E_base_x  = eps0 * wp_sq_x * dt / denom_x;
                Real_big coeff_E_cross_x = 0.5 * wc_dt_x / beta; 
                Real_big jx_old = static_cast<Real_big>(jx(i, j)); 
                Real_big ex_n   = static_cast<Real_big>(ex(i, j));
                Real_big jy_star = 0.25 * static_cast<Real_big>(jy(i, j) + jy(i + 1, j) + jy(i, j - 1) + jy(i + 1, j - 1));
                Real_big ey_star = 0.25 * static_cast<Real_big>(ey(i, j) + ey(i + 1, j) + ey(i, j - 1) + ey(i + 1, j - 1));

                //Real_big jy_star = 0.25f * static_cast<Real_big>(jy(i-1, j) + jy(i - 1, j+1) + jy(i, j) + jy(i, j + 1));
                //Real_big ey_star = 0.25f * static_cast<Real_big>(ey(i-1, j) + ey(i - 1, j+1) + ey(i, j ) + ey(i, j + 1));
                jx_next(i, j) = damp * ((coeff_J_self_x * jx_old - coeff_J_cross_x * jy_star) + beta * coeff_E_base_x * (ex_n - coeff_E_cross_x * ey_star)); 



            } else {
                jx_next(i, j) = 0.0; 
            }

            if (ne_jy > 0 && !(pec&4)) {
                Real_big wp_sq_y = (ne_jy * qe * qe) / (eps0 * me);
                Real_big wc_dt_y = wc_jy * dt;
                Real_big denom_y = beta * beta + 0.25 * wc_dt_y * wc_dt_y; 
                Real_big coeff_J_self_y  = (alpha * beta - 0.25 * wc_dt_y * wc_dt_y) / denom_y;
                Real_big coeff_J_cross_y = wc_dt_y / denom_y;
                Real_big coeff_E_base_y  = eps0 * wp_sq_y * dt / denom_y;
                Real_big coeff_E_cross_y = 0.5 * wc_dt_y / beta; 
                Real_big jy_old = static_cast<Real_big>(jy(i, j)); 
                Real_big ey_n   = static_cast<Real_big>(ey(i, j));
                Real_big jx_star = 0.25 * static_cast<Real_big>(jx(i, j) + jx(i - 1, j) + jx(i, j + 1) + jx(i - 1, j + 1));
                Real_big ex_star = 0.25 * static_cast<Real_big>(ex(i, j) + ex(i - 1, j) + ex(i, j + 1) + ex(i - 1, j + 1));
                //Real_big jx_star = 0.25f * static_cast<Real_big>(jx(i, j-1) + jx(i + 1, j-1) + jx(i, j) + jx(i + 1, j));
                //Real_big ex_star = 0.25f * static_cast<Real_big>(ex(i, j-1) + ex(i + 1, j-1) + ex(i, j) + ex(i + 1, j));
                jy_next(i, j) = damp * ((coeff_J_self_y * jy_old + coeff_J_cross_y * jx_star) + beta * coeff_E_base_y * (ey_n + coeff_E_cross_y * ex_star));




            } else {
                jy_next(i, j) = 0.0; 
            }



            /*
            Real_big local_ne = ne_2d(i, j); 
            if (local_ne > 0.0) {
                Real_big wp_sq = (local_ne * qe * qe) / (eps0 * me);
                Real_big wc = omega_ce_2D(i, j);
                Real_big wc_dt = wc * dt;
                        
                Real_big denom = beta * beta + 0.25 * wc_dt * wc_dt; 
                Real_big coeff_J_self  = (alpha * beta - 0.25 * wc_dt * wc_dt) / denom;
                Real_big coeff_J_cross = (beta * wc_dt) / denom;
                Real_big coeff_E_base  = eps0 * wp_sq * dt / denom;
                Real_big coeff_E_cross = 0.5 * wc_dt / beta; 

                // Real_big jx_old = jx(i, j); 
                // Real_big jy_old = jy(i, j); 
                // Real ex_n   = ex(i, j); 
                // Real ey_n   = ey(i, j); 

                Real_big jx_old = static_cast<Real_big>(jx(i, j)); 
                Real_big jy_old = static_cast<Real_big>(jy(i, j)); 
                Real_big ex_n   = static_cast<Real_big>(ex(i, j)); 
                Real_big ey_n   = static_cast<Real_big>(ey(i, j));

                Real_big jy_star = 0.25f * static_cast<Real_big>(jy(i, j) + jy(i + 1, j) + jy(i, j - 1) + jy(i + 1, j - 1));
                Real_big ey_star = 0.25f * static_cast<Real_big>(ey(i, j) + ey(i + 1, j) + ey(i, j - 1) + ey(i + 1, j - 1));
                Real_big jx_star = 0.25f * static_cast<Real_big>(jx(i, j) + jx(i - 1, j) + jx(i, j + 1) + jx(i - 1, j + 1));
                Real_big ex_star = 0.25f * static_cast<Real_big>(ex(i, j) + ex(i - 1, j) + ex(i, j + 1) + ex(i - 1, j + 1));

                



                // Real damp = fi3(i) * fj3(j); 
                Real_big damp = static_cast<Real_big>(fi3(i)) * static_cast<Real_big>(fj3(j));

                jx_next(i, j) = damp * ((coeff_J_self * jx_old - coeff_J_cross * jy_star) + beta * coeff_E_base * (ex_n - coeff_E_cross * ey_star)); 
                jy_next(i, j) = damp * ((coeff_J_self * jy_old + coeff_J_cross * jx_star) + beta * coeff_E_base * (ey_n + coeff_E_cross * ex_star));
            }
            else {
                jx_next(i, j) = 0.0; 
                jy_next(i, j) = 0.0; 
            }*/
        }
    );



/*
    Kokkos::parallel_for("Update_J_Race_Free_Aligned", 
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({2, 2}, {nx - 2, ny - 2}),
        KOKKOS_LAMBDA(const int i, const int j) {    

            double ne_jx = 0.5 * (ne_2d(i, j) + ne_2d(i + 1, j));
            double wc_jx = 0.5 * (omega_ce_2D(i, j) + omega_ce_2D(i + 1, j));

            if (ne_jx > 0.0) {
                double wp_sq_x = (ne_jx * qe * qe) / (eps0 * me);
                double wc_dt_x = wc_jx * dt;
                double denom_x = beta * beta + 0.25 * wc_dt_x * wc_dt_x;
                
                double coeff_J_self_x  = (alpha * beta - 0.25 * wc_dt_x * wc_dt_x) / denom_x;
                double coeff_J_cross_x = (beta * wc_dt_x) / denom_x;
                double coeff_E_base_x  = (eps0 * wp_sq_x * dt) / denom_x;
                double coeff_E_cross_x = 0.5 * wc_dt_x / beta; 

                double jx_old = jx(i, j); 
                double ex_n   = ex(i, j); 

                double jy_star = 0.25 * (jy(i, j) + jy(i + 1, j) + jy(i, j - 1) + jy(i + 1, j - 1));
                double ey_star = 0.25 * (ey(i, j) + ey(i + 1, j) + ey(i, j - 1) + ey(i + 1, j - 1));

                double damp_x = fi3(i) * fj3(j); 

                jx_next(i, j) = damp_x * ((coeff_J_self_x * jx_old - coeff_J_cross_x * jy_star) + 
                                beta * coeff_E_base_x * (ex_n - coeff_E_cross_x * ey_star)); 
            } else {
                jx_next(i, j) = 0.0; 
            }

            double ne_jy = 0.5 * (ne_2d(i, j) + ne_2d(i, j + 1));
            double wc_jy = 0.5 * (omega_ce_2D(i, j) + omega_ce_2D(i, j + 1));

            if (ne_jy > 0.0) {
                double wp_sq_y = (ne_jy * qe * qe) / (eps0 * me);
                double wc_dt_y = wc_jy * dt;
                double denom_y = beta * beta + 0.25 * wc_dt_y * wc_dt_y;
                
                double coeff_J_self_y  = (alpha * beta - 0.25 * wc_dt_y * wc_dt_y) / denom_y;
                double coeff_J_cross_y = (beta * wc_dt_y) / denom_y;
                double coeff_E_base_y  = (eps0 * wp_sq_y * dt) / denom_y;
                double coeff_E_cross_y = 0.5 * wc_dt_y / beta; 

                double jy_old = jy(i, j); 
                double ey_n   = ey(i, j); 

                double jx_star = 0.25 * (jx(i, j) + jx(i - 1, j) + jx(i, j + 1) + jx(i - 1, j + 1));
                double ex_star = 0.25 * (ex(i, j) + ex(i - 1, j) + ex(i, j + 1) + ex(i - 1, j + 1));

                double damp_y = fi3(i) * fj3(j); 

                jy_next(i, j) = damp_y * ((coeff_J_self_y * jy_old + coeff_J_cross_y * jx_star) + 
                                beta * coeff_E_base_y * (ey_n + coeff_E_cross_y * ex_star));
            } else {
                jy_next(i, j) = 0.0; 
            }
        }
    );*/







    std::swap(jx, jx_next);
    std::swap(jy, jy_next);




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



        Kokkos::parallel_for("MXYK_E_Update_Pure", 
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
            Real_big jx_v    = static_cast<Real_big>(jx(i, j));
            Real_big jy_v    = static_cast<Real_big>(jy(i, j));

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
            // J was masked before the buffer swap. Hz is masked in its update.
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