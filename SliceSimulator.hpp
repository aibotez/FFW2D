#ifndef SLICE_SIMULATOR_HPP
#define SLICE_SIMULATOR_HPP

#include <iostream>
#include <cmath>
#include <vector>
#include <string>
#include <random>
#include <stdexcept>
#include <algorithm>
#include <Kokkos_Core.hpp>
#include <Kokkos_Timer.hpp>


#include "AntGeo.hpp"
#include "readGfile.hpp"
#include "data_saver.hpp"
#include "data_saver_real.hpp"
#include "utils.hpp"
#include "FDTD_Config.hpp"
#include "OMode_Core.hpp"
#include "XMode_Core.hpp"
// #include <Kokkos_Half.hpp>
#include "PrecisionTypes.hpp"



class SliceSimulator {
public:

    SliceSimulator(const InputParameters& params, int total_slices, int current_slice_id,int slices_per_period)
        : params_(params), total_slices_(total_slices), slice_id_(current_slice_id), slices_per_period(slices_per_period) {}

    ~SliceSimulator() = default;

    void run() {
        using namespace std;
        std::cout << ">>> [SLICE " << slice_id_ << " / " << total_slices_ 
                  << "] Initializing Independent Simulation Sub-Domain..." << std::endl;


        const double pi = 3.14159265358979323846;
        const double c = 3e8;
        const double eps0 = 8.854e-12;
        const double me = 9.109e-31;
        const double qe = 1.602e-19;
        int sweep_req = params_.sweep;
        double f = params_.freq_hz;
        if (sweep_req == 1)
        {
            double f1 = params_.f_start;
            double f2 = params_.f_end;
            f = (f1+f2)/2;
            //f = f2;

            cout<<"sweep mode, f1 = "<<f1<<" f2 = "<<f2<<" T_sweep = "<<params_.T_sweep*1e9<<" ns."<<endl;
        }
        else{
            cout<<"fix frequency mode, f = "<<f<<endl;
        }
        const double lambda = c / f;

        

        const int receive_ants_num = params_.rx_num;
        const int x_div = params_.xy_div;
        const double dx = lambda / x_div;
        const double dy = dx;
        
        double dt = dx / (2.0 * c);
        if (params_.dtfactor < 0) {
            dt = dx / (2.0 * c) / 2.0;
            if (params_.mode == "X") dt = dx / (2.0 * c) / 3.0;
        } else {
            dt = dx / (2.0 * c) / params_.dtfactor;
        }
        const double coeff_EH = (c * dt) / dx;

        if (sweep_req == 1) params_.nsteps = ceil(params_.T_sweep/dt);

        const double Rmin = params_.R_min;
        const double Rmax = params_.R_max;
        const int nx = int((Rmax - Rmin) / dx);
        const double Zmin = params_.Z_min;
        const double Zmax = params_.Z_max;
        const int ny = int((Zmax - Zmin) / dy);

        double vc = (params_.vc_mode == 0) ? params_.vc_constant : 5e6;
        const int nsteps_per_slice = params_.nsteps; 







        double rmaxis=0, zmaxis=0, Bcenter=0, Rcenter=0, a = 0.45;
        std::vector<double> cpu_R(nx), cpu_Z(ny);
        std::vector<std::vector<double>> cpu_ne_2d(nx, std::vector<double>(ny, 0.0));
        std::vector<std::vector<double>> cpu_rho_2d(nx, std::vector<double>(ny, 0.0));
        std::vector<std::vector<double>> cpu_ne_2d_tmp(nx, std::vector<double>(ny, 0.0));

        // std::vector<double> src_R, src_Z;

        for (int i = 0; i < nx; ++i) cpu_R[i] = Rmin + i * dx;
        for (int j = 0; j < ny; ++j) cpu_Z[j] = Zmin + j * dy;

        GFileData gdata;
        if (!read_gfile(params_.gfile_path, gdata)) {
            throw std::runtime_error("Failed to read input equilibrium: " + params_.gfile_path);
        }

        int turb_mode = params_.turb_mode;



        if (turb_mode < 2)
        {
            Profile1D ne_prof;
            load_1d_profile(params_.density_prof_path, ne_prof);
            size_t length = ne_prof.y.size();
            std::vector<double> host_rho(length), host_ne(length);
            for (size_t i = 0; i < length; ++i) {
                host_rho[i] = ne_prof.x[i];
                host_ne[i] = ne_prof.y[i] * 1e19;
            }

            map_rho_and_density(gdata, host_rho, host_ne, cpu_R, cpu_Z, cpu_ne_2d, cpu_rho_2d);

        }

        else if(turb_mode == 2)
        {

            string fename = params_.slice_file_ne2d+"_"+to_string(slice_id_);
            
            if (sweep_req==1) fename = params_.slice_file_ne2d;
            
            const string fename_R = params_.slice_file_R; 
            const string fename_Z = params_.slice_file_Z; 

            Data1D src_R;
            Data1D src_Z;

            load_1d_data(fename_R,src_R);
            load_1d_data(fename_Z,src_Z);

            GridData2D src_ne_2d0;
            load_2d_grid(fename, src_ne_2d0, src_R.data, src_Z.data);
            std::vector<std::vector<double>> src_ne_2d = grid_data_to_2d(src_ne_2d0);
            slice_2d_density(src_R.data, src_Z.data, src_ne_2d, cpu_R, cpu_Z, cpu_ne_2d);

        }




        // map_density_from_gfile(params_.gfile_path, host_rho, host_ne, cpu_R, cpu_Z, cpu_ne_2d, cpu_rho_2d, rmaxis, zmaxis, Bcenter, Rcenter, a);
        
        rmaxis = gdata.rmaxis;
        zmaxis = gdata.zmaxis;
        Rcenter = gdata.Rcenter;
        Bcenter = std::abs(gdata.Bcenter);
        a =  gdata.a;
        if (params_.R0 > 0) Rcenter = params_.R0;
        if (params_.Bt0 > 0) Bcenter = params_.Bt0;
        if (params_.a > 0) a = params_.a;
        

  
        Kokkos::View<Real**> rho_2d("rho_2d", nx, ny);
        Kokkos::View<Real_big**> theta_local("theta_local", nx, ny);
        auto rho_h = Kokkos::create_mirror_view(rho_2d);
        auto theta_local_h = Kokkos::create_mirror_view(theta_local);

        for (int i = 0; i < nx; ++i) {
            for (int j = 0; j < ny; ++j) {
                double dR = cpu_R[i] - rmaxis;
                double dZ = cpu_Z[j] - zmaxis;
                double theta_val = std::atan2(dZ, dR);
                if (theta_val < 0.0) theta_val += 2.0 * pi;
                theta_local_h(i, j) = theta_val;
                rho_h(i, j) = cpu_rho_2d[i][j];
            }
        }
        Kokkos::deep_copy(rho_2d, rho_h);
        Kokkos::deep_copy(theta_local, theta_local_h);


        int turb_num = params_.turb_num;
        //turb_num = 60;

        int turb_num_tot = (params_.turb_rand == 1) ? (20 + turb_num) : turb_num;

        if(turb_mode == 2) turb_num_tot = 0;

        Kokkos::View<Real*> turb_rho_c("turb_rho_c", turb_num_tot);
        Kokkos::View<Real*> turb_delta_r("turb_delta_r", turb_num_tot);
        Kokkos::View<Real*> turb_m_mode("turb_m_mode", turb_num_tot);
        Kokkos::View<Real*> turb_kr("turb_kr", turb_num_tot);
        Kokkos::View<Real_big*> turb_fre("turb_fre", turb_num_tot);
        Kokkos::View<Real*> turb_phase("turb_phase", turb_num_tot);
        Kokkos::View<Real*> turb_delta_ne("turb_delta_ne", turb_num_tot);

        auto turb_rho_c_h = Kokkos::create_mirror_view(turb_rho_c);
        auto turb_delta_r_h = Kokkos::create_mirror_view(turb_delta_r);
        auto turb_m_mode_h = Kokkos::create_mirror_view(turb_m_mode);
        auto turb_kr_h = Kokkos::create_mirror_view(turb_kr);
        auto turb_fre_h = Kokkos::create_mirror_view(turb_fre);
        auto turb_phase_h = Kokkos::create_mirror_view(turb_phase);
        auto turb_delta_ne_h = Kokkos::create_mirror_view(turb_delta_ne);

        std::mt19937 gen(12345); 
        std::uniform_real_distribution<double> rand_phase(0.0, 2.0 * pi);
        std::uniform_real_distribution<double> rand_freq(10e3, 500e3);
        std::uniform_int_distribution<int> rand_m(params_.turb_rand_m_range[0], params_.turb_rand_m_range[1]);
        std::uniform_int_distribution<int> rand_kr(params_.turb_rand_kr_range[0], params_.turb_rand_kr_range[1]);
        //std::uniform_real_distribution<double> rand_kr(params_.turb_rand_kr_range[0], params_.turb_rand_kr_range[1]);
        std::uniform_real_distribution<double> rand_delta_r(0.2, 0.5);
        Real_big max_tur_f = 0;
        for (int ntu = 0; ntu < turb_num; ntu++) {
            turb_rho_c_h[ntu] = params_.turb_rho_c[ntu];
            turb_delta_r_h[ntu] = params_.turb_delta_r[ntu];
            turb_m_mode_h[ntu] = params_.turb_m_mode[ntu];
            turb_phase_h[ntu] = rand_phase(gen);
            turb_fre_h[ntu] = params_.turb_fre[ntu];
            turb_delta_ne_h[ntu] = params_.turb_delta_ne[ntu];
            turb_kr_h[ntu] = 0;
            if (turb_fre_h[ntu] > max_tur_f) max_tur_f = turb_fre_h[ntu];
        }




        /*turb_num_tot = turb_num;
        for (int ntu = 0; ntu < turb_num; ntu++) {
            turb_rho_c_h[ntu] = 0.65;
            turb_delta_r_h[ntu] = rand_delta_r(gen);
            turb_m_mode_h[ntu] = rand_m(gen);
            turb_phase_h[ntu] = rand_phase(gen);
            turb_fre_h[ntu] = 0;
            turb_delta_ne_h[ntu] = 0.005;
            turb_kr_h[ntu] = 1.0 * rand_kr(gen);
            //spectral_weight = std::exp(- std::pow((turb_m_mode_h[ntu] * L_theta) / (2.0 * rcc), 2.0) / 2.0);
            //turb_delta_ne_h[ntu]   = 0.005 * spectral_weight;
        }*/




        for (int ntu = turb_num; ntu < turb_num_tot; ntu++) {
            turb_rho_c_h[ntu] = params_.turb_rho_c[0];
            turb_delta_r_h[ntu] = rand_delta_r(gen);
            turb_m_mode_h[ntu] = rand_m(gen);
            turb_phase_h[ntu] = rand_phase(gen);
            turb_fre_h[ntu] = rand_freq(gen);
            turb_delta_ne_h[ntu] = params_.turb_rand_delta_ne;
            turb_kr_h[ntu] = rand_kr(gen);
        }

        double T_min = 0;
        double delta_t_slice = 0;
        double t_start_offset = 0;
        if (turb_num_tot > 0 && max_tur_f>0)
        {
            T_min = 1.0 / max_tur_f;
            delta_t_slice = T_min / slices_per_period;
            t_start_offset = slice_id_ * delta_t_slice;
            std::cout << ">>> [SLICE " << slice_id_ << "] Time Horizon Starts From: " 
                    << t_start_offset * 1e6 << " us." << std::endl;
        }
        else if(turb_mode == 2){
            delta_t_slice = params_.slice_file_dt/1000.0;
            t_start_offset = slice_id_ * delta_t_slice;
        }





        Kokkos::deep_copy(turb_rho_c, turb_rho_c_h);
        Kokkos::deep_copy(turb_delta_r, turb_delta_r_h);
        Kokkos::deep_copy(turb_m_mode, turb_m_mode_h);
        Kokkos::deep_copy(turb_fre, turb_fre_h);
        Kokkos::deep_copy(turb_phase, turb_phase_h);
        Kokkos::deep_copy(turb_delta_ne, turb_delta_ne_h);
        Kokkos::deep_copy(turb_kr, turb_kr_h);


        FDTDConfig FDTD_cfg;
        FDTD_cfg.nx = nx; FDTD_cfg.ny = ny; FDTD_cfg.npml = params_.pml_cells;
        FDTD_cfg.dx = dx; FDTD_cfg.dy = dy; FDTD_cfg.dt = dt; FDTD_cfg.vc = vc; FDTD_cfg.f = f;

        Kokkos::View<Real_big**> ne_2d("ne_2d", nx, ny);
        Kokkos::View<int**> is_metal("is_metal", nx, ny);
        Kokkos::View<Real_big**> omega_ce_2D("omega_ce_2D", nx, ny);
        Kokkos::View<Real_big**> omega_pe_2D("omega_pe_2D", nx, ny);
        auto ne_2d_h = Kokkos::create_mirror_view(ne_2d);
        auto is_metal_h = Kokkos::create_mirror_view(is_metal);
        auto omega_ce_2D_h = Kokkos::create_mirror_view(omega_ce_2D);
        auto omega_pe_2D_h = Kokkos::create_mirror_view(omega_pe_2D);
        int npml = FDTD_cfg.npml;

        Kokkos::deep_copy(is_metal_h, 0);

        int VacuumCalibration = params_.VacuumCalibration;
        
        double f_start = f;
        double f_end =0;
        double T_sweep = 0;
        double chirp_rate = 0;
        if (sweep_req==1)
        {
            f_start = params_.f_start;
            f_end   = params_.f_end;
            T_sweep = params_.T_sweep;
            chirp_rate = (f_end - f_start) / T_sweep;

        }
        else{
             chirp_rate = 0;
        }

        double Rinsert = params_.R_metal;
        int Ri = static_cast<int>((Rinsert-Rmin)/dx);

        for (int i = 2; i < nx - 2; i++) {
            for (int j = 0; j < ny - 1; j++) {

                if (VacuumCalibration == 1 && sweep_req==1)
                {
                    cpu_ne_2d_tmp[i][j] = 0;
                    is_metal_h(npml,j) = 1;
                    is_metal_h(npml+1,j) = 1;
                    is_metal_h(npml+2,j) = 1;
                }
                else{
                    cpu_ne_2d_tmp[i][j] = 0.0625 * cpu_ne_2d[i-2][j] + 0.25 * cpu_ne_2d[i-1][j] + 0.375 * cpu_ne_2d[i][j] + 0.25 * cpu_ne_2d[i+1][j] + 0.0625 * cpu_ne_2d[i+2][j];
                    //cpu_ne_2d_tmp[i][j] = 0;


                    //is_metal_h(Ri-2,j) = 1;
                    //is_metal_h(Ri-1,j) = 1;
                    //is_metal_h(Ri,j) = 1;

                    //if (i<= Ri + 10) cpu_ne_2d_tmp[i][j] = 0;

                }

                if (Rinsert>Rmin)
                {
                    is_metal_h(Ri,j) = 1;
                    is_metal_h(Ri+1,j) = 1;
                    is_metal_h(Ri+2,j) = 1;
                    cpu_ne_2d_tmp[Ri][j] = 0;
                    cpu_ne_2d_tmp[Ri+1][j] = 0;
                    cpu_ne_2d_tmp[Ri+2][j] = 0;

                }

                //cpu_ne_2d_tmp[i][j] = 0;




                
            }
        }

       
        for (int i = 0; i < nx; i++) {
            double R = Rmin + i * dx;
            double Bt = Bcenter * Rcenter / R;
            double omega_ce_val = qe * Bt / me;
            for (int j = 0; j < ny; j++) {
                double ne_val = cpu_ne_2d_tmp[i][j];
                if (ne_val >= 0) {
                    double profile_y = 1.0;
                    if (j < npml || j >= ny - npml || i < npml || i >= nx - npml) profile_y = 0.0;
                    ne_val = ne_val * profile_y;
                    ne_2d_h(i, j) = ne_val;
                    omega_pe_2D_h(i, j) = ne_val * qe * qe / (eps0 * me);
                    omega_ce_2D_h(i, j) = omega_ce_val;
                }
            }
        }

        const auto& p=params_;

        AntennaConfig ant_cfg{};

        Kokkos::View<int**> receive_idx("receive_idx",receive_ants_num,2);
        Kokkos::View<Real**> receive_ey("receive_ey",receive_ants_num,nsteps_per_slice);
        Kokkos::View<int*> src_i_rece("src_i_rece",receive_ants_num);
        auto receive_idx_h=Kokkos::create_mirror_view(receive_idx);
        auto src_i_rece_h=Kokkos::create_mirror_view(src_i_rece);
        auto M=Kokkos::create_mirror(is_metal);
        auto H=Kokkos::create_mirror(is_metal);
        for(int i=0;i<nx;i++)for(int j=0;j<ny;j++){
            H(i,j)=is_metal_h(i,j) || (i+1<nx && is_metal_h(i+1,j)) ||
                (j+1<ny && is_metal_h(i,j+1)) || (i+1<nx && j+1<ny && is_metal_h(i+1,j+1));
        }
        std::vector<std::array<float,4>> weights(1);
        scheme_b::OBoundary ob;
        const scheme_b::Profile shape(p.tx_profile);
        auto cells=[&](double length){
            if(!(length>=dx/2 && length<=std::max(nx,ny)*dx))
                throw std::runtime_error("Antenna dimension outside grid or unresolved");
            return int(std::lround(length/dx));
        };
        if(p.rx_margin>p.tx_wall) throw std::runtime_error("RX averaging margin exceeds wall");
        int margin=int(std::lround(p.rx_margin/dx));
        for(int a=-1;a<receive_ants_num;++a){
            bool tx=a<0;
            double R=tx?p.antenna_launch_R:p.antenna_rx_R[a];
            double Z=tx?p.antenna_launch_Z:p.antenna_rx_Z[a];
            if(R<Rmin || R>=Rmax || Z<Zmin || Z>=Zmax)
                throw std::runtime_error("Antenna position outside domain");
            const double horn_length = tx ? p.antenna_horn_length : p.antenna_rx_horn_length;
            scheme_b::Guide g{int(nx*(R-Rmin)/(Rmax-Rmin)),int(ny*(Z-Zmin)/(Zmax-Zmin)),
                nx-npml-p.tx_offset,cells(p.tx_width/2),
                cells(p.tx_wall),cells(horn_length),
                cells(p.bend_lead),cells(p.bend_length),p.flare_step,p.bend_step,
                tx?p.antenna_launch_angle:p.antenna_rx_angle[a],
                tx?p.antenna_horn_angle:p.antenna_rx_horn_angle,p.tx_ratio};
            if(std::abs(g.angle)>=90 || g.flare<0 || g.flare>=90 || g.port<=g.cx ||
               g.cx<=npml || g.half*g.ratio<1 || g.flareStep>nx || g.bendStep>nx ||
               margin>g.wall)
                throw std::runtime_error("Invalid angle, opening, port or discretization");
            int center=g.cy;
            bool straight=p.mode=="X" && g.angle==0 && g.ratio==1 && shape.y.size()==2;
            scheme_b::Table nodes;
            auto rows=straight?scheme_b::straightReceiver(g,nx,ny,npml,horn_length/dx,nodes):
                scheme_b::generate(g,nx,center,shape.y.size()==2?nullptr:&shape,&ob);
            for(const auto& [index,row]:rows){
                auto [i,j]=index;
                if(i<npml || i>=nx || j<npml || j>=ny-npml || H(i,j))
                    throw std::runtime_error("Antenna "+std::to_string(a)+" out of bounds or overlapping at "+
                        std::to_string(i)+","+std::to_string(j));
                auto [v,b,t,l,r]=row;
                if(!v){H(i,j)=1;continue;}
                double eff=std::max(v,(b+t+l+r)/p.cut_limit);
                if(weights.size()>size_t(std::numeric_limits<int>::max()>>4))
                    throw std::runtime_error("Too many cut cells for packed mask");
                H(i,j)=int(weights.size())<<4;
                weights.push_back({float(b/eff),float(t/eff),float(l/eff),float(r/eff)});
            }
            for(const auto& entry:nodes)is_metal_h(entry.first.first,entry.first.second)=1;
            int lo=center-g.half,hi=center+g.half;
            if(lo<=npml || hi>=ny-npml) throw std::runtime_error("Feed outside interior");
            for(int j=lo-1;j<=hi;++j)
                if(bool(H(g.port,j)&1)!=(j<lo || j>=hi)) throw std::runtime_error("Blocked or missing port");
            if(tx)ant_cfg={g.port,lo,hi};
            else{
                receive_idx_h(a,0)=lo-margin;
                receive_idx_h(a,1)=hi+margin;
                src_i_rece_h(a)=g.port;
            }
            cout<<(tx?"TX":"RX")<<" id="<<a<<" R="<<R<<" Z="<<Z<<" angle="<<g.angle
                <<" throat="<<g.cx<<","<<g.cy<<" feed="<<g.port<<","<<center
                <<" width="<<2*g.half<<" wall="<<g.wall<<" horn="<<g.length<<" half_angle_deg="<<g.flare<<endl;
        }
        Kokkos::deep_copy(receive_idx,receive_idx_h);
        Kokkos::deep_copy(src_i_rece,src_i_rece_h);
        // Samimi Jx and Jy share the projected Ez node. Use actual metal
        // intersections at integer nodes, independent of the Hz cell mask.
        if(p.mode=="X"){
            for(const auto& entry:ob.metal){
                const auto [i,j]=entry.first;
                if(i>=0 && i<nx && j>=0 && j<ny) is_metal_h(i,j)=1;
            }
        }
        if(p.mode=="O"){
            auto gradients=ob.finish(is_metal_h,nx,ny,p.cut_limit);
            weights.resize(1);
            Kokkos::deep_copy(M,is_metal_h);
            for(auto& [idx,w]:gradients){
                auto [i,j]=idx;
                if(weights.size()>size_t(std::numeric_limits<int>::max()>>4))
                    throw std::runtime_error("Too many O cut edges");
                M(i,j)|=int(weights.size())<<4;
                weights.push_back({w[0],w[1],0,0});
            }
            const int port=ant_cfg.src_i_inj;
            for(int j=ant_cfg.local_src_y_down;j<=ant_cfg.local_src_y_up;j++){
                bool wall=j==ant_cfg.local_src_y_down||j==ant_cfg.local_src_y_up;
                if(bool(is_metal_h(port,j))!=wall)throw std::runtime_error("O port PEC mismatch");
            }
        }
        Kokkos::View<float*[4]> cut("cut",weights.size());
        auto ch=Kokkos::create_mirror_view(cut);
        for(size_t i=0;i<weights.size();++i)for(int k=0;k<4;++k)ch(i,k)=weights[i][k];
        cout<<"Conformal cells: "<<weights.size()-1<<endl;
        if(p.mode=="X")for(int i=0;i<nx;i++)for(int j=0;j<ny;j++){
            // A shared edge is closed if either cell has no air along it.
            // The cut table stores bottom, top, left, right open lengths / area.
            auto closed=[&](int cell,int side) {
                const int k=cell>>4;
                return (cell&1) || (k && weights[k][side]==0.f);
            };
            const bool ex0=closed(H(i,j),0) || (j && closed(H(i,j-1),1));
            const bool ey0=closed(H(i,j),2) || (i && closed(H(i-1,j),3));
            M(i,j)=H(i,j)+2*ex0+4*ey0+8*is_metal_h(i,j);
        }
        Kokkos::deep_copy(cut,ch);
        // O uses nodal PEC bits and positive-edge gradient indices.
        const int span=ant_cfg.local_src_y_up-ant_cfg.local_src_y_down;
        Kokkos::View<Real*> mode_profile("mode_profile",span+1);
        if(p.mode=="X") {
            Kokkos::deep_copy(is_metal,M);
        } else {
            auto mp=Kokkos::create_mirror_view(mode_profile);
            for(int t=0;t<=span;++t)mp(t)=static_cast<Real>(std::sin(pi*t/span));
            Kokkos::deep_copy(mode_profile,mp);
            Kokkos::deep_copy(is_metal,M);
        }
        Kokkos::deep_copy(omega_pe_2D, omega_pe_2D_h);
        Kokkos::deep_copy(omega_ce_2D, omega_ce_2D_h);
        Kokkos::deep_copy(ne_2d, ne_2d_h);

        Kokkos::View<Real_big**> ne_base_2d("ne_base_2d", nx, ny);
        Kokkos::deep_copy(ne_base_2d, ne_2d_h);


        Kokkos::View<Real**> ex("ex", nx, ny);
        Kokkos::View<Real_big**> ey("ey", nx, ny);
        Kokkos::View<Real**> jx("jx", nx, ny), jy("jy", nx, ny);
        Kokkos::View<Real_big**> dz("dz", nx, ny);
        Kokkos::View<Real**> hz("hz", nx, ny);
        Kokkos::View<Real**> hx("hx", nx, ny), hy("hy", nx, ny);
        Kokkos::View<Real_big**> sx("sx", nx, ny), sx1("sx1", nx, ny), sx2("sx2", nx, ny);
        Kokkos::View<Real_big**> split_x("split_x",nx,ny), split_y("split_y",nx,ny);
        
        Kokkos::View<Real_big*> gi2("gi2", nx), gi3("gi3", nx), fi1("fi1", nx), fi2("fi2", nx), fi3("fi3", nx);
        Kokkos::View<Real_big*> gj2("gj2", ny), gj3("gj3", ny), fj1("fj1", ny), fj2("fj2", ny), fj3("fj3", ny);
        auto gi2_h = Kokkos::create_mirror_view(gi2); auto gi3_h = Kokkos::create_mirror_view(gi3);
        auto fi1_h = Kokkos::create_mirror_view(fi1); auto fi2_h = Kokkos::create_mirror_view(fi2); auto fi3_h = Kokkos::create_mirror_view(fi3);
        auto gj2_h = Kokkos::create_mirror_view(gj2); auto gj3_h = Kokkos::create_mirror_view(gj3);
        auto fj1_h = Kokkos::create_mirror_view(fj1); auto fj2_h = Kokkos::create_mirror_view(fj2); auto fj3_h = Kokkos::create_mirror_view(fj3);

        for (int i = 0; i < nx; i++) { gi2_h(i) = 1.0; gi3_h(i) = 1.0; fi1_h(i) = 0.0; fi2_h(i) = 1.0; fi3_h(i) = 1.0; }
        for (int j = 0; j < ny; j++) { gj2_h(j) = 1.0; gj3_h(j) = 1.0; fj1_h(j) = 0.0; fj2_h(j) = 1.0; fj3_h(j) = 1.0; }

        // Matched cubic profiles, sampled on integer E and half-integer H sites.
        // q = sigma*dt/(2*epsilon0), qmax=0.8 at Courant number 0.5.
        if (npml<0 || 2*npml+4>=std::min(nx,ny))
            throw std::runtime_error("Invalid PML thickness");
        const double qmax=1.6*coeff_EH;
        for(int k=0;k<npml;++k){
            double q=qmax*std::pow((npml-k)/double(npml),3);
            double r=qmax*std::pow((npml-k-0.5)/double(npml),3);
            for(int i:{k,nx-1-k}){gi2_h(i)=1./(1.+q);gi3_h(i)=(1.-q)/(1.+q);}
            for(int j:{k,ny-1-k}){gj2_h(j)=1./(1.+q);gj3_h(j)=(1.-q)/(1.+q);}
            for(int i:{k,nx-2-k}){fi2_h(i)=1./(1.+r);fi3_h(i)=(1.-r)/(1.+r);}
            for(int j:{k,ny-2-k}){fj2_h(j)=1./(1.+r);fj3_h(j)=(1.-r)/(1.+r);}
        }
        Kokkos::deep_copy(gi2, gi2_h); Kokkos::deep_copy(gi3, gi3_h);
        Kokkos::deep_copy(fi1, fi1_h); Kokkos::deep_copy(fi2, fi2_h); Kokkos::deep_copy(fi3, fi3_h);
        Kokkos::deep_copy(gj2, gj2_h); Kokkos::deep_copy(gj3, gj3_h);
        Kokkos::deep_copy(fj1, fj1_h); Kokkos::deep_copy(fj2, fj2_h); Kokkos::deep_copy(fj3, fj3_h);


        double shear_beta = 0.0;


        

        if (turb_num<1 && turb_mode!=2) turb_mode = 0;
        

        if (turb_num_tot > 0 && turb_mode ==1) {
            
            double t_slice = t_start_offset; 

            Kokkos::parallel_for("Analytical_Turbulence_Background_Setup", 
                Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {nx, ny}),
                KOKKOS_LAMBDA(const int i, const int j) {
                    Real rho_local = rho_2d(i, j);
                    Real_big total_fluctuation = 0.0;
                    
                    for (int ntu = 0; ntu < turb_num_tot; ntu++) {
                        Real_big envelope = 1.0;
                        Real_big r_diff = static_cast<Real_big>(rho_local - turb_rho_c(ntu));
                        Real_big turb_delta_ri = static_cast<Real_big>(turb_delta_r(ntu)) * static_cast<Real_big>(turb_delta_r(ntu));
                        if (ntu < turb_num) envelope = Kokkos::exp(-(r_diff * r_diff) / (turb_delta_ri));
                        if (envelope > 1e-4) {
                            Real_big theta_sheared = theta_local(i, j) - shear_beta * (r_diff * r_diff);

                            Real_big angle = turb_kr(ntu) * r_diff + static_cast<Real_big>(turb_m_mode(ntu)) * theta_sheared - 2.0 * pi * turb_fre(ntu) * t_slice + turb_phase(ntu);
                            total_fluctuation += static_cast<Real_big>(turb_delta_ne(ntu)) * envelope * Kokkos::cos(angle);
                        }
                    }
                    Real_big total_ne = ne_base_2d(i, j) * (1.0 + total_fluctuation);
                    if (total_ne < 0.0) total_ne = 0.0;
                    ne_2d(i, j) = total_ne;
                    omega_pe_2D(i, j) = total_ne * qe * qe / (eps0 * me);
                }
            );
        }



        int nsteps = nsteps_per_slice;
        int current_frame = 0;
        int total_saved_frames = 0; hid_t file_id;  hid_t dset_E; hid_t dset_ne_2d;


        int output_interval = params_.output_interval;
        if (output_interval > 0 && turb_mode ==0){

            total_saved_frames = nsteps / output_interval;
            file_id = H5Fcreate("ffw2d_evolution.h5", H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
            dset_E = DataSaverReal::create_time_evolve_2d(file_id, "Edis", total_saved_frames, nx, ny, 5);
            dset_ne_2d = DataSaverReal::create_time_evolve_2d(file_id, "ne_2d", total_saved_frames, nx, ny, 5);
            std::vector<int> evo(2, 0);
            evo[0] = output_interval; evo[1] = nsteps;
            DataSaver::save_1d("evo.dat", evo);

        }


        cout<<"a = "<<a<<" m "<<endl;
		cout<<"Rmin = "<<Rmin<<" m, Rmax = "<<Rmax<<" m"<<endl;
		cout<<"Zmin = "<<Zmin<<" m, Zmax = "<<Zmax<<" m"<<endl;
		cout<<"Rcenter = "<<Rcenter<<" m, Bcenter = "<<Bcenter<<" T"<<endl;
		cout<<"Rmaxis = "<<rmaxis<<" m, Zmaxis = "<<zmaxis<<" m"<<endl;
		cout<<"nx = "<<nx<<", ny = "<<ny<<", dx = "<< dx*1000 <<" mm, dy = "<<dy*1000<<" mm"<<endl;
		cout<<"dt = "<<dt*1e9 <<" ns, "<<"dtfactor = "<< dx/2/c/dt<<endl;
		cout<<"**************************************************************"<<endl;
		cout<<"**************************************************************"<<endl;

        std::vector<double> save_grfile(8, 0);
        save_grfile[0] = Rmin; save_grfile[1] = rmaxis;
        save_grfile[2] = Rcenter; save_grfile[3] = Bcenter;
        save_grfile[4] = (npml+3)*dx;save_grfile[5] = f_start;
        save_grfile[6] = f_end; save_grfile[7] = T_sweep;


        





        Kokkos::Timer timer;

        double rc = 0.24;
        //double Lt = 7.0/100.0;
        double vtheta = 3.0e8/20.0;



        for (int n = 0; n < nsteps_per_slice; n++) {

            double At = 0.5 * (1-cos(2*3.14*n/nsteps_per_slice));

            double t = t_start_offset + n * dt; 
            //double signal = 10.0 * sin(2.0 * pi * f * t);
            double freqf = f_start + 0.5 * chirp_rate * t;
            double source_phase = 2.0 * pi * freqf * t;
            double signal = 10.0 * sin(source_phase);



            if(turb_mode==0 && turb_num_tot > 0)
            {

                Kokkos::parallel_for("Analytical_Turbulence_Overlay", Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {nx, ny}),
					KOKKOS_LAMBDA(const int i, const int j) {
						Real rho_local = rho_2d(i, j);
						Real_big total_fluctuation = 0.0;

						for (int ntu = 0; ntu < turb_num_tot; ntu++) {
							Real_big r_diff = static_cast<Real_big>(rho_local - turb_rho_c(ntu));
							Real_big envelope = 1.0;
                            //double deltaY = theta_local(i, j) * rc;
                            //if (theta_local(i, j) > 3.14) deltaY = (theta_local(i, j)-3.1415926*2.0) * rc;
                            Real_big turb_delta_ri = static_cast<Real_big>(turb_delta_r(ntu)) * static_cast<Real_big>(turb_delta_r(ntu));
							if (ntu < turb_num) envelope = Kokkos::exp(-(r_diff * r_diff) / (turb_delta_ri));
                            //envelope = Kokkos::exp(-turb_m_mode(ntu)*turb_m_mode(ntu)*Lt*Lt/8.0/rc/rc) * Kokkos::exp(-(r_diff * r_diff) / (turb_delta_r(ntu) * turb_delta_r(ntu)));
							if (envelope > 1e-4) {

                                double omega_theta =  turb_m_mode(ntu)*vtheta/rc;   //vtheta = 2*np.pi*f*rc/m

								Real_big theta_sheared = theta_local(i, j) - shear_beta * (r_diff * r_diff);
                                //double angle =  turb_kr(ntu) *r_diff+turb_m_mode(ntu) * theta_sheared - omega_theta * t + turb_phase(ntu);
								Real_big angle = turb_kr(ntu) *r_diff + static_cast<Real_big>(turb_m_mode(ntu)) * theta_sheared - 2.0 * pi * turb_fre(ntu) * t + turb_phase(ntu);
								total_fluctuation += static_cast<Real_big>(turb_delta_ne(ntu)) * envelope * Kokkos::cos(angle);
							}
						}
						Real_big total_ne = ne_base_2d(i, j) * (1.0 + total_fluctuation);
						if (total_ne < 0.0) total_ne = 0.0;
						ne_2d(i, j) = total_ne;
						Real_big omega_pe_val = total_ne * qe * qe / (eps0 * me);
						omega_pe_2D(i, j) = omega_pe_val;
					}
				);

            } 



            if (params_.mode == "O") {
                Run_O_Mode_Iteration(FDTD_cfg, ant_cfg, receive_ants_num, ne_2d, is_metal, cut, receive_idx, src_i_rece, receive_ey, ey, omega_pe_2D, n, signal, coeff_EH, dz, hx, hy, sx, sx1, sx2, split_x, split_y, mode_profile, gi2, gi3, gj2, gj3, fi1, fi2, fi3, fj1, fj2, fj3);
            } else if (params_.mode == "X") {
                Run_X_Mode_Iteration(FDTD_cfg, ant_cfg, receive_ants_num, ne_2d, is_metal, cut, receive_idx, src_i_rece, receive_ey, ey, omega_ce_2D, n, signal, coeff_EH, ex, jx, jy, hz, gi2, gi3, gj2, gj3, fi1, fi2, fi3, fj1, fj2, fj3, split_x, split_y);
            }

            if (n % 20000 == 0) {
                std::cout << "[Slice " << slice_id_ <<" / "<<total_slices_<< "] step=" << n << " / " << nsteps_per_slice 
                          << " real_time=" << t * 1e6 << " us | Elapsed: " << timer.seconds() << " s" << std::endl;
            }

            if (output_interval > 0 && turb_mode ==0 && n % output_interval ==0)
            {
                DataSaverReal::write_to_frame(dset_E, ey, current_frame);
                DataSaverReal::write_to_frame(dset_ne_2d, ne_2d, current_frame);
                current_frame++;
            }


        }

        Kokkos::fence();
        if (output_interval > 0 && turb_mode ==0)
        {
            H5Dclose(dset_E);
		    H5Dclose(dset_ne_2d);
        }

        auto receive_ey_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), receive_ey);



		std::vector<double> time(nsteps_per_slice, 0.0);
		std::vector<std::vector<double>> I_raw(receive_ants_num, std::vector<double>(nsteps_per_slice, 0.0));		
		std::vector<std::vector<double>> Q_raw(receive_ants_num, std::vector<double>(nsteps_per_slice, 0.0));	
		for (int n = 0; n < nsteps_per_slice; n++){
			double t = t_start_offset + n * dt; 
            double freqf = f_start  + 0.5 * chirp_rate * t ;
            double phase = 2.0 * pi * freqf * t;
			time[n] = t*1e9;
			for(int nant=0; nant<receive_ants_num; nant++){
                double rx_signal = static_cast<double>(receive_ey_host(nant, n));
				//double rx_signal = receive_ey_host(nant, n);
				I_raw[nant][n] = rx_signal * std::cos(phase);
				Q_raw[nant][n] = rx_signal * std::sin(phase);
			}
			
		}
        std::vector<double> time_slice(total_slices_, 0.0);
        for (int n = 0; n < total_slices_; n++){
            time_slice[n] = delta_t_slice * n;
        }
        




        std::string IQ_Ifilename = "IQ_Isig_" + std::to_string(slice_id_) + ".dat";
        std::string IQ_Qfilename = "IQ_Qsig_" + std::to_string(slice_id_) + ".dat";

        if(turb_mode == 0 || sweep_req == 1) 
        {
            IQ_Ifilename = "IQ_Isig.dat"; 
            IQ_Qfilename = "IQ_Qsig.dat"; 
        }
        if (VacuumCalibration == 1)
        {
            IQ_Ifilename = "IQ_Isig_vacuum.dat"; 
            IQ_Qfilename = "IQ_Qsig_vacuum.dat"; 
        }
        


        DataSaver::save_2d(IQ_Ifilename, I_raw);
		DataSaver::save_2d(IQ_Qfilename, Q_raw);
        if (t_start_offset == 0) 
        {
            DataSaver::save_1d("time.dat", time);
            auto E_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ey);
            auto ne_2d_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ne_2d);
            auto ne_base_2d_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ne_base_2d);

            if (params_.mode == "O"){
                auto hx_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), hx);
                auto hy_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), hy);
                DataSaver::save_2d("Hxdis.dat", hx_host);
                DataSaver::save_2d("Hydis.dat", hy_host);
            }else if (params_.mode == "X") {
                auto ex_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ex);
                auto hz_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), hz);
                DataSaver::save_2d("Exdis.dat", ex_host);
                DataSaver::save_2d("Eydis.dat", E_host);
                DataSaver::save_2d("Hzdis.dat", hz_host);
            }



            DataSaver::save_2d("Edis.dat", E_host);
            DataSaver::save_2d("receive_E.dat", receive_ey_host);
            DataSaver::save_2d("antenna_geo.dat", is_metal_h);
            DataSaver::save_2d("rho_2d.dat", cpu_rho_2d);
            DataSaver::save_1d("R.dat", cpu_R);
            DataSaver::save_1d("Z.dat", cpu_Z);


            if (VacuumCalibration == 0 || sweep_req ==0)
            {
                DataSaver::save_2d("ne_2d.dat", ne_2d_host);
                DataSaver::save_2d("ne_2d_0.dat", ne_base_2d_host);
            }
            
            
            DataSaver::save_1d("time_slice.dat", time_slice);
            DataSaver::save_1d("gr.dat", save_grfile);
            
            
            
            



            //IQ_Ifilename = "IQ_Isig.dat"; 
            //IQ_Qfilename = "IQ_Qsig.dat"; 

            //DataSaver::save_2d(IQ_Ifilename, I_raw);
            //DataSaver::save_2d(IQ_Qfilename, Q_raw);



        }
        







        std::cout << ">>> [SLICE " << slice_id_ << "] Finished."  << std::endl;
    }

private:
    InputParameters params_;
    int total_slices_;
    int slice_id_;
    int slices_per_period;
};

#endif