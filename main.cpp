#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <algorithm>
#include <cstdlib>
#include <thread>
#include <Kokkos_Core.hpp>
#include "SliceSimulator.hpp"

#if defined(USE_MPI)
#include <mpi.h>
#endif

using namespace std;
const string FFW2D_Version = "1.0.0";

int main(int argc, char* argv[])
{
    int rank = 0, size = 1;
    int local_size = 1;
#if defined(USE_MPI) || defined(USE_GPU)
    int local_rank = 0;
#endif

#if defined(USE_MPI)
    // 1) 必须先 MPI_Init，再 Kokkos::initialize
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // 节点内局部 rank（跨节点时 rank % gpu_count 会错乱）
    {
        MPI_Comm node_comm;
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                            MPI_INFO_NULL, &node_comm);
        MPI_Comm_rank(node_comm, &local_rank);
        MPI_Comm_size(node_comm, &local_size);
        MPI_Comm_free(&node_comm);
    }
#endif

#if defined(USE_GPU)
    // 2) 只在 GPU 后端编译时绑定设备；CPU 构建完全不碰 CUDA
    {
        int gpu_count = 0;
        cudaGetDeviceCount(&gpu_count);
        if (gpu_count <= 0) {
            std::cerr << "Rank " << rank << ": no CUDA device visible" << std::endl;
#if defined(USE_MPI)
            MPI_Abort(MPI_COMM_WORLD, 1);
#else
            return 1;
#endif
        }
        cudaSetDevice(local_rank % gpu_count);
    }
#endif

    // 3) CPU 多 rank：默认每 rank 线程数 = 每节点核数 / 每节点 rank 数，可用环境变量覆盖
#ifndef _WIN32
    if (!std::getenv("OMP_NUM_THREADS")) {
        int cores = static_cast<int>(std::thread::hardware_concurrency());
        int nthreads = std::max(1, cores / local_size);
        setenv("OMP_NUM_THREADS", std::to_string(nthreads).c_str(), 1);
    }
#endif

    Kokkos::initialize(argc, argv);
    {
        cout << "------------ FFW2D " << FFW2D_Version << " ------------" << endl;
        if (rank == 0) {
#if defined(USE_MPI)
            cout << "MPI ranks: " << size
                 << " (per node: " << local_size << ") | ";
#endif
            Kokkos::DefaultExecutionSpace exec;
            cout << "exec space: " << Kokkos::DefaultExecutionSpace::name()
                 << " | concurrency: " << exec.concurrency()
                 << endl;
        }

        std::string input_file = "ffw2d_input.dat";
        if (argc >= 2) input_file = argv[1];
        else if (std::ifstream("input_ffw2d.dat")) input_file = "input_ffw2d.dat";

        // 所有 rank 读同一文件；Allreduce 保证要么全部成功、要么全部一起退出
        InputParameters params;
        int ok = read_input_file(input_file, params) ? 1 : 0;
        int ok_all = ok;
#if defined(USE_MPI)
        MPI_Allreduce(&ok, &ok_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#endif
        if (!ok_all) {
            Kokkos::finalize();
#if defined(USE_MPI)
            int finalized = 0;
            MPI_Finalized(&finalized);
            if (!finalized) MPI_Finalize();
#endif
            return -1;
        }

        if (rank == 0) {
            const double ref = params.sweep == 1 ? (params.f_start + params.f_end)/2 : params.freq_hz;
            cout << "[antenna] input=" << input_file << " mode=" << params.mode
                 << " antenna_scale_mode=" << params.antenna_scale_mode
                 << " geometry=independent_horns tx_ratio=" << params.tx_ratio << " rx_ratio=" << params.tx_ratio
                 << " tx_profile_points=" << params.tx_profile.size()
                 << " TX_half_angle_deg=" << params.antenna_horn_angle
                 << " f_ref_Hz=" << ref << " TX_width_m=" << params.tx_width
                 << " TX_horn_m=" << params.antenna_horn_length
                 << " RX_width_m=" << params.tx_width
                 << " RX_horn_m=" << params.antenna_rx_horn_length
                 << " RX_half_angle_deg=" << params.antenna_rx_horn_angle << endl;
        }

        int turb_mode = params.turb_mode;
        int slices_per_period = params.turb_slice;
        int total_periods = params.turb_period;
        int total_slices = slices_per_period * total_periods;

        if (turb_mode == 2) { total_periods = 1; total_slices = slices_per_period; params.turb_num = 0;}
        if (turb_mode == 0) {
            total_slices = 1;
        } else if (rank == 0) {
            cout << ">>> [SIM PLAN] Total Cycles: " << total_periods
                 << " | Slices Per Cycle: " << slices_per_period
                 << " | Total Independent Slices: " << total_slices << endl;
        }

        std::vector<double> Basic_Par(4, 0.0);
        Basic_Par[0] = params.freq_hz; Basic_Par[1] = total_slices;
        Basic_Par[2] = params.nsteps;  Basic_Par[3] = params.rx_num;
        if (rank == 0) DataSaver::save_1d("Basic_Par.dat", Basic_Par);
#if defined(USE_MPI)
        MPI_Barrier(MPI_COMM_WORLD);
#endif

        Kokkos::Timer timer;
        for (int s_id = rank; s_id < total_slices; s_id += size) {
            SliceSimulator simulator(params, total_slices, s_id, slices_per_period);
            simulator.run();
            Kokkos::fence();   // 等待异步 kernel 完成，再做文件写出/下一次
        }

        double total_time = timer.seconds();
        if (rank == 0) {
            cout << "\n=========================================" << endl;
            cout << "FFW2D Loop Simulation Finished!" << endl;
            cout << "Total computation time: " << total_time << " seconds." << endl;
            cout << "=========================================\n" << endl;
        }
        // 不要在这里 MPI_Finalize()
    }
    Kokkos::finalize();          // 必须先 finalize Kokkos，再 finalize MPI
#if defined(USE_MPI)
    {
        int finalized = 0;
        MPI_Finalized(&finalized);
        if (!finalized) MPI_Finalize();
    }
#endif

    if (rank == 0)
        cout << ">>> All slices completed. Use Python/Post-processing to concatenate data." << endl;
    return 0;
}