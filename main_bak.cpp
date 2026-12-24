#include <iostream>
#include <string>
#include <Kokkos_Core.hpp>
#include "SliceSimulator.hpp"
#include <mpi.h>



using namespace std;
const string FFW2D_Version = "1.0.0";






int main(int argc, char* argv[])

{

    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int gpu_count = 0;
    cudaGetDeviceCount(&gpu_count);
    int device_id = rank % gpu_count;
    cudaSetDevice(device_id);


    cout << "------------ FFW2D " << FFW2D_Version << " ------------" << endl;
    
    Kokkos::initialize(argc, argv);
    {



        if (Kokkos::is_initialized()) {
			
			if (std::string(Kokkos::DefaultExecutionSpace::name()) == "OpenMP") {
				int num_threads = Kokkos::DefaultHostExecutionSpace::impl_max_hardware_threads();
				std::cout << "========= Runing on CPU =========" << std::endl;
				std::cout << "Running on Execution Space: " << Kokkos::DefaultExecutionSpace::name() << std::endl;
				std::cout << "Number of OpenMP Threads (Cores) Used: " << num_threads << std::endl;
				std::cout << "===========================================" << std::endl;
			} else {
				std::cout << "========= Runing on GPU =========" << std::endl;
				std::cout << "Current execution space is : " 
						  << Kokkos::DefaultExecutionSpace::name() << std::endl;
				std::cout << "===========================================" << std::endl;
			}
			
        }








        std::string input_file = "ffw2d_input.dat";
        if (argc >= 2) {
            input_file = argv[1];
        }
        
        InputParameters params;
        if (!read_input_file(input_file, params)) {
            Kokkos::finalize();
            return -1;
        }






		int turb_mode = params.turb_mode;
		//int turb_num = params.turb_num;

        int slices_per_period = params.turb_slice;
        int total_periods = params.turb_period;
        int total_slices = slices_per_period * total_periods;




        // --------------------------------------------------------------
        // one node
        // --------------------------------------------------------------
		
        if (turb_mode == 2) {
            //turb_num = 2;
            total_periods = 1;
            total_slices = slices_per_period;
        }

		if(turb_mode==0)
		{
			total_slices = 1;

		} 
		else{
			cout << ">>> [SIM PLAN] Total Cycles: " << total_periods 
				<< " | Slices Per Cycle: " << slices_per_period 
				<< " | Total Independent Slices: " << total_slices << endl;
		}
		std::vector<double> Basic_Par(4, 0.0);
		Basic_Par[0] = params.freq_hz;Basic_Par[1] = total_slices;Basic_Par[2] = params.nsteps;Basic_Par[3] = params.rx_num;
		DataSaver::save_1d("Basic_Par.dat", Basic_Par);

		Kokkos::Timer timer;

        // for (int s_id = 0; s_id < total_slices; s_id++) {
        //     SliceSimulator simulator(params, total_slices, s_id,slices_per_period);
        //     simulator.run();
        // }

        for (int s_id = rank; s_id < total_slices; s_id += size) {
            SliceSimulator simulator(params, total_slices, s_id, slices_per_period);
            simulator.run();
        }

        // 4. 结束 MPI
        MPI_Finalize();


		double total_time = timer.seconds();
		cout << "\n=========================================" << endl;
        cout << "FFW2D Loop Simulation Finished!" << endl;
        cout << "Total computation time: " << total_time << " seconds." << endl;
        cout << "=========================================\n" << endl;




        // --------------------------------------------------------------
        // 模式 B：【未来支持多节点/多GPU（MPI）的架构预留伪代码】
        // --------------------------------------------------------------
        /*
        int mpi_rank = 0, mpi_size = 1;
        MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
        MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);

        // 使用静态负载均衡：每个MPI进程/每张卡绑定并处理不同的切片
        for (int s_id = mpi_rank; s_id < total_slices; s_id += mpi_size) {
            // 如果是在多显卡机器上，在这里让不同的进程去绑定不同的 GPU：
            // Kokkos::InitArguments args; args.device_id = mpi_rank % num_gpus;
            
            SliceSimulator simulator(params, total_slices, s_id);
            simulator.run();
        }
        */
        // ==============================================================
    }
    Kokkos::finalize();
    
    cout << ">>> All slices completed. Use Python/Post-processing to concatenate data." << endl;
    return 0;
}