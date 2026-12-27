module purge
module load gcc/13.3 mpi/openmpi/4.1.6 hdf5/1.14.6-parallel kokkos-gpu/5.3.0

rm -rf build/*

cd build
cmake .. -DUSE_GPU=ON -DUSE_MPI=ON -DKokkos_ROOT=$Kokkos_ROOT  && make



# cp /data/envs/FFW2D/1.0.0GPU_base/build/ffw2d /data/envs/FFW2D/1.0.0GPU_base/exe/ffw2d16_gpu/