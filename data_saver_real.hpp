#ifndef DATA_SAVER_REAL_HPP
#define DATA_SAVER_REAL_HPP

#include <hdf5.h>
#include <iostream>
#include <string>
#include <vector>
#include <Kokkos_Core.hpp>

namespace DataSaverReal {

    // =====================================================================
    // 🌟 1. 静态数据集创建接口（与时间帧数完全无关，一次性写入）
    // =====================================================================

    /**
     * @brief 创建静态一维数据集（例如：托卡马克的半径 R 轴坐标，或单色诊断网格）
     */
    inline hid_t create_static_1d(hid_t file_id, const std::string& dataset_name, size_t nx, int compression_level = 5) {
        hsize_t dims[1] = { static_cast<hsize_t>(nx) };
        hid_t dataspace_id = H5Screate_simple(1, dims, NULL);
        hid_t prop_id = H5Pcreate(H5P_DATASET_CREATE);

        if (nx > 1024) {
            H5Pset_chunk(prop_id, 1, dims);
            if (compression_level > 0) H5Pset_deflate(prop_id, compression_level);
        }

        hid_t dataset_id = H5Dcreate2(file_id, dataset_name.c_str(), H5T_NATIVE_DOUBLE,
                                      dataspace_id, H5P_DEFAULT, prop_id, H5P_DEFAULT);
        H5Sclose(dataspace_id);
        H5Pclose(prop_id);
        return dataset_id;
    }

    /**
     * @brief 创建静态二维数据集（例如：平衡态的静态背景电子密度 ne_2D, 磁轴位形 psi_2D 等）
     */
    inline hid_t create_static_2d(hid_t file_id, const std::string& dataset_name, size_t nx, size_t ny, int compression_level = 5) {
        hsize_t dims[2] = { static_cast<hsize_t>(nx), static_cast<hsize_t>(ny) };
        hid_t dataspace_id = H5Screate_simple(2, dims, NULL);
        hid_t prop_id = H5Pcreate(H5P_DATASET_CREATE);

        if ((nx * ny) > 1024) {
            H5Pset_chunk(prop_id, 2, dims);
            if (compression_level > 0) H5Pset_deflate(prop_id, compression_level);
        }

        hid_t dataset_id = H5Dcreate2(file_id, dataset_name.c_str(), H5T_NATIVE_DOUBLE,
                                      dataspace_id, H5P_DEFAULT, prop_id, H5P_DEFAULT);
        H5Sclose(dataspace_id);
        H5Pclose(prop_id);
        return dataset_id;
    }

    // =====================================================================
    // 🌟 2. 时变动态数据集创建接口（第一维由 total_steps 占用，用于流式追加）
    // =====================================================================

    /**
     * @brief 创建随时间演化的一维数据（HDF5 内部形状: [Total_Steps, Length]）
     */
    inline hid_t create_time_evolve_1d(hid_t file_id, const std::string& dataset_name, size_t total_steps, size_t length, int compression_level = 5) {
        hsize_t dims[2] = { static_cast<hsize_t>(total_steps), static_cast<hsize_t>(length) };
        hid_t dataspace_id = H5Screate_simple(2, dims, NULL);
        hid_t prop_id = H5Pcreate(H5P_DATASET_CREATE);

        hsize_t chunk_dims[2] = { 1, static_cast<hsize_t>(length) };
        H5Pset_chunk(prop_id, 2, chunk_dims);

        if (compression_level > 0) H5Pset_deflate(prop_id, compression_level);

        hid_t dataset_id = H5Dcreate2(file_id, dataset_name.c_str(), H5T_NATIVE_DOUBLE, dataspace_id, H5P_DEFAULT, prop_id, H5P_DEFAULT);
        H5Sclose(dataspace_id);
        H5Pclose(prop_id);
        return dataset_id;
    }

    /**
     * @brief 创建随时间变化的二维数据（HDF5 内部形状: [Total_Steps, NX, NY]）
     */
    inline hid_t create_time_evolve_2d(hid_t file_id, const std::string& dataset_name, size_t total_steps, size_t nx, size_t ny, int compression_level = 5) {
        hsize_t dims[3] = { static_cast<hsize_t>(total_steps), static_cast<hsize_t>(nx), static_cast<hsize_t>(ny) };
        hid_t dataspace_id = H5Screate_simple(3, dims, NULL);
        hid_t prop_id = H5Pcreate(H5P_DATASET_CREATE);

        hsize_t chunk_dims[3] = { 1, static_cast<hsize_t>(nx), static_cast<hsize_t>(ny) };
        H5Pset_chunk(prop_id, 3, chunk_dims);

        if (compression_level > 0) H5Pset_deflate(prop_id, compression_level);

        hid_t dataset_id = H5Dcreate2(file_id, dataset_name.c_str(), H5T_NATIVE_DOUBLE, dataspace_id, H5P_DEFAULT, prop_id, H5P_DEFAULT);
        H5Sclose(dataspace_id);
        H5Pclose(prop_id);
        return dataset_id;
    }

    // =====================================================================
    // 🌟 3. 静态数据专属写入接口（整块无脑写入，不需要任何帧索引）
    // =====================================================================

    template <typename DataType, typename... Properties>
    void write_static(hid_t dataset_id, const Kokkos::View<DataType*, Properties...>& view1d) {
        auto host_view = Kokkos::create_mirror_view(view1d);
        Kokkos::deep_copy(host_view, view1d);
        Kokkos::fence();
        H5Dwrite(dataset_id, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, host_view.data());
    }

    template <typename DataType, typename... Properties>
    void write_static(hid_t dataset_id, const Kokkos::View<DataType**, Properties...>& view2d) {
        auto host_view = Kokkos::create_mirror_view(view2d);
        Kokkos::deep_copy(host_view, view2d);
        Kokkos::fence();
        H5Dwrite(dataset_id, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, host_view.data());
    }

    inline void write_static(hid_t dataset_id, const std::vector<double>& vec) {
            // H5S_ALL 会自动通知 HDF5 去读取对应的 Dataset 空间配置，无脑、安全、零拷贝直接写入
         H5Dwrite(dataset_id, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, vec.data());
    }

    // =====================================================================
    // 🌟 4. 时变流式数据写入接口（使用 Hyperslab 追加到指定帧数）
    // =====================================================================

    template <typename DataType, typename... Properties>
    void write_to_frame(hid_t dataset_id, const Kokkos::View<DataType*, Properties...>& view1d, int current_frame_idx) {
        size_t length = view1d.extent(0);
        auto host_view = Kokkos::create_mirror_view(view1d);
        Kokkos::deep_copy(host_view, view1d);
        Kokkos::fence();

        hsize_t start[2] = { static_cast<hsize_t>(current_frame_idx), 0 };
        hsize_t count[2] = { 1, static_cast<hsize_t>(length) };

        hid_t file_space = H5Dget_space(dataset_id);
        H5Sselect_hyperslab(file_space, H5S_SELECT_SET, start, NULL, count, NULL);
        hid_t mem_space = H5Screate_simple(2, count, NULL);
        H5Dwrite(dataset_id, H5T_NATIVE_DOUBLE, mem_space, file_space, H5P_DEFAULT, host_view.data());
        H5Sclose(mem_space);
        H5Sclose(file_space);
    }

    template <typename DataType, typename... Properties>
    void write_to_frame(hid_t dataset_id, const Kokkos::View<DataType**, Properties...>& view2d, int current_frame_idx) {
        size_t nx = view2d.extent(0);
        size_t ny = view2d.extent(1);


        Kokkos::View<DataType**, Kokkos::LayoutRight, typename Kokkos::View<DataType**, Properties...>::execution_space>
        device_buf("device_h5_transpose_buf", nx, ny);
        Kokkos::deep_copy(device_buf, view2d);
        Kokkos::View<DataType**, Kokkos::LayoutRight, Kokkos::HostSpace> host_view("host_h5_buf", nx, ny);
        Kokkos::deep_copy(host_view, device_buf);
        Kokkos::fence();



        //auto host_view = Kokkos::create_mirror_view(view2d);
        //Kokkos::deep_copy(host_view, view2d);
        //Kokkos::fence();

        hsize_t start[3] = { static_cast<hsize_t>(current_frame_idx), 0, 0 };
        hsize_t count[3] = { 1, static_cast<hsize_t>(nx), static_cast<hsize_t>(ny) };

        hid_t file_space = H5Dget_space(dataset_id);
        H5Sselect_hyperslab(file_space, H5S_SELECT_SET, start, NULL, count, NULL);
        hid_t mem_space = H5Screate_simple(3, count, NULL);
        H5Dwrite(dataset_id, H5T_NATIVE_DOUBLE, mem_space, file_space, H5P_DEFAULT, host_view.data());
        H5Sclose(mem_space);
        H5Sclose(file_space);
    }
}

#endif // DATA_SAVER_REAL_HPP