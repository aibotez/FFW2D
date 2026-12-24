#ifndef DATA_SAVER_HPP
#define DATA_SAVER_HPP

#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <Kokkos_Core.hpp> // 💡 引入 Kokkos 以支持 View 类型

namespace DataSaver {

    /**
     * @brief 保存标准一维 std::vector
     */
    template <typename T>
    void save_1d(const std::string& filename, const std::vector<T>& vec1d) {
        std::ofstream fout(filename);
        if (!fout.is_open()) {
            std::cerr << ">>> [ERROR] Cannot open file for writing: " << filename << std::endl;
            return;
        }
        for (size_t i = 0; i < vec1d.size(); ++i) {
            fout << vec1d[i] << " ";
        }
        fout.close();
        //std::cout << ">>> [SUCCESS] Saved 1D data to: " << filename << std::endl;
    }

    /**
     * @brief 【重载接口 1】保存标准的二维嵌套 std::vector Matrix
     */
    template <typename T>
    void save_2d(const std::string& filename, const std::vector<std::vector<T>>& matrix2d) {
        std::ofstream fout(filename);
        if (!fout.is_open()) {
            std::cerr << ">>> [ERROR] Cannot open file for writing: " << filename << std::endl;
            return;
        }
        
        size_t dim1 = matrix2d.size(); 
        for (size_t i = 0; i < dim1; ++i) {
            size_t dim2 = matrix2d[i].size(); 
            for (size_t j = 0; j < dim2; ++j) {
                fout << matrix2d[i][j] << " ";
            }
            fout << "\n";
        }
        fout.close();
        //std::cout << ">>> [SUCCESS] Saved 2D vector to: " << filename << std::endl;
    }

    /**
     * @brief 【重载接口 2】🌟 专为 Kokkos::View 打造的二维保存接口
     * 自动兼容任何 Layout (LayoutRight/LayoutLeft) 和任何内存空间的二维 View。
     * 内部自动识别第一维数据宽度(nx)与第二维数据宽度(ny)。
     */
    template <typename DataType, typename... Properties>
    void save_2d(const std::string& filename, const Kokkos::View<DataType**, Properties...>& view2d) {
        std::ofstream fout(filename);
        if (!fout.is_open()) {
            std::cerr << ">>> [ERROR] Cannot open file for writing: " << filename << std::endl;
            return;
        }

        // 💡 通过 Kokkos 内置的 extent 属性自动推导真实的二维矩阵维度 (nx, ny)
        size_t dim1 = view2d.extent(0); // 对应外层 nx
        size_t dim2 = view2d.extent(1); // 对应内层 ny

        for (size_t i = 0; i < dim1; ++i) {
            for (size_t j = 0; j < dim2; ++j) {
                // 用圆括号 (i, j) 访问 Kokkos 元素
                fout << view2d(i, j) << " ";
            }
            fout << "\n";
        }
        fout.close();
        //std::cout << ">>> [SUCCESS] Saved 2D Kokkos::View to: " << filename << " (Shape: [" << dim1 << "x" << dim2 << "])" << std::endl;
    }
}

#endif // DATA_SAVER_HPP