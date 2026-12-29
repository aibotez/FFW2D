#ifndef READ_GFILE_HPP
#define READ_GFILE_HPP

#include <iostream>
#include <fstream>
#include <sstream>
#include <cmath>
#include <algorithm>
#include <vector>
#include <string>

// // static ���ֲ�����ֻ�ڵ�ǰ���뵥Ԫ�ɼ���Header-only ��ܰ�ȫ
// static std::string trim_string(const std::string& str) {
//     size_t first = str.find_first_not_of(" \t\r\n");
//     if (first == std::string::npos) return "";
//     size_t last = str.find_last_not_of(" \t\r\n");
//     return str.substr(first, (last - first + 1));
// }

// static double local_interp1d(double x_val, const std::vector<double>& x_prof, const std::vector<double>& y_prof) {
//     int size = x_prof.size();
//     if (x_val <= x_prof[0]) return y_prof[0];
//     if (x_val >= x_prof[size - 1]) return y_prof[size - 1];
    
//     int low = 0;
//     int high = size - 1;
//     while (high - low > 1) {
//         int mid = (low + high) / 2;
//         if (x_val >= x_prof[mid]) low = mid;
//         else high = mid;
//     }
//     double t = (x_val - x_prof[low]) / (x_prof[high] - x_prof[low]);
//     return y_prof[low] + t * (y_prof[high] - y_prof[low]);
// }



struct GFileData {
    int nw = 0;                     // R 方向网格数
    int nh = 0;                     // Z 方向网格数
    double rdim = 0.0, zdim = 0.0;   // R, Z 物理范围大小
    double rleft = 0.0, zmid = 0.0;  // R 起始位置, Z 中点位置
    double rmaxis = 0.0, zmaxis = 0.0; // 磁轴位置 (R, Z)
    double Rcenter = 0.0, Bcenter = 0.0; // 磁中心 R 与真空中心磁场 B0
    double simag = 0.0;             // 磁轴通量 \psi_axis
    double sibry = 0.0;             // 边界通量 \psi_boundary
    double a = 0.0;                 // 小半径 Minor radius (m)

    std::vector<double> g_R;        // G-file 1D R 坐标轴
    std::vector<double> g_Z;        // G-file 1D Z 坐标轴
    std::vector<double> psi_2d;     // 2D 磁通量矩阵 \psi(R, Z) (一维展平，大小 nw * nh)

    // 快捷访问 2D \psi(i, j)
    double psi(int i, int j) const {
        return psi_2d[j * nw + i];
    }
};

// 字符串去除首尾空格
static inline std::string trim_string(const std::string& str) {
    size_t first = str.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return "";
    size_t last = str.find_last_not_of(" \t\r\n");
    return str.substr(first, (last - first + 1));
}

// 1D 通用线性插值
static inline double local_interp1d(double x_val, const std::vector<double>& x_prof, const std::vector<double>& y_prof) {
    if (x_prof.empty()) return 0.0;
    if (x_val <= x_prof.front()) return y_prof.front();
    if (x_val >= x_prof.back()) return y_prof.back();

    auto it = std::lower_bound(x_prof.begin(), x_prof.end(), x_val);
    int low = std::distance(x_prof.begin(), it) - 1;
    if (low < 0) low = 0;

    double t = (x_val - x_prof[low]) / (x_prof[low + 1] - x_prof[low]);
    return y_prof[low] + t * (y_prof[low + 1] - y_prof[low]);
}

// ============================================================================
// 2. G-file 读取与解析模块 (G-File Parser)
// ============================================================================

/**
 * @brief 专门解析 G-file，读取磁面 \psi 矩阵与几何参数，完全与密度映射解耦
 */
inline bool read_gfile(const std::string& gfile_path, GFileData& gdata) {
    std::ifstream infile(gfile_path);
    if (!infile.is_open()) {
        std::cerr << ">>> [ERROR] Failed to locate or open G-file: " << gfile_path << std::endl;
        return false;
    }

    std::string line;
    std::getline(infile, line);
    std::vector<std::string> tokens;
    std::string token;
    std::stringstream iss(line);
    while (iss >> token) { tokens.push_back(token); }
    
    if (tokens.size() < 2) {
        std::cerr << ">>> [ERROR] Invalid G-file header format!" << std::endl;
        return false;
    }

    gdata.nw = std::stoi(tokens[tokens.size() - 2]); 
    gdata.nh = std::stoi(tokens[tokens.size() - 1]); 

    if (gdata.nw < 2 || gdata.nh < 2) {
        std::cerr << ">>> [ERROR] Invalid GEQDSK dimensions." << std::endl;
        return false;
    }
    std::vector<double> data;
    while (std::getline(infile, line)) {
        std::string trimmed_line = trim_string(line);
        if (trimmed_line.empty()) continue;

        bool has_E = false;
        for (char c : trimmed_line) {
            if (c == 'E' || c == 'e') { has_E = true; break; }
        }
        if (!has_E) break; 

        // 解析 16 字符固定宽度的 Fortran 科学计数法格式
        for (size_t i = 0; i < line.length(); i += 16) {
            std::string chunk = trim_string(line.substr(i, 16));
            if (!chunk.empty()) {
                size_t e_pos = chunk.find_first_of("EEe");
                if (e_pos != std::string::npos && e_pos + 1 < chunk.length()) {
                    if (chunk[e_pos+1] != '+' && chunk[e_pos+1] != '-' && chunk.find('-', e_pos) != std::string::npos) {
                        size_t minus_pos = chunk.find('-', e_pos);
                        chunk.insert(minus_pos, "E");
                    }
                }
                data.push_back(std::stod(chunk));
            }
        }
    }
    infile.close();

    if (data.size() < 10) {
        std::cerr << ">>> [ERROR] Corrupted G-file parameters!" << std::endl;
        return false;
    }

    // 解析首部核心参数
    gdata.rdim    = data[0]; gdata.zdim    = data[1]; gdata.Rcenter = data[2];
    gdata.rleft   = data[3]; gdata.zmid    = data[4];
    gdata.rmaxis  = data[5]; gdata.zmaxis  = data[6];
    gdata.simag   = data[7]; gdata.sibry   = data[8]; gdata.Bcenter = data[9];

    // 构建 G-file 1D 坐标轴
    gdata.g_R.resize(gdata.nw);
    gdata.g_Z.resize(gdata.nh);
    for (int i = 0; i < gdata.nw; ++i) gdata.g_R[i] = gdata.rleft + (static_cast<double>(i) / (gdata.nw - 1)) * gdata.rdim;
    for (int j = 0; j < gdata.nh; ++j) gdata.g_Z[j] = (gdata.zmid - gdata.zdim / 2.0) + (static_cast<double>(j) / (gdata.nh - 1)) * gdata.zdim;

    // GEQDSK has 20 scalars and four radial arrays before PSIRZ.
    // QPSI follows PSIRZ and must not be counted as the last flux row.
    const std::size_t first = 20u + 4u * static_cast<std::size_t>(gdata.nw);
    const std::size_t count = static_cast<std::size_t>(gdata.nw) * gdata.nh;
    if (data.size() < first || data.size() - first < count) {
        std::cerr << ">>> [ERROR] G-file is missing part of PSIRZ." << std::endl;
        return false;
    }
    gdata.psi_2d.assign(data.begin() + first, data.begin() + first + count);

    // 计算中赤道面上的小半径 a (Minor Radius)
    int g_j_mid = 0;
    double min_dz = 1e10;
    for (int j = 0; j < gdata.nh; ++j) {
        if (std::abs(gdata.g_Z[j] - gdata.zmaxis) < min_dz) {
            min_dz = std::abs(gdata.g_Z[j] - gdata.zmaxis);
            g_j_mid = j;
        }
    }

    double R_edge = gdata.rmaxis; 
    for (int i = 0; i < gdata.nw - 1; ++i) {
        if (gdata.g_R[i] >= gdata.rmaxis) { 
            double psi_curr = gdata.psi(i, g_j_mid);
            double psi_next = gdata.psi(i + 1, g_j_mid);
            
            if ((psi_curr <= gdata.sibry && psi_next >= gdata.sibry) || 
                (psi_curr >= gdata.sibry && psi_next <= gdata.sibry)) {
                double frac = (gdata.sibry - psi_curr) / (psi_next - psi_curr);
                R_edge = gdata.g_R[i] + frac * (gdata.g_R[i+1] - gdata.g_R[i]);
                break;
            }
        }
    }
    gdata.a = R_edge - gdata.rmaxis;

    std::cout << ">>> [SUCCESS] G-file parsed successfully! R_axis=" << gdata.rmaxis 
              << " m, Z_axis=" << gdata.zmaxis << " m, Minor Radius a=" << gdata.a << " m" << std::endl;
    return true;
}

// ============================================================================
// 3. 映射与插值模块 (Density Mappers)
// ============================================================================

/**
 * @brief 基于解析好的 GFileData 将 \rho 和 1D 密度剖面映射到 2D FDTD 网格上
 */
inline void map_rho_and_density(
    const GFileData& gdata,
    const std::vector<double>& host_rho_prof,
    const std::vector<double>& host_ne_prof,
    const std::vector<double>& grid_R,
    const std::vector<double>& grid_Z,
    std::vector<std::vector<double>>& ne_2d,
    std::vector<std::vector<double>>& rho_2d
) {
    int nFDTD_R = grid_R.size();
    int nFDTD_Z = grid_Z.size();

    // 内存调整分配
    if (rho_2d.size() != static_cast<size_t>(nFDTD_R) || (nFDTD_R > 0 && rho_2d[0].size() != static_cast<size_t>(nFDTD_Z))) {
        rho_2d.assign(nFDTD_R, std::vector<double>(nFDTD_Z, 0.0));
    }
    if (ne_2d.size() != static_cast<size_t>(nFDTD_R) || (nFDTD_R > 0 && ne_2d[0].size() != static_cast<size_t>(nFDTD_Z))) {
        ne_2d.assign(nFDTD_R, std::vector<double>(nFDTD_Z, 0.0));
    }

    std::cout << ">>> [INFO] Mapping Equilibrium Rho and 2D Density (" << nFDTD_R << "x" << nFDTD_Z << ")..." << std::endl;

    for (int i = 0; i < nFDTD_R; ++i) {
        double r_target = grid_R[i];

        // 边界保护
        if (r_target < gdata.g_R.front() || r_target > gdata.g_R.back()) {
            for (int j = 0; j < nFDTD_Z; ++j) {
                rho_2d[i][j] = 1.0;
                ne_2d[i][j] = 0.0;
            }
            continue;
        }

        // 使用 lower_bound 进行二分定位 R 索引，效率优于 while 循环
        auto it_r = std::lower_bound(gdata.g_R.begin(), gdata.g_R.end(), r_target);
        int r_idx = std::distance(gdata.g_R.begin(), it_r) - 1;
        if (r_idx < 0) r_idx = 0;
        if (r_idx >= gdata.nw - 1) r_idx = gdata.nw - 2;

        double u = (r_target - gdata.g_R[r_idx]) / (gdata.g_R[r_idx + 1] - gdata.g_R[r_idx]);

        for (int j = 0; j < nFDTD_Z; ++j) {
            double z_target = grid_Z[j];

            if (z_target < gdata.g_Z.front() || z_target > gdata.g_Z.back()) {
                rho_2d[i][j] = 1.0;
                ne_2d[i][j] = 0.0;
                continue;
            }

            auto it_z = std::lower_bound(gdata.g_Z.begin(), gdata.g_Z.end(), z_target);
            int z_idx = std::distance(gdata.g_Z.begin(), it_z) - 1;
            if (z_idx < 0) z_idx = 0;
            if (z_idx >= gdata.nh - 1) z_idx = gdata.nh - 2;

            double v = (z_target - gdata.g_Z[z_idx]) / (gdata.g_Z[z_idx + 1] - gdata.g_Z[z_idx]);

            // 双线性插值 \psi
            double psi00 = gdata.psi(r_idx, z_idx);
            double psi10 = gdata.psi(r_idx + 1, z_idx);
            double psi01 = gdata.psi(r_idx, z_idx + 1);
            double psi11 = gdata.psi(r_idx + 1, z_idx + 1);

            double psi_local = (1.0 - u) * (1.0 - v) * psi00 + 
                                      u  * (1.0 - v) * psi10 + 
                               (1.0 - u) * v         * psi01 + 
                                      u  * v         * psi11;

            // 计算归一化磁通量与归一化半径 \rho
            double psi_N = (psi_local - gdata.simag) / (gdata.sibry - gdata.simag);
            if (psi_N < 0.0) psi_N = 0.0;

            double rho_local = std::sqrt(psi_N);
            rho_2d[i][j] = rho_local;

            // 1D 剖面插值得到 2D 密度
            ne_2d[i][j] = local_interp1d(rho_local, host_rho_prof, host_ne_prof);
        }
    }

    std::cout << ">>> [SUCCESS] Rho and 2D Density Mapping complete." << std::endl;
}

/**
 * @brief 直接从已知 2D 密度矩阵做双线性插值切片（用于湍流/极向不均匀数据）
 */
inline void slice_2d_density(
    const std::vector<double>& src_R,
    const std::vector<double>& src_Z,
    const std::vector<std::vector<double>>& src_ne_2d,
    const std::vector<double>& grid_R,
    const std::vector<double>& grid_Z,
    std::vector<std::vector<double>>& ne_2d
) {
    int nFDTD_R = grid_R.size();
    int nFDTD_Z = grid_Z.size();
    int nSrc_R = src_R.size();
    int nSrc_Z = src_Z.size();

    if (ne_2d.size() != static_cast<size_t>(nFDTD_R) || 
       (nFDTD_R > 0 && ne_2d[0].size() != static_cast<size_t>(nFDTD_Z))) {
        ne_2d.assign(nFDTD_R, std::vector<double>(nFDTD_Z, 0.0));
    }

    std::cout << ">>> [INFO] Commencing Direct 2D Density Slice/Interpolation..." << std::endl;

    for (int i = 0; i < nFDTD_R; ++i) {
        double r_target = grid_R[i];
        if (r_target < src_R.front() || r_target > src_R.back()) {
            for (int j = 0; j < nFDTD_Z; ++j) ne_2d[i][j] = 0.0;
            continue;
        }

        auto it_r = std::lower_bound(src_R.begin(), src_R.end(), r_target);
        int r_idx = std::distance(src_R.begin(), it_r) - 1;
        if (r_idx < 0) r_idx = 0;
        if (r_idx >= nSrc_R - 1) r_idx = nSrc_R - 2;

        double u = (r_target - src_R[r_idx]) / (src_R[r_idx + 1] - src_R[r_idx]);

        for (int j = 0; j < nFDTD_Z; ++j) {
            double z_target = grid_Z[j];
            if (z_target < src_Z.front() || z_target > src_Z.back()) {
                ne_2d[i][j] = 0.0;
                continue;
            }

            auto it_z = std::lower_bound(src_Z.begin(), src_Z.end(), z_target);
            int z_idx = std::distance(src_Z.begin(), it_z) - 1;
            if (z_idx < 0) z_idx = 0;
            if (z_idx >= nSrc_Z - 1) z_idx = nSrc_Z - 2;

            double v = (z_target - src_Z[z_idx]) / (src_Z[z_idx + 1] - src_Z[z_idx]);

            double ne00 = src_ne_2d[r_idx][z_idx];
            double ne10 = src_ne_2d[r_idx + 1][z_idx];
            double ne01 = src_ne_2d[r_idx][z_idx + 1];
            double ne11 = src_ne_2d[r_idx + 1][z_idx + 1];

            ne_2d[i][j] = (1.0 - u) * (1.0 - v) * ne00 +
                          u         * (1.0 - v) * ne10 +
                          (1.0 - u) * v         * ne01 +
                          u         * v         * ne11;
        }
    }

    std::cout << ">>> [SUCCESS] Direct 2D density interpolation finished!" << std::endl;
}

#endif // READ_GFILE_HPP