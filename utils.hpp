#include <iostream>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <limits>
#include <string>
#include <algorithm>
#include <map>

#include <vector>
#include <cmath>






struct Data1D {
    std::vector<double> data;
    size_t size() const { return data.size(); }
    bool empty() const { return data.empty(); }
};

// 1D 剖面数据 (比如 Rho - Ne, R - Te 等映射关系)
struct Profile1D {
    std::vector<double> x;
    std::vector<double> y;

    size_t size() const { return x.size(); }
    bool empty() const { return x.empty(); }

    // 通用一维线性插值接口
    double interp(double x_val) const {
        if (x.empty()) return 0.0;
        if (x_val <= x.front()) return y.front();
        if (x_val >= x.back()) return y.back();

        auto it = std::lower_bound(x.begin(), x.end(), x_val);
        int idx = std::distance(x.begin(), it) - 1;
        if (idx < 0) idx = 0;

        double t = (x_val - x[idx]) / (x[idx + 1] - x[idx]);
        return y[idx] + t * (y[idx + 1] - y[idx]);
    }
};

// 通用 2D 网格数据结构（采用扁平化一维数组，提高内存连续性）
struct GridData2D {
    std::vector<double> x; // 网格 X (或 R) 轴坐标，维度 Nx
    std::vector<double> y; // 网格 Y (或 Z) 轴坐标，维度 Ny
    
    // 2D 物理场矩阵，一维展开，存储大小为 Nx * Ny
    // 内存布局为：data_2d[i * Ny + j] -> 代表 (x[i], y[j]) 处的数值
    std::vector<double> values; 

    size_t nx() const { return x.size(); }
    size_t ny() const { return y.size(); }
    bool empty() const { return values.empty(); }

    // 安全访问 2D 网格点
    double operator()(size_t i, size_t j) const {
        return values[i * ny() + j];
    }
    double& operator()(size_t i, size_t j) {
        return values[i * ny() + j];
    }

    // 2D 双线性插值通用接口
    double interp2d(double x_target, double y_target) const {
        if (empty() || x.size() < 2 || y.size() < 2) return 0.0;
        if (x_target < x.front() || x_target > x.back() ||
            y_target < y.front() || y_target > y.back()) {
            return 0.0; // 超出网格外推范围默认返回 0
        }

        auto it_x = std::lower_bound(x.begin(), x.end(), x_target);
        int i = std::distance(x.begin(), it_x) - 1;
        if (i < 0) i = 0;
        if (i >= static_cast<int>(nx()) - 1) i = nx() - 2;

        auto it_y = std::lower_bound(y.begin(), y.end(), y_target);
        int j = std::distance(y.begin(), it_y) - 1;
        if (j < 0) j = 0;
        if (j >= static_cast<int>(ny()) - 1) j = ny() - 2;

        double u = (x_target - x[i]) / (x[i + 1] - x[i]);
        double v = (y_target - y[j]) / (y[j + 1] - y[j]);

        double val00 = (*this)(i, j);
        double val10 = (*this)(i + 1, j);
        double val01 = (*this)(i, j + 1);
        double val11 = (*this)(i + 1, j + 1);

        return (1.0 - u) * (1.0 - v) * val00 +
               u         * (1.0 - v) * val10 +
               (1.0 - u) * v         * val01 +
               u         * v         * val11;
    }
};

// ============================================================================
// 2. 通用底层解析函数 (Internal Utility)
// ============================================================================

namespace detail {
    // 解析纯文本文件，自动跳过空行和以 #, ;, // 开头的注释行
    inline bool parse_text_file(const std::string& filename, std::vector<std::vector<double>>& raw_matrix) {
        std::ifstream file(filename);
        if (!file.is_open()) {
            std::cerr << ">>> [ERROR] Cannot open file: " << filename << std::endl;
            return false;
        }

        raw_matrix.clear();
        std::string line;

        while (std::getline(file, line)) {
            size_t first = line.find_first_not_of(" \t\r\n");
            if (first == std::string::npos) continue; // 空行

            // 跳过常见注释符号 (#, ;, //)
            if (line[first] == '#' || line[first] == ';' || 
               (line[first] == '/' && first + 1 < line.length() && line[first + 1] == '/')) {
                continue;
            }

            std::stringstream ss(line);
            std::vector<double> row;
            double val;
            while (ss >> val) {
                row.push_back(val);
            }

            if (!row.empty()) {
                raw_matrix.push_back(row);
            }
        }
        file.close();
        return !raw_matrix.empty();
    }
}

// ============================================================================
// 3. 通用数据加载 API (High-Level API)
// ============================================================================

/**
 * @brief 读取单列/单行一维数组数据
 */
inline bool load_1d_data(const std::string& filename, Data1D& data_1d) {
    std::vector<std::vector<double>> raw;
    if (!detail::parse_text_file(filename, raw)) return false;

    data_1d.data.clear();
    for (const auto& row : raw) {
        for (double val : row) {
            data_1d.data.push_back(val);
        }
    }
    std::cout << ">>> [INFO] Loaded 1D data: " << filename << " (" << data_1d.size() << " elements)" << std::endl;
    return true;
}

/**
 * @brief 将 GridData2D 转换为 std::vector<std::vector<double>> [Nx][Ny]
 */
inline std::vector<std::vector<double>> grid_data_to_2d(const GridData2D& grid_data) {
    size_t nx = grid_data.nx();
    size_t ny = grid_data.ny();

    std::vector<std::vector<double>> mat_2d(nx, std::vector<double>(ny, 0.0));

    for (size_t i = 0; i < nx; ++i) {
        for (size_t j = 0; j < ny; ++j) {
            mat_2d[i][j] = grid_data(i, j);
        }
    }

    return mat_2d;
}



/**
 * @brief 读取 1D Profile 剖面数据（支持智能识别按列存储或按行存储）
 */
inline bool load_1d_profile(const std::string& filename, Profile1D& prof) {
    std::vector<std::vector<double>> raw;
    if (!detail::parse_text_file(filename, raw)) return false;

    prof.x.clear();
    prof.y.clear();

    size_t max_cols = 0;
    for (const auto& row : raw) max_cols = std::max(max_cols, row.size());

    // 格式推断：如果总行数小于最大列数，按行存储处理（Row-format: Row0=X, Row1=Y）
    bool is_row_format = (raw.size() < max_cols);

    if (is_row_format) {
        if (raw.size() < 2) {
            std::cerr << ">>> [ERROR] Row-format profile requires at least 2 rows!" << std::endl;
            return false;
        }
        prof.x = raw[0];
        prof.y = raw[1];
    } else {
        // 按列存储处理（Column-format: Col0=X, Col1=Y）
        for (const auto& row : raw) {
            if (row.size() >= 2) {
                prof.x.push_back(row[0]);
                prof.y.push_back(row[1]);
            }
        }
    }

    if (prof.x.size() != prof.y.size() || prof.x.empty()) {
        std::cerr << ">>> [ERROR] Profile X and Y size mismatch or empty in file: " << filename << std::endl;
        return false;
    }

    // 统一为 X 升序，保证下游插值（默认升序）对正序/倒序输入都正确
    if (!std::is_sorted(prof.x.begin(), prof.x.end())) {
        std::vector<size_t> order(prof.x.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(),
                  [&](size_t a, size_t b) { return prof.x[a] < prof.x[b]; });
        std::vector<double> xs(order.size()), ys(order.size());
        for (size_t i = 0; i < order.size(); ++i) {
            xs[i] = prof.x[order[i]];
            ys[i] = prof.y[order[i]];
        }
        prof.x.swap(xs);
        prof.y.swap(ys);
        std::cout << ">>> [INFO] Profile X was not ascending; reordered to ascending." << std::endl;
    }

    std::cout << ">>> [INFO] Loaded 1D profile (" << (is_row_format ? "Row" : "Column") 
              << "): " << filename << " (" << prof.size() << " points)" << std::endl;
    return true;
}

/**
 * @brief 读取通用 2D 矩阵/网格数据
 * @details 支持自定义坐标传入，并自动对比数据矩阵的行列维度。
 *          若文本数据为 Ny(Z) x Nx(R)，将自动转置为标准的 Nx(R) x Ny(Z) 存储格式。
 */
inline bool load_2d_grid(
    const std::string& filename, 
    GridData2D& grid_data, 
    const std::vector<double>& custom_x = {}, 
    const std::vector<double>& custom_y = {}
) {
    std::vector<std::vector<double>> raw;
    if (!detail::parse_text_file(filename, raw)) return false;

    grid_data.x.clear();
    grid_data.y.clear();
    grid_data.values.clear();

    // 1. 如果指定了外部坐标 (custom_x: Nx, custom_y: Ny)
    if (!custom_x.empty() && !custom_y.empty()) {
        grid_data.x = custom_x;
        grid_data.y = custom_y;

        size_t target_nx = grid_data.nx();
        size_t target_ny = grid_data.ny();

        size_t raw_rows = raw.size();
        size_t raw_cols = raw_rows > 0 ? raw[0].size() : 0;

        grid_data.values.resize(target_nx * target_ny, 0.0);

        // 判定数据行列格式是否相反 (即原始数据是 Ny 行 x Nx 列)
        bool need_transpose = false;


        std::cout<<"raw_rows,target_nx,raw_cols,target_ny"<<'\t'<<raw_rows<<'\t'<<target_nx<<'\t'<<raw_cols<<'\t'<<target_ny<<std::endl;

        if (raw_rows == target_ny && raw_cols == target_nx) {
            need_transpose = true;
            std::cout << ">>> [INFO] Detected transpose layout in file (" 
                      << raw_rows << "x" << raw_cols << "). Auto-transposing to target (" 
                      << target_nx << "x" << target_ny << ")..." << std::endl;
        } else if (raw_rows == target_nx && raw_cols == target_ny) {
            need_transpose = false;
        } else {
            // 当维度未能完全严格吻合时的容错判断（例如多出空列或解析差异）
            if (std::abs(static_cast<int>(raw_rows) - static_cast<int>(target_ny)) < 
                std::abs(static_cast<int>(raw_rows) - static_cast<int>(target_nx))) {
                need_transpose = true;
                std::cout << ">>> [WARNING] Matrix dimensions mismatch. Inferred transpose layout." << std::endl;
            }
        }

        // 数据填充逻辑
        if (need_transpose) {
            // 原始格式为 [Z][R]，自动转置存储为 grid_data(i, j) = [R][Z]
            for (size_t j = 0; j < std::min(raw_rows, target_ny); ++j) {
                for (size_t i = 0; i < std::min(raw[j].size(), target_nx); ++i) {
                    grid_data(i, j) = raw[j][i]* 1e19;
                }
            }
        } else {
            // 原始格式即为 [R][Z]，直接拷贝
            for (size_t i = 0; i < std::min(raw_rows, target_nx); ++i) {
                for (size_t j = 0; j < std::min(raw[i].size(), target_ny); ++j) {
                    grid_data(i, j) = raw[i][j]* 1e19;
                }
            }
        }

    } else {
        // 2. 文件内部自带坐标 (第 1 行为 X/R 向量，第 2 行为 Y/Z 向量，第 3 行开始为矩阵)
        if (raw.size() < 3) {
            std::cerr << ">>> [ERROR] Integrated 2D data file must have at least 3 rows!" << std::endl;
            return false;
        }

        grid_data.x = raw[0];
        grid_data.y = raw[1];

        size_t nx = grid_data.nx();
        size_t ny = grid_data.ny();
        grid_data.values.resize(nx * ny, 0.0);

        // 自带坐标的文件默认第 3 行开始为矩阵内容 [i][j]
        for (size_t i = 0; i < nx; ++i) {
            if (i + 2 >= raw.size()) break;
            for (size_t j = 0; j < std::min(raw[i + 2].size(), ny); ++j) {
                grid_data(i, j) = raw[i + 2][j];
            }
        }
    }

    std::cout << ">>> [INFO] Loaded 2D grid data: " << filename 
              << " [Layout: " << grid_data.nx() << " x " << grid_data.ny() << "]" << std::endl;
    return true;
}






struct InputParameters {
	//
	
	
	
	// model
	std::string mode;
    // gfile
    std::string gfile_path;
    std::string density_prof_path;
    std::string temperature_prof_path;
	double R0;
	double Bt0;
	double a;

    // FDTD grid
    int nsteps;
    double R_min, R_max;
    double Z_min, Z_max;
	int xy_div;
	double dtfactor;
    double R_metal;


    // wave
    double freq_hz;
    int sweep;
    int VacuumCalibration;
    double f_start;
    double f_end;
    double T_sweep;


    int vc_mode;
    double vc_constant;

    // turbluence
    int turb_mode;
    int turb_slice;
    int turb_period;
    int turb_num;
    std::vector<double> turb_ktheta;
    std::vector<double> turb_rho_c;
    std::vector<double> turb_delta_r;
    std::vector<double> turb_delta_ne;
	std::vector<double> turb_m_mode;
	std::vector<double> turb_fre;
	int turb_rand;
	double turb_rand_delta_ne;
	std::vector<double> turb_rand_m_range;
	std::vector<double> turb_rand_kr_range;

    std::string slice_file_R;
    std::string slice_file_Z;
    std::string slice_file_ne2d;
    double slice_file_dt;
    
	
	


    int antenna_scale_mode = 1;
    double cut_limit{};
    double tx_width{}, rx_width{}, tx_wall{}, rx_wall{}, bend_lead{}, bend_length{};
    double tx_ratio{}, rx_ratio{}, rx_margin{};
    int tx_offset{}, rx_offset{}, flare_step{}, bend_step{};
    std::vector<double> tx_profile, rx_profile, rx2_profile;
    double antenna_launch_R;
    double antenna_launch_Z;
    double antenna_launch_angle;
    double antenna_horn_length;
    double antenna_horn_angle;
    double antenna_rx_horn_length;
    double antenna_rx_horn_angle;
    //double antenna_waist;

    int rx_num;
    std::vector<double> antenna_rx_R;
    std::vector<double> antenna_rx_Z;
    std::vector<double> antenna_rx_angle;


    int output_interval;
    int save_signal_interval;
    int pml_cells;
};


inline std::string trim(const std::string& str) {
    size_t first = str.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return "";
    size_t last = str.find_last_not_of(" \t\r\n");
    return str.substr(first, (last - first + 1));
}

// ====================================================================

// ====================================================================
inline std::vector<double> parse_double_array(std::string str) {
    std::vector<double> result;
    

    str.erase(std::remove(str.begin(), str.end(), '['), str.end());
    str.erase(std::remove(str.begin(), str.end(), ']'), str.end());
    
    std::stringstream ss(str);
    std::string item;
    while (std::getline(ss, item, ',')) {
        item = trim(item); 
        if (!item.empty()) {
            try {
                result.push_back(std::stod(item));
            } catch (...) {
                std::cerr << "warnning:cannot transfer vector to ' " << item << "' double" << std::endl;
            }
        }
    }
    return result;
}


std::string trim1(const std::string& str) {
    size_t first = str.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return "";
    size_t last = str.find_last_not_of(" \t\r\n");
    return str.substr(first, (last - first + 1));
}


bool read_input_file(const std::string& filename, InputParameters& params) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "error: cannot open inputfile " << filename << std::endl;
        return false;
    }

    std::map<std::string, std::string> kv_store;
    std::string line;

    while (std::getline(file, line)) {

        line = trim(line);
        if (line.empty()) continue;


        size_t comment_pos = line.find('#');
        if (comment_pos != std::string::npos) {
            line = line.substr(0, comment_pos);
            line = trim(line);
            if (line.empty()) continue; 
        }


        size_t eq_pos = line.find('=');
        if (eq_pos == std::string::npos) continue;

        std::string key = trim(line.substr(0, eq_pos));
        std::string value = trim(line.substr(eq_pos + 1));

        if (!key.empty() && !value.empty()) {
            kv_store[key] = value;
        }
    }
    file.close();


    try {
		
		params.mode = kv_store["mode"];
        if (params.mode != "X" && params.mode != "O")
            throw std::invalid_argument("mode must be X or O");
        params.gfile_path = kv_store["gfile_path"];
        params.density_prof_path = kv_store["density_prof_path"];
        params.temperature_prof_path = kv_store["temperature_prof_path"];
		
		
		

		params.R0 = std::stod(kv_store["R0"]);
		params.Bt0 = std::stod(kv_store["Bt0"]);
		params.a = std::stod(kv_store["a"]);
		params.dtfactor = std::stoi(kv_store["dtfactor"]);

        params.nsteps = std::stoi(kv_store["nsteps"]);
        params.R_min  = std::stod(kv_store["R_min"]);
        params.R_max  = std::stod(kv_store["R_max"]);
        params.Z_min  = std::stod(kv_store["Z_min"]);
        params.Z_max  = std::stod(kv_store["Z_max"]);
        params.xy_div = std::stod(kv_store["xy_div"]);
        params.R_metal  = std::stod(kv_store["R_metal"]);
        


        params.freq_hz = std::stod(kv_store["freq_hz"]);
        params.sweep     = std::stoi(kv_store["sweep"]);
        params.VacuumCalibration = std::stoi(kv_store["VacuumCalibration"]);
        params.f_start = std::stod(kv_store["f_start"]);
        params.f_end = std::stod(kv_store["f_end"]);
        params.T_sweep = std::stod(kv_store["T_sweep"]);



        params.vc_mode     = std::stoi(kv_store["vc_mode"]);
        params.vc_constant = std::stod(kv_store["vc_constant"]);




        params.turb_mode      = std::stoi(kv_store["turb_mode"]);
        params.turb_slice      = std::stoi(kv_store["turb_slice"]);
        params.turb_period      = std::stoi(kv_store["turb_period"]);

        params.turb_num      = std::stoi(kv_store["turb_num"]);
		params.turb_ktheta = parse_double_array(kv_store["turb_ktheta"]);
		params.turb_rho_c = parse_double_array(kv_store["turb_rho_c"]);
		params.turb_delta_r = parse_double_array(kv_store["turb_delta_r"]);
		params.turb_delta_ne = parse_double_array(kv_store["turb_delta_ne"]);
		params.turb_m_mode = parse_double_array(kv_store["turb_m_mode"]);
		params.turb_fre = parse_double_array(kv_store["turb_fre"]);
		
		params.turb_rand = std::stoi(kv_store["turb_rand"]);
		
		params.turb_rand_delta_ne = std::stod(kv_store["turb_rand_delta_ne"]);

		params.turb_rand_m_range = parse_double_array(kv_store["turb_rand_m_range"]);
		params.turb_rand_kr_range = parse_double_array(kv_store["turb_rand_kr_range"]);

        params.slice_file_R = kv_store["slice_file_R"];
        params.slice_file_Z = kv_store["slice_file_Z"];
        params.slice_file_ne2d = kv_store["slice_file_ne2d"];
        params.slice_file_dt = std::stod(kv_store["slice_file_dt"]);

        


		
		
		


        params.antenna_launch_R     = std::stod(kv_store["antenna_launch_R"]);
        params.antenna_launch_Z     = std::stod(kv_store["antenna_launch_Z"]);
        params.antenna_launch_angle = std::stod(kv_store["antenna_launch_angle"]);

        const auto scale = kv_store.find("antenna_scale_mode");
        const std::string mode = scale == kv_store.end() ? "1" : scale->second;
        if (mode != "0" && mode != "1" && mode != "2")
            throw std::invalid_argument("antenna_scale_mode must be 0, 1 or 2");
        params.antenna_scale_mode = std::stoi(mode);

        auto required=[&](const std::string& key) {
            if(!kv_store.count(key)) throw std::runtime_error("Missing input: "+key);
            return kv_store.at(key);
        };
        auto number=[&](const std::string& key) {
            auto text=required(key);
            size_t used=0;
            double x=std::stod(text,&used);
            if(used!=text.size() || !std::isfinite(x)) throw std::runtime_error("Invalid input: "+key);
            return x;
        };
        auto integer=[&](const std::string& key) {
            double x=number(key);
            if(x<0 || x>std::numeric_limits<int>::max() || x!=std::floor(x))
                throw std::runtime_error("Expected nonnegative integer: "+key);
            return int(x);
        };
        params.rx_num = integer("rx_num");
        // Match the mesh reference frequency. A sweep uses one fixed geometry.
        const double f_ref = params.sweep == 1
            ? (params.f_start + params.f_end) / 2.0 : params.freq_hz;
        if (!(f_ref > 0) || !std::isfinite(f_ref) || params.xy_div <= 0)
            throw std::invalid_argument("Invalid antenna reference frequency or xy_div");
        // Convert to metres once at input time, never in the time or slice loops.
        const double lambda_ref = 3e8 / f_ref;
        const double guide_unit = params.antenna_scale_mode == 0 ? 1.0 : lambda_ref;
        const double horn_unit = params.antenna_scale_mode == 2 ? lambda_ref : 1.0;
        auto length_m = [&](const char* key, double unit) {
            const double metres = number(key) * unit;
            if (!std::isfinite(metres) || metres <= 0)
                throw std::invalid_argument(std::string("Invalid antenna length: ") + key);
            return metres;
        };
        auto horn_ang_it = kv_store.find("antenna_horn_angle");
        params.antenna_horn_angle = (horn_ang_it == kv_store.end()) ? 12.0 : std::stod(horn_ang_it->second);
        auto rx_horn_ang_it = kv_store.find("antenna_rx_horn_angle");
        params.antenna_rx_horn_angle = (rx_horn_ang_it == kv_store.end()) ? 12.0 : std::stod(rx_horn_ang_it->second);

		params.antenna_rx_R = parse_double_array(kv_store["antenna_rx_R"]);
        params.antenna_rx_Z = parse_double_array(kv_store["antenna_rx_Z"]);
		params.antenna_rx_angle = parse_double_array(kv_store["antenna_rx_angle"]);
        //params.antenna_rx_Z_step = parse_double_array(kv_store["antenna_rx_Z_step"]);


        if (params.antenna_rx_R.size() < size_t(params.rx_num) ||
            params.antenna_rx_Z.size() < size_t(params.rx_num) ||
            params.antenna_rx_angle.size() < size_t(params.rx_num))
            throw std::invalid_argument("Supply R, Z and angle for each RX");

        params.antenna_horn_length = length_m("antenna_horn_length", horn_unit);
        params.antenna_rx_horn_length = params.rx_num || kv_store.count("antenna_rx_horn_length")
            ? length_m("antenna_rx_horn_length", horn_unit) : -1.0;
        auto check_position = [&](double r,double z,double tilt) {
            if (!(r>=params.R_min && r<params.R_max && z>=params.Z_min &&
                  z<params.Z_max && std::abs(tilt)<90))
                throw std::invalid_argument("Antenna outside domain or invalid tilt");
        };
        check_position(params.antenna_launch_R,params.antenna_launch_Z,params.antenna_launch_angle);
        for(int i=0;i<params.rx_num;++i)
            check_position(params.antenna_rx_R[i],params.antenna_rx_Z[i],params.antenna_rx_angle[i]);
        // In mode 0 the caller supplies physical dimensions. Never infer
        // a fixed hardware size from the operating frequency.
        auto guide_length = [&](const char* key, double wavelengths) {
            if (params.antenna_scale_mode == 0 || kv_store.count(key))
                return length_m(key, guide_unit);
            return wavelengths * lambda_ref;
        };
        params.tx_width = guide_length("tx_width", 0.6);
        params.rx_width = guide_length("rx_width", 0.6);
        params.tx_wall = guide_length("tx_wall", 0.2);
        params.rx_wall = guide_length("rx_wall", 0.2);
        params.bend_lead = guide_length("bend_lead", 2.7);
        params.bend_length = guide_length("bend_length", 9.75);
        params.rx_margin = params.antenna_scale_mode == 0 || kv_store.count("rx_margin")
            ? number("rx_margin") * guide_unit : std::min(0.15 * lambda_ref, params.rx_wall);
        // O uses an equal-width guide. A 0.725 taper on 0.6 lambda is below cutoff.
        const bool o_mode = params.mode == "O";
        params.tx_ratio = kv_store.count("tx_ratio") ? number("tx_ratio") : (o_mode ? 1.0 : 0.725);
        params.rx_ratio = kv_store.count("rx_ratio") ? number("rx_ratio") : 1.0;
        params.tx_offset = kv_store.count("tx_offset") ? integer("tx_offset") : 10;
        params.rx_offset = kv_store.count("rx_offset") ? integer("rx_offset") : 10;
        params.flare_step = kv_store.count("flare_step") ? integer("flare_step") : 3;
        params.bend_step = kv_store.count("bend_step") ? integer("bend_step") : 2;
        if (params.tx_ratio<=0 || params.tx_ratio>1 || params.rx_ratio<=0 || params.rx_ratio>1 ||
            params.rx_margin<0 || params.rx_margin>params.rx_wall ||
            !params.tx_offset || !params.rx_offset || !params.flare_step || !params.bend_step)
            throw std::invalid_argument("Invalid guide, margin, port, segment step or horn length");
        auto profile = [&](const char* key) {
            std::string text = required(key);
            if (text.front()=='[' && text.back()==']') text=text.substr(1,text.size()-2);
            std::istringstream list(text);
            std::vector<double> v;
            std::string token;
            while (std::getline(list,token,',')) {
                token=trim(token);
                size_t used=0;
                double y=std::stod(token,&used);
                if (used!=token.size() || !std::isfinite(y))
                    throw std::invalid_argument(std::string("Invalid knot in ")+key);
                v.push_back(y);
            }
            if (v.size()<2 || text.back()==',' || v.front()!=0 || v.back()!=1 ||
                !std::is_sorted(v.begin(),v.end()))
                throw std::invalid_argument(std::string(key)+" must increase from 0 to 1");
            return v;
        };
        if (kv_store.count("tx_profile")) params.tx_profile = profile("tx_profile");
        else if (o_mode) params.tx_profile = {0,0.08142,0.17769,0.22621,0.30479,0.31742,0.38224,0.45018,0.57637,0.63255,0.69143,0.76256,0.81124,0.91476,1};
        else params.tx_profile = {0,0.1001,0.4308,0.5136,0.5401,0.6691,0.814,1};
        params.rx_profile = kv_store.count("rx_profile") ? profile("rx_profile") : std::vector<double>{0,1};
        if (kv_store.count("rx2_profile")) params.rx2_profile = profile("rx2_profile");
        else if (kv_store.count("rx_profile")) params.rx2_profile = params.rx_profile;
        else params.rx2_profile = {0,0.08710604415210731,0.39985561737222763,0.48050789796775795,0.5238986163799664,0.6845974314133797,0.8387339717329814,1};
        params.cut_limit = kv_store.count("cut_limit") ? number("cut_limit") : 6.8;
        if (params.cut_limit <= 0) throw std::invalid_argument("cut_limit must be positive");

        params.output_interval      = std::stoi(kv_store["output_interval"]);

        params.pml_cells            = std::stoi(kv_store["pml_cells"]);

    } catch (const std::exception& e) {
        std::cerr << "parse error:  " << e.what() << std::endl;
        return false;
    }

    return true;
}