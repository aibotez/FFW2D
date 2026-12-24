#ifndef ANT_GEOMETRY_HPP
#define ANT_GEOMETRY_HPP

#include <Kokkos_Core.hpp>
#include <cmath>

// ?? �����ṹ�壺ͳһ�������ߵ�ȫ����ת����
struct AntennaConfig {
    double theta;      // ��ת����
    double cos_t;      // ��ǰ������ң����� GPU ���ظ�����
    double sin_t;      // ��ǰ�������
    double center_x;   // ȫ����ת���� X
    double center_y;   // ȫ����ת���� Y
	//double join_x;
    
    // ���ؼ��γ���
    double local_src_x;
	mutable int src_i_inj;
    double src_j_start;
    double src_j_end;
	mutable int local_src_y_up;
	mutable int local_src_y_down;
    int wg_width,wall_thickness;
	double local_wg_back;     
    double local_wg_front;
    double local_horn_front; 
    //double local_wg_back_0;
	double horn_open;	
	
	
	void update_geometry(double local_src_y_up2, double local_src_y_down2) const {
        local_src_y_up = local_src_y_up2;
        local_src_y_down = local_src_y_down2;
    }


    AntennaConfig(double f, double dx, double theta_deg, double cx, double cy,int nx,
                  double horn_length_cells = 120.0, double horn_angle_deg = 12.0) {
        double pi = std::acos(-1.0);
        
        double c = 3e8;
        const double lambda = c / f;
        double W_waveguide_phys = 0.72 * lambda;
        int W_waveguide_cells = static_cast<int>(std::round(W_waveguide_phys / dx));
        if (W_waveguide_cells % 2 != 0) {
            W_waveguide_cells += 1;
        }

        //int local_horn_front = -1 * static_cast<int>(std::round(lambda * 2 / dx));

        theta = theta_deg * pi / 180.0;
        cos_t = std::cos(theta);
        sin_t = std::sin(theta);
        center_x = cx;
        center_y = cy;
		local_src_y_up = 0;
		local_src_y_down = 0;
		src_i_inj = 0;
		double horn_open_theta = horn_angle_deg * pi / 180.0;
		horn_open = std::sin(horn_open_theta);

    
        wg_width = W_waveguide_cells;
        
        src_j_start = 0.0 - wg_width / 2.0 + 2.0;
        src_j_end   = 0.0 + wg_width / 2.0 - 2.0;
		wall_thickness = 3;
		local_wg_back = 30.0;
		local_wg_front = 0.0;
		local_horn_front = -horn_length_cells; 
		local_src_x = local_wg_back+80;
    }

    // ?? ���ģ���ȫ���������� (i,j) ӳ���δ��ת�ı������� (lx, ly)
    // ���� KOKKOS_INLINE_FUNCTION ��ǣ��������� GPU (Device) �ڲ���ֱ�ӵ���
	
	
	
	KOKKOS_INLINE_FUNCTION 
	void to_local(int i, int j, double& lx, double& ly) const {
		// 1. ��������ȫ�����ĵ������λ��
		double dx_rot = static_cast<double>(i) - center_x;
		double dy_rot = static_cast<double>(j) - center_y;
		
		// ?? �ϸ����ӳ����ת (��ȫ����б����Ͷ��ر�׼��ˮƽ/��ֱ��������ϵ)
		lx =  dx_rot * cos_t - dy_rot * sin_t;
		ly = dx_rot * sin_t + dy_rot * cos_t;
	}
	
	KOKKOS_INLINE_FUNCTION 
	void to_global(double lx, double ly, int& i, int& j) const {
		// ?? �ϸ��������ת (�����ر�׼�� lx, ly ӳ���ȫ����б����)
		double dx_rot = lx * cos_t + ly * sin_t;
		double dy_rot = -lx * sin_t + ly * cos_t;
		
		// �������ĵ����꣬�ָ���ȫ��������������λ��
		double i_raw = dx_rot + center_x;
		double j_raw = dy_rot + center_y;
		
		// ?? ����������ʹ�� C++/Kokkos ֧�ֵĿ⺯�� std::round 
		// �����Զ��������ش��������͸������������룬�����������ξ�ݴ�λ�ͽض�©��
		i = static_cast<int>(std::round(i_raw));
		j = static_cast<int>(std::round(j_raw));
	}
	
	
};



template <typename ViewType>
void initialize_tilted_antenna2(ViewType is_metal_h, int nx, int ny, const AntennaConfig& config) {
	
	
	
}


template <typename ViewType>
void initialize_tilted_antenna(ViewType is_metal_h, int nx, int ny, int npml,const AntennaConfig& config) {
    double local_wg_back = config.local_wg_back;     
    double local_wg_front = config.local_wg_front;
    double local_horn_front = config.local_horn_front; 
    //double local_wg_back_0 = config.local_wg_back_0;
	//double horn_open = config.horn_open;
	
    int wall_thickness = config.wall_thickness;

    // Ԥ�������б�ǵ�����ֵ�������ڱ�������ϵ����ˮƽ���β���
    double tan_theta = config.sin_t / config.cos_t; 

    // ?? ���ģ�ͨ�����㷴�㣬��׼ץȡ���ϱڡ��� local_wg_back_0 = 60 ʱ��ȫ�� X ������λ��
    // ����������̶���ȫ��ֱ����������Ϊ����ͼ�ġ����Դ�ֱ���ǽ��
    //int end_i = 0, dummy_j = 0;
    //config.to_global(local_wg_back_0, config.wg_width / 2.0, end_i, dummy_j);
	
	int src_i=0,jtm=0;
	config.to_global(config.local_src_x/config.cos_t , 0, src_i, jtm);
	config.src_i_inj = src_i;
    config.src_i_inj = nx-(npml+10);


	int ads_jup=0,ads_jdown=10000;
    for(int i = 0; i < nx; i++) {
        for(int j = 0; j < ny; j++) {
            //is_metal_h(i, j) = 0; // Ĭ������

            // 1. �ռ�ħ�����ѵ�ǰ���ͶӰ��������б����ϵ
            double lx, ly;
            config.to_local(static_cast<double>(i), static_cast<double>(j), lx, ly);

            // =============================================================
            // ������һ��lx > 30 ֮�󣺽��봿ˮƽ���߲�������
            // =============================================================
            if (lx > local_wg_back) {
                
                // ?? ����������ֻ�е�ȫ������ i С������������ֱ�ǽ�ֹ�� end_i ʱ���Ż�ˮƽ�ܱ�
                //if (i <= end_i) {
                    double delta_lx = lx - local_wg_back;
                    double ly_center_offset = delta_lx * tan_theta; // ���μ��β�����

                    // ���㵱ǰλ�ö�Ӧ�Ĳ�����ܱ����ĸ߶�
                    double current_ly_up = (config.wg_width / 2.0) + ly_center_offset;
                    double current_ly_down = (-config.wg_width / 2.0) + ly_center_offset;
					
                    // ����ˮƽ�ϱ�
                    if (ly >= current_ly_up && ly < (current_ly_up + wall_thickness)) {
                        is_metal_h(i, j) = 1;
						if (i == src_i)
						{
							ads_jup = std::max(j, ads_jup);
						}
                    }
                    // ����ˮƽ�±�
                    if (ly <= current_ly_down && ly > (current_ly_down - wall_thickness)) {
                        is_metal_h(i, j) = 1;
						if (i == src_i){
							ads_jdown = std::min(j, ads_jdown);
						}
						
                    }
                //}
            }
            
            // =============================================================
            // ���������lx <= 30 ֮ǰ���ϸ�����ת�������б������������+��б������
            // =============================================================
            else {
                // --- A. ��б����ƽ�б� --- (0 <= lx <= 30)
                if (lx >= local_wg_front && lx <= local_wg_back) {
                    if (ly >= (config.wg_width / 2.0) && ly < (config.wg_width / 2.0 + wall_thickness)) {
                        is_metal_h(i, j) = 1;
                    }
                    if (ly <= (-config.wg_width / 2.0) && ly > (-config.wg_width / 2.0 - wall_thickness)) {
                        is_metal_h(i, j) = 1;
                    }
                }
                
                // --- B. ����������б�ſ���� --- (-35 <= lx < 0)
				double horn_limit_up  = local_horn_front; 
				double horn_limit_down = local_horn_front; // ?? ���Ĳ��������������ڱ������������ǰ�� 12 �����񣬲��뱻��תѹ���ĳ���

				// 1. ����������
				if (lx >= horn_limit_up && lx < local_wg_front) {
					
					double dx_horn = local_wg_front - lx; 
					double half_span = config.wg_width / 2.0 + dx_horn * config.horn_open; 
					
					if (ly >= half_span && ly < (half_span + wall_thickness)) {
						is_metal_h(i, j) = 1;
					}
				}

				// 2. ���������ȣ����������ø�Զ���Ӷ���ȫ���������������ȵȳ����ȽǶȣ�
				if (lx >= horn_limit_down && lx < local_wg_front) {
					double dx_horn = local_wg_front - lx; 
					double half_span = config.wg_width / 2.0 + dx_horn * config.horn_open; 
					
					if (ly <= -half_span && ly > (-half_span - wall_thickness)) {
						is_metal_h(i, j) = 1;
					}
				}
            }

        }
    }
	
	
	
	config.local_src_y_down  = ads_jdown;
	config.local_src_y_up=ads_jup;
}




#endif // GEOMETRY_HPP