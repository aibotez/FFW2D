#pragma once


struct FDTDConfig {
    int nx, ny;        // 2D 网格尺寸
    int npml;          // PML 吸收层厚度
    double dx, dy;     // 空间步长 (ddx, ddy)
    double dt;         // 时间步长
    double vc;         // 碰撞频率
    double f;          // 天线波源频率
};