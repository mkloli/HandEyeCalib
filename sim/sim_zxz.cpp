// ZXZ 逆解数值推导: R = Rz(c)*Rx(b)*Rz(a), 展开
#define _USE_MATH_DEFINES
#include <Eigen/Dense>
#include <cstdio>
#include <cmath>

int main()
{
    const auto Rx = [](double t) { Eigen::Matrix3d m; m << 1,0,0, 0,cos(t),-sin(t), 0,sin(t),cos(t); return m; };
    const auto Rz = [](double t) { Eigen::Matrix3d m; m << cos(t),-sin(t),0, sin(t),cos(t),0, 0,0,1; return m; };
    const double a = 0.7, b = 0.4, c = 0.9;
    Eigen::Matrix3d R = Rz(c) * Rx(b) * Rz(a);
    printf("R =\n%.6f %.6f %.6f\n%.6f %.6f %.6f\n%.6f %.6f %.6f\n",
           R(0,0),R(0,1),R(0,2), R(1,0),R(1,1),R(1,2), R(2,0),R(2,1),R(2,2));
    // 理论展开 (Rz(c)Rx(b)Rz(a)):
    // R(0,0) = cc*ca - cs*sa*cb? 直接列标准 ZXZ (Z-X-Z, 先 a 后 b 后 c):
    // R = | ca*cc - sa*cb*sc,  -sa*cc - ca*cb*sc,  sb*sc |
    //     | ca*sc + sa*cb*cc,  -sa*sc + ca*cb*cc, -sb*cc |
    //     | sa*sb,              ca*sb,             cb    |
    printf("\ncheck: R(2,2)=%.6f cb=%.6f\n", R(2,2), cos(b));
    printf("b = acos(R(2,2)) = %.6f (expect %.6f)\n", acos(std::min(1.0,std::max(-1.0,R(2,2)))), b);
    printf("a = atan2(R(2,0), R(2,1)) = %.6f (expect %.6f)\n", atan2(R(2,0), R(2,1)), a);
    printf("c = atan2(-R(0,2), R(1,2))? = %.6f | atan2(R(0,2),-R(1,2))=%.6f (expect %.6f)\n",
           atan2(-R(0,2), R(1,2)), atan2(R(0,2), -R(1,2)), c);
    return 0;
}
