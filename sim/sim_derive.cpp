// 符号推导 ZYX 分支的逆解: 数值展开验证
#define _USE_MATH_DEFINES
#include <Eigen/Dense>
#include <cstdio>
#include <cmath>

int main()
{
    const auto Rx = [](double t) { Eigen::Matrix3d m; m << 1,0,0, 0,cos(t),-sin(t), 0,sin(t),cos(t); return m; };
    const auto Ry = [](double t) { Eigen::Matrix3d m; m << cos(t),0,sin(t), 0,1,0, -sin(t),0,cos(t); return m; };
    const auto Rz = [](double t) { Eigen::Matrix3d m; m << cos(t),-sin(t),0, sin(t),cos(t),0, 0,0,1; return m; };
    // rpyToRotation ZYX: R = Rx(c) * Ry(b) * Rz(a)
    const double a = 0.7, b = 0.4, c = 0.9; // a=X角? 不, 签名 rpyToRotation(a,b,c) ZYX 分支 R = Rx(c)*Ry(b)*Rz(a)
    // 参数 p = [x,y,z, a,b,c] 其中 a 对应输入向量 p[3]. ZYX 分支把 p[3] 当 Z 角!
    // 看 ConfigPage/UI: RPY 输入是 rx ry rz, order=ZYX 时 rpyToRotation(rx,ry,rz, ZYX) => R = Rx(rz)*Ry(ry)*Rz(rx)
    Eigen::Matrix3d R = Rx(c) * Ry(b) * Rz(a);
    printf("R =\n%.6f %.6f %.6f\n%.6f %.6f %.6f\n%.6f %.6f %.6f\n",
           R(0,0),R(0,1),R(0,2), R(1,0),R(1,1),R(1,2), R(2,0),R(2,1),R(2,2));
    // 标准公式 (R = Rx(g)*Ry(b)*Rz(a), 即 "ZYX 顺序, a 绕 Z 最先"):
    // R(0,0) = cb*ca
    // R(0,1) = -cb*sa
    // R(0,2) = sb
    // R(1,0) = sa*cg + ca*sb*sg
    // R(2,0) = ca*sg - sa*sb*cg ... 直接数值验证候选:
    printf("\ncandidate: b=asin(R(0,2))=%.6f (expect %.6f)\n", asin(std::min(1.0, std::max(-1.0, R(0, 2)))), b);
    printf("a=atan2(-R(0,1),R(0,0))=%.6f (expect %.6f)\n", atan2(-R(0,1), R(0,0)), a);
    printf("c=atan2(-R(1,2),R(2,2))=%.6f (expect %.6f)\n", atan2(-R(1,2), R(2,2)), c);
    // ZXZ: R = Rz(c)*Rx(b)*Rz(a)
    Eigen::Matrix3d R2 = Rz(c) * Rx(b) * Rz(a);
    printf("\nZXZ R2(1,1)=%.6f expect cos(b)=%.6f\n", R2(1,1), cos(b));
    printf("b=acos(R2(1,1))=%.6f (expect %.6f)\n", acos(std::min(1.0, std::max(-1.0, R2(1,1)))), b);
    printf("a=atan2(R2(2,1)?-R2(0,1)?: 试 atan2(R2(0,1), -R2(2,1)) = %.6f (expect %.6f)\n", atan2(R2(0,1), -R2(2,1)), a);
    printf("c=atan2(R2(1,2), R2(1,0)) = %.6f (expect %.6f)\n", atan2(R2(1,2), R2(1,0)), c);
    return 0;
}
