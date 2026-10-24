// 推导: rpyToRotation XYZ 分支 R = Rz(c)*Ry(b)*Rx(a) 的元素展开, 求逆解公式
#define _USE_MATH_DEFINES
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cstdio>
#include <cmath>

int main()
{
    // R = Rz(c) Ry(b) Rx(a):
    // Ry(b) Rx(a) = | cb,  sb*sa,  sb*ca |
    //               | 0,   ca,   -sa    |
    //               | -sb, cb*sa, cb*ca |
    // Rz(c)*(...) = | cb*cc,  cc*sb*sa - cs*ca,  cc*sb*ca + cs*sa |
    //               | cb*cs,  cs*sb*sa + cc*ca,  cs*sb*ca - cc*sa |
    //               | -sb,    cb*sa,             cb*ca            |
    // 所以:
    //   R(2,0) = -sin(b)  ->  b = asin(-R(2,0))
    //   R(2,1) = cb*sa, R(2,2) = cb*ca  ->  a = atan2(R(2,1), R(2,2))
    //   R(0,0) = cb*cc, R(1,0) = cb*cs  ->  c = atan2(R(1,0), R(0,0))
    // 注意参数顺序: rpyToRotation(a,b,c,...) 中 a 是 X 角, b 是 Y 角, c 是 Z 角
    // rotationToRpy 输出 r(0)=a(X), r(1)=b(Y), r(2)=c(Z)
    // 验证:
    const double a = 30 * M_PI / 180, b = 45 * M_PI / 180, c = 60 * M_PI / 180;
    const auto Rx = [](double t) { Eigen::Matrix3d m; m << 1,0,0, 0,cos(t),-sin(t), 0,sin(t),cos(t); return m; };
    const auto Ry = [](double t) { Eigen::Matrix3d m; m << cos(t),0,sin(t), 0,1,0, -sin(t),0,cos(t); return m; };
    const auto Rz = [](double t) { Eigen::Matrix3d m; m << cos(t),-sin(t),0, sin(t),cos(t),0, 0,0,1; return m; };
    Eigen::Matrix3d R = Rz(c) * Ry(b) * Rx(a);
    printf("R(2,0)=%.6f  -sin(b)=%.6f\n", R(2, 0), -sin(b));
    printf("a = atan2(R(2,1),R(2,2)) = %.4f deg (expect 30)\n", atan2(R(2, 1), R(2, 2)) * 180 / M_PI);
    printf("b = asin(-R(2,0))        = %.4f deg (expect 45)\n", asin(-R(2, 0)) * 180 / M_PI);
    printf("c = atan2(R(1,0),R(0,0)) = %.4f deg (expect 60)\n", atan2(R(1, 0), R(0, 0)) * 180 / M_PI);
    // 而 rpyToRotation XYZ 分支: R = Rz(c)*Ry(b)*Rx(a) — 正是上面的定义!
    // 现行 rotationToRpy XYZ: a = atan2(R(2,1),R(2,2)) b = asin(-R(2,0)) c = atan2(R(1,0),R(0,0))  — 应该对!
    // 那测试为何 87/200 失败? 看输出: in=[9.44 125.39 -57.51] out=[-170.56 54.60 122.48]
    // out 三个角都不同但代表同一旋转? 检验: 这两组欧拉角生成的矩阵是否相同
    Eigen::Matrix3d R1 = Rz(-57.515 * M_PI / 180) * Ry(125.392 * M_PI / 180) * Rx(9.440 * M_PI / 180);
    Eigen::Matrix3d R2 = Rz(122.485 * M_PI / 180) * Ry(54.608 * M_PI / 180) * Rx(-170.560 * M_PI / 180);
    printf("in-matrix vs out-matrix max diff: %.3e\n", (R1 - R2).cwiseAbs().maxCoeff());
    // b>90° 时 asin 主值歧义: sin(b)=sin(180-b), atan2 也跳变 — 数学上仍是同一旋转, 只是不同的欧拉角组合
    return 0;
}
