#pragma once
// hccore 动态库导出宏
#ifdef HCCORE_LIBRARY
#define HCCORE_API __declspec(dllexport)
#else
#define HCCORE_API __declspec(dllimport)
#endif
