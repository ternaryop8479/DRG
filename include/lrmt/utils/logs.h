/**
 * @file logs.h
 * @brief 日志及日志回调设计
 * @note 初始状态下，所有日志均处于开启状态，且回调使用std::cerr
 * @warn 日志回调不允许抛异常且不允许调用LRMT API
 * @author ternaryop8479
 * @date 2026-11-21
 */

#ifndef LRMT_INCLUDE_UTILS_LOGS_H
#define LRMT_INCLUDE_UTILS_LOGS_H

#include <string>

namespace lrmt {

// 日志回调类型
typedef void (*LogCallback)(const std::string &content);

void set_info_callback(LogCallback call_back); ///< 设置INFO及PROGRESS的日志回调
void set_warn_error_callback(LogCallback call_back); ///< 设置WARN及ERROR的日志回调
void set_debug_callback(LogCallback call_back); ///< 设置DEBUG的日志回调

void log_info(const std::string &content); ///< 输出INFO/PROGRESS日志
void log_warn_error(const std::string &content); ///< 输出WARN/ERROR日志
void log_debug(const std::string &content); ///< 输出DEBUG日志

} // namespace lrmt

#endif // LRMT_INCLUDE_UTILS_LOGS_H
