/**
 * @file logs.cpp
 * @brief 日志及日志回调实现
 * @author ternaryop8479
 * @date 2026-11-21
 */

#include "lrmt/utils/logs.h"
#include <atomic>
#include <iostream>

namespace lrmt {

static void default_log_callback(const std::string &content) {
	std::cerr << content << std::endl;
}

static std::atomic<LogCallback> info_callback = default_log_callback;
static std::atomic<LogCallback> warn_error_callback = default_log_callback;
static std::atomic<LogCallback> debug_callback = default_log_callback;

void set_info_callback(LogCallback call_back) {
	info_callback = call_back;
}
void set_warn_error_callback(LogCallback call_back) {
	warn_error_callback = call_back;
}
void set_debug_callback(LogCallback call_back) {
	debug_callback = call_back;
}

void log_info(const std::string &content) {
	LogCallback callback = info_callback.load(std::memory_order_relaxed);
	if (callback != nullptr)
		callback(content);
}
void log_warn_error(const std::string &content) {
	LogCallback callback = warn_error_callback.load(std::memory_order_relaxed);
	if (callback != nullptr)
		callback(content);
}
void log_debug(const std::string &content) {
	LogCallback callback = debug_callback.load(std::memory_order_relaxed);
	if (callback != nullptr)
		callback(content);
}

} // namespace lrmt
