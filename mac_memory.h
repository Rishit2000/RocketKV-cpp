#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <nlohmann/json.hpp>
#ifdef __APPLE__
#include <mach/mach.h>
#endif

// Phase-local process accounting, rather than a lifetime high-water mark.
class MacMemorySampler {
public:
    explicit MacMemorySampler(bool enabled) : enabled_(enabled) {
#ifdef __APPLE__
        if (enabled_) {
            sample();
            worker_ = std::thread([this] {
                std::unique_lock<std::mutex> lock(mutex_);
                while (!wake_.wait_for(lock, std::chrono::milliseconds(10), [this] { return stopped_; })) sample();
            });
        }
#endif
    }
    ~MacMemorySampler() { stop(); }

    nlohmann::json finish() {
        stop();
#ifdef __APPLE__
        if (enabled_) sample();
#endif
        return {{"available", samples_ > 0}, {"samples", samples_},
                {"sampling_interval_ms", 10}, {"failed_samples", failures_},
                {"peak_phys_footprint_bytes", samples_ ? nlohmann::json(footprint_) : nlohmann::json(nullptr)},
                {"peak_resident_bytes", samples_ ? nlohmann::json(resident_) : nlohmann::json(nullptr)},
                {"peak_compressed_bytes", samples_ ? nlohmann::json(compressed_) : nlohmann::json(nullptr)}};
    }

private:
    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopped_ = true;
        }
        wake_.notify_one();
        if (worker_.joinable()) worker_.join();
    }
#ifdef __APPLE__
    void sample() {
        task_vm_info_data_t info{};
        mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
        if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS
                || count < TASK_VM_INFO_REV1_COUNT) {
            ++failures_;
            return;
        }
        ++samples_;
        footprint_ = std::max<uint64_t>(footprint_, info.phys_footprint);
        resident_ = std::max<uint64_t>(resident_, info.resident_size);
        compressed_ = std::max<uint64_t>(compressed_, info.compressed);
    }
#endif
    bool enabled_, stopped_ = false;
    uint64_t footprint_ = 0, resident_ = 0, compressed_ = 0, samples_ = 0, failures_ = 0;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::thread worker_;
};
