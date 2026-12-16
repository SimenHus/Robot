#pragma once
#include <queue> // Adds queue functionality
#include <mutex> // Adds mutex functionality
#include <condition_variable> // Adds condition variable functionality
#include <functional>
#include <unordered_map>
#include <atomic>
#include <optional>

// Class to hold queue incoming events
template <typename T>
class ThreadSafeQueue {
private:
    std::queue<T> queue_;
    std::optional<T> latest_;
    bool onlyLatest = false;
    std::mutex mutex_; // Queue mutex
    std::condition_variable cv_; // Condition variable to allow async waiting
    std::atomic<bool> running_ = true;

public:
    inline void insert(T &msg) {
        std::lock_guard<std::mutex> lock(mutex_); // Lock mutex while inserting into queue
        if (!running_) {
            return;
        }

        if (onlyLatest) {
            latest_ = std::move(msg);
        }
        else {
            queue_.push(std::move(msg)); // Add event to queue. std::move since msg contains unique ptr
        }
        cv_.notify_one(); // Notify the condition variable that a new item is available in the queue
    };

    inline void stop() {
        std::lock_guard<std::mutex> lock(mutex_);
        running_ = false;
        latest_.reset();
        cv_.notify_all(); // Wake up EVERY thread waiting in waitAndPop
    }

    inline void setSingleItemQueue() {
        std::lock_guard<std::mutex> lock(mutex_);
        onlyLatest = true;
    }

    inline void setNormalQueue() {
        std::lock_guard<std::mutex> lock(mutex_);
        onlyLatest = false;
    }
    
    inline bool waitAndPop(T &msg) {
        std::unique_lock<std::mutex> lock(mutex_); // Lock mutex with flexible unique_lock. Necessary for cv_ waiting
        // [&]{return !queue_.empty();}: Anonymous function capturing all variables as reference [&] and returns true when the queue is not empty
        // Python equivalent to "lambda : return queue not empty
        if (onlyLatest) {
            cv_.wait(lock, [&] {return latest_.has_value() || !running_;}); // Wait until value is available or running signal turned off
        }
        else {
            cv_.wait(lock, [&]{return !queue_.empty() || !running_;}); // Wait until queue is not empty or running signal turned off
        }

        if (!running_) {
            return false;
        }
        
        // Reach this point when the queue is not empty
        if (onlyLatest) {
            msg = std::move(*latest_);
            latest_.reset();
        }
        else {
            msg = std::move(queue_.front()); // Get first item from queue. Use std::move since msg can contain unique ptr
            queue_.pop(); // Remove item from queue
        }
        
        return true;
    };
};