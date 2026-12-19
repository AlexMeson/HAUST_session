#ifndef LUCKFOX_RKNN_V4L2_CAPTURE_H
#define LUCKFOX_RKNN_V4L2_CAPTURE_H

#include "opencv2/core/core.hpp"

class V4l2UsbCamera
{
public:
    V4l2UsbCamera();
    ~V4l2UsbCamera();

    /// @brief 定位uvc设备
    /// @return 
    static const char *findUvcDevice();

    /// @brief 打开设备
    /// @param device_path 设备路径(/dev/video?) 
    /// @param width 
    /// @param height 
    /// @return 
    bool open(const char *device_path, int width, int height);

    /// @brief 检查设备是否打开
    /// @return 
    bool isOpened() const;

    /// @brief 关闭设备
    void release();

    /// @brief 读取设备画面
    /// @param bgr cv::Mat容器
    /// @return 
    bool read(cv::Mat &bgr);


    int width() const;
    int height() const;

    
private:
    // v4l内部实现类
    struct Impl;
    Impl *impl_;
};

#endif
