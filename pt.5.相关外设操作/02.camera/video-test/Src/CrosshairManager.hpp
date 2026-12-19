// CrosshairManager.hpp
#include <opencv2/opencv.hpp>
#include <string>

class CrosshairManager {
public:
    CrosshairManager();
    ~CrosshairManager();
    
    /// @brief 加载PNG准星图片
    /// @param path PNG文件路径
    /// @param size 期望大小（自动缩放），默认保持原尺寸
    /// @return 是否加载成功
    bool Load(const std::string &path, cv::Size size = cv::Size(0, 0));
    
    /// @brief 叠加到图像上
    /// @param frame 目标图像（BGR格式，会被修改）
    /// @param position 位置（-1表示居中）
    void Overlay(cv::Mat &frame, cv::Point position = cv::Point(-1, -1));
    
    /// @brief 设置透明度
    /// @param alpha 0.0(透明) ~ 1.0(不透明)
    void SetAlpha(float alpha) { alpha_ = std::max(0.0f, std::min(1.0f, alpha)); }
    
    /// @brief 设置缩放
    /// @param scale 缩放比例
    void SetScale(float scale) { scale_ = std::max(0.1f, scale); }
    
private:
    cv::Mat overlay_;        // 存储RGBA格式的准星图
    cv::Mat overlay_rgb_;    // RGB部分
    cv::Mat overlay_alpha_;  // Alpha通道
    float alpha_;
    float scale_;
    cv::Size original_size_;
    
    /// @brief 执行Alpha混合
    void AlphaBlend(cv::Mat &frame, const cv::Mat &fg, const cv::Mat &alpha, 
                    cv::Point pos, float alpha_factor);
};