// CrosshairManager.cpp
#include "CrosshairManager.hpp"
#include "opencv2/imgproc.hpp"
// #include "opencv2/imgcodecs.hpp"
#include <cmath>

CrosshairManager::CrosshairManager()
: alpha_(0.8f), scale_(1.0f)
{

}

CrosshairManager::~CrosshairManager() 
{
}


bool CrosshairManager::Load(const std::string &path, cv::Size size) 
{
    // 1. 以 RGBA 格式读取 PNG
    overlay_ = cv::imread(path, cv::IMREAD_UNCHANGED);
    if (overlay_.empty()) 
    {
        printf("加载准星失败: %s\n", path.c_str());
        return false;
    }
    
    // 2. 检查通道数（必须有Alpha通道）
    if (overlay_.channels() != 4) 
    {
        printf("PNG 必须包含 Alpha 通道 (RGBA)\n");
        return false;
    }
    
    original_size_ = overlay_.size();
    
    // 3. 如果指定了大小，进行缩放
    if (size.width > 0 && size.height > 0) 
    {
        cv::resize(overlay_, overlay_, size, 0, 0, cv::INTER_LINEAR);
    }
    
    // 4. 分离RGB和Alpha通道
    cv::Mat channels[4];
    cv::split(overlay_, channels);
    overlay_rgb_ = cv::Mat(overlay_.size(), CV_8UC3);
    overlay_alpha_ = channels[3].clone();
    
    // 合并RGB通道
    cv::Mat rgb_channels[3] = {channels[0], channels[1], channels[2]};
    cv::merge(rgb_channels, 3, overlay_rgb_);
    
    return true;
}

void CrosshairManager::Overlay(cv::Mat &frame, cv::Point position) {
    if (overlay_.empty() || frame.empty()) {
        return;
    }
    
    // 1. 计算放置位置
    if (position.x < 0 || position.y < 0) {
        // 居中显示
        position.x = (frame.cols - overlay_rgb_.cols) / 2;
        position.y = (frame.rows - overlay_rgb_.rows) / 2;
    }
    
    // 2. 边界检查
    cv::Rect roi_rect(position.x, position.y, 
                      overlay_rgb_.cols, overlay_rgb_.rows);
    roi_rect &= cv::Rect(0, 0, frame.cols, frame.rows);
    
    if (roi_rect.width <= 0 || roi_rect.height <= 0) {
        return;  // 完全在画面外
    }
    
    // 3. 裁剪准星到有效区域（如果部分在画面外）
    cv::Mat cropped_rgb = overlay_rgb_(cv::Rect(0, 0, roi_rect.width, roi_rect.height));
    cv::Mat cropped_alpha = overlay_alpha_(cv::Rect(0, 0, roi_rect.width, roi_rect.height));
    
    // 4. 执行Alpha混合
    AlphaBlend(frame, cropped_rgb, cropped_alpha, 
               cv::Point(roi_rect.x, roi_rect.y), alpha_);
}

void CrosshairManager::AlphaBlend(cv::Mat &frame, const cv::Mat &fg_rgb, 
                                   const cv::Mat &fg_alpha, 
                                   cv::Point pos, float alpha_factor) {
    // 对每个像素进行Alpha混合
    for (int y = 0; y < fg_rgb.rows; y++) {
        if (pos.y + y >= frame.rows) break;
        
        const uchar* fg_row = fg_rgb.ptr<uchar>(y);
        const uchar* alpha_row = fg_alpha.ptr<uchar>(y);
        uchar* frame_row = frame.ptr<uchar>(pos.y + y) + pos.x * 3;
        
        for (int x = 0; x < fg_rgb.cols; x++) {
            if (pos.x + x >= frame.cols) break;
            
            // Alpha值归一化 (0-255)
            float alpha = (alpha_row[x] / 255.0f) * alpha_factor;
            float beta = 1.0f - alpha;
            
            // 分别对BGR通道混合
            frame_row[0] = (uchar)(frame_row[0] * beta + fg_row[x * 3 + 0] * alpha);
            frame_row[1] = (uchar)(frame_row[1] * beta + fg_row[x * 3 + 1] * alpha);
            frame_row[2] = (uchar)(frame_row[2] * beta + fg_row[x * 3 + 2] * alpha);
            
            frame_row += 3;
        }
    }
}