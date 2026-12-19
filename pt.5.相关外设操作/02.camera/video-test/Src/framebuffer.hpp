#ifndef INC_CXX_FRAMEBUFFER_H
#define INC_CXX_FRAMEBUFFER_H


#include <iostream>
#include <string>

#include <linux/fb.h>

#include "opencv2/core/core.hpp"


class CFramebuffer;
using FB = CFramebuffer;


class CFramebuffer
{

public:
    enum E_fbcolor
    {
        RED    = 0xFF0000,
        ORANGE = 0xFF7F00,
        YELLOW = 0xFFFF00,
        GREEN  = 0x00FF00,
        CYAN   = 0x00FFFF,
        BLUE   = 0x0000FF,
        PURPLE = 0x7F00FF,
        WHITE  = 0xFFFFFF,
        BLACK  = 0x000000,
    };

public:
    /// 禁用无参构造
    CFramebuffer() = delete;

    /// @brief 有参构造
    /// @param device_path 设备路径 
    CFramebuffer(std::string device_path);
    CFramebuffer(const char *device_path);

    /// 禁用拷贝构造
    CFramebuffer(const CFramebuffer &obj) = delete;

    /// @brief 析构函数
    ~CFramebuffer();

public:
    /// @brief 清屏
    void Clear(int color = FB::BLACK);

    /// @brief 显示图像
    /// @param image 图像数组地址（取模）
    /// @param image_width 图像宽度
    /// @param image_height 图像高度
    /// @param x 显示横坐标
    /// @param y 显示纵坐标
    /// @param channel 颜色通道（默认24位彩色）
    void DisplayImage(const uint8_t *image, int image_width, int image_height, int x = 0, int y = 0, int channel = 3);

    /// 显示opencv::Mat数据
    void DisplayMat(cv::Mat &mat);

#ifdef HAVE_JPEG_CODEC
    /// @brief 显示JPEG图像
    /// @param jpeg_image 
    /// @param x 
    /// @param y 
    void DisplayJPEG(std::string jpeg_image, int x, int y)
    {
        DisplayJPEG(jpeg_image.c_str(), x, y);
    }
    void DisplayJPEG(const char *jpeg_image, int x, int y);

    /// @brief 截图
    /// @param path 存储位置
    void ScreenShot(const char *path = "/tmp/screenshot/");
#endif

    /// @brief 显示一行像素数据
    /// @param x 
    /// @param y 
    /// @param line 
    void DisplayRow(int x, int y, const uint8_t *line, int image_width);

    
private:
    /// @brief 设备初始化
    /// @param path 设备路径
    /// @return 
    int Open(const char *path);

    /// @brief 设备关闭
    /// @return 
    int Close();

    /// @brief 显示像素点
    /// @param x 
    /// @param y 
    /// @param color 
    void DisplayPixel(int x, int y, int color);



public:
    int       m_fd;           // 描述符
    uint8_t * m_memAddr;      // fb设备地址
    
    uint32_t m_width;
    uint32_t m_height;
    uint32_t m_bpp;
    uint32_t m_pixelSize;
    uint32_t m_rowSize;
    uint32_t m_colSize;
    uint32_t m_visibleSize;     // 可视区显存大小

    struct fb_fix_screeninfo m_finfo;   /// 固定参数
    struct fb_var_screeninfo m_vinfo;   /// 可变参数

};



#endif /* INC_CXX_FRAMEBUFFER_H */
