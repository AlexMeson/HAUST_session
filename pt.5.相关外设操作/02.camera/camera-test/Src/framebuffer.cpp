#include <memory>
#include <iostream>
#include <cmath>

#include <stdint.h>
#include <stdio.h>
#include <unistd.h>
#include <string.h>
#include <stdlib.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <assert.h>

#include "framebuffer.hpp"
#include "opencv2/opencv.hpp"

#ifdef HAVE_JPEG_CODEC
#include "JPEGCodec.hpp"
#endif


using namespace std;


static inline uint32_t rgb888_2_565(uint32_t color)
{
    return  ((color & 0xF80000) >> 8) |
            ((color & 0x00FC00) >> 5) |
            ((color & 0x0000F8) >> 3);
}


// 将 RGB565 像素 (16位) 转换为 RGB888 像素 (32位，按 0x00RRGGBB 排列)
static inline uint32_t rgb565_2_rgb888(uint16_t rgb565) 
{
    uint8_t r5 = (rgb565 >> 11) & 0x1F;  // 高5位
    uint8_t g6 = (rgb565 >> 5)  & 0x3F;  // 中间6位
    uint8_t b5 = rgb565         & 0x1F;  // 低5位

    uint8_t r8 = (r5 << 3) | (r5 >> 2);  // 5位 -> 8位 (r5>>2 取高3位补低位)
    uint8_t g8 = (g6 << 2) | (g6 >> 4);  // 6位 -> 8位 (g6>>4 取高2位补低位)
    uint8_t b8 = (b5 << 3) | (b5 >> 2);  // 5位 -> 8位

    return (r8 << 16) | (g8 << 8) | b8;  // 返回 0xRRGGBB 格式
}



static uint32_t shift_component(uint8_t value, uint32_t length, uint32_t offset);

/// @brief RGB888转fb32 
///
static uint32_t rgb888_to_fb32(uint8_t r, uint8_t g, uint8_t b, uint8_t a,
                               const struct fb_var_screeninfo &var);


CFramebuffer::CFramebuffer(std::string device_path)
{
    CFramebuffer(device_path.c_str());
}

CFramebuffer::CFramebuffer(const char *device_path)
{
    int ret = Open(device_path);
    assert(!ret);
}


CFramebuffer::~CFramebuffer()
{
    Close();
}


/// @brief 清屏
/// @note 会出现波纹 - 待处理 
/// 
void CFramebuffer::Clear(int color)
{
    for(size_t x = 0; x < m_width; x++)
    {
        for(size_t y = 0; y < m_height; y++)
        {
            DisplayPixel(x, y, color);
        }
    }
}


/// @brief 显示图像（RGB888）
/// 
void CFramebuffer::DisplayImage(const uint8_t *image, int image_width, int image_height, int x, int y, int channel)
{
    const uint8_t *pline = image;
    for(int i = 0; i < image_height; i++)
    {
        DisplayRow(x, y++, pline, image_width);
        pline += image_width * channel;
    }
}


void CFramebuffer::DisplayRow(int x, int y, const uint8_t *line, int image_width)
{
    uint32_t pixel_color = 0x00;
    for(int i = 0; i < image_width * 3; i += 3)
    {
        pixel_color = (line[i] << 16) | (line[i + 1] << 8) | line[i + 2];
        DisplayPixel(x++, y, pixel_color);
    }
}


/// @brief 设备初始化
///
int CFramebuffer::Open(const char *path)
{
    // 打开设备
    m_fd = open(path, O_RDWR);
    if( m_fd == -1 )
    {
        perror("open");
        return -1;
    }
    // 获取设备固定参数
    if(-1 == ioctl(m_fd, FBIOGET_FSCREENINFO, &m_finfo) )
    {
        perror("ioctl FBIOGET_FSCREENINFO");
        return -1;
    }
    // 获取设备可变参数
    if(-1 == ioctl(m_fd, FBIOGET_VSCREENINFO, &m_vinfo) )
    {
        perror("ioctl FBIOGET_VSCREENINFO");
        return -1;
    }
    m_width = m_vinfo.xres;
    m_height = m_vinfo.yres;
    m_bpp = m_vinfo.bits_per_pixel;
    m_pixelSize = m_bpp / 8;
    m_rowSize = m_width * m_pixelSize;
    m_colSize = m_height * m_pixelSize;
    m_visibleSize = m_width * m_height * m_pixelSize;
    
    // 内存映射
    m_memAddr = (uint8_t *)mmap(NULL, m_visibleSize, PROT_READ | PROT_WRITE, MAP_SHARED, m_fd, 0);
    if( m_memAddr == MAP_FAILED )
    {
        perror("mmap");
        return -1;
    }
    
    // 调试信息
    printf("====== Device fb0 init completed ======\n");
    printf("| width  | height | bpp  | memory size\n");
    printf("| %-7u| %-7u| %-5u| %u/%u\n", \
            m_width, m_height, m_bpp, m_visibleSize, m_finfo.smem_len);
    printf("=======================================\n");

    return 0;
}


/// @brief 关闭设备
///
int CFramebuffer::Close()
{
    munmap(m_memAddr, m_visibleSize);
    return close(m_fd);
}


/// @brief 显示单个像素点
///  
void CFramebuffer::DisplayPixel(int x, int y, int color)
{
    // 边界检查
    if( x < 0 || x >= (int)m_width || y < 0 || y >= (int)m_height)
    {
        return;
    }

    // 定位目标像素点地址
    uint8_t  *pen8  = m_memAddr + y * m_rowSize + x * m_pixelSize;
    uint16_t *pen16 = (uint16_t *)pen8;
    uint32_t *pen32 = (uint32_t *)pen8;

    switch( m_bpp )
    {
        case 16:    /* RGB888 转 RGB565 */
        {
            *pen16 = rgb888_2_565(color);
            break;
        }
        case 32:
        {
            // uint32_t value = rgb888_to_fb32((color >> 16) & 0xFF, (color >> 8) & 0xFF, color & 0xFF, (color >> 24) & 0xFF, m_vinfo);
            // printf("value = %#010x\n", value);
            *pen32 = color;
            break;
        }
        default:
        {
            printf("Can not support %d bpp.\n", m_bpp);
        }
    }
}


#ifdef HAVE_JPEG_CODEC
/// @brief 显示JPEG图像
/// 
void CFramebuffer::DisplayJPEG(const char *jpeg_image, int x, int y)
{
    CJPEGCodec *jpeg_codec = CJPEGCodec::instance();    // JPEG编解码单例
    std::unique_ptr<uint8_t []> output;
    int output_width;              
    int output_height;
    int output_components;

    // 进行解码
    jpeg_codec->Decode(jpeg_image, output, output_width, output_height, output_components);

    // 显示解码数据
    DisplayImage(output.get(), output_width, output_height, x, y, output_components);
}
#endif


#ifdef HAVE_JPEG_CODEC
void CFramebuffer::ScreenShot(const char *path)
{
    int rgb_size = m_width * m_height * 3;      // 为了存储屏幕rgb24数据预留的空间大小
    auto rgb24 = std::make_unique<uint8_t []>(rgb_size);

    int pixel_count = m_width * m_height;
    uint32_t rgb;
    uint8_t *input = rgb24.get();

    // 取出屏幕中所有像素点颜色数据存储在临时内存中
    for(int i = 0; i < pixel_count; i++)
    {
        rgb = rgb565_2_rgb888( *(uint16_t *)(m_memAddr + i * m_pixelSize) );
        input[0] = (uint8_t)((rgb >> 16) & 0xFF);
        input[1] = (uint8_t)((rgb >> 8 ) & 0xFF);
        input[2] = (uint8_t)((rgb >> 0 ) & 0xFF);
        input += 3;
    }
    if(-1 == CJPEGCodec::instance()->Encode(path, rgb24, m_width, m_height) )
    {
        printf("Screenshot failed.\n");
    }
}
#endif


void CFramebuffer::DisplayMat(cv::Mat &mat)
{
    if (mat.empty()) 
    {
        printf("DisplayMat: 图像为空\n");
        return;
    }

    // 确保图像为 BGR 彩色格式 (CV_8UC3)
    cv::Mat display_mat;
    if (mat.channels() == 1) 
    {
        // 灰度图 → BGR → RGB
        cv::cvtColor(mat, display_mat, cv::COLOR_GRAY2BGR);
        cv::cvtColor(display_mat, display_mat, cv::COLOR_BGR2RGB);
    } else if (mat.channels() == 3) 
    {
        // BGR → RGB
        cv::cvtColor(mat, display_mat, cv::COLOR_BGR2RGB);
    } else if (mat.channels() == 4) 
    {
        // BGRA → RGB（丢弃 Alpha）
        cv::cvtColor(mat, display_mat, cv::COLOR_BGRA2RGB);
    } else 
    {
        printf("DisplayMat: Can not support channels %d\n", mat.channels());
        return;
    }

    // 2. 计算居中位置
    int image_width = display_mat.cols;
    int image_height = display_mat.rows;
    
    int x = ((int)m_width - image_width) / 2;
    int y = ((int)m_height - image_height) / 2;
    
    // 如果图像大于屏幕，则缩放适配屏幕（保持宽高比）
    // if (image_width > (int)m_width || image_height > (int)m_height) 
    // {
    //     double scale_x = (double)m_width / image_width;
    //     double scale_y = (double)m_height / image_height;
    //     double scale = std::min(scale_x, scale_y) * 0.95;  // 留 5% 边距
        
    //     int new_width = (int)(image_width * scale);
    //     int new_height = (int)(image_height * scale);
        
    //     cv::resize(display_mat, display_mat, cv::Size(new_width, new_height), 
    //                0, 0, cv::INTER_LINEAR);
        
    //     image_width = display_mat.cols;
    //     image_height = display_mat.rows;
    //     x = (m_width - image_width) / 2;
    //     y = (m_height - image_height) / 2;
    // }

    // 3. 逐像素显示（调用已有的 DisplayImage）
    // DisplayImage 需要连续的 RGB888 数据
    DisplayImage(display_mat.data, image_width, image_height, x, y, 3);
}




uint32_t shift_component(uint8_t value, uint32_t length, uint32_t offset)
{
    if (length == 0)
    {
        return 0;
    }
    if (length >= 8)
    {
        return (uint32_t)value << offset;
    }
    return (uint32_t)(value >> (8 - length)) << offset;
}


uint32_t rgb888_to_fb32(uint8_t r, uint8_t g, uint8_t b, uint8_t a,
                               const struct fb_var_screeninfo &var)
{
    uint32_t pixel = 0;
    // 颜色偏移
    pixel |= shift_component(r, var.red.length, var.red.offset);
    pixel |= shift_component(g, var.green.length, var.green.offset);
    pixel |= shift_component(b, var.blue.length, var.blue.offset);
    pixel |= shift_component(a, var.transp.length, var.transp.offset);
    return pixel;
}
