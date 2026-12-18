#ifndef INC_FRAMEBUFFER_H
#define INC_FRAMEBUFFER_H


#include <unistd.h>
#include <linux/fb.h>
#include <stdint.h>

#define RED         0xFF0000
#define ORANGE      0xFF7F00
#define YELLOW      0xFFFF00
#define GREEN       0x00FF00
#define CYAN        0x00FFFF
#define BLUE        0x0000FF
#define PURPLE      0x7F00FF
#define GRAY        0x646464
#define BLACK       0x0
#define WHITE       0xFFFFFF


/*
    可视区域大小

    480 x 480 x 4 = 921600 字节

*/

typedef struct 
{

    int m_fd;                           // 设备描述符
    struct fb_fix_screeninfo m_finfo;   // fb固定参数
    struct fb_var_screeninfo m_vinfo;   // fb可变参数

    int32_t m_width;            // 宽（像素）
    int32_t m_height;           // 高（像素）
    int32_t m_bpp;              // 位深
    int32_t m_pixelSize;        // 像素点大小（字节）
    int32_t m_rowSize;          // 行大小（字节）
    uint8_t *mapAddr;

}
fb_t;


/// @brief fb设备初始化
/// @param fb 
/// @param path 设备路径
/// @return 成功返回0，失败返回-1
///
int fb_open(fb_t *fb, const char *path);


/// @brief 关闭释放fb设备
/// @param fb 目标对象
/// @return 
///
void fb_close(fb_t *fb);


/// @brief 清屏
/// @param fb 
/// @param color 颜色 
//
void fb_clear(fb_t *fb, uint32_t color);


/// @brief 显示一个像素点数据
/// @param fb 
/// @param x 横坐标
/// @param y 纵坐标
/// @param color 颜色
///
void fb_display_pixel(fb_t *fb, int x, int y, uint32_t color);



void fb_display_image(fb_t *fb, int x, int y, const uint8_t *image, int image_width, int image_height);


#endif /* INC_FRAMEBUFFER_H */