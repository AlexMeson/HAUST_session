
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <errno.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/ioctl.h>


#include "framebuffer.h"



int fb_open(fb_t *fb, const char *path)
{
    if( fb == NULL )
    {
        return -1;
    }
    // 打开设备
    if(-1 == (fb->m_fd = open(path, O_RDWR)) )
    {
        perror("open");
        return -1;
    }

    // 查询fb固定参数
    if(-1 == ioctl(fb->m_fd, FBIOGET_FSCREENINFO, &fb->m_finfo))
    {
        perror("ioctl FBIOGET_FSCREENINFO");
        return -1;
    }
    // 查询fb可变参数
    if(-1 == ioctl(fb->m_fd, FBIOGET_VSCREENINFO, &fb->m_vinfo))
    {
        perror("ioctl FBIOGET_FSCREENINFO");
        return -1;
    }
    // 同步上下文成员
    fb->m_width = fb->m_vinfo.xres;
    fb->m_height = fb->m_vinfo.yres;
    fb->m_bpp = fb->m_vinfo.bits_per_pixel;
    fb->m_pixelSize = fb->m_bpp / 8;
    
    // 调试参数信息
    printf("\n");
    printf("[%d x %d x %d]\n", fb->m_width, fb->m_height, fb->m_bpp);
    printf("Framebuffer memory length = %u\n", fb->m_finfo.smem_len);
    printf("Framebuffer row length    = %u\n", fb->m_finfo.line_length);
    
    // 获取显存地址（需要内存映射）
    fb->mapAddr = mmap(NULL, fb->m_finfo.smem_len, PROT_READ | PROT_WRITE, MAP_SHARED, fb->m_fd, 0);
    if( MAP_FAILED == fb->mapAddr )
    {
        perror("mmap");
        return -1;
    }
    
    printf("Framebuffer init compeleted.\n\n");
    return 0;
}



void fb_close(fb_t *fb)
{
    if( fb == NULL )
    {
        return;
    }
    // 解除内存映射
    munmap(fb->mapAddr, fb->m_finfo.smem_len);

    // 关闭设备
    close(fb->m_fd);
}


void fb_clear(fb_t *fb, uint32_t color)
{
    if( fb == NULL )
    {
        return;
    }
    for(int y = 0; y < fb->m_height; y++)
    {
        for(int x = 0; x < fb->m_width; x++)
        {
            fb_display_pixel(fb, x, y, color);
        }
    }
}


void fb_display_pixel(fb_t *fb, int x, int y, uint32_t color)
{
    if( fb == NULL )
    {
        return;
    }
    if( x < 0 || x >= fb->m_width || y < 0 || y > fb->m_height )
    {
        return;
    }

    uint8_t  *pen8 = fb->mapAddr + y * fb->m_finfo.line_length + x * fb->m_pixelSize;
    uint16_t *pen16 = (uint16_t *)pen8;
    uint32_t *pen32 = (uint32_t *)pen8;

    switch( fb->m_bpp )
    {
        case 8 : 
        {
            // 单色屏？RGB888 转 RGB332
        };
        case 16 : 
        {
            // RGB888 转 RGB565
            break;
        };
        case 32 : 
        {
            *pen32 = color;
            break;
        };
        default :
        {
            printf("Can not support %d bit-per-pixel.\n", fb->m_bpp);
        }
    }
}


/// @brief 显示一行数据（RGB888）
/// @param fb 屏幕
/// @param x 横坐标
/// @param y 纵坐标
/// @param line 行数据首地址
/// @param width 宽度（像素）
///
static void fb_display_line(fb_t *fb, int x, int y, const uint8_t *line, int width)
{
    int pixel_size = 3; // RGB888 24位 3字节 
    for(int i = 0; i < width * pixel_size; i += pixel_size)  // 以字节为单位
    {
        // 得到了一个像素点的数据
        int color = (line[i + 0] << 16) | (line[i + 1] << 8) | (line[i + 2]);
        // 写入数据
        fb_display_pixel(fb, x++, y, color);
    }
}


void fb_display_image(fb_t *fb, int x, int y, const uint8_t *image, int image_width, int image_height)
{
    const uint8_t *pline = image;
    for(int i = 0; i < image_height; i++)
    {
        fb_display_line(fb, x, y++, pline, image_width);
        pline += image_width * 3;   // RGB88 3字节
    }
}
