#include <iostream>
#include <unistd.h>

#include <signal.h>

#include "v4l2_capture.h"
#include "framebuffer.hpp"
#include "CrosshairManager.hpp"


#define HAVE_CROSSHAIR


static volatile bool g_Runflag = true;


void SIGINT_Handler(int signum)
{
    g_Runflag = false;
}


int main() 
{

    CFramebuffer fb("/dev/fb0");    // 创建 fb 对象
    V4l2UsbCamera camera;           // 创建 usb-camera 对象
    cv::Mat mat;                    // 定义一个Mat容器 后续用来存储每一帧画面
    
    // 自动定位摄像头节点（/dev/video??）
    const char *uvc_device = V4l2UsbCamera::findUvcDevice();    
    if (!uvc_device) 
    {
        printf("UVC Device not found.\n");
        return -1;
    }
    printf("UVC Device : %s\n", uvc_device);
    
    // 打开摄像头
    if (false == camera.open(uvc_device, 640, 480)) 
    {
        printf("UVC Device open failed.\n");
        return -1;
    }
    printf("video - [%dx%d]\n", camera.width(), camera.height() );
    
    
#ifdef HAVE_CROSSHAIR
    CrosshairManager crosshair;
    if (!crosshair.Load("./crosshair.png", cv::Size(256, 256))) 
    {
        printf("加载失败\n");
    }
    crosshair.SetAlpha(0.9f);  // 透明度90%
#endif
    
    // 清屏
    fb.Clear();

    // 循环采集并显示
    while (g_Runflag) 
    {
        camera.read(mat);   // 读取一帧画面 存储到mat对象种
        
#ifdef HAVE_CROSSHAIR
        // 叠加准星
        crosshair.Overlay(mat);  // 默认居中
#endif
            
        // 显示到屏幕
        fb.DisplayMat(mat);
    }
    

    camera.release();

    return 0;
}