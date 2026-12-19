// V4L2 capture helper for USB cameras on Luckfox Pico.
/*

*/
#include <fcntl.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <errno.h>

#include "v4l2_capture.h"

#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/select.h>
#include <sys/time.h>
#include <unistd.h>
#include <stdio.h>
#include <string.h>


#include <cstdio>
#include <cstring>
#include <climits>

#include "opencv2/highgui/highgui.hpp"
#include "opencv2/imgproc.hpp"


#define USB_CAM_BUFFER_COUNT 4


// 摄像头内部实现类
struct V4l2UsbCamera::Impl
{
    /* usb camera 内部上下文成员 */
    int fd;
    int width;
    int height;
    int buffer_count;
    uint32_t pixel_format;
    void *buffers[USB_CAM_BUFFER_COUNT];            // 每个缓冲区位置（映射）
    size_t buffer_lengths[USB_CAM_BUFFER_COUNT];    // 每个缓冲区的大小
    bool streaming;

    Impl()
    : fd(-1)
    , width(0)
    , height(0)
    , buffer_count(0)
    , pixel_format(0)
    , streaming(false)
    {
        memset(buffers, 0, sizeof(buffers));
        memset(buffer_lengths, 0, sizeof(buffer_lengths));
    }
};


/// @brief ioctl封装
/// @param fd 
/// @param request 
/// @param arg 
/// @return 
/// @note  xioctl 对 ioctl 进行了封装，主要处理被信号中断的情况，保证V4L工作健壮性
///        当使用 ioctl 获取摄像头画面或其他操作时，如果遇到信号中断，程序会自动进行重试
static int xioctl(int fd, unsigned long request, void *arg)
{
    int ret;
    do
    {
        ret = ioctl(fd, request, arg);
    }
    while (ret < 0 && errno == EINTR);
    return ret;
}


/// @brief 查找UVC设备（USB Video Camera）
/// @return UVC设备路径
const char *V4l2UsbCamera::findUvcDevice()
{
    static char path[32];

    for (int i = 0; i < 64; i++)
    {
        // 从 video0 ~ video63 尝试遍历打开每一个video设备
        snprintf(path, sizeof(path), "/dev/video%d", i);
        int fd = ::open(path, O_RDWR | O_NONBLOCK);
        if (fd < 0)
        {
            continue;
        }
        /*
            struct v4l2_capability --- 视频设备功能和属性的核心数据结构
            用于确认设备兼容性并了解其能力
        */
        struct v4l2_capability cap;
        memset(&cap, 0, sizeof(cap));
        // 尝试读取刚刚打开的设备能力
        bool is_uvc = (xioctl(fd, VIDIOC_QUERYCAP, &cap) == 0) && (strncmp((const char *)cap.driver, "uvcvideo", 8)) == 0;
        close(fd);

        if (is_uvc)
        {
            return path;
        }
    }

    return NULL;
}

static bool try_set_format(int fd, __u32 pixel_format, int width, int height,
                           int &actual_width, int &actual_height)
{
    /*
        struct v4l2_format 是 V4L2 编程中用于描述和设置数据流格式的核心结构，是视频设备格式协商的接口规范
    */
    struct v4l2_format fmt;
    memset(&fmt, 0, sizeof(fmt));

    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;     // 设置为"单平面视频捕获"
    fmt.fmt.pix.width = width;                  // 画面宽度
    fmt.fmt.pix.height = height;                // 画面高度
    fmt.fmt.pix.pixelformat = pixel_format;     // 设置像素格式
    fmt.fmt.pix.field = V4L2_FIELD_ANY;         // 图像场序：默认使用逐行扫描

    // 设置图像格式
    if (xioctl(fd, VIDIOC_S_FMT, &fmt) < 0)
    {
        return false;
    }
    if (fmt.fmt.pix.pixelformat != pixel_format || fmt.fmt.pix.sizeimage == 0)
    {
        return false;
    }

    // 确认实际宽高
    actual_width = fmt.fmt.pix.width;
    actual_height = fmt.fmt.pix.height;
    return actual_width > 0 && actual_height > 0;
}


/// @brief YUV数据转BGR
/// @param src  
/// @param width 
/// @param height 
/// @param bgr 
/// @return 
static bool yuyv_to_bgr(const unsigned char *src, int width, int height,
                        cv::Mat &bgr)
{
    if (!src || width <= 0 || height <= 0)
    {
        return false;
    }

    // 构造一个cv::Mat容器，按照YUV格式存储捕获到的原始数据
    cv::Mat yuyv(height, width, CV_8UC2, const_cast<unsigned char *>(src));
    // 将yuv格式的数据 转换为 显示屏能操作的rgb数据（BGR）
    cv::cvtColor(yuyv, bgr, cv::COLOR_YUV2BGR_YUYV);
    // 检查是否成功
    return !bgr.empty();
}



static bool mjpeg_to_bgr(const unsigned char *src, size_t size, cv::Mat &bgr)
{
    if (size == 0 || size > INT_MAX)
    {
        return false;
    }

    cv::Mat encoded(1, (int)size, CV_8UC1, (void *)src);
    cv::Mat decoded = cv::imdecode(encoded, cv::IMREAD_COLOR);
    if (decoded.empty() || decoded.channels() != 3)
        return false;

    bgr = decoded;
    return true;
}



V4l2UsbCamera::V4l2UsbCamera()
: impl_(new Impl)
{

}


V4l2UsbCamera::~V4l2UsbCamera()
{
    release();
    delete impl_;
}


/// @brief 打开设备
/// 
bool V4l2UsbCamera::open(const char *device_path, int width, int height)
{
    // 保证其他的设备资源被释放
    release();

    // 参数检查
    if (!device_path || width <= 0 || height <= 0)
    {
        return false;
    }

    // 非阻塞模式打开设备
    impl_->fd = ::open(device_path, O_RDWR | O_NONBLOCK, 0);
    if (impl_->fd < 0)
    {
        printf("v4l2: open %s failed: %s\n", device_path, strerror(errno));
        return false;
    }

    // 查询设备能力
    struct v4l2_capability cap;
    memset(&cap, 0, sizeof(cap));
    if (xioctl(impl_->fd, VIDIOC_QUERYCAP, &cap) < 0)
    {
        printf("v4l2 [x]: VIDIOC_QUERYCAP failed on %s: %s\n", device_path, strerror(errno));
        release();
        return false;
    }

    // capabilities成员用来查询整个物理设备的能力，是相关能力数据的并集
    // V4L2_CAP_VIDEO_CAPTURE 字段用来检查当前设备是否支持视频捕获能力
    bool has_capture = (cap.capabilities & V4L2_CAP_VIDEO_CAPTURE) != 0;
    if (cap.capabilities & V4L2_CAP_DEVICE_CAPS)
    {
        has_capture = (cap.device_caps & V4L2_CAP_VIDEO_CAPTURE) != 0;
    }
    if (!has_capture)
    {
        printf("v4l2 [x]: %s is not a video capture device\n", device_path);
        release();
        return false;
    }

    // 用来存储格式设置完毕后的实际画面宽高
    int actual_width = 0;
    int actual_height = 0;

    // 优先设置为 YUV 格式
    if (try_set_format(impl_->fd, V4L2_PIX_FMT_YUYV, width, height, actual_width, actual_height))
    {
        impl_->pixel_format = V4L2_PIX_FMT_YUYV;
    }
    // 设置为 MJPEG 格式
    else if (try_set_format(impl_->fd, V4L2_PIX_FMT_MJPEG, width, height, actual_width, actual_height))
    {
        impl_->pixel_format = V4L2_PIX_FMT_MJPEG;
    }
    // YUV 或 MJPEG 方案都失败
    else
    {
        /*
            通过 VIDIOC_ENUM_FMT 逐个枚举设备支持的所有格式
            一旦设置成功立即退出循环
        */
        struct v4l2_fmtdesc desc;
        bool found = false;

        for (int i = 0; ; i++)
        {
            memset(&desc, 0, sizeof(desc));
            desc.index = i;
            desc.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;    // 设置为检查视频捕获能力
            // 开始检索
            if (xioctl(impl_->fd, VIDIOC_ENUM_FMT, &desc) < 0)
            {
                break;
            }
            if (desc.pixelformat != V4L2_PIX_FMT_YUYV && desc.pixelformat != V4L2_PIX_FMT_MJPEG)
            {
                continue;
            }

            if (try_set_format(impl_->fd, desc.pixelformat, width, height, actual_width, actual_height))
            {
                impl_->pixel_format = desc.pixelformat;
                found = true;
                break;
            }
        }

        if (!found)
        {
            printf("v4l2 [x]: no supported YUYV/MJPEG format on %s\n", device_path);
            release();
            return false;
        }
    }

    // 同步上下文数据
    impl_->width = actual_width & ~1;   // 宽度兼容为偶数（YUV格式要求：每两个像素组成一个YUYV单元，宽度必须是偶数，否则最后一个像素无法配对）
    impl_->height = actual_height;

    /*
        struct v4l2_requestbuffers 是 V4L2 规范中用于申请和配置视频流缓冲区的核心结构体
        VIDIOC_REQBUFS 用来指示驱动程序准备空间存储视频数据
    */
    // 为后续存储捕获的视频画面申请缓冲区
    struct v4l2_requestbuffers req = {0};
    req.count = USB_CAM_BUFFER_COUNT;           // 缓冲区数量
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;     // 明确缓冲区用途为视频捕获
    req.memory = V4L2_MEMORY_MMAP;              // 指定缓冲区内存的来源和管理方式（让内核分配内存）

    // 发起申请（申请好的内存在内核种）
    if (xioctl(impl_->fd, VIDIOC_REQBUFS, &req) < 0)
    {
        printf("v4l2 [x]: VIDIOC_REQBUFS failed: %s\n", strerror(errno));
        release();
        return false;
    }
    // 检查参数（确认设备实际分配的缓冲区数量能否满足使用）
    if (req.count < 2 || req.count > USB_CAM_BUFFER_COUNT)
    {
        printf("v4l2 [x]: driver returned unsupported buffer count %d\n", req.count);
        release();
        return false;
    }

    /*
        struct v4l2_buffer --- V4L2 中最核心的数据结构之一，代表了一个具体的缓冲区实例
        用于在应用程序和驱动程序之间传递视频帧数据
    */

    // 上下文数据同步
    impl_->buffer_count = req.count;

    // 查询每一块缓冲区并创建内存映射
    for (int i = 0; i < impl_->buffer_count; i++)
    {
        struct v4l2_buffer buf;
        memset(&buf, 0, sizeof(buf));
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;
        buf.index = i;

        // 查看缓冲区详细信息
        if (xioctl(impl_->fd, VIDIOC_QUERYBUF, &buf) < 0)
        {
            printf("v4l2 [x]: VIDIOC_QUERYBUF failed: %s\n", strerror(errno));
            release();
            return false;
        }
        // 建立内存映射到impl
        impl_->buffers[i] = mmap(NULL, buf.length, PROT_READ | PROT_WRITE, MAP_SHARED, impl_->fd, buf.m.offset);
        if (impl_->buffers[i] == MAP_FAILED)
        {
            impl_->buffers[i] = NULL;
            printf("v4l2 [x]: mmap failed: %s\n", strerror(errno));
            release();
            return false;
        }
        impl_->buffer_lengths[i] = buf.length;
    }
    /* 至此，程序清楚每一块用于摄像头捕获的缓冲区映射位置，以及映射大小 */

    // 所有缓冲区入队，通知驱动程序内存已就绪
    for (int i = 0; i < impl_->buffer_count; i++)
    {
        struct v4l2_buffer buf;
        memset(&buf, 0, sizeof(buf));
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;
        buf.index = i;

        if (xioctl(impl_->fd, VIDIOC_QBUF, &buf) < 0)   // 入队
        {
            printf("v4l2 [x]: VIDIOC_QBUF failed: %s\n", strerror(errno));
            release();
            return false;
        }
    }

    // 启动数据采集（准备阶段结束，设备开始工作）
    enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(impl_->fd, VIDIOC_STREAMON, &type) < 0)
    {
        printf("v4l2 [x]: VIDIOC_STREAMON failed: %s\n", strerror(errno));
        release();
        return false;
    }
    impl_->streaming = true;

    return true;
}


bool V4l2UsbCamera::isOpened() const
{
    return impl_->fd >= 0;
}


void V4l2UsbCamera::release()
{
    if (impl_->fd < 0)
    {
        return;
    }

    // 停止设备捕获工作
    if (impl_->streaming)
    {
        enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        xioctl(impl_->fd, VIDIOC_STREAMOFF, &type);
        impl_->streaming = false;
    }

    // 解除内存映射
    for (int i = 0; i < impl_->buffer_count; i++)
    {
        if (impl_->buffers[i])
        {
            munmap(impl_->buffers[i], impl_->buffer_lengths[i]);
            impl_->buffers[i] = NULL;
            impl_->buffer_lengths[i] = 0;
        }
    }

    // 释放内核缓冲区
    struct v4l2_requestbuffers req;
    memset(&req, 0, sizeof(req));
    req.count = 0;                              // 缓冲区数量设置为0 表示释放内存
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;     // 明确缓冲区用途为视频捕获
    req.memory = V4L2_MEMORY_MMAP;              // 指定缓冲区内存的来源和管理方式

    // 发起申请
    if (xioctl(impl_->fd, VIDIOC_REQBUFS, &req) < 0)
    {
        printf("v4l2 [x]: VIDIOC_REQBUFS(free) failed: %s\n", strerror(errno));
    }

    close(impl_->fd);
    impl_->fd = -1;
    impl_->width = 0;
    impl_->height = 0;
    impl_->buffer_count = 0;
    impl_->pixel_format = 0;

}


bool V4l2UsbCamera::read(cv::Mat &bgr)
{
    if (impl_->fd < 0 || impl_->buffer_count < 2)
    {
        return false;
    }

    fd_set fds;
    struct timeval timeout;
    FD_ZERO(&fds);
    FD_SET(impl_->fd, &fds);
    timeout.tv_sec = 2;
    timeout.tv_usec = 0;

    // 检查是否有可读数据
    int sel = select(impl_->fd + 1, &fds, NULL, NULL, &timeout);
    if (sel < 0)
    {
        printf("v4l2 [x]: select failed: %s\n", strerror(errno));
        return false;
    }
    if (sel == 0)
    {
        printf("v4l2 [!]: timeout waiting for frame\n");
        return false;
    }

    struct v4l2_buffer buf;
    memset(&buf, 0, sizeof(buf));
    buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    buf.memory = V4L2_MEMORY_MMAP;

    // 从驱动队列中取出已填充好数据的缓冲区
    if (xioctl(impl_->fd, VIDIOC_DQBUF, &buf) < 0)
    {
        if (errno != EAGAIN)
        {
            printf("v4l2: VIDIOC_DQBUF failed: %s\n", strerror(errno));
        }
        return false;
    }

    // 检查驱动是否返回异常的缓冲区索引
    if (buf.index >= (unsigned int)impl_->buffer_count)
    {
        printf("v4l2 [x]: invalid buffer index %u\n", buf.index);
        return false;
    }

    // 数据长度处理（取最小值防止数据溢出）
    size_t used = buf.bytesused;
    if (used > impl_->buffer_lengths[buf.index])
    {
        used = impl_->buffer_lengths[buf.index];
    }

    // 存储有数据缓冲区的地址 方便后续操作
    const unsigned char *data = (const unsigned char *)impl_->buffers[buf.index];
    bool ok = false;

    // 根据先前设置好的操作格式（YUV）进行处理转换
    if (impl_->pixel_format == V4L2_PIX_FMT_YUYV && used >= (size_t)impl_->width * impl_->height * 2)
    {
        // data ：指向原始捕获的yuv数据
        // 
        ok = yuyv_to_bgr(data, impl_->width, impl_->height, bgr);
    }
    else if (impl_->pixel_format == V4L2_PIX_FMT_MJPEG)
    {
        ok = mjpeg_to_bgr(data, used, bgr);
    }
    else
    {
        printf("v4l2 [!]: unexpected frame size %d\n", (int)used);
    }

    // 缓冲区重新入队
    if (xioctl(impl_->fd, VIDIOC_QBUF, &buf) < 0)
    {
        printf("v4l2: VIDIOC_QBUF failed: %s\n", strerror(errno));
    }

    return ok;
}

int V4l2UsbCamera::width() const
{
    return impl_->width;
}

int V4l2UsbCamera::height() const
{
    return impl_->height;
}
