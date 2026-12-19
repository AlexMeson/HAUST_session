#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include "retinaface_facenet.h"



/// @brief 校验命令行参数数量
/// @param argc 命令行参数数量
/// @return 参数数量合法返回 1，否则返回 0
static int32_t is_argument_count_valid(int argc);


/// @brief 将输入图像等比缩放并补边后写入模型输入内存
/// @param source 原始 OpenCV 图像
/// @param app_ctx RetinaFace 模型上下文
/// @param pad_x 左侧补边像素数
/// @param pad_y 顶部补边像素数
/// @return 模型输入图像相对原图的缩放比例
/// @note 模型元数据 rgb2bgr 为 true，因此直接传入 OpenCV 读取的 BGR 图像
static float prepare_input_image(const cv::Mat& source,
                                 const rknn_app_context_t& app_ctx,
                                 int32_t& pad_x,
                                 int32_t& pad_y);


/// @brief 将检测框映射回原图并绘制人脸框及置信度
/// @param image 用于绘制结果的输出图像
/// @param results RetinaFace 检测结果
/// @param scale 模型输入相对原图的缩放比例
/// @param pad_x 左侧补边像素数
/// @param pad_y 顶部补边像素数
/// @return 无
static void draw_face_results(cv::Mat& image,
                              const object_detect_result_list& results,
                              float scale,
                              int32_t pad_x,
                              int32_t pad_y);


/// @brief 执行单张图像的人脸检测并保存结果
/// @param model_path RKNN 模型文件路径
/// @param input_path 输入图像路径
/// @param output_path 输出图像路径
/// @return 成功返回 0，失败返回 -1
///
static int32_t run_face_detection(const char* model_path,
                                  const char* input_path,
                                  const char* output_path);



int main(int argc, char** argv)
{

    // 参数检查
    if(argc < 3 || argc > 4)
    {
        printf("usage: %s <rknn> <input.jpg> [output.jpg]\n", argv[0]);
        return -1;
    }
    // 确认输出文件名
    const char *output_path = (4 == argc) ? argv[3] : "output.jpg";

    // 执行人脸检测
    return run_face_detection(argv[1], argv[2], output_path);
}





static float prepare_input_image(const cv::Mat& source,
                                 const rknn_app_context_t& app_ctx,
                                 int32_t& pad_x,
                                 int32_t& pad_y)
{
    const float width_scale = static_cast<float>(app_ctx.model_width) / source.cols;
    const float height_scale = static_cast<float>(app_ctx.model_height) / source.rows;
    const float scale = std::min(width_scale, height_scale);

    const int32_t resized_width = static_cast<int32_t>(source.cols * scale);
    const int32_t resized_height = static_cast<int32_t>(source.rows * scale);

    cv::Mat resized_image;
    cv::resize(source, resized_image, cv::Size(resized_width, resized_height));

    cv::Mat model_input(app_ctx.model_height,
                        app_ctx.model_width,
                        CV_8UC3,
                        app_ctx.input_mems[0]->virt_addr);
    model_input.setTo(cv::Scalar(0, 0, 0));

    pad_x = (app_ctx.model_width - resized_width) / 2;
    pad_y = (app_ctx.model_height - resized_height) / 2;
    resized_image.copyTo(model_input(cv::Rect(pad_x, pad_y, resized_width, resized_height)));

    return scale;
}

static void draw_face_results(cv::Mat& image,
                              const object_detect_result_list& results,
                              float scale,
                              int32_t pad_x,
                              int32_t pad_y)
{
    for(int32_t index = 0; index < results.count; index++)
    {
        const object_detect_result& result = results.results[index];

        int32_t left = static_cast<int32_t>((result.box.left - pad_x) / scale);
        int32_t top = static_cast<int32_t>((result.box.top - pad_y) / scale);
        int32_t right = static_cast<int32_t>((result.box.right - pad_x) / scale);
        int32_t bottom = static_cast<int32_t>((result.box.bottom - pad_y) / scale);

        left = std::max(0, std::min(left, image.cols - 1));
        top = std::max(0, std::min(top, image.rows - 1));
        right = std::max(0, std::min(right, image.cols - 1));
        bottom = std::max(0, std::min(bottom, image.rows - 1));

        const cv::Rect face_rect(left, top, right - left, bottom - top);
        const cv::Scalar face_color(0, 255, 0);

        // 在图像中绘制矩形框
        cv::rectangle(image, face_rect, face_color, 2);

        char label[32] = {0};
        snprintf(label, sizeof(label), "face %.2f", result.prop);
        const int32_t text_y = (face_rect.y > 16) ? (face_rect.y - 5) : (face_rect.y + 16);

        // 在图像中绘制文本
        cv::putText(image,
                    label,
                    cv::Point(face_rect.x, text_y),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.55,
                    face_color,
                    1,
                    cv::LINE_AA);
    }
}


static int32_t run_face_detection(const char* model_path,
                                  const char* input_path,
                                  const char* output_path)
{
    /* 1. 获取原始图像数据 */
    // cv::Mat 是 Opencv 中用来存储图像的容器
    cv::Mat source_image = cv::imread(input_path, cv::IMREAD_COLOR);    // 按彩色3通道读取
    if(source_image.empty())    // 检查图像是否为空
    {
        printf("cannot read image: %s\n", input_path);
        return -1;
    }


    /* 2. 创建并初始化 rknn 上下文对象 */
    rknn_app_context_t app_ctx;
    memset(&app_ctx, 0x00, sizeof(app_ctx));
    // 初始化人脸检测模型
    if(0 != init_retinaface_model(model_path, &app_ctx))    // 加载 人脸检测 模型
    {
        printf("init_retinaface_model failed\n");
        return -1;
    }

    /* 3. 输入数据预处理 */
    int32_t pad_x = 0;  // 左侧补边像素数
    int32_t pad_y = 0;  // 顶部补边像素数
    const float scale = prepare_input_image(source_image, app_ctx, pad_x, pad_y);


    /* 4. 运行 NPU 推理检测，得到推理结果 */
    /* 5. 对于推理结果进行后处理 */
    object_detect_result_list results;
    memset(&results, 0, sizeof(results));
    if(0 != inference_retinaface_model(&app_ctx, &results))
    {
        printf("inference_retinaface_model failed\n");
        release_retinaface_model(&app_ctx);
        return -1;
    }

    /* 6. 将处理完毕的数据 以框标记形式绘制在图像中 */
    cv::Mat output_image = source_image.clone();
    draw_face_results(output_image, results, scale, pad_x, pad_y);

    /// 将结果图像保存到本地
    if(false == cv::imwrite(output_path, output_image))
    {
        printf("cannot write image: %s\n", output_path);
        release_retinaface_model(&app_ctx);
        return -1;
    }

    printf("detected faces: %d\n", results.count);
    printf("saved: %s\n", output_path);

    /* 7. 释放 rknn 资源 */
    release_retinaface_model(&app_ctx);
    return 0;
}
