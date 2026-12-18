// Copyright (c) 2023 by Rockchip Electronics Co., Ltd. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.


#ifndef _RKNN_DEMO_RETINAFACE_RV1106_H_
#define _RKNN_DEMO_RETINAFACE_RV1106_H_

#include "rknn_api.h"

#include <stdint.h>
#include <vector>
#include "rknn_api.h"

#include "opencv2/core/core.hpp"
#include "opencv2/highgui/highgui.hpp"
#include "opencv2/imgproc/imgproc.hpp"


/// @brief DMA 缓冲区信息
typedef struct
{
    char *dma_buf_virt_addr;    // DMA 缓冲区在 CPU 侧的虚拟地址
    int dma_buf_fd;             // DMA 缓冲区的文件描述符
    int size;                   // 缓冲区字节大小
}
rknn_dma_buf;


/// @brief 模型输入图像坐标系下的人脸矩形
typedef struct 
{
    int left;                   // 左边界横坐标
    int top;                    // 上边界纵坐标
    int right;                  // 右边界横坐标
    int bottom;                 // 下边界纵坐标
}
image_rect_t; 

/// @brief 模型输入图像坐标系下的二维点
typedef struct 
{
    int x;                      // 横坐标
    int y;                      // 纵坐标
}
point_t;


/// @brief 单张人脸的检测结果
typedef struct 
{
    image_rect_t box;           // 人脸框在模型输入图中的像素坐标
    float prop;                 // 人脸置信度
    point_t point[5];           // 面部五点关键点，依次为左眼、右眼、鼻尖、左嘴角和右嘴角
}
object_detect_result;

/// @brief 一帧图像的人脸检测结果集合
typedef struct 
{
    //int id;
    int count;                          // 实际输出的人脸数量，当前后处理最多写入 4 个
    object_detect_result results[128];  // 检测结果存储区，数组容量为 128
}
object_detect_result_list;


/// @brief RKNN 模型运行上下文
typedef struct 
{
    rknn_context rknn_ctx;                  // RKNN 模型实例句柄
    rknn_tensor_mem* max_mem;               // 双模型共享内部内存池，仅在内存共享分支使用
    rknn_tensor_mem* net_mem;               // 模型内部网络内存映射，仅在内存共享分支使用
    rknn_input_output_num io_num;           // 输入和输出张量数量
    rknn_tensor_attr* input_attrs;          // 输入张量属性副本，由 init 函数动态分配
    rknn_tensor_attr* output_attrs;         // 输出张量属性副本，由 init 函数动态分配
#if defined(RV1106_1103) 
    rknn_tensor_mem* input_mems[1];         // 输入张量零拷贝内存，RetinaFace 和 Facenet 均为单输入
    rknn_tensor_mem* output_mems[3];        // 输出张量零拷贝内存，RetinaFace 使用 3 个输出槽位
    rknn_dma_buf img_dma_buf;               // 图像 DMA 缓冲区，当前示例流程未使用
#endif
    int model_channel;                      // 模型输入通道数
    int model_width;                        // 模型输入宽度
    int model_height;                       // 模型输入高度
    
    bool is_quant;                          // 输出张量是否采用非对称量化
}
rknn_app_context_t;


/// @brief 初始化 RetinaFace 和 Facenet 两个模型
/// @param model_path RetinaFace 模型路径
/// @param model_path2 Facenet 模型路径
/// @param app_retinaface_ctx RetinaFace 运行上下文
/// @param app_facenet_ctx Facenet 运行上下文
/// @return 成功返回 0，失败返回 -1
int init_retinaface_facenet_model(const char *model_path, const char *model_path2,rknn_app_context_t *app_retinaface_ctx,rknn_app_context_t *app_facenet_ctx);

//retinaface
/// @brief 初始化 RetinaFace 模型并绑定零拷贝输入输出内存
/// @param model_path RetinaFace 模型路径
/// @param app_ctx RetinaFace 运行上下文
/// @return 成功返回 0，失败返回 -1
int init_retinaface_model(const char* model_path, rknn_app_context_t* app_ctx);


/// @brief 释放 RetinaFace 模型上下文和运行内存
/// @param app_ctx RetinaFace 运行上下文
/// @return 当前实现固定返回 0
/// @note 官方实现先销毁 rknn_ctx，再以已清零的句柄调用 rknn_destroy_mem，释放顺序后续需要重点确认
int release_retinaface_model(rknn_app_context_t* app_ctx);


/// @brief 执行 RetinaFace 推理并完成先验框解码和 NMS
/// @param app_ctx RetinaFace 运行上下文
/// @param od_results 输出人脸框、置信度和五点关键点
/// @return 成功返回 0，rknn_run 失败返回 -1
///
int inference_retinaface_model(rknn_app_context_t* app_ctx, object_detect_result_list* od_results);


/// @brief 将输入图像坐标按尺寸比例映射到输出图像坐标
/// @param input 作为坐标基准的输入图像
/// @param output 坐标映射的目标图像
/// @param x 待映射的横坐标，函数原地更新
/// @param y 待映射的纵坐标，函数原地更新
/// @return 无
void mapCoordinates(cv::Mat input, cv::Mat output, int *x, int *y);	

//facenet
/// @brief 初始化 Facenet 人脸特征提取模型
/// @param model_path Facenet 模型路径
/// @param app_ctx Facenet 运行上下文
/// @return 成功返回 0，失败返回 -1
int init_facenet_model(const char* model_path, rknn_app_context_t* app_ctx);


/// @brief 释放 Facenet 模型上下文和运行内存
/// @param app_ctx Facenet 运行上下文
/// @return 当前实现固定返回 0
/// @note 官方实现的上下文与内存释放顺序存在与 RetinaFace 相同的问题
int release_facenet_model(rknn_app_context_t* app_ctx);


/// @brief 将输入图像等比缩放并写入指定尺寸的输出图像
/// @param input 输入人脸图像
/// @param output 用于提供目标尺寸和输出内存的图像
/// @return 无
/// @note 当前实现只覆盖居中区域，不会主动清零四周填充区
void letterbox(cv::Mat input, cv::Mat output);


/// @brief 计算两个 128 维人脸特征的欧氏距离
/// @param output1 第一个人脸特征向量
/// @param output2 第二个人脸特征向量
/// @return 两个特征向量之间的欧氏距离
/// @note 函数名中的 duclidean 为官方保留拼写
float get_duclidean_distance(float *output1,float *output2);


/// @brief 对 Facenet 的量化输出进行反量化和 L2 归一化
/// @param app_ctx Facenet 运行上下文
/// @param output 模型输出的 128 字节量化特征
/// @param out_fp32 归一化后的 128 维浮点特征
/// @return 无
void output_normalization(rknn_app_context_t* app_ctx,uint8_t *output, float *out_fp32);

#endif 
