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

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "retinaface_facenet.h"

#include "rknn_box_priors.h"

// 置 1 时两个模型共享一块内部内存池，当前单人脸检测流程关闭该分支
#define USE_RKNN_MEM_SHARE 0



/// @brief 将浮点坐标限制在指定范围内
/// @param x 待限制的浮点值
/// @param min 最小值
/// @param max 最大值
/// @return 截断为整数后的范围内坐标
int clamp(float x, int min, int max) {
    if (x > max) return max;
    if (x < min) return min;
    return x;
}

/// @brief 打印输入或输出张量的维度、格式、类型和量化参数
/// @param attr 待打印的张量属性
/// @return 无
static void dump_tensor_attr(rknn_tensor_attr *attr)
{
    printf("  index=%d, name=%s, n_dims=%d, dims=[%d, %d, %d, %d], n_elems=%d, size=%d, fmt=%s, type=%s, qnt_type=%s, "
           "zp=%d, scale=%f\n",
           attr->index, attr->name, attr->n_dims, attr->dims[0], attr->dims[1], attr->dims[2], attr->dims[3],
           attr->n_elems, attr->size, get_format_string(attr->fmt), get_type_string(attr->type),
           get_qnt_type_string(attr->qnt_type), attr->zp, attr->scale);
}


int init_retinaface_model(const char *model_path, rknn_app_context_t *app_ctx)
{
    int ret;
    int model_len = 0;
    char *model;
    rknn_context ctx = 0;

    /// 初始化并加载模型文件
    /// 通过磁盘文件路径加载 .rknn 文件
    /// 默认使用高优先级处理
    ret = rknn_init(&ctx, (char *)model_path, 0, 0, NULL);
    if (ret < 0)
    {
        printf("rknn_init fail! ret = %d\n", ret);
        return -1;
    }

    
    rknn_input_output_num io_num;   // 用于存储输入输出数量（Tensor）

    /// 查询模型信息（主要为了获取模型内部的参数）
    ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret != RKNN_SUCC)
    {
        printf("rknn_query fail! ret = %d\n", ret);
        return -1;
    }
    printf("model input num: %d, output num: %d\n", io_num.n_input, io_num.n_output);

    // 获取模型的输入具体信息
    printf("input tensors:\n");
    rknn_tensor_attr input_attrs[io_num.n_input];   // 用于存储具体输入信息
    memset(input_attrs, 0, sizeof(input_attrs));
    for (int i = 0; i < io_num.n_input; i++)
    {
        input_attrs[i].index = i;
        ret = rknn_query(ctx, RKNN_QUERY_NATIVE_INPUT_ATTR, &(input_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC)
        {
            printf("rknn_query fail! ret=%d\n", ret);
            return -1;
        }
        dump_tensor_attr(&(input_attrs[i]));    // 调试信息输出
    }
    
    /// 零拷贝模式必须查询 NPU 原生输出布局，RetinaFace 固定有 3 个输出张量
    // 获取模型输出的具体信息
    printf("output tensors:\n");
    rknn_tensor_attr output_attrs[io_num.n_output];     // 存储模型输出数据
    memset(output_attrs, 0, sizeof(output_attrs));
    for (int i = 0; i < io_num.n_output; i++)
    {
        output_attrs[i].index = i;
        //When using the zero-copy API interface, query the native output tensor attribute
        ret = rknn_query(ctx, RKNN_QUERY_NATIVE_NHWC_OUTPUT_ATTR, &(output_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC)
        {
            printf("rknn_query fail! ret=%d\n", ret);
            return -1;
        }
        dump_tensor_attr(&(output_attrs[i]));
    }


    // 将输入声明为 UINT8 和 NHWC 后，归一化与量化由 NPU 内部融合完成
    // 实际输入缓冲区按 BGR 三通道逐像素排列
    input_attrs[0].type = RKNN_TENSOR_UINT8;
    // default fmt is NHWC,1106 npu only support NHWC in zero copy mode
    input_attrs[0].fmt = RKNN_TENSOR_NHWC;
    printf("input_attrs[0].size_with_stride = %d\n", input_attrs[0].size_with_stride);
    // 申请好的输入零拷贝内存直接同步给上下文参数
    app_ctx->input_mems[0] = rknn_create_mem(ctx, input_attrs[0].size_with_stride);

    // Set input tensor memory
    ret = rknn_set_io_mem(ctx, app_ctx->input_mems[0], &input_attrs[0]);
    if (ret < 0) {
        printf("input_mems rknn_set_io_mem fail! ret=%d\n", ret);
        return -1;
    }

    // 三个输出分别是人脸框回归、分类得分和五点关键点
    // Set output tensor memory
    for (uint32_t i = 0; i < io_num.n_output; ++i) 
    {
        app_ctx->output_mems[i] = rknn_create_mem(ctx, output_attrs[i].size_with_stride);
        printf("output mem [%d] = %d \n",i ,output_attrs[i].size_with_stride);
        ret = rknn_set_io_mem(ctx, app_ctx->output_mems[i], &output_attrs[i]);
        if (ret < 0) 
        {
            printf("output_mems rknn_set_io_mem fail! ret=%d\n", ret);
            return -1;
        }
    }

    // 将 RKNN 句柄和张量属性保存到应用上下文，供后续推理与反量化使用
    // Set to context
    app_ctx->rknn_ctx = ctx;

    // 在模型初始化阶段记录输出张量是否采用非对称仿射量化，供后续后处理判断是否需要反量化
    if (output_attrs[0].qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC)
    {
        app_ctx->is_quant = true;
    }
    else
    {
        app_ctx->is_quant = false;
    }

    // input_attrs 和 output_attrs 必须在堆上保留副本，函数返回后栈上数组会失效
    app_ctx->io_num = io_num;
    app_ctx->input_attrs = (rknn_tensor_attr *)malloc(io_num.n_input * sizeof(rknn_tensor_attr));
    memcpy(app_ctx->input_attrs, input_attrs, io_num.n_input * sizeof(rknn_tensor_attr));
    app_ctx->output_attrs = (rknn_tensor_attr *)malloc(io_num.n_output * sizeof(rknn_tensor_attr));
    memcpy(app_ctx->output_attrs, output_attrs, io_num.n_output * sizeof(rknn_tensor_attr));

    // 根据张量属性推导模型输入尺寸，RetinaFace 为 640×640×3
    if (input_attrs[0].fmt == RKNN_TENSOR_NCHW) 
    {
        printf("model is NCHW input fmt\n");
        app_ctx->model_channel = input_attrs[0].dims[1];
        app_ctx->model_height  = input_attrs[0].dims[2];
        app_ctx->model_width   = input_attrs[0].dims[3];
    }
    else 
    {
        printf("model is NHWC input fmt\n");
        app_ctx->model_height  = input_attrs[0].dims[1];
        app_ctx->model_width   = input_attrs[0].dims[2];
        app_ctx->model_channel = input_attrs[0].dims[3];
    } 
    // 输出调试信息
    printf("model input height=%d, width=%d, channel=%d\n",
           app_ctx->model_height, app_ctx->model_width, app_ctx->model_channel);

    return 0;
}



int init_retinaface_facenet_model(const char *model_path, const char *model_path2,rknn_app_context_t *app_retinaface_ctx,rknn_app_context_t *app_facenet_ctx)
{
    int ret;
    int model_len = 0;
    char *model;
    rknn_context ctx_retinaface = 0;
    rknn_context ctx_facenet = 0;

#if USE_RKNN_MEM_SHARE
    // 两个模型先后加载并查询各自内部内存需求
    //retinaface
    printf("init retinaface\n");
    rknn_init(&ctx_retinaface, (char *)model_path, 0, RKNN_FLAG_MEM_ALLOC_OUTSIDE, NULL);
    rknn_mem_size mem_size_retinaface;
    rknn_query(ctx_retinaface, RKNN_QUERY_MEM_SIZE, &mem_size_retinaface, sizeof(mem_size_retinaface)); //查询分配给网络的内存大小

    //facenet
    printf("init facenet\n");
    rknn_init(&ctx_facenet, (char *)model_path2, 0, RKNN_FLAG_MEM_ALLOC_OUTSIDE, NULL);
    rknn_mem_size mem_size_facenet;
    rknn_query(ctx_facenet, RKNN_QUERY_MEM_SIZE, &mem_size_facenet, sizeof(mem_size_facenet)); //查询分配给网络的内存大小

    // 取两个模型内部内存的较大值作为共享内存池总大小
    uint32_t max_interal_size = (mem_size_retinaface.total_internal_size > mem_size_facenet.total_internal_size)?
                                mem_size_retinaface.total_internal_size : mem_size_facenet.total_internal_size;
                                 
    //uint32_t max_interal_size = mem_size_retinaface.total_internal_size + mem_size_facenet.total_internal_size;
    

    printf("max internal mem size = %d\n",max_interal_size);

    //alloc memory
    printf("Alloc memory\n");
    app_retinaface_ctx->max_mem = rknn_create_mem(ctx_retinaface,max_interal_size);
    app_retinaface_ctx->net_mem = rknn_create_mem_from_fd(ctx_retinaface,app_retinaface_ctx->max_mem->fd,       //内存文件描述符
                                                            app_retinaface_ctx->max_mem->virt_addr,             //内存的虚拟地址
                                                            mem_size_retinaface.total_internal_size,            //内存大小
                                                            0);
    rknn_set_internal_mem(ctx_retinaface,app_retinaface_ctx->net_mem);
    printf("Alloc retinaface memory success\n");

    // Facenet 从同一 DMA 内存池的 RetinaFace 内存偏移之后开始映射
    // @todo 当前 max_interal_size 只取较大值，但这里又按偏移切分，两者同时非零时可能越界
    app_facenet_ctx->net_mem    = rknn_create_mem_from_fd(ctx_facenet,app_retinaface_ctx->max_mem->fd,    
                                                            app_retinaface_ctx->max_mem->virt_addr + mem_size_retinaface.total_internal_size,
                                                            mem_size_facenet.total_internal_size,
                                                            0);
    rknn_set_internal_mem(ctx_facenet,app_facenet_ctx->net_mem); 
    printf("Alloc facenet memory success\n");
#else

    // 默认路径下两个模型分别由 RKNN 运行库分配内部内存
    //retinaface
    printf("init retinaface\n");
    rknn_init(&ctx_retinaface, (char *)model_path, 0, 0, NULL);

    //facenet
    printf("init facenet\n");
    rknn_init(&ctx_facenet, (char *)model_path2, 0, 0, NULL);

#endif


    //-----------------------------------
    // Retinaface in/output Setting
    printf("Retinaface Info\n");
    // Get Model Input Output Number
    rknn_input_output_num io_num;
    ret = rknn_query(ctx_retinaface, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret != RKNN_SUCC)
    {
        printf("rknn_query fail! ret=%d\n", ret);
        return -1;
    }
    printf("model input num: %d, output num: %d\n", io_num.n_input, io_num.n_output);

    // Get Model Input Info
    printf("input tensors:\n");
    rknn_tensor_attr input_attrs[io_num.n_input];
    memset(input_attrs, 0, sizeof(input_attrs));
    for (int i = 0; i < io_num.n_input; i++)
    {
        input_attrs[i].index = i;
        ret = rknn_query(ctx_retinaface,
                        RKNN_QUERY_NATIVE_INPUT_ATTR,
                        &(input_attrs[i]),
                        sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC)
        {
            printf("rknn_query fail! ret=%d\n", ret);
            return -1;
        }
        dump_tensor_attr(&(input_attrs[i]));
    }

    // Get Model Output Info
    printf("output tensors:\n");
    rknn_tensor_attr output_attrs[io_num.n_output];
    memset(output_attrs, 0, sizeof(output_attrs));
    for (int i = 0; i < io_num.n_output; i++)
    {
        output_attrs[i].index = i;
        //When using the zero-copy API interface, query the native output tensor attribute
        ret = rknn_query(ctx_retinaface,
                        RKNN_QUERY_NATIVE_NHWC_OUTPUT_ATTR,
                        &(output_attrs[i]),
                        sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC)
        {
            printf("rknn_query fail! ret=%d\n", ret);
            return -1;
        }
        dump_tensor_attr(&(output_attrs[i]));
    }

    // default input type is int8 (normalize and quantize need compute in outside)
    // if set uint8, will fuse normalize and quantize to npu
    input_attrs[0].type = RKNN_TENSOR_UINT8;
    // default fmt is NHWC,1106 npu only support NHWC in zero copy mode
    input_attrs[0].fmt = RKNN_TENSOR_NHWC;
    printf("input_attrs[0].size_with_stride=%d\n", input_attrs[0].size_with_stride);
    app_retinaface_ctx->input_mems[0] = rknn_create_mem(ctx_retinaface, input_attrs[0].size_with_stride);
    // Set input tensor memory
    ret = rknn_set_io_mem(ctx_retinaface, app_retinaface_ctx->input_mems[0], &input_attrs[0]);
    if (ret < 0) {
        printf("input_mems rknn_set_io_mem fail! ret=%d\n", ret);
        return -1;
    }

    // Set output tensor memory
    for (uint32_t i = 0; i < io_num.n_output; ++i) {
        app_retinaface_ctx->output_mems[i] = rknn_create_mem(ctx_retinaface, output_attrs[i].size_with_stride);
        printf("output mem [%d] = %d \n",i ,output_attrs[i].size_with_stride);
        ret = rknn_set_io_mem(ctx_retinaface, app_retinaface_ctx->output_mems[i], &output_attrs[i]);
        if (ret < 0) {
            printf("output_mems rknn_set_io_mem fail! ret=%d\n", ret);
            return -1;
        }
    }

    // Set to context
    app_retinaface_ctx->rknn_ctx = ctx_retinaface;

    // TODO
    if (output_attrs[0].qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC)
    {
        app_retinaface_ctx->is_quant = true;
    }
    else
    {
        app_retinaface_ctx->is_quant = false;
    }

    app_retinaface_ctx->io_num = io_num;
    
    app_retinaface_ctx->input_attrs = (rknn_tensor_attr *)malloc(io_num.n_input * sizeof(rknn_tensor_attr));
    memcpy(app_retinaface_ctx->input_attrs, input_attrs, io_num.n_input * sizeof(rknn_tensor_attr));
    
    app_retinaface_ctx->output_attrs = (rknn_tensor_attr *)malloc(io_num.n_output * sizeof(rknn_tensor_attr));
    memcpy(app_retinaface_ctx->output_attrs, output_attrs, io_num.n_output * sizeof(rknn_tensor_attr));

    printf("model is NHWC input fmt\n");
    app_retinaface_ctx->model_height  = input_attrs[0].dims[1];
    app_retinaface_ctx->model_width   = input_attrs[0].dims[2];
    app_retinaface_ctx->model_channel = input_attrs[0].dims[3];

    //-----------------------------------------
    // Facenet in/output Setting 
    printf("Facenet Info\n");
    // Get Model Input Output Number
    rknn_input_output_num io_num_facenet;
    rknn_query(ctx_facenet, RKNN_QUERY_IN_OUT_NUM, &io_num_facenet, sizeof(io_num_facenet));
    printf("model input num: %d, output num: %d\n", io_num_facenet.n_input, io_num_facenet.n_output);

    // Get Model Input Info
    printf("input tensors:\n");
    rknn_tensor_attr input_attrs_facenet[io_num_facenet.n_input];
    memset(input_attrs_facenet, 0, sizeof(input_attrs_facenet));
    for (int i = 0; i < io_num_facenet.n_input; i++)
    {
        input_attrs_facenet[i].index = i;
        ret = rknn_query(ctx_facenet, RKNN_QUERY_NATIVE_INPUT_ATTR, &(input_attrs_facenet[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC)
        {
            printf("rknn_query fail! ret=%d\n", ret);
            return -1;
        }
        dump_tensor_attr(&(input_attrs_facenet[i]));
    }

    // Get Model Output Info
    printf("output tensors:\n");
    rknn_tensor_attr output_attrs_facenet[io_num_facenet.n_output];
    memset(output_attrs_facenet, 0, sizeof(output_attrs_facenet));
    for (int i = 0; i < io_num_facenet.n_output; i++)
    {
        output_attrs_facenet[i].index = i;
        //When using the zero-copy API interface, query the native output tensor attribute
        ret = rknn_query(ctx_facenet, RKNN_QUERY_NATIVE_NHWC_OUTPUT_ATTR, &(output_attrs_facenet[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC)
        {
            printf("rknn_query fail! ret=%d\n", ret);
            return -1;
        }
        dump_tensor_attr(&(output_attrs_facenet[i]));
    }

    // default input type is int8 (normalize and quantize need compute in outside)
    // if set uint8, will fuse normalize and quantize to npu
    // @todo 此处操作的是 RetinaFace 的 input_attrs，而不是 input_attrs_facenet，启用双模型联合初始化前需要核对
    input_attrs[0].type = RKNN_TENSOR_UINT8;
    // default fmt is NHWC,1106 npu only support NHWC in zero copy mode
    input_attrs[0].fmt = RKNN_TENSOR_NHWC;
    printf("input_attrs[0].size_with_stride=%d\n", input_attrs_facenet[0].size_with_stride);
    app_facenet_ctx->input_mems[0] = rknn_create_mem(ctx_facenet, input_attrs_facenet[0].size_with_stride);

    // Set input tensor memory
    ret = rknn_set_io_mem(ctx_facenet, app_facenet_ctx->input_mems[0], &input_attrs_facenet[0]);
    if (ret < 0) {
        printf("input_mems rknn_set_io_mem fail! ret=%d\n", ret);
        return -1;
    }

    // Set output tensor memory
    for (uint32_t i = 0; i < io_num_facenet.n_output; ++i) {
        app_facenet_ctx->output_mems[i] = rknn_create_mem(ctx_facenet, output_attrs_facenet[i].size_with_stride);
        printf("output mem [%d] = %d \n",i ,output_attrs_facenet[i].size_with_stride);
        ret = rknn_set_io_mem(ctx_facenet, app_facenet_ctx->output_mems[i], &output_attrs_facenet[i]);
        if (ret < 0) {
            printf("output_mems rknn_set_io_mem fail! ret=%d\n", ret);
            return -1;
        }
    }
    // Set to context
    app_facenet_ctx->rknn_ctx = ctx_facenet;

    // TODO
    if (output_attrs_facenet[0].qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC)
    {
        app_facenet_ctx->is_quant = true;
    }
    else
    {
        app_facenet_ctx->is_quant = false;
    }

    app_facenet_ctx->io_num = io_num_facenet;
    app_facenet_ctx->input_attrs = (rknn_tensor_attr *)malloc(io_num_facenet.n_input * sizeof(rknn_tensor_attr));
    memcpy(app_facenet_ctx->input_attrs, input_attrs_facenet, io_num_facenet.n_input * sizeof(rknn_tensor_attr));
    app_facenet_ctx->output_attrs = (rknn_tensor_attr *)malloc(io_num_facenet.n_output * sizeof(rknn_tensor_attr));
    memcpy(app_facenet_ctx->output_attrs, output_attrs_facenet, io_num_facenet.n_output * sizeof(rknn_tensor_attr));


    printf("Init success \n");

    return 0;
}


/// @brief 释放 RetinaFace 模型及其 CPU 侧资源
/// @param app_ctx RetinaFace 运行上下文
/// @return 当前实现固定返回 0
/// @note 官方顺序先调用 rknn_destroy，随后使用已置 0 的 rknn_ctx 调用 rknn_destroy_mem，释放顺序需要重点确认
///
int release_retinaface_model(rknn_app_context_t *app_ctx)
{
    
    if (app_ctx->rknn_ctx != 0)
    {
        rknn_destroy(app_ctx->rknn_ctx);
        app_ctx->rknn_ctx = 0;
    }
    
    if (app_ctx->net_mem != NULL)
    {
        printf("destory mem\n");
        rknn_destroy_mem(app_ctx->rknn_ctx, app_ctx->net_mem);
        free(app_ctx->net_mem);
    }
    
    if (app_ctx->max_mem != NULL)
    {
        printf("destory mem\n");
        rknn_destroy_mem(app_ctx->rknn_ctx, app_ctx->max_mem);
        free(app_ctx->max_mem);
    }
    
    
    if (app_ctx->input_attrs != NULL)
    {
        free(app_ctx->input_attrs);
        app_ctx->input_attrs = NULL;
    }
    if (app_ctx->output_attrs != NULL)
    {
        free(app_ctx->output_attrs);
        app_ctx->output_attrs = NULL;
    }
    for (int i = 0; i < app_ctx->io_num.n_input; i++) {
        if (app_ctx->input_mems[i] != NULL) {
            rknn_destroy_mem(app_ctx->rknn_ctx, app_ctx->input_mems[i]);
            free(app_ctx->input_mems[i]);
        }
    }
    for (int i = 0; i < app_ctx->io_num.n_output; i++) {
        if (app_ctx->output_mems[i] != NULL) {
            rknn_destroy_mem(app_ctx->rknn_ctx, app_ctx->output_mems[i]);
            free(app_ctx->output_mems[i]);
        }
    }
    return 0;
}



/// @brief 计算两个矩形框的交并比
/// @param xmin0 第一个框左边界
/// @param ymin0 第一个框上边界
/// @param xmax0 第一个框右边界
/// @param ymax0 第一个框下边界
/// @param xmin1 第二个框左边界
/// @param ymin1 第二个框上边界
/// @param xmax1 第二个框右边界
/// @param ymax1 第二个框下边界
/// @return 两个框的交并比
/// @note 计算宽高时额外加 1，沿用整数像素坐标的离散面积计算方式
static float CalculateOverlap(float xmin0, float ymin0, float xmax0, float ymax0, float xmin1, float ymin1, float xmax1, float ymax1) {
    float w = fmax(0.f, fmin(xmax0, xmax1) - fmax(xmin0, xmin1) + 1);
    float h = fmax(0.f, fmin(ymax0, ymax1) - fmax(ymin0, ymin1) + 1);
    float i = w * h;
    float u = (xmax0 - xmin0 + 1) * (ymax0 - ymin0 + 1) + (xmax1 - xmin1 + 1) * (ymax1 - ymin1 + 1) - i;
    return u <= 0.f ? 0.f : (i / u);
}

/// @brief 按得分从高到低排序，并同步重排原始先验索引
/// @param input 待排序的置信度数组，函数会原地重排
/// @param left 排序区间左端点
/// @param right 排序区间右端点
/// @param indices 与得分一一对应的先验索引，函数会与得分同步交换
/// @return 当前分区的枢轴位置
/// @note 后续 NMS 依赖 indices 找到得分对应的位置框
static int quick_sort_indice_inverse(float *input, int left, int right, int *indices) {
    float key;
    int key_index;
    int low = left;
    int high = right;
    if (left < right) {
        key_index = indices[left];
        key = input[left];
        while (low < high) {
            while (low < high && input[high] <= key) {
                high--;
            }
            input[low] = input[high];
            indices[low] = indices[high];
            while (low < high && input[low] >= key) {
                low++;
            }
            input[high] = input[low];
            indices[high] = indices[low];
        }
        input[low] = key;
        indices[low] = key_index;
        quick_sort_indice_inverse(input, left, low - 1, indices);
        quick_sort_indice_inverse(input, low + 1, right, indices);
    }
    return low;
}

/// @brief 对候选框执行非极大值抑制
/// @param validCount 候选框数量
/// @param outputLocations 归一化的人脸框坐标数组
/// @param order 按得分降序排列的候选索引，被抑制项写为 -1
/// @param threshold IoU 抑制阈值
/// @param width 模型输入宽度，用于还原像素坐标
/// @param height 模型输入高度，用于还原像素坐标
/// @return 当前实现固定返回 0
///
static int nms(int validCount, float *outputLocations, int order[], float threshold, int width, int height) {
    for (int i = 0; i < validCount; ++i) {
        if (order[i] == -1) {
            continue;
        }
        int n = order[i];
        for (int j = i + 1; j < validCount; ++j) {
            int m = order[j];
            if (m == -1) {
                continue;
            }
            float xmin0 = outputLocations[n * 4 + 0] * width;
            float ymin0 = outputLocations[n * 4 + 1] * height;
            float xmax0 = outputLocations[n * 4 + 2] * width;
            float ymax0 = outputLocations[n * 4 + 3] * height;

            float xmin1 = outputLocations[m * 4 + 0] * width;
            float ymin1 = outputLocations[m * 4 + 1] * height;
            float xmax1 = outputLocations[m * 4 + 2] * width;
            float ymax1 = outputLocations[m * 4 + 3] * height;

            float iou = CalculateOverlap(xmin0, ymin0, xmax0, ymax0, xmin1, ymin1, xmax1, ymax1);

            if (iou > threshold) {
                order[j] = -1;
            }
        }
    }
    return 0;
}

/// @brief 将数值截断到指定区间
/// @param val 待截断的浮点值
/// @param min 最小值
/// @param max 最大值
/// @return 截断后的整数值
inline static int32_t __clip(float val, float min, float max)
{
    float f = val <= min ? min : (val >= max ? max : val);
    return f;
}

/// @brief 将浮点值按非对称量化参数转换为 int8
/// @param f32 待量化的浮点值
/// @param zp 零点
/// @param scale 缩放因子
/// @return 量化后的 int8 值
/// @note 当前 RetinaFace 后处理只使用反量化，该函数在示例中未被调用
///
static int8_t qnt_f32_to_affine(float f32, int32_t zp, float scale)
{
    float dst_val = (f32 / scale) + zp;
    int8_t res = (int8_t)__clip(dst_val, -128, 127);
    return res;
}

/// @brief 将非对称量化的 int8 输出还原为浮点值
/// @param qnt NPU 输出的 int8 量化值
/// @param zp 零点
/// @param scale 缩放因子
/// @return 反量化后的浮点值
static float deqnt_affine_to_f32(int8_t qnt, int32_t zp, float scale) { return ((float)qnt - (float)zp) * scale; }



int inference_retinaface_model(rknn_app_context_t *app_ctx, object_detect_result_list *od_results)
{
    int ret;
    // rknn_run 同步触发 NPU 推理，完成后三个输出缓冲区中已是原生 int8 结果
    ret = rknn_run(app_ctx->rknn_ctx, nullptr);
    if (ret < 0) 
    {
        printf("rknn_run fail! ret=%d\n", ret);
        return -1;
    }
    
    // 输出 0 为人脸框回归，输出 1 为分类得分，输出 2 为五点关键点偏移
    uint8_t *location =   (uint8_t *)(app_ctx->output_mems[0]->virt_addr);
    uint8_t *scores   =   (uint8_t *)(app_ctx->output_mems[1]->virt_addr);
    uint8_t *landms   =   (uint8_t *)(app_ctx->output_mems[2]->virt_addr);

    //printf("%d %d %d %d\n",location[320],location[321],location[322],location[323]);

    const float (*prior_ptr)[4];
    int num_priors;
    // 640×640 图像在 stride 8、16、32 上共生成 16800 个先验框
    // 320×320 图像生成 4200 个先验框，每个先验项为归一化的中心点、宽和高
    if (app_ctx->model_width == 320 && app_ctx->model_height == 320)
    {
        num_priors = 4200;
        prior_ptr = BOX_PRIORS_320;
    }
    else
    {
        num_priors = 16800;
        prior_ptr = BOX_PRIORS_640;
    }
    
    int filter_indices[num_priors];
    float props[num_priors]; //储存priors的分数 
    uint32_t location_size = app_ctx->output_mems[0]->size; 
    uint32_t landms_size = app_ctx->output_mems[2]->size; 
    float loc_fp32[location_size]; 
    float landms_fp32[landms_size];
    memset(loc_fp32, 0,sizeof(float)*location_size);
    memset(filter_indices, 0, sizeof(int)*num_priors);
    memset(props, 0, sizeof(float)*num_priors);

    int validCount = 0;
    // RetinaFace 沿用 SSD 风格的坐标和尺寸方差
    const float VARIANCES[2] = {0.1, 0.2};

    //将预设值转换为f32 用于output[0]

    int loc_zp =            app_ctx->output_attrs[0].zp; 
    float loc_scale =       app_ctx->output_attrs[0].scale;

    int scores_zp =         app_ctx->output_attrs[1].zp;    
    float scores_scale =    app_ctx->output_attrs[1].scale;

    int landms_zp =         app_ctx->output_attrs[2].zp;    
    float landms_scale =    app_ctx->output_attrs[2].scale;

    // 遍历全部先验框，仅保留人脸置信度高于 0.5 的候选框
    // box_process
    for(int i = 0;i < num_priors; i++)
    {
        // 每个位置有两个分类值，第 1 个为背景，第 2 个为人脸
        float face_score = deqnt_affine_to_f32(scores[i*2+1], scores_zp, scores_scale);
        if (face_score >  0.5)//获取全部的bbox的数据
        {
            //printf("i = %d , face_score = %f\n",i,face_score);
            filter_indices[validCount] = i;
            props[validCount] = face_score; //储存
            int offset = i*4;
            uint8_t *bbox = location + offset;
            
            /* 神经网络输出的不是最终框，而是相对这个先验框的调整量 */
            // 回归量乘以 0.1 后加回先验中心，宽高乘以 0.2 后通过指数还原
            float box_x = ( deqnt_affine_to_f32(bbox[0],loc_zp,loc_scale)) * VARIANCES[0] * prior_ptr[i][2] + prior_ptr[i][0];
            float box_y = ( deqnt_affine_to_f32(bbox[1],loc_zp,loc_scale)) * VARIANCES[0] * prior_ptr[i][3] + prior_ptr[i][1];
            float box_w = (float) expf(( deqnt_affine_to_f32(bbox[2],loc_zp,loc_scale)) * VARIANCES[1]) * prior_ptr[i][2];
            float box_h = (float) expf(( deqnt_affine_to_f32(bbox[3],loc_zp,loc_scale)) * VARIANCES[1]) * prior_ptr[i][3];
    
            // 将中心点加宽高形式转换为左上和右下角形式
            float xmin = box_x - box_w * 0.5f;
            float ymin = box_y - box_h * 0.5f;
            float xmax = xmin + box_w;
            float ymax = ymin + box_h;

            loc_fp32[offset + 0] = xmin;
            loc_fp32[offset + 1] = ymin;
            loc_fp32[offset + 2] = xmax;
            loc_fp32[offset + 3] = ymax;
            // 10 个回归量组成 5 个关键点的 x、y 坐标，同样相对先验中心做偏移
            for(int j = 0; j < 5;j++)
            {
                landms_fp32[i * 10 + 2 * j] = deqnt_affine_to_f32(landms[i * 10 + 2 * j],landms_zp,landms_scale)
                                         * VARIANCES[0] * prior_ptr[i][2] + prior_ptr[i][0];
                landms_fp32[i * 10 + 2 * j + 1] = deqnt_affine_to_f32(landms[i * 10 + 2 * j + 1],landms_zp,landms_scale)
                                         * VARIANCES[0] * prior_ptr[i][3] + prior_ptr[i][1];
            }
      
            ++validCount;
        }
    }

    
    // 按人脸置信度从高到低排序，并同步保留每个得分对应的先验索引
    // 快速排列
    quick_sort_indice_inverse(props, 0, validCount - 1, filter_indices);

    // 在 640×640 模型坐标系下做 NMS，IoU 超过 0.2 的低分重复框会被标记为 -1
    // nms
    nms(validCount, loc_fp32, filter_indices, 0.2,
        app_ctx->model_width, app_ctx->model_height);

    uint8_t num_face_count = 0; 
    for (int i = 0; i < validCount; ++i) 
    {
        // @note 当前官方示例在这里实际限制为 4 张人脸，提示文案却写成 128
        if (num_face_count >= 4) 
        {
            printf("Warning: detected more than 128 faces, can not handle that");
            break;
        }
        if (filter_indices[i] == -1 || props[i] < 0.5) {
            continue;
        }

        int n = filter_indices[i];
        
        // 后处理中的框和关键点先以归一化坐标保存，此处还原到 640×640 的模型输入像素坐标
        float x1 = loc_fp32[n * 4 + 0] * app_ctx->model_width ;
        float y1 = loc_fp32[n * 4 + 1] * app_ctx->model_height;
        float x2 = loc_fp32[n * 4 + 2] * app_ctx->model_width ;
        float y2 = loc_fp32[n * 4 + 3] * app_ctx->model_height ;

        // 限制坐标范围，避免边缘人脸出现越界框
        od_results->results[num_face_count].box.left   = (int)(clamp(x1, 0, app_ctx->model_width) );
        od_results->results[num_face_count].box.top    = (int)(clamp(y1, 0, app_ctx->model_height) );
        od_results->results[num_face_count].box.right  = (int)(clamp(x2, 0, app_ctx->model_width) );
        od_results->results[num_face_count].box.bottom = (int)(clamp(y2, 0, app_ctx->model_height) );
        od_results->results[num_face_count].prop = props[i];//置信度
        for(int j = 0;j < 5;j++)
        {
            float ponit_x = landms_fp32[n * 10 + 2 * j]*app_ctx->model_width;
            float ponit_y = landms_fp32[n * 10 + 2 * j+1]*app_ctx->model_height;

            od_results->results[num_face_count].point[j].x = (int)(clamp(ponit_x, 0, app_ctx->model_width));
            od_results->results[num_face_count].point[j].y = (int)(clamp(ponit_y, 0, app_ctx->model_height));
            //printf("x = %d,y=%d\n",(int)(clamp(ponit_x, 0, 640)),(int)(clamp(ponit_y, 0, 640)));
        }
        
        num_face_count++;
    }

    od_results->count = num_face_count;

    //printf("num_face_count = %d\n",num_face_count);

out:
    return ret;
}

/// @brief 将 640×640 坐标系下的人脸框缩放到 240×240 坐标系
/// @param det_result 待缩放的检测结果
/// @return 无
/// @note 该函数硬编码了旧的 240×240 显示尺寸，当前人脸检测 main 未调用
void det_remap(object_detect_result *det_result)
{
    const int originalWidth = 640;
    const int originalHeight = 640;

    int targetWidth  = 240;
    int targetHeight = 240;

    double scaleX = static_cast<double>(targetWidth) / originalWidth;
    double scaleY = static_cast<double>(targetHeight) / originalHeight;

    det_result->box.left   = static_cast<int>(det_result->box.left  * scaleX);
    det_result->box.top    = static_cast<int>(det_result->box.top   * scaleY);
    det_result->box.right  = static_cast<int>(det_result->box.right * scaleX);
    det_result->box.bottom = static_cast<int>(det_result->box.bottom* scaleY);
}

void mapCoordinates(cv::Mat input, cv::Mat output, int *x, int *y) {	
	float scaleX = (float)output.cols / (float)input.cols; 
	float scaleY = (float)output.rows / (float)input.rows;
    
    *x = (int)((float)*x / scaleX);
    *y = (int)((float)*y / scaleY);
}
