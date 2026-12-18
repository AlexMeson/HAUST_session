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


/// @brief 将非对称量化的 int8 特征值还原为浮点值
/// @param qnt NPU 输出的 int8 量化值
/// @param zp 零点
/// @param scale 缩放因子
/// @return 反量化后的浮点值
static float deqnt_affine_to_f32(int8_t qnt, int32_t zp, float scale) { return ((float)qnt - (float)zp) * scale; }

/// @brief 打印 Facenet 张量的维度、格式、类型和量化参数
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

int init_facenet_model(const char *model_path, rknn_app_context_t *app_ctx)
{
    int ret;
    int model_len = 0;
    char *model;
    rknn_context ctx = 0;

    // 模型路径模式由 RKNN 运行库直接读取并解析 .rknn 文件
    ret = rknn_init(&ctx, (char *)model_path, 0, 0, NULL);
    if (ret < 0)
    {
        printf("rknn_init fail! ret=%d\n", ret);
        return -1;
    }

    // Get Model Input Output Number
    rknn_input_output_num io_num;
    ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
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
        ret = rknn_query(ctx, RKNN_QUERY_NATIVE_INPUT_ATTR, &(input_attrs[i]), sizeof(rknn_tensor_attr));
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
        ret = rknn_query(ctx, RKNN_QUERY_NATIVE_NHWC_OUTPUT_ATTR, &(output_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC)
        {
            printf("rknn_query fail! ret=%d\n", ret);
            return -1;
        }
        dump_tensor_attr(&(output_attrs[i]));
    }

    // 输入声明为 UINT8 和 NHWC，归一化与量化由 NPU 内部融合完成
    // default input type is int8 (normalize and quantize need compute in outside)
    // if set uint8, will fuse normalize and quantize to npu
    input_attrs[0].type = RKNN_TENSOR_UINT8;
    // default fmt is NHWC,1106 npu only support NHWC in zero copy mode
    input_attrs[0].fmt = RKNN_TENSOR_NHWC;
    printf("input_attrs[0].size_with_stride=%d\n", input_attrs[0].size_with_stride);
    app_ctx->input_mems[0] = rknn_create_mem(ctx, input_attrs[0].size_with_stride);

    // Set input tensor memory
    ret = rknn_set_io_mem(ctx, app_ctx->input_mems[0], &input_attrs[0]);
    if (ret < 0) {
        printf("input_mems rknn_set_io_mem fail! ret=%d\n", ret);
        return -1;
    }

    // Set output tensor memory
    for (uint32_t i = 0; i < io_num.n_output; ++i) {
        app_ctx->output_mems[i] = rknn_create_mem(ctx, output_attrs[i].size_with_stride);
        printf("output mem [%d] = %d \n",i ,output_attrs[i].size_with_stride);
        ret = rknn_set_io_mem(ctx, app_ctx->output_mems[i], &output_attrs[i]);
        if (ret < 0) {
            printf("output_mems rknn_set_io_mem fail! ret=%d\n", ret);
            return -1;
        }
    }

    // 保存 RKNN 句柄、张量属性和模型输入尺寸，供特征提取与反量化使用
    // Set to context
    app_ctx->rknn_ctx = ctx;

    // TODO
    if (output_attrs[0].qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC)
    {
        app_ctx->is_quant = true;
    }
    else
    {
        app_ctx->is_quant = false;
    }

    // 张量属性必须复制到堆内存，避免函数返回后引用失效的栈数组
    app_ctx->io_num = io_num;
    app_ctx->input_attrs = (rknn_tensor_attr *)malloc(io_num.n_input * sizeof(rknn_tensor_attr));
    memcpy(app_ctx->input_attrs, input_attrs, io_num.n_input * sizeof(rknn_tensor_attr));
    app_ctx->output_attrs = (rknn_tensor_attr *)malloc(io_num.n_output * sizeof(rknn_tensor_attr));
    memcpy(app_ctx->output_attrs, output_attrs, io_num.n_output * sizeof(rknn_tensor_attr));

    if (input_attrs[0].fmt == RKNN_TENSOR_NCHW) 
    {
        printf("model is NCHW input fmt\n");
        app_ctx->model_channel = input_attrs[0].dims[1];
        app_ctx->model_height  = input_attrs[0].dims[2];
        app_ctx->model_width   = input_attrs[0].dims[3];
    } else 
    {
        printf("model is NHWC input fmt\n");
        app_ctx->model_height  = input_attrs[0].dims[1];
        app_ctx->model_width   = input_attrs[0].dims[2];
        app_ctx->model_channel = input_attrs[0].dims[3];
    } 

    printf("model input height=%d, width=%d, channel=%d\n",
           app_ctx->model_height, app_ctx->model_width, app_ctx->model_channel);

    return 0;
}

int release_facenet_model(rknn_app_context_t *app_ctx)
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

/// @brief 将人脸图像等比缩放并写入 160×160 的特征提取输入内存
/// @param image 输入人脸图像
/// @param input_data 模型输入 DMA 缓冲区虚拟地址
/// @return 无
/// @note 当前实现只覆盖居中区域，不会主动清零四周填充区
void letterbox(cv::Mat image, unsigned char * input_data)
{
    float scale_cols = 160/(float)image.cols ;
    float scale_rows = 160/(float)image.rows ;
    float scale = scale_cols < scale_rows ? scale_cols : scale_rows; 
    
    int dst_cols = (int)(scale * image.cols);
    int dst_rows = (int)(scale * image.rows);

    cv::Mat dst_image;
    cv::resize(image, dst_image, cv::Size(dst_cols,dst_rows));
    //resize 
    cv::Mat letterboxImage(160, 160, CV_8UC3, (void*)input_data);
    
    //add black
    // @note 代码没有对四周填充区清零，与 add black 的注释意图不一致
    int x_offset = (160 - dst_cols) / 2;
    int y_offset = (160 - dst_rows) / 2;
    dst_image.copyTo(letterboxImage(cv::Rect(x_offset, y_offset, dst_cols, dst_rows)));


}

float get_duclidean_distance(float *output1,float *output2)
{
    float sum = 0;
    for(int i = 0;i < 128;i++)
    {
        sum += (output1[i] - output2[i]) * (output1[i] - output2[i]);
    }
    float norm = sqrt(sum); 
    return norm;
}

void output_normalization(rknn_app_context_t* app_ctx,uint8_t *output, float *out_fp32)
{
    int32_t zp =  app_ctx->output_attrs->zp;
    float scale = app_ctx->output_attrs->scale;

    for(int i = 0; i < 128; i ++)
        out_fp32[i] = deqnt_affine_to_f32(output[i],zp,scale);
    float sum = 0;
    for(int i = 0; i < 128; i++)
        sum += out_fp32[i] * out_fp32[i];
    float norm = sqrt(sum);
    for(int i = 0; i < 128; i++)
        out_fp32[i] /= norm; 
}

void letterbox(cv::Mat input, cv::Mat output)
{
	float scaleX = (float)output.cols / (float)input.cols; 
	float scaleY = (float)output.rows / (float)input.rows;

    float scale = scaleX < scaleY ? scaleX : scaleY;
    int inputWidth   = (int)((float)input.cols * scale);
    int inputHeight  = (int)((float)input.rows * scale);

    int leftPadding = (output.cols - inputWidth) / 2;
    int topPadding  = (output.rows - inputHeight) / 2;	

    cv::Mat inputResize;
    cv::resize(input, inputResize, cv::Size(inputWidth,inputHeight));	
        
    // @note 仅覆盖居中的缩放图，输出 Mat 中原有的边缘内容不会被主动清零
    cv::Mat letterboxImage(output.rows, output.cols, CV_8UC3, (void*)output.data);
    inputResize.copyTo(letterboxImage(cv::Rect(leftPadding, topPadding, inputWidth, inputHeight)));
}
