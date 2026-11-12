// Tencent is pleased to support the open source community by making ncnn available.
//
// Copyright (C) 2020 THL A29 Limited, a Tencent company. All rights reserved.
//
// Licensed under the BSD 3-Clause License (the "License"); you may not use this file except
// in compliance with the License. You may obtain a copy of the License at
//
// https://opensource.org/licenses/BSD-3-Clause
//
// Unless required by applicable law or agreed to in writing, software distributed
// under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
// CONDITIONS OF ANY KIND, either express or implied. See the License for the
// specific language governing permissions and limitations under the License.

#include "net.h"

#include <stdio.h>
#include <vector>

// Keep in sync with docs/static/js/detect.js (MAX_DETECTIONS / empty sentinel).
static const int kMaxDetections = 20;
static const float kEmptySentinel = -233.f;

struct Object
{
    float x;
    float y;
    float w;
    float h;
    int label;
    float prob;
};

static ncnn::Net* yolo = 0;

static int detect_yolo(const unsigned char* rgba_data, int width, int height, std::vector<Object>& objects)
{
    if (!yolo)
    {
        yolo = new ncnn::Net;
        fprintf(stderr, "opt num_threads = %d\n", yolo->opt.num_threads);
        yolo->load_param("yolo-fastest-opt.param");
        yolo->load_model("yolo-fastest-opt.bin");
    }

    const int target_size = 320;

    // letterbox pad to multiple of 32
    int w = width;
    int h = height;
    float scale = 1.f;
    if (w > h)
    {
        scale = (float)target_size / w;
        w = target_size;
        h = h * scale;
    }
    else
    {
        scale = (float)target_size / h;
        h = target_size;
        w = w * scale;
    }

    ncnn::Mat in = ncnn::Mat::from_pixels_resize(rgba_data, ncnn::Mat::PIXEL_RGBA2RGB, width, height, w, h);

    // pad to target_size rectangle
    int wpad = (w + 31) / 32 * 32 - w;
    int hpad = (h + 31) / 32 * 32 - h;
    ncnn::Mat in_pad;
    ncnn::copy_make_border(in, in_pad, hpad / 2, hpad - hpad / 2, wpad / 2, wpad - wpad / 2, ncnn::BORDER_CONSTANT, 114.f);

    const float norm_vals[3] = {1 / 255.f, 1 / 255.f, 1 / 255.f};
    in_pad.substract_mean_normalize(0, norm_vals);

    ncnn::Extractor ex = yolo->create_extractor();

    ex.input("data", in_pad);
    ncnn::Mat out;
    ex.extract("output", out);

    int count = out.h;
    objects.resize(count);
    for (int i = 0; i < count; i++)
    {
        const float* values = out.row(i);

        // Raw detector values are scaled by the original frame size.
        // Letterbox padding is not inverted here. Print one frame of `values`
        // before changing this mapping: NCNN Yolov3DetectionOutput usually
        // emits network-input pixels, which need (value - pad) / scale instead.
        float x1 = values[2] * width;
        float y1 = values[3] * height;
        float x2 = values[4] * width;
        float y2 = values[5] * height;
        float score = values[1];
        int label = values[0];

        if (x1 < 0) x1 = 0;
        if (y1 < 0) y1 = 0;
        if (x2 < 0) x2 = 0;
        if (y2 < 0) y2 = 0;

        if (x1 > width) x1 = width;
        if (y1 > height) y1 = height;
        if (x2 > width) x2 = width;
        if (y2 > height) y2 = height;

        objects[i].label = label;
        objects[i].prob = score;
        objects[i].x = x1;
        objects[i].y = y1;
        objects[i].w = x2 - x1;
        objects[i].h = y2 - y1;
    }
    return 0;
}

static void write_results(float* result_buffer, std::vector<Object>& objects)
{
    if (objects.size() > (size_t)kMaxDetections)
        objects.resize(kMaxDetections);

    size_t i = 0;
    for (; i < objects.size(); i++)
    {
        const Object& obj = objects[i];
        result_buffer[0] = obj.label;
        result_buffer[1] = obj.prob;
        result_buffer[2] = obj.x;
        result_buffer[3] = obj.y;
        result_buffer[4] = obj.w;
        result_buffer[5] = obj.h;
        result_buffer += 6;
    }
    for (; i < (size_t)kMaxDetections; i++)
    {
        result_buffer[0] = kEmptySentinel;
        result_buffer[1] = kEmptySentinel;
        result_buffer[2] = kEmptySentinel;
        result_buffer[3] = kEmptySentinel;
        result_buffer[4] = kEmptySentinel;
        result_buffer[5] = kEmptySentinel;
        result_buffer += 6;
    }
}

#if defined(YOLO_SYNC)

extern "C" {

void yolo_ncnn(const unsigned char* rgba_data, int w, int h, float* result_buffer)
{
    std::vector<Object> objects;
    detect_yolo(rgba_data, w, h, objects);
    write_results(result_buffer, objects);
}

}

#else

#include <thread>

static const unsigned char* rgba_data = 0;
static int g_w = 0;
static int g_h = 0;
static float* result_buffer = 0;

static ncnn::Mutex lock;
static ncnn::ConditionVariable condition;

static ncnn::Mutex finish_lock;
static ncnn::ConditionVariable finish_condition;

static void worker()
{
    while (1)
    {
        lock.lock();
        while (rgba_data == 0)
            condition.wait(lock);

        std::vector<Object> objects;
        detect_yolo(rgba_data, g_w, g_h, objects);
        write_results(result_buffer, objects);

        rgba_data = 0;
        lock.unlock();

        finish_lock.lock();
        finish_condition.signal();
        finish_lock.unlock();
    }
}

static std::thread worker_thread(worker);

extern "C" {

void yolo_ncnn(const unsigned char* _rgba_data, int _w, int _h, float* _result_buffer)
{
    lock.lock();
    while (rgba_data != 0)
        condition.wait(lock);

    rgba_data = _rgba_data;
    g_w = _w;
    g_h = _h;
    result_buffer = _result_buffer;

    lock.unlock();
    condition.signal();

    finish_lock.lock();
    while (rgba_data != 0)
        finish_condition.wait(finish_lock);
    finish_lock.unlock();
}

}

#endif
