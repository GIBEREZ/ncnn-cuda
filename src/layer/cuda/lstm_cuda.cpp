// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "lstm_cuda.h"

#if NCNN_CUDA
#include <limits.h>
#include <string.h>

namespace ncnn {

    LSTM_cuda::LSTM_cuda()
    {
        one_blob_only = false;
        support_inplace = false;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int LSTM_cuda::load_param(const ParamDict& pd)
    {
        support_cuda = false;
        num_output = pd.get(0, 0);
        const int weight_count = pd.get(1, 0);
        direction = pd.get(2, 0);
        hidden_size = pd.get(3, num_output);
        int8_scale_term = pd.get(8, 0);
        const int directions = direction == 2 ? 2 : 1;
        if (direction < 0 || direction > 2 || num_output <= 0 || hidden_size <= 0 || hidden_size > INT_MAX / 4 / directions)
            return -1;

        const int rows = 4 * hidden_size * directions;
        if (weight_count <= 0 || weight_count % rows || num_output > INT_MAX / rows)
            return -1;
#if !NCNN_INT8
        if (int8_scale_term)
            return -1;
#endif
        num_input = weight_count / rows;
        support_int8_storage = int8_scale_term != 0;
        support_fp16_storage = !int8_scale_term;
        support_bf16_storage = !int8_scale_term;
        support_cuda = true;
        return 0;
    }

    // Preserve logical rows even for a padded Mat or a borrowed model buffer.
    static Mat read_vector(const ModelBin& mb, int count, int type, size_t bytes)
    {
        Mat data = mb.load(count, type);
        if (data.empty() || data.elempack != 1 || data.n != 1 || data.elemsize != bytes
            || (size_t)data.w * data.h * data.d * data.c != (size_t)count)
            return Mat();

        Mat flat = data.reshape(count);
        if (flat.empty() || flat.refcount)
            return flat;

        Mat copy(count, bytes);
        if (!copy.empty())
            memcpy(copy.data, flat.data, count * bytes);
        return copy;
    }

#if NCNN_INT8
    static Mat read_descales(const ModelBin& mb, int rows)
    {
        const Mat scales = read_vector(mb, rows, 1, 4u);
        if (scales.empty())
            return Mat();

        Mat descales(rows);
        if (!descales.empty())
            for (int i = 0; i < rows; i++)
                descales[i] = 1.f / scales[i];
        return descales;
    }
#endif

    int LSTM_cuda::load_model(const ModelBin& mb)
    {
        model = LSTMCudaModel();
        if (!support_cuda || num_input <= 0)
            return -1;

        const int directions = direction == 2 ? 2 : 1;
        const int rows = 4 * hidden_size * directions;
        const size_t bytes = int8_scale_term ? 1u : 4u;
        input_weights = read_vector(mb, rows * num_input, 0, bytes);
        if (input_weights.empty())
            return -100;

        bias = read_vector(mb, rows, 0, 4u);
        if (bias.empty())
            return -100;

        recurrent_weights = read_vector(mb, rows * num_output, 0, bytes);
        if (recurrent_weights.empty())
            return -100;

        if (hidden_size != num_output)
        {
            projection = read_vector(mb, directions * num_output * hidden_size, 0, 4u);
            if (projection.empty())
                return -100;
        }

#if NCNN_INT8
        if (int8_scale_term)
        {
            input_descales = read_descales(mb, rows);
            if (input_descales.empty())
                return -100;
            recurrent_descales = read_descales(mb, rows);
            if (recurrent_descales.empty())
                return -100;
        }
#endif
        return 0;
    }

    int LSTM_cuda::upload_model(CudaTransfer& cmd, const Option& opt)
    {
        Option raw = opt;
        raw.use_fp16_storage = false;
        raw.use_bf16_storage = false;
        model.bf16 = !int8_scale_term && opt.use_bf16_storage;
        cmd.record_upload(input_weights, model.input_weights, opt);
        cmd.record_upload(recurrent_weights, model.recurrent_weights, opt);
        cmd.record_upload(bias, model.bias, raw);
        if (hidden_size != num_output)
            cmd.record_upload(projection, model.projection, int8_scale_term ? raw : opt);
        if (model.input_weights.empty() || model.recurrent_weights.empty() || model.bias.empty()
            || (hidden_size != num_output && model.projection.empty()))
        {
            NCNN_LOGE("  *  CUDA LSTM upload_model failed  weight or bias upload failed");
            return -100;
        }
#if NCNN_INT8
        if (int8_scale_term)
        {
            cmd.record_upload(input_descales, model.input_descales, raw);
            cmd.record_upload(recurrent_descales, model.recurrent_descales, raw);
            if (model.input_descales.empty() || model.recurrent_descales.empty())
            {
                NCNN_LOGE("  *  CUDA LSTM upload_model failed  weight descale upload failed");
                return -100;
            }
        }
#endif
        if (opt.lightmode)
        {
            input_weights.release();
            recurrent_weights.release();
            bias.release();
            projection.release();
#if NCNN_INT8
            input_descales.release();
            recurrent_descales.release();
#endif
        }
        return 0;
    }

    int LSTM_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA LSTM forward  num_output=%d direction=%d hidden_size=%d int8_scale_term=%d", num_output, direction, hidden_size, int8_scale_term);
        const int ret = run(&input_blob, &output_blob, false, false, cmd, opt);
        if (ret != 0)
            return ret;

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA LSTM forward done");
        return 0;
    }

    int LSTM_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA LSTM forward  num_output=%d direction=%d hidden_size=%d int8_scale_term=%d", num_output, direction, hidden_size, int8_scale_term);
        if ((input_blobs.size() != 1 && input_blobs.size() != 3) || (output_blobs.size() != 1 && output_blobs.size() != 3))
        {
            NCNN_LOGE("  *  CUDA LSTM forward failed  invalid state count");
            return -1;
        }
        const int ret = run(input_blobs.data(), output_blobs.data(), input_blobs.size() == 3, output_blobs.size() == 3, cmd, opt);
        if (ret != 0)
            return ret;

        for (size_t i = 0; i < output_blobs.size(); i++)
        {
            const CudaMat& out = output_blobs[i];
            NCNN_LOGE("  *  forward output_blob[%d] w=%d,h=%d,d=%d,c=%d,dims=%d", (int)i, out.w, out.h, out.d, out.c, out.dims);
        }
        NCNN_LOGE("  *  CUDA LSTM forward done");
        return 0;
    }

    int LSTM_cuda::run(const CudaMat* input_blobs, CudaMat* output_blobs, bool initial_state, bool final_state, CudaCompute& cmd, const Option& opt) const
    {
        const CudaMat& input = input_blobs[0];
        const int directions = direction == 2 ? 2 : 1;
        if (input.empty() || input.dims > 2 || input.w != num_input)
        {
            NCNN_LOGE("  *  CUDA LSTM forward failed  empty sequence or invalid input dimensions");
            return -1;
        }
        const size_t bytes = input.elemsize;
        const bool narrow = bytes == 2u && (opt.use_fp16_storage || opt.use_bf16_storage) && model.bf16 == opt.use_bf16_storage;
        if (model.input_weights.empty() || model.recurrent_weights.empty() || model.bias.empty()
            || (hidden_size != num_output && model.projection.empty())
#if NCNN_INT8
            || (int8_scale_term && (model.input_descales.empty() || model.recurrent_descales.empty()))
#endif
        )
        {
            NCNN_LOGE("  *  CUDA LSTM forward failed  missing uploaded model tensors");
            return -100;
        }
        if (int8_scale_term ? (!opt.use_int8_inference || bytes != 4u || model.input_weights.elemsize != 1u)
                            : ((bytes != 4u && !narrow) || model.input_weights.elemsize != bytes))
        {
            NCNN_LOGE("  *  CUDA LSTM forward failed  inconsistent input or weight precision");
            return -1;
        }

        const int widths[] = {num_output, hidden_size};
        for (int i = 1; i < 3; i++)
        {
            const int width = widths[i - 1];
            if (initial_state)
            {
                const CudaMat& state = input_blobs[i];
                if (state.empty() || state.dims > 2 || state.w != width || state.h != directions || state.elemsize != bytes)
                {
                    NCNN_LOGE("  *  CUDA LSTM forward failed  invalid input state %d", i);
                    return -1;
                }
            }
            if (final_state)
            {
                if (initial_state && input_blobs[i].dims == 1)
                    output_blobs[i].create(width, bytes, opt.blob_cudaallocator);
                else
                    output_blobs[i].create(width, directions, bytes, opt.blob_cudaallocator);
            }
        }
        output_blobs[0].create(num_output * directions, input.h, bytes, opt.blob_cudaallocator);
        for (int i = 0; i < (final_state ? 3 : 1); i++)
        {
            if (output_blobs[i].empty())
            {
                NCNN_LOGE("  *  CUDA LSTM forward failed  output_blob[%d] allocation failed", i);
                return -100;
            }
        }

        const int ret = lstm_cuda(input_blobs, output_blobs, initial_state, final_state, model, direction, hidden_size, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA LSTM forward failed  lstm_cuda returned %d", ret);
            return ret;
        }
        return 0;
    }

} // namespace ncnn
#endif // NCNN_CUDA
