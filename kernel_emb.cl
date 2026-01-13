


__kernel void conv1d_l1(
    __global const float* input,
    __global const float* filter,
    __global const float* bias,
    __global float* output)

{
    int ch  = get_global_id(0); // output channel index
    int pos = get_global_id(1); // output position

    int kernel_size = 100;
    int out_len = 685;

     if (ch < 64 && pos < 685)
     {
         float sum = 0.0f;
         for (int k = 0; k < kernel_size; k++) {
            sum += input[pos + k] * filter[ch * kernel_size + k];
        }
        sum += bias[ch];
        output[ch * out_len + pos] = sum < 0 ? 0 : sum;
     }
}


__kernel void conv1d_l2(
    __global const float* input,   // (64 * 685)
    __global const float* filter,  // (32 * 64 * 50)
    __global const float* bias,    // (32)
    __global float* output)        // (32 * 636)
{
    int ch  = get_global_id(0); // output channel index (0–31)
    int pos = get_global_id(1); // output position index (0–635)

    const int in_channels = 64;
    const int kernel_size = 50;
    const int in_len      = 685;
    const int out_len     = 636;

    if (ch < 32 && pos < out_len)
    {
        float sum = 0.0f;

        // Loop over all input channels
        for (int ic = 0; ic < in_channels; ic++)
        {
            int input_offset  = ic * in_len + pos;
            int filter_offset = ch * (in_channels * kernel_size) + ic * kernel_size;

            // Convolve along the kernel window
            for (int k = 0; k < kernel_size; k++)
            {
                sum += input[input_offset + k] * filter[filter_offset + k];
            }
        }

        // Add bias and apply ReLU
        sum += bias[ch];
        output[ch * out_len + pos] = sum < 0.0f ? 0.0f : sum;
    }
}


__kernel void maxpool1d(__global const float *input, __global float *output)
{
    int ch = get_global_id(0);   // channel index (0-31)
    int i = get_global_id(1);    // output position index (0-158)
    
    int channels = 32;
    int input_len = 636;
    int pool_size = 4;
    int output_len = 159;

      if (ch < channels && i < output_len) {
        const __global float *in_ch = input + ch * input_len;
        
        float max_val = in_ch[i * pool_size];  // Initialize to first element
        int start_idx = i * pool_size;

        // Pool window
        for (int k = 1; k < pool_size; k++) {
            float val = in_ch[start_idx + k];
            if (val > max_val)
                max_val = val;
        }
        
        output[ch * output_len + i] = max_val;
    }
}

__kernel void dense_layer1(__global const float *input,  __global const float* filter,
                        __global const float* bias, __global float *output)
{
    int out_neurons = 100;
    int fltn_size = 5088;
    int tid = get_global_id(0);
    float temp = 0.0;

    for(int i = 0; i<fltn_size; i++)
    {
        temp += input[i] * filter[tid*fltn_size+i];
    }

    output[tid] = temp + bias[tid];
    output[tid] = output[tid] < 0 ? 0 : output[tid];


}

__kernel void dense_layer2(__global const float *input,  __global const float* filter,
                        __global const float* bias, __global float *output)
{
    int fltn_size = 100;
    int tid = get_global_id(0);
    float temp = 0.0;

    for(int i = 0; i<fltn_size; i++)
    {
        temp += input[i] * filter[tid*fltn_size+i];
    }

    output[tid] = temp + bias[tid];
    
}
