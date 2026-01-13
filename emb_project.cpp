#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#include <iostream>
#include <string>
#include "C:\Users\ImadF\vcpkg\installed\x64-windows\include\CL/cl.h"
#include <fstream>
#include <sstream>
#include <chrono>
#include <stdexcept>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include "helper_functions.h"
#include <cmath>

void reorder_input(const float* in, float* out);

//float* read_samples(const char* filepath, int* count);

const char* layer1_weight_path = "C:\\Users\\ImadF\\Downloads\\hello_world\\hello_world\\OpenCL_Exercises\\EMB_PROJECT_W\\layer1_weights.txt";
const char* layer1_bias_path = "C:\\Users\\ImadF\\Downloads\\hello_world\\hello_world\\OpenCL_Exercises\\EMB_PROJECT_W\\layer1_biases.txt";
const char* layer2_weight_path = "C:\\Users\\ImadF\\Downloads\\hello_world\\hello_world\\OpenCL_Exercises\\EMB_PROJECT_W\\layer2_weights.txt";
const char* layer2_bias_path = "C:\\Users\\ImadF\\Downloads\\hello_world\\hello_world\\OpenCL_Exercises\\EMB_PROJECT_W\\layer2_biases.txt";
const char* dense1_weight_path = "C:\\Users\\ImadF\\Downloads\\hello_world\\hello_world\\OpenCL_Exercises\\EMB_PROJECT_W\\fc_layer_weights_flattened.txt";
const char* dense1_bias_path = "C:\\Users\\ImadF\\Downloads\\hello_world\\hello_world\\OpenCL_Exercises\\EMB_PROJECT_W\\fc_layer_biases.txt";
const char* dense2_weight_path = "C:\\Users\\ImadF\\Downloads\\hello_world\\hello_world\\OpenCL_Exercises\\EMB_PROJECT_W\\last_weights_flattened.txt";
const char* dense2_bias_path = "C:\\Users\\ImadF\\Downloads\\hello_world\\hello_world\\OpenCL_Exercises\\EMB_PROJECT_W\\last_biases.txt";

int scratch_cntr = 1;

const char* input_file_path = "C:\\Users\\ImadF\\Downloads\\sample_c6.txt";
void CL_status(cl_int status, const std::string &err_msg) //Used for error checking
{
    std::string err;
    if(status!=CL_SUCCESS)
    {
        err = err_msg + " OpenCL Status: " + std::to_string(status);
        throw std::runtime_error(err);
    }
}

int main(int argc, char *argv[])
{

cl_platform_id platforms[4];
cl_uint num_platforms;
cl_int status = clGetPlatformIDs(4, platforms, &num_platforms);
CL_status(status, "clGetPlatformIDs");

//std::cout << "Platforms found: " << num_platforms << std::endl;

// List all platforms
for (cl_uint i = 0; i < num_platforms; i++) {
    char name[128];
    clGetPlatformInfo(platforms[i], CL_PLATFORM_NAME, sizeof(name), name, NULL);
    //std::cout << "Platform " << i << ": " << name << std::endl;
}

int use_cpu = 0;  // change to 1 for CPU

cl_device_type dev_type = use_cpu ? CL_DEVICE_TYPE_CPU : CL_DEVICE_TYPE_GPU;
cl_platform_id selected_platform = use_cpu ? platforms[1] : platforms[0];  
// ^ adjust index if your CPU platform is not 1

cl_device_id device_id;
status = clGetDeviceIDs(selected_platform, dev_type, 1, &device_id, NULL);
CL_status(status, "clGetDeviceIDs");

cl_context context = clCreateContext(NULL, 1, &device_id, NULL, NULL, &status);
CL_status(status, "clCreateContext");

cl_command_queue command_queue =
clCreateCommandQueue(context, device_id, CL_QUEUE_PROFILING_ENABLE, &status);
CL_status(status, "clCreateCommandQueue");

// --- Verify which device is being used ---
char device_name[128];
clGetDeviceInfo(device_id, CL_DEVICE_NAME, sizeof(device_name), device_name, NULL);
//std::cout << "Device Name: " << device_name << std::endl;

cl_device_type type;
clGetDeviceInfo(device_id, CL_DEVICE_TYPE, sizeof(type), &type, NULL);
if (type & CL_DEVICE_TYPE_GPU)
    std::cout << "G" << std::endl;
else if (type & CL_DEVICE_TYPE_CPU)
    std::cout << "C" << std::endl;


    int input_shape = 784;

    int kernel1_size = 100;
    int kernel2_size = 50;

    int n_filters1 = 64;
    int n_filters2 = 32;

    int maxpool_size = 4;

    int output1_size = input_shape - kernel1_size + 1; //685
    int output2_size = output1_size - kernel2_size + 1; //636

    int flatten_size = 5088; //after 2 conv layers and pooling
    int n_neurons_dense1 = 100;
    int n_neurons_dense2 = 14; //number of output classes

    int n_param = 0;

    //LAYER 1
    //store weights in form: [channel 0 wts] [channel 1 wts] ... [channel 63 wts]
    float* layer1_weights = (float*) malloc(sizeof(float) * kernel1_size * n_filters1);
    float* weights = read_weights(layer1_weight_path,&n_param);
    layer1_weights = weights; // will reuse weights pointer for further layers
    
   // std::cout << "Read " << n_param <<" weights for layer 1" << std::endl;  

    n_param = 0;

    float* layer1_biases = (float*) malloc(sizeof(float) * n_filters1);
    float* biases =  read_weights(layer1_bias_path,&n_param);
    layer1_biases = biases; //will reuse biases pointer for further layers

    //std::cout << "Read " << n_param <<" biases for layer 1" << std::endl;

    n_param = 0;

    //LAYER 2
    float* layer2_weights = (float*) malloc(sizeof(float) * kernel2_size* n_filters2 * n_filters1);
    weights = read_weights(layer2_weight_path, &n_param);
    layer2_weights = weights; // will reuse weights pointer for further layers

   // std:: cout<<"Read " <<n_param << " weights for layer 2" << std::endl;

    n_param = 0;

    float* layer2_biases = (float*) malloc(sizeof(float) * n_filters2);
    biases = read_weights(layer2_bias_path, &n_param);
    layer2_biases = biases; //will reuse biases pointer for further layers

   // std:: cout<<"Read " <<n_param << " biases for layer 2" << std::endl;

    n_param = 0;

    //LAYER3 - DENSE1
    float* dense1_weights = (float*) malloc(sizeof(float) * flatten_size * n_neurons_dense1);
    weights = read_weights(dense1_weight_path, &n_param);
    dense1_weights = weights; // will reuse weights pointer for further layers

  //  std:: cout<< "Read " << n_param << "weights for dense layer 1" << std::endl;

    n_param = 0;

    float* dense1_biases = (float*) malloc(sizeof(float) * n_neurons_dense1);
    biases = read_weights(dense1_bias_path, &n_param);
    dense1_biases = biases; //will reuse biases pointer for further layers

   // std:: cout<< "Read" <<n_param << " biases for dense layer 1" << std::endl;

    //LAYER4 - DENSE 2
    float* dense2_weights = (float*) malloc(sizeof(float) * n_neurons_dense1*n_neurons_dense2);
    weights = read_weights(dense2_weight_path, &n_param);
    dense2_weights = weights;

   // std:: cout << "Read " << n_param << " weights for dense layer 2" << std::endl;

    n_param = 0;

    float* dense2_biases = (float*) malloc(sizeof(float) * n_neurons_dense2);
    biases = read_weights(dense2_bias_path, &n_param);
    dense2_biases = biases;

   // std:: cout << "Read " << n_param << " biases for dense layer 2" << std::endl;

    float* mp_output = (float*) malloc(sizeof(float) * n_filters2 * (output2_size/maxpool_size));
    float* re_ordered_output = (float*) malloc (sizeof(float) * n_filters2 * (output2_size/maxpool_size));
    float* dense2_output = (float*) malloc(sizeof(float)* n_neurons_dense2);


    //Buffers for 1st Conv Layer
    cl_mem inputBuf = clCreateBuffer(context, CL_MEM_READ_ONLY , sizeof(float) * input_shape, NULL, &status);
    CL_status(status,"clCreateBuffer: A_obj");
    cl_mem filterBuf = clCreateBuffer(context, CL_MEM_READ_ONLY , sizeof(float) * n_filters1 * kernel1_size, NULL, &status);
    CL_status(status,"clCreateBuffer: filter");
    cl_mem biasBuf = clCreateBuffer(context, CL_MEM_READ_ONLY , sizeof(float) * n_filters1, NULL, &status);
    CL_status(status,"clCreateBuffer: bias");
    cl_mem outputBuf1 = clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(float) * output1_size * n_filters1, NULL, &status);
    CL_status(status,"clCreateBuffer: outputBuf1");

    //Buffers for 2nd Conv Layer
    cl_mem inputBuf2 = clCreateBuffer(context, CL_MEM_READ_ONLY, sizeof(float) * output1_size * n_filters1, NULL, &status);
    CL_status(status,"clCreateBuffer: inputBuf2");
    cl_mem filterBuf2 = clCreateBuffer(context, CL_MEM_READ_ONLY, sizeof(float)*n_filters1 * n_filters2 * kernel2_size, NULL, &status);
    CL_status(status,"clCreateBuffer: filterBuf2");
    cl_mem biasBuf2 = clCreateBuffer(context, CL_MEM_READ_ONLY, sizeof(float) * n_filters2, NULL, &status);
    CL_status(status,"clCreateBuffer: biasBuf2");
    cl_mem outputBuf2 = clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(float) * n_filters2 *output2_size, NULL, &status);
    CL_status(status,"clCreateBuffer: outputBuf2");

    //Buffers for MaxPooling Layer
    cl_mem inputBuf_pool = clCreateBuffer(context, CL_MEM_READ_ONLY, sizeof(float) *n_filters2*output2_size, NULL, &status);
    CL_status(status,"clCreateBuffer: inputBuf_pool");
    cl_mem outputBuf_pool = clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(float)*n_filters2*(output2_size/maxpool_size),NULL, &status);
    CL_status(status,"clCreateBuffer: outputBuf_pool");

    //Buffers for Dense Layer 1
    cl_mem dense1_inputBuf = clCreateBuffer(context, CL_MEM_READ_ONLY, sizeof(float) *flatten_size, NULL, &status);
    CL_status(status,"clCreateBuffer: dense1_inputBuf");
    cl_mem dense1_weightsBuf = clCreateBuffer(context, CL_MEM_READ_ONLY, sizeof(float) * n_neurons_dense1 * flatten_size, NULL, &status);
    CL_status(status,"clCreateBuffer: dense1_weightsBuf");
    cl_mem dense1_biasesBuf = clCreateBuffer(context, CL_MEM_READ_ONLY, sizeof(float) * n_neurons_dense1, NULL, &status);
    CL_status(status,"clCreateBuffer: dense1_biasesBuf");
    cl_mem dense1_outputBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(float) * n_neurons_dense1, NULL, &status);
    CL_status(status,"clCreateBuffer: dense1_outputBuf");

    //Buffers for Dense Layer 2
    cl_mem dense2_weightsBuf = clCreateBuffer(context, CL_MEM_READ_ONLY, sizeof(float) * n_neurons_dense1 * n_neurons_dense2, NULL, &status);
    CL_status(status,"clCreateBuffer: dense2_weightsBuf");
    cl_mem dense2_biasesBuf = clCreateBuffer(context, CL_MEM_READ_ONLY, sizeof(float) * n_neurons_dense2, NULL, &status);
    CL_status(status,"clCreateBuffer: dense2_biasesBuf");
    cl_mem dense2_outputBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(float) * n_neurons_dense2, NULL, &status);
    CL_status(status,"clCreateBuffer: dense2_outputBuf");

    //Read buffer from maxpooling layer
   /// cl_mem output_buf_mp = clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(float)*n_filters2*(output2_size/maxpool_size), NULL, &status);
    //CL_status(status,"clCreateBuffer: output_buf_mp");


    //Read kernel file
    std::string file_str;
    std::ifstream in("kernel_emb.cl", std::ios::in | std::ios::binary);
    if (in)
    {
        in.seekg(0, std::ios::end);
        file_str.reserve(in.tellg());
        in.seekg(0, std::ios::beg);
        file_str.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        in.close();
    }
    else
    {
        throw std::runtime_error("Cannot Open Kernel File");
    }
    //printf("Kernel file read successfully\n");
    //create program from kernel source
    const char *file_c_str = file_str.c_str();
    cl_program program = clCreateProgramWithSource(context,1,(const char **)&file_c_str,NULL,&status);
    CL_status(status,"clCreateProgramWithSource");

    status = clBuildProgram(program,1,&device_id,NULL,NULL,NULL);
    CL_status(status,"clBuildProgram");

    size_t log_size = 0;
clGetProgramBuildInfo(program, device_id, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);
if (log_size) {
    char *log = (char*)malloc(log_size + 1);
    clGetProgramBuildInfo(program, device_id, CL_PROGRAM_BUILD_LOG, log_size, log, NULL);
    log[log_size] = '\0';
    //fprintf(stderr, "Build log:\n%s\n", log);
    free(log);
}
CL_status(status, "clBuildProgram");
    
    //create kernels
    cl_kernel kernel_l1 = clCreateKernel(program,"conv1d_l1",&status);
    CL_status(status,"clCreateKernel: conv1d_2");
    

    cl_kernel kernel_l2 = clCreateKernel(program, "conv1d_l2", &status);
    CL_status(status, "clCreateKernel: conv1d_l2");
        

    cl_kernel kernel_mp = clCreateKernel(program, "maxpool1d", &status);
    CL_status(status, "clCreateKernel: maxpool1d");

    cl_kernel kernel_dl1 = clCreateKernel(program, "dense_layer1", &status);
    CL_status(status, "clCreateKernel: dense_layer1");

    cl_kernel kernel_dl2 = clCreateKernel(program, "dense_layer2", &status);
    CL_status(status, "clCreateKernel: dense_layer2");


    //printf("fine till here\n");
    
    //Read input data

    float* samples = read_samples(input_file_path, &scratch_cntr);
    auto start_exec = std::chrono::high_resolution_clock::now();

    //set kernel arguments
    status = clSetKernelArg(kernel_l1,0,sizeof(cl_mem),(void *)&inputBuf);
    CL_status(status,"clSetKernelArg: inputBuf");
    status = clSetKernelArg(kernel_l1,1,sizeof(cl_mem),(void *)&filterBuf);
    CL_status(status,"clSetKernelArg: filterBuf");
    status = clSetKernelArg(kernel_l1,2,sizeof(cl_mem),(void *)&biasBuf);
    CL_status(status,"clSetKernelArg: biasBuf");
    status = clSetKernelArg(kernel_l1,3,sizeof(cl_mem),(void *)&outputBuf1);
    CL_status(status,"clSetKernelArg: outputBuf");

    //Write data to device buffers
    status = clEnqueueWriteBuffer(command_queue,inputBuf,CL_TRUE,0,sizeof(float) * input_shape,samples,0,NULL,NULL);
    CL_status(status,"clEnqueueWriteBuffer: inputBuf");
    status = clEnqueueWriteBuffer(command_queue,filterBuf,CL_TRUE,0,sizeof(float) * n_filters1 * kernel1_size,layer1_weights,0,NULL,NULL);
    CL_status(status,"clEnqueueWriteBuffer: filterBuf");
    status = clEnqueueWriteBuffer(command_queue,biasBuf,CL_TRUE,0,sizeof(float) * n_filters1,layer1_biases,0,NULL,NULL);
    CL_status(status,"clEnqueueWriteBuffer: biasBuf");
       //  printf("fine till here\n");
    size_t global_work_size[2] = {n_filters1, output1_size};

    cl_event ev;
    status = clEnqueueNDRangeKernel(command_queue,kernel_l1,2,NULL,global_work_size,NULL,0,NULL,&ev);
   // std::cout << "clEnqueueNDRangeKernel status = " << status << std::endl;

    CL_status(status,"clEnqueueNDRangeKernel");
    clWaitForEvents(1,&ev); // Wait for the kernel to finish

    cl_ulong GPU_time_start_c1 = 0;
    cl_ulong GPU_time_end_c1 = 0; 
    clGetEventProfilingInfo(ev,CL_PROFILING_COMMAND_START,sizeof(GPU_time_start_c1),&GPU_time_start_c1,NULL);
    clGetEventProfilingInfo(ev,CL_PROFILING_COMMAND_END,sizeof(GPU_time_end_c1),&GPU_time_end_c1,NULL);
    clReleaseEvent(ev); 


    cl_ulong GPU_total_time_nano_sec = GPU_time_end_c1 - GPU_time_start_c1;
    double GPU_total_time_ms_c1 = GPU_total_time_nano_sec / 1e6;  // convert to milliseconds //PRINT_AT_END

   // std::cout  << GPU_total_time_ms_c1 << std::endl;

    //LAYER 1 COMPLETED 

    //LAYER 2 STARTS HERE

    //set kernel arguments for layer 2
    status = clSetKernelArg(kernel_l2, 0,sizeof(cl_mem), (void*)&outputBuf1);
    CL_status(status,"clSetKernelArg: outputBuf");
    status = clSetKernelArg(kernel_l2, 1, sizeof(cl_mem), (void*)&filterBuf2);
    CL_status(status,"clSetKernelArg: filterBuf2");
    status = clSetKernelArg(kernel_l2, 2, sizeof(cl_mem), (void*)&biasBuf2);
    CL_status(status,"clSetKernelArg: biasBuf2");
    status  = clSetKernelArg(kernel_l2, 3, sizeof(cl_mem), (void*)&outputBuf2);
    CL_status(status,"clSetKernelArg: outputBuf2");

    //write data to device buffers for layer 2
    status = clEnqueueWriteBuffer(command_queue, filterBuf2, CL_TRUE,0,sizeof(float)*n_filters1*n_filters2*kernel2_size, layer2_weights, 0, NULL, NULL);
    CL_status(status,"clEnqueueWriteBuffer: filterBuf2");
    status = clEnqueueWriteBuffer(command_queue, biasBuf2, CL_TRUE, 0, sizeof(float)*n_filters2, layer2_biases, 0,NULL, NULL);
    CL_status(status,"clEnqueueWriteBuffer: biasBuf2");

    size_t global_work_size_l2[2] = {n_filters2, output2_size};

    cl_event ev2;
    status = clEnqueueNDRangeKernel(command_queue, kernel_l2, 2, NULL,global_work_size_l2, NULL, 0,NULL, &ev2);
    CL_status(status,"clEnqueueNDRangeKernel: layer 2");

    clWaitForEvents(1,&ev2); // Wait for the kernel to finish
    cl_ulong GPU_time_start_c2 = 0;
    cl_ulong GPU_time_end_c2 = 0;
    clGetEventProfilingInfo(ev2,CL_PROFILING_COMMAND_START,sizeof(GPU_time_start_c2),&GPU_time_start_c2,NULL);
    clGetEventProfilingInfo(ev2,CL_PROFILING_COMMAND_END,sizeof(GPU_time_end_c2),&GPU_time_end_c2,NULL);
    clReleaseEvent(ev2);
    cl_ulong GPU_total_time_nano_sec_c2 = GPU_time_end_c2 - GPU_time_start_c2;
    double GPU_total_time_ms_c2 = GPU_total_time_nano_sec_c2 / 1e6;  // convert to milliseconds //PRINT_AT_END
    //std::cout << GPU_total_time_ms_c2 << std::endl;
    auto mid_exec = std::chrono::high_resolution_clock::now();

    //LAYER 2 COMPLETED

    //MAXPOOLING LAYER STARTS HERE
    status = clSetKernelArg(kernel_mp, 0, sizeof(cl_mem), (void*)&outputBuf2); //input to the kernel
    CL_status(status,"clSetKernelArg: outputBuf2");
    status = clSetKernelArg(kernel_mp, 1, sizeof(cl_mem), (void*)&outputBuf_pool);
    CL_status(status,"clSetKernelArg: outputBuf_pool");

    size_t global_work_size_mp[2] = {n_filters2, output2_size / maxpool_size};
    cl_event ev3;
    status = clEnqueueNDRangeKernel(command_queue, kernel_mp, 2, NULL, global_work_size_mp, NULL, 0, NULL, &ev3);
    CL_status(status,"clEnqueueNDRangeKernel: maxpooling");
    clWaitForEvents(1,&ev3); // Wait for the kernel to finish
    cl_ulong GPU_time_start_mp = 0;
    cl_ulong GPU_time_end_mp = 0;
    clGetEventProfilingInfo(ev3,CL_PROFILING_COMMAND_START,sizeof(GPU_time_start_mp),&GPU_time_start_mp,NULL);
    clGetEventProfilingInfo(ev3,CL_PROFILING_COMMAND_END,sizeof(GPU_time_end_mp),&GPU_time_end_mp,NULL);
    clReleaseEvent(ev3);

    cl_ulong GPU_total_time_nano_sec_mp = GPU_time_end_mp - GPU_time_start_mp;
    double GPU_total_time_ms_mp = GPU_total_time_nano_sec_mp / 1e6;  // convert to milliseconds //PRINT_AT_END
   // std::cout << "MaxPooling Kernel : " << GPU_total_time_ms_mp << " ms" << std::endl;
    //MAXPOOLING LAYER COMPLETED

    //read back the output from maxpooling layer
    cl_event read_ev;
    status = clEnqueueReadBuffer(command_queue, outputBuf_pool, CL_TRUE,0,sizeof(float)*n_filters2*(output2_size/maxpool_size),mp_output,0,NULL,&read_ev);
    CL_status(status,"clEnqueueReadBuffer: outputBuf_pool");

    clWaitForEvents(1,&read_ev); // Wait for the kernel to finish
    cl_ulong GPU_time_start_read = 0;
    cl_ulong GPU_time_end_read = 0;
    clGetEventProfilingInfo(read_ev,CL_PROFILING_COMMAND_START,sizeof(GPU_time_start_read),&GPU_time_start_read,NULL);
    clGetEventProfilingInfo(read_ev,CL_PROFILING_COMMAND_END,sizeof(GPU_time_end_read),&GPU_time_end_read,NULL);
    clReleaseEvent(read_ev);

    cl_ulong GPU_total_time_nano_sec_read = GPU_time_end_read - GPU_time_start_read;
    double GPU_total_time_ms_read = GPU_total_time_nano_sec_read / 1e6;  // convert to milliseconds //PRINT_AT_END
    //std::cout << "Read Buffer : " << GPU_total_time_ms_read << " ms" << std::endl;

    auto dense_exec = std::chrono::high_resolution_clock::now();
    //DENSE LAYER 1
    //Reorder
    reorder_input(mp_output,re_ordered_output);
    free(mp_output);

    /*  ON CPU
    float temp = 0;

    for(int i = 0; i<n_neurons_dense1; i++)
    {
        for(int j = 0; j<flatten_size; j++)
        {
            temp = temp + re_ordered_output[j] * dense1_weights[i*flatten_size + j];
        }
        dense1_output[i] = temp;
        temp = 0;
    }*/
    
    /* ON GPU */
    //arguments for dense layer 1
    status = clSetKernelArg(kernel_dl1, 0, sizeof(cl_mem), (void*)&dense1_inputBuf);
    CL_status(status,"clSetKernelArg: dense1_inputBuf");
    status = clSetKernelArg(kernel_dl1, 1, sizeof(cl_mem), (void*)&dense1_weightsBuf);
    CL_status(status,"clSetKernelArg: dense1_weightsBuf");
    status = clSetKernelArg(kernel_dl1, 2, sizeof(cl_mem), (void*)&dense1_biasesBuf);
    CL_status(status,"clSetKernelArg: dense1_biasesBuf");
    status = clSetKernelArg(kernel_dl1, 3, sizeof(cl_mem), (void*)&dense1_outputBuf);
    CL_status(status,"clSetKernelArg: dense1_outputBuf");

    //write data to device buffers for dense layer 1
    status = clEnqueueWriteBuffer(command_queue, dense1_inputBuf, CL_TRUE, 0, sizeof(float)*flatten_size, re_ordered_output, 0, NULL, NULL);
    CL_status(status,"clEnqueueWriteBuffer: dense1_inputBuf");
    status = clEnqueueWriteBuffer(command_queue, dense1_weightsBuf, CL_TRUE, 0, sizeof(float)*n_neurons_dense1*flatten_size, dense1_weights, 0, NULL, NULL);
    CL_status(status,"clEnqueueWriteBuffer: dense1_weightsBuf");
    status = clEnqueueWriteBuffer(command_queue, dense1_biasesBuf, CL_TRUE, 0, sizeof(float)*n_neurons_dense1, dense1_biases, 0, NULL, NULL);
    CL_status(status,"clEnqueueWriteBuffer: dense1_biasesBuf");
    size_t global_work_size_dense1[1] = {n_neurons_dense1};
    cl_event ev_dense1;

    status = clEnqueueNDRangeKernel(command_queue, kernel_dl1, 1, NULL, global_work_size_dense1, NULL, 0, NULL, &ev_dense1);
    CL_status(status,"clEnqueueNDRangeKernel: dense layer 1");

    clWaitForEvents(1,&ev_dense1); // Wait for the kernel to finish
    cl_ulong GPU_time_start_dl1 = 0;
    cl_ulong GPU_time_end_dl1 = 0;
    clGetEventProfilingInfo(ev_dense1,CL_PROFILING_COMMAND_START,sizeof(GPU_time_start_dl1),&GPU_time_start_dl1,NULL);
    clGetEventProfilingInfo(ev_dense1,CL_PROFILING_COMMAND_END,sizeof(GPU_time_end_dl1),&GPU_time_end_dl1,NULL);
    clReleaseEvent(ev_dense1);
    cl_ulong GPU_total_time_nano_sec_dl1 = GPU_time_end_dl1 - GPU_time_start_dl1;
    double GPU_total_time_ms_dl1 = GPU_total_time_nano_sec_dl1 / 1e6;  // convert to milliseconds //PRINT_AT_END

    //std::cout << GPU_total_time_ms_dl1 << std::endl;

    //DENSE LAYER 1 COMPLETED
    //DENSE LAYER 2 TO BE IMPLEMENTED SIMILARLY


    //arguments for dense layer 2 to be set here
    status = clSetKernelArg(kernel_dl2, 0, sizeof(cl_mem), (void*)&dense1_outputBuf); //input to dense layer 2 is output of dense layer 1
    CL_status(status,"clSetKernelArg: dense1_outputBuf");
    status = clSetKernelArg(kernel_dl2, 1, sizeof(cl_mem), (void*)&dense2_weightsBuf);
    CL_status(status,"clSetKernelArg: dense2_weightsBuf");
    status = clSetKernelArg(kernel_dl2, 2, sizeof(cl_mem), (void*)&dense2_biasesBuf);
    CL_status(status,"clSetKernelArg: dense2_biasesBuf");
    status = clSetKernelArg(kernel_dl2, 3, sizeof(cl_mem), (void*)&dense2_outputBuf);
    CL_status(status,"clSetKernelArg: dense2_outputBuf");

    //write data to device buffers for dense layer 2
    status = clEnqueueWriteBuffer(command_queue, dense2_weightsBuf, CL_TRUE, 0, sizeof(float)*n_neurons_dense1*n_neurons_dense2, dense2_weights, 0, NULL, NULL);
    CL_status(status,"clEnqueueWriteBuffer: dense2_weightsBuf");
    status = clEnqueueWriteBuffer(command_queue, dense2_biasesBuf, CL_TRUE, 0, sizeof(float)*n_neurons_dense2, dense2_biases, 0, NULL, NULL);
    CL_status(status,"clEnqueueWriteBuffer: dense2_biasesBuf");
    size_t global_work_size_dense2[1] = {n_neurons_dense2};
    cl_event ev_dense2;
    status = clEnqueueNDRangeKernel(command_queue, kernel_dl2, 1, NULL, global_work_size_dense2, NULL, 0, NULL, &ev_dense2);
    CL_status(status,"clEnqueueNDRangeKernel: dense layer 2");
    clWaitForEvents(1,&ev_dense2); // Wait for the kernel to finish
    cl_ulong GPU_time_start_dl2 = 0;
    cl_ulong GPU_time_end_dl2 = 0;
    clGetEventProfilingInfo(ev_dense2,CL_PROFILING_COMMAND_START,sizeof(GPU_time_start_dl2),&GPU_time_start_dl2,NULL);
    clGetEventProfilingInfo(ev_dense2,CL_PROFILING_COMMAND_END,sizeof(GPU_time_end_dl2),&GPU_time_end_dl2,NULL);
    clReleaseEvent(ev_dense2);
    cl_ulong GPU_total_time_nano_sec_dl2 = GPU_time_end_dl2 - GPU_time_start_dl2;
    double GPU_total_time_ms_dl2 = GPU_total_time_nano_sec_dl2 / 1e6;  // convert to milliseconds //PRINT_AT_END
    //std::cout  << GPU_total_time_ms_dl2  << std::endl;

    //Read back final output from dense layer 2
    cl_event read_ev2;
    status = clEnqueueReadBuffer(command_queue, dense2_outputBuf, CL_TRUE,0,sizeof(float)*n_neurons_dense2,dense2_output,0,NULL,&read_ev2);
    CL_status(status,"clEnqueueReadBuffer: dense2_outputBuf");
    clWaitForEvents(1,&read_ev2); // Wait for the kernel to finish
    cl_ulong GPU_time_start_read2 = 0;
    cl_ulong GPU_time_end_read2 = 0;
    clGetEventProfilingInfo(read_ev2,CL_PROFILING_COMMAND_START,sizeof(GPU_time_start_read2),&GPU_time_start_read2,NULL);
    clGetEventProfilingInfo(read_ev2,CL_PROFILING_COMMAND_END,sizeof(GPU_time_end_read2),&GPU_time_end_read2,NULL);
    clReleaseEvent(read_ev2);
    cl_ulong GPU_total_time_nano_sec_read2 = GPU_time_end_read2 - GPU_time_start_read2;
    double GPU_total_time_ms_read2 = GPU_total_time_nano_sec_read2 / 1e6;  // convert to milliseconds //PRINT_AT_END
    //std::cout << "Read Buffer Dense Layer 2 : " << GPU_total_time_ms_read2 << " ms" << std::endl;

    //Softmax
    float max_logit = dense2_output[0];
for (int i = 1; i < n_neurons_dense2; i++)
    if (dense2_output[i] > max_logit) max_logit = dense2_output[i];

float sum_exp = 0.0f;
for (int i = 0; i < n_neurons_dense2; i++) {
    float z = dense2_output[i] - max_logit;           // shift
    // optional clamp to avoid overflow on pathological inputs
    if (z > 80.0f) z = 80.0f;
    if (z < -80.0f) z = -80.0f;
    float e = expf(z);
    dense2_output[i] = e;
    sum_exp += e;
}

// Handle degenerate sum (all underflowed or NaNs)
if (!(sum_exp > 0.0f) || !std::isfinite(sum_exp)) {
    // fallback: one-hot on argmax of original logits
    int argmax = 0;
    for (int i = 1; i < n_neurons_dense2; ++i)
        if (dense2_output[i] > dense2_output[argmax]) argmax = i;
    for (int i = 0; i < n_neurons_dense2; ++i) dense2_output[i] = 0.0f;
    dense2_output[argmax] = 1.0f;
} else {
    float inv_sum = 1.0f / sum_exp;
    for (int i = 0; i < n_neurons_dense2; i++)
        dense2_output[i] *= inv_sum;
}
    //print all probabilities
    for (int i = 0; i < n_neurons_dense2; i++) {
       // std::cout << "Class " << i+1 << " : " << dense2_output[i] << std::endl;
    }

    //print predicted class
    int predicted_class = 0;
    float max_prob = dense2_output[0];
    for (int i = 1; i < n_neurons_dense2; i++) {
        if (dense2_output[i] > max_prob) {
            max_prob = dense2_output[i];
            predicted_class = i;
        }
    }

    //std::cout << "Pred: " << predicted_class+1 << std::endl;

    //DENSE LAYER 2 COMPLETED
    
    auto end_exec = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> total_exec_time = end_exec - start_exec;
    std::chrono::duration<double, std::milli> mid_exec_time = mid_exec - start_exec;
    std::chrono::duration<double, std::milli> dense_exec_time = end_exec - dense_exec;

#if 0
    std::cout  << GPU_total_time_ms_c1 << "ms" << std::endl;
    std::cout << GPU_total_time_ms_c2 << "ms" << std::endl;
    std::cout << GPU_total_time_ms_dl1 << "ms" << std::endl;
    std::cout  << GPU_total_time_ms_dl2  << "ms" << std::endl;
#endif
    std::cout << "Total : " << total_exec_time.count() << std::endl;   //TOTAL TIME

    return 0;
}

void reorder_input(const float* in, float* out)
{
    // in  = original array: [ch0_all_timesteps][ch1_all_timesteps]...
    // out = reordered array: [t0 all ch][t1 all ch]...
    int num_channels = 32;
    int num_timesteps = 159;
    for (int t = 0; t < num_timesteps; t++) {
        for (int ch = 0; ch < num_channels; ch++) {

            int in_idx  = ch * num_timesteps + t;   // original layout
            int out_idx = t  * num_channels + ch;   // Keras layout

            out[out_idx] = in[in_idx];
        }
    }
}
