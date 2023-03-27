# Install_requires
* torch (with cuda)
* onnx

# Installation
```
git clone https://github.com/sunwoolee/lptorch.git
cd lptorch
make clean
make run
```

# Installation with multiple CUDA architectures
Check your GPU compute capability at https://developer.nvidia.com/cuda-gpus#compute  
```
export TORCH_CUDA_ARCH_LIST="{your GPU compute capability}"
# export TORCH_CUDA_ARCH_LIST="6.1 7.5 8.6"
```
Follow **Installation** in the latest cuda architecture environment.