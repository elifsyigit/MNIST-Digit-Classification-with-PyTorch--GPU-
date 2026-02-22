To execute the code, you must either modify how the dataset is called or download the MNIST dataset from [this link](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv) and move it to the related file directory.

*Profiler Results*
If you look at the profiler output, you'll notice the CPU time is way higher than the CUDA time. This happens because the model is just too small, not because the GPU isn't working.

With only two linear layers and a batch size of 32, the peak GPU memory is barely 18 MB. The GPU blasts through these matrix operations instantly.

The real bottleneck here is the kernel launch overhead. The CPU actually spends more time scheduling the operations and moving small chunks of data to the GPU than the GPU spends doing the math. To actually saturate the GPU and see the CUDA time take over, we would need a much larger batch size or a deeper network.