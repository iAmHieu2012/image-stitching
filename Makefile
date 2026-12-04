NVCC      := $(shell which nvcc 2>/dev/null || echo /opt/cuda/bin/nvcc)
CXX       := g++
CXXFLAGS  := -O3 -std=c++17 -Wall -Wextra
# sm_75 = Tesla T4 (Colab). -arch=sm_75 cũng nhúng PTX nên vẫn chạy được trên GPU mới hơn (L4, A100).
ARCH      ?= -arch=sm_75
NVCCFLAGS := -O3 -std=c++17 $(ARCH)

TARGET    := stitch
CPU_SRCS  := src/v0_sequential.cpp src/v0_helpers.cpp src/stb_impl.cpp
GPU_SRCS  := src/v1_basic.cu src/v2_memory.cu src/v3_parallel.cu src/v4_pipeline.cu
HEADERS   := src/common.h src/versions.h src/cuda_utils.cuh src/v0_helpers.h

all: $(TARGET)

$(TARGET): src/main.cu $(GPU_SRCS) $(CPU_SRCS) $(HEADERS)
	@if [ -x "$(NVCC)" ]; then \
		echo "Compiling with $(NVCC)..."; \
		$(NVCC) $(NVCCFLAGS) src/main.cu $(GPU_SRCS) $(CPU_SRCS) -o $(TARGET); \
	else \
		echo "nvcc not found, compiling CPU build (V0 only) with $(CXX)..."; \
		$(CXX) $(CXXFLAGS) -x c++ src/main.cu -x c++ src/v0_sequential.cpp src/stb_impl.cpp -o $(TARGET); \
	fi

cpu: src/main.cu $(CPU_SRCS) $(HEADERS)
	$(CXX) $(CXXFLAGS) -x c++ src/main.cu -x c++ src/v0_sequential.cpp src/stb_impl.cpp -o $(TARGET)

# Công cụ minh hoạ: ghi kết quả từng stage của V0 (chạy CPU, không cần GPU)
stage_dump: tools/stage_dump.cpp src/v0_sequential.cpp src/stb_impl.cpp src/common.h src/versions.h
	$(CXX) $(CXXFLAGS) -Isrc tools/stage_dump.cpp src/stb_impl.cpp -o stage_dump

clean:
	rm -f $(TARGET) stage_dump

.PHONY: all cpu clean
