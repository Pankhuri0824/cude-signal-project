NVCC = nvcc
CXXFLAGS = -std=c++11
LDFLAGS = -lcufft

all:
	$(NVCC) src/main.cu -o signalproc $(CXXFLAGS) $(LDFLAGS)
