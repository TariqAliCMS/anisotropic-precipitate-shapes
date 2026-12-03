NVCC  ?= nvcc
ARCH  ?= -arch=sm_86
FLAGS ?= -O3
LIBS  := -lcufft -lcuda -lcudart -lcurand -lcublas

all: bin/aps2d

bin/aps2d: src/*.cu include/aps2d.h
	@mkdir -p bin
	cd src && $(NVCC) $(FLAGS) $(ARCH) aps2d.cu -o ../bin/aps2d $(LIBS)

clean:
	rm -rf bin

.PHONY: all clean
