# FortInfer — plain Makefile for Linux / macOS. Needs gfortran >= 15
# (do concurrent locality specifiers: local / shared / default(none)).
#
#   make                 release build: build/<os>/release/fortinfer (os = linux, darwin)
#   make test            release build + unit tests
#   make debug           -O0 -g -fcheck=all into build/<os>/debug (tests: make MODE=debug test)
#   make ARCH=x86-64-v3  portable instead of -march=native (ARCH= for compiler default)
#   make ptx             regenerate src/fortinfer_cuda_ptx.f90 (needs nvcc; optional,
#                        the generated file is checked in)
#   make install PREFIX=$HOME/.local
#
# Windows uses build.ps1 (or CMake); this file is for POSIX systems.

FC      ?= gfortran
ifeq ($(origin FC),default)
FC      := gfortran
endif
UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)
# separate from build.ps1's build/release, so a shared checkout (WSL) never mixes objects
PLATFORM := $(shell uname -s | tr A-Z a-z)
FC_MAJOR := $(shell $(FC) -dumpversion | cut -d. -f1)
STD     ?= -std=f2023
ifeq ($(shell [ $(FC_MAJOR) -ge 15 ] && echo ok),)
  $(error gfortran >= 15 is required, $(FC) is version $(FC_MAJOR); set FC=gfortran-15)
endif
ARCH    ?= native
PREFIX  ?= /usr/local
NVCC    ?= nvcc

ifneq ($(ARCH),)
  ifneq ($(filter arm64 aarch64,$(UNAME_M)),)
    ARCHFLAG := -mcpu=$(ARCH)
  else
    ARCHFLAG := -march=$(ARCH)
  endif
endif

COMMON  := $(STD) -fimplicit-none -Wall -Wno-maybe-uninitialized
ifeq ($(MODE),debug)
  OUT    := build/$(PLATFORM)/debug
  FFLAGS := $(COMMON) -O0 -g -fcheck=all -fbacktrace -ffpe-trap=invalid,zero -fopenmp
  LDRT   := -fopenmp
else
  OUT    := build/$(PLATFORM)/release
  FFLAGS := $(COMMON) -O3 $(ARCHFLAG) -ffast-math -funroll-loops -fopenmp
  # Bundle the compiler runtimes. A fully static glibc binary could not dlopen
  # libcuda.so.1, so libc stays shared. libgomp.a is linked by path when the
  # compiler ships it (Linux, Homebrew gcc); otherwise fall back to -lgomp.
  LIBGOMP_A := $(shell $(FC) -print-file-name=libgomp.a)
  LIBQM_A   := $(shell $(FC) -print-file-name=libquadmath.a)
  ifneq ($(wildcard $(LIBGOMP_A)),)
    LDRT := -static-libgfortran -static-libgcc $(LIBGOMP_A) -lpthread
    ifneq ($(wildcard $(LIBQM_A)),)
      LDRT += $(LIBQM_A)
    endif
  else
    LDRT := -static-libgfortran -static-libgcc -fopenmp
  endif
endif
ifeq ($(UNAME_S),Linux)
  LDLIBS := -ldl -lm
endif

SRCS := src/fortinfer_types.f90 src/fortinfer_os.F90 src/fortinfer_math.f90 src/fortinfer_lora.f90 \
        src/fortinfer_loader.f90 src/fortinfer_tokenizer.f90 src/fortinfer_cuda_ptx.f90 \
        src/fortinfer_cuda.F90 src/fortinfer_transformer.f90 src/fortinfer_sampler.f90 \
        src/fortinfer_capi.f90 src/fortinfer_finetune.f90
OBJS := $(foreach s,$(SRCS),$(OUT)/$(notdir $(basename $(s))).o)

.PHONY: all release debug test check ptx install uninstall clean
all release: $(OUT)/fortinfer

debug:
	$(MAKE) MODE=debug all

$(OUT):
	mkdir -p $(OUT)

# Modules must be compiled in dependency order: each object depends on the previous one.
$(OUT)/fortinfer_types.o:       src/fortinfer_types.f90 | $(OUT)
$(OUT)/fortinfer_os.o:          src/fortinfer_os.F90 $(OUT)/fortinfer_types.o
$(OUT)/fortinfer_math.o:        src/fortinfer_math.f90 $(OUT)/fortinfer_os.o
$(OUT)/fortinfer_lora.o:        src/fortinfer_lora.f90 $(OUT)/fortinfer_math.o
$(OUT)/fortinfer_loader.o:      src/fortinfer_loader.f90 $(OUT)/fortinfer_lora.o
$(OUT)/fortinfer_tokenizer.o:   src/fortinfer_tokenizer.f90 $(OUT)/fortinfer_loader.o
$(OUT)/fortinfer_cuda.o:        src/fortinfer_cuda.F90 $(OUT)/fortinfer_tokenizer.o $(OUT)/fortinfer_cuda_ptx.o
$(OUT)/fortinfer_transformer.o: src/fortinfer_transformer.f90 $(OUT)/fortinfer_cuda.o
$(OUT)/fortinfer_sampler.o:     src/fortinfer_sampler.f90 $(OUT)/fortinfer_transformer.o
$(OUT)/fortinfer_capi.o:        src/fortinfer_capi.f90 $(OUT)/fortinfer_sampler.o
$(OUT)/fortinfer_finetune.o:    src/fortinfer_finetune.f90 $(OUT)/fortinfer_capi.o

# ~1 MB of string literals: no optimisation needed
$(OUT)/fortinfer_cuda_ptx.o: src/fortinfer_cuda_ptx.f90 | $(OUT)
	$(FC) $(STD) -O0 -ffree-line-length-none -J $(OUT) -c $< -o $@

$(OUT)/%.o:
	$(FC) $(FFLAGS) -J $(OUT) -c $< -o $@

$(OUT)/fortinfer: app/main.f90 $(OBJS)
	$(FC) $(FFLAGS) -J $(OUT) $^ $(LDRT) $(LDLIBS) -o $@
	@echo "built $@ ($(STD), gfortran $(FC_MAJOR))"

$(OUT)/test_math: test/test_math.f90 $(OBJS)
	$(FC) $(FFLAGS) -J $(OUT) $^ $(LDRT) $(LDLIBS) -o $@

test check: $(OUT)/fortinfer $(OUT)/test_math
	./$(OUT)/test_math

ptx:
	mkdir -p build
	$(NVCC) -ptx -arch=compute_61 -O3 -Wno-deprecated-gpu-targets gpu/kernels.cu -o build/kernels.ptx
	$(NVCC) -ptx -arch=compute_80 -O3 gpu/kernels.cu -o build/kernels_sm80.ptx
	$(FC) $(STD) -O2 tools/embed_ptx.f90 -o build/embed_ptx
	./build/embed_ptx src/fortinfer_cuda_ptx.f90 cuda_ptx_source build/kernels.ptx \
	  cuda_ptx_sm80 build/kernels_sm80.ptx

install: $(OUT)/fortinfer
	install -d $(DESTDIR)$(PREFIX)/bin
	install -m 755 $(OUT)/fortinfer $(DESTDIR)$(PREFIX)/bin/fortinfer

uninstall:
	rm -f $(DESTDIR)$(PREFIX)/bin/fortinfer

clean:
	rm -rf build/$(PLATFORM)
