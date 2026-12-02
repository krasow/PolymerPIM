ifndef UPMEM_HOME
$(error UPMEM_HOME is not defined. Please source upmem_env.sh.)
endif

DAPPA_HOME ?= $(abspath $(dir $(lastword $(MAKEFILE_LIST)))../../../opt/DaPPA)
DAPPA_LIB := $(DAPPA_HOME)/build/release
TESTS_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))..)

CXXFLAGS := -std=c++17 -O3 -fopenmp -fwrapv -DBENCH_DIR='"$(TESTS_DIR)"' \
    -I$(DAPPA_HOME)/include \
    -I$(DAPPA_HOME)/third_party -I$(DAPPA_HOME)/src -I$(TESTS_DIR) \
    -I$(TESTS_DIR)/dappa `dpu-pkg-config --cflags dpu`
LIBS := -L$(DAPPA_LIB) -Wl,-rpath,$(DAPPA_LIB) -ldappa \
    `dpu-pkg-config --libs dpu`

BIN_DIR := bin
HOST := $(BIN_DIR)/host

.PHONY: all clean

all: $(HOST)

$(HOST): host.cpp Param.h $(wildcard Param.generated.h) $(TESTS_DIR)/dappa/dappa_bench.h
	@test -f $(DAPPA_LIB)/libdappa.so || { echo "DaPPA missing: run scripts/install_dappa.sh" >&2; exit 1; }
	@mkdir -p $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $(EXTRA_FLAGS) host.cpp -o $@ $(LIBS)

clean:
	rm -rf $(BIN_DIR)
