ROOT := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
CXX ?= g++
CXXFLAGS ?= -O3 -DNDEBUG -std=c++17 -fopenmp -Wall -Wextra
LDLIBS ?= -ljpeg -lcrypto
BUILD_DIR ?= $(ROOT)build
PYTHON ?= python3
PREFIX ?= /usr/local
BIN := $(BUILD_DIR)/adacodec_preprocess
SRC := $(ROOT)src/adacodec_preprocess.cpp

ifeq ($(NATIVE),1)
CXXFLAGS += -march=native
endif

.PHONY: all clean test install
all: $(BIN)

$(BIN): $(SRC)
	mkdir -p "$(BUILD_DIR)"
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) "$<" -o "$@" $(LDFLAGS) $(LDLIBS)

test: $(BIN)
	ADACODEC_PREPROCESS_BIN="$(BIN)" $(PYTHON) -m unittest discover -s "$(ROOT)tests" -v

install: $(BIN)
	install -d "$(DESTDIR)$(PREFIX)/bin"
	install -m 755 "$(BIN)" "$(DESTDIR)$(PREFIX)/bin/adacodec_preprocess"

clean:
	rm -f "$(BIN)"
