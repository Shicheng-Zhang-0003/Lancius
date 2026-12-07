# 2M2 CPU Makefile — Qwen-as-CU / Lancius-as-ALU (C Implementation)

CC      := gcc
CFLAGS  := -O2 -Wall -Wextra -Wpedantic -Werror -Wno-format-truncation -std=c11 \
           -Iinclude -I../../include
LDFLAGS := ../../build/lib/liblancius.a -lm -lpthread -lgomp

SRC_DIR  := src
INC_DIR  := include
BIN_DIR  := bin

SRCS := $(wildcard $(SRC_DIR)/*.c)
OBJS := $(patsubst $(SRC_DIR)/%.c,$(BIN_DIR)/%.o,$(SRCS))
TARGET := $(BIN_DIR)/cpu

.PHONY: all clean run test

all: $(TARGET)

$(BIN_DIR):
	@mkdir -p $(BIN_DIR)

$(TARGET): $(OBJS) | $(BIN_DIR)
	$(CC) $(CFLAGS) -o $@ $(OBJS) $(LDFLAGS)

$(BIN_DIR)/%.o: $(SRC_DIR)/%.c | $(BIN_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

run: $(TARGET)
	@echo "Running 2M2 CPU..."
	@./$(TARGET)

test: $(TARGET)
	@./tests/run_tests.sh

clean:
	@rm -rf $(BIN_DIR)

help:
	@echo "2M2 CPU Build Targets:"
	@echo "  all      - Build the CPU binary"
	@echo "  run      - Build and run with default settings"
	@echo "  test     - Run the full 2M2 test suite"
	@echo "  clean    - Remove build artifacts"
	@echo ""
	@echo "Usage: ./bin/cpu [--models DIR] [--lancius PATH] [--load-qwen]"
	@echo "              [--problem TEXT] [--candidate TEXT] [--plan-file FILE]"
	@echo "              [--ensemble] [--feature-file FILE] [--family FAMILY]"
	@echo "              [--clone N] [--asm-file FILE] [--max-cycles N]"
	@echo "              [--program N] [--qwen-cmd CMD] [--qwen-decide]"