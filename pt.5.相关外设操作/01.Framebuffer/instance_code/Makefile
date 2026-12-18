
CROSS_COMPILER = arm-rockchip830-linux-uclibcgnueabihf-
CC  = $(CROSS_COMPILER)gcc
CXX = $(CROSS_COMPILER)g++

BIN = bin

$(BIN): main.c framebuffer.c jason.c
	$(CC) $^ -o $@
