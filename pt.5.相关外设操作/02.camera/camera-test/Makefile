BUILD_DIR = Build
BIN = bin
LIBC_TYPE ?= uclibc

CROSS_COMPILER ?= /home/meson/luckfox/arm-rockchip830-linux-uclibcgnueabihf/bin/arm-rockchip830-linux-uclibcgnueabihf-
CC  = $(CROSS_COMPILER)gcc
CXX = $(CROSS_COMPILER)g++

# 参与编译
SRCS += main.cc
SRCS += Src/v4l2_capture.cc
SRCS += Src/framebuffer.cpp
SRCS += Src/CrosshairManager.cpp


# 编译参数 & 链接参数
INCS += -I ./Include
INCS += -I ./Src

CFLAGS += $(INCS)
CFLAGS += -Wall -std=c99

CXXFLAGS += $(INCS)
CXXFLAGS += -Wall 
CXXFLAGS += -std=c++14
CXXFLAGS += -O2

LDFLAGS += -L ./Lib
LDFLAGS += -L ./Lib/lib

LDFLAGS += -lopencv_features2d
LDFLAGS += -lopencv_highgui
LDFLAGS += -lopencv_imgproc
LDFLAGS += -lopencv_photo
LDFLAGS += -lopencv_video
LDFLAGS += -lopencv_core

DEPFLAGS = -MMD -MP


C_SRCS   := $(filter %.c, $(SRCS))
CC_SRCS  := $(filter %.cc, $(SRCS))
CXX_SRCS := $(filter %.cpp, $(SRCS))
C_OBJS   := $(addprefix $(BUILD_DIR)/, $(notdir $(patsubst %.c, %.o, $(C_SRCS))))
CC_OBJS  := $(addprefix $(BUILD_DIR)/, $(notdir $(patsubst %.cc, %.o, $(CC_SRCS))))
CXX_OBJS := $(addprefix $(BUILD_DIR)/, $(notdir $(patsubst %.cpp, %.o, $(CXX_SRCS))))

DEPS += $(C_OBJS:.o=.d)
DEPS += $(CC_OBJS:.o=.d)
DEPS += $(CXX_OBJS:.o=.d)

vpath %.c $(sort $(dir $(C_SRCS)))
vpath %.cc $(sort $(dir $(CC_SRCS)))
vpath %.cpp $(sort $(dir $(CXX_SRCS)))


.PHONY: all clean test
all: $(BIN)


$(BIN):$(C_OBJS) $(CC_OBJS) $(CXX_OBJS)
	$(CXX) $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) -c $< -o $@ $(CFLAGS) $(DEPFLAGS)

$(BUILD_DIR)/%.o: %.cc
	@mkdir -p $(dir $@)
	$(CXX) -c $< -o $@ $(CXXFLAGS) $(DEPFLAGS)

$(BUILD_DIR)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) -c $< -o $@ $(CXXFLAGS) $(DEPFLAGS)


# 清理构建文件
clean:
	rm -rf $(BUILD_DIR) $(BIN)

# 测试变量内容
test:
	@echo $(C_SRCS)
	@echo $(C_OBJS)
	@echo $(CC_SRCS)
	@echo $(CC_OBJS)
	@echo $(CXX_SRCS)
	@echo $(CXX_OBJS)

-include $(DEPS)
