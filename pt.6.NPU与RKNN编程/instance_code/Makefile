BUILD_DIR = Build
BIN = bin
LIBC_TYPE ?= uclibc

CROSS_COMPILER ?= /home/meson/luckfox/arm-rockchip830-linux-uclibcgnueabihf/bin/arm-rockchip830-linux-uclibcgnueabihf-
CC  = $(CROSS_COMPILER)gcc
CXX = $(CROSS_COMPILER)g++

# 参与编译
SRCS += main.cc
SRCS += src/retinaface.cc


# 编译参数 & 链接参数
CFLAGS += -Wall
CXXFLAGS += -I ./include
CXXFLAGS += -I ./include/rknn 
CXXFLAGS += -DRV1106_1103
CXXFLAGS += -O2 -g -std=c++11 -Wall

OPENCV_LIBS := \
	lib/$(LIBC_TYPE)/lib/libopencv_core.a \
	lib/$(LIBC_TYPE)/lib/libopencv_imgproc.a \
	lib/$(LIBC_TYPE)/lib/libopencv_highgui.a \
	lib/$(LIBC_TYPE)/lib/libopencv_photo.a \
	lib/$(LIBC_TYPE)/lib/libopencv_video.a \
	lib/$(LIBC_TYPE)/lib/libopencv_features2d.a

JPEG_LIB := third_party/jpeg_turbo/armhf_uclibc/libturbojpeg.a

LDFLAGS += -L./lib/$(LIBC_TYPE)
LDFLAGS += -Wl,--start-group
LDFLAGS += $(OPENCV_LIBS)
LDFLAGS += $(JPEG_LIB)
LDFLAGS += -lrknnmrt
LDFLAGS += -Wl,--end-group
LDFLAGS += -Wl,-rpath,'$$ORIGIN/lib/$(LIBC_TYPE)'
LDFLAGS += -lpthread -lm -ldl -lrt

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


.PHONY: all clean test copy install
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

copy:
	cp $(BIN) $(NFS_DIR)

install: $(BIN)
	@mkdir -p install/bin install/model
	cp $(BIN) install/bin/
	cp model/*.rknn install/model/

# 测试变量内容
test:
	@echo $(C_SRCS)
	@echo $(C_OBJS)
	@echo $(CC_SRCS)
	@echo $(CC_OBJS)
	@echo $(CXX_SRCS)
	@echo $(CXX_OBJS)

-include $(DEPS)
