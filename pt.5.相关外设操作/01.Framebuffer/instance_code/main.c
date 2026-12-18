#include "framebuffer.h"

#include <unistd.h>


extern const unsigned char gImage_jason[691200];


int main()
{

    uint32_t color[] = 
    {
        RED   ,
        ORANGE,
        YELLOW,
        GREEN ,
        CYAN  ,
        BLUE  ,
        PURPLE,
        GRAY  ,
        BLACK ,
        WHITE
    };


    fb_t fb0;

    fb_open(&fb0, "/dev/fb0");
    fb_clear(&fb0, BLACK);

    fb_display_image(&fb0, 0, 0, gImage_jason, 480, 480);

    // for(int i = 0; i < sizeof(color) / sizeof(uint32_t); i++)
    // {
    //     fb_clear(&fb0, color[i]);
    //     sleep(5);
    // }

    fb_close(&fb0);

    return 0;
}