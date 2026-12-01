    .section .rodata.nsx_fb_bench_image, "a"
    .balign 16
    .global nsx_fb_bench_image
nsx_fb_bench_image:
    .incbin NSX_FB_BENCH_IMAGE_PATH
    .global nsx_fb_bench_image_end
nsx_fb_bench_image_end:
    .section .note.GNU-stack, "", %progbits
